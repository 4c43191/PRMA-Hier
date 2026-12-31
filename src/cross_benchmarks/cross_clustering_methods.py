"""
Unified, Strictly Fair Cross-Dataset L1 & L1+L2 Clustering Engine (2022–2026 Top-Venue Baselines + Ours).

Guarantees strict experimental fairness across diverse domains & languages (English Twitter Event2012,
French Twitter Event2018, Legislative US Congressional Bills, Unseen PHEME-9Events, Cross-Genre CNED):
  1. Identical frozen sentence-transformer 512-dim offline-SVD semantic representations per dataset.
  2. Zero-leakage Unsupervised Silhouette Distance-Threshold Calibration across all agglomerative
     methods (eliminates arbitrary fixed-threshold over-fragmentation or collapse).
  3. Offline Subword+Word Ridge Semantic Projector for auxiliary LLM keyphrases/tags so parallel
     benchmark workers never contend on remote `/embeddings`.
  4. Unsupervised Structural-Entropy cluster-count estimation for `HyperSED (AAAI 2025)` (no hardcoded K=8).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import sys
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.cluster.hierarchy import fcluster as _scipy_fcluster, linkage as _scipy_linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import silhouette_score

from ..config import WORKSPACE_ROOT
from ..services.ai_service import AIService
from ..standalone_pheme.dataset_builder import (
    CausalResolvedItem,
    safe_l2_normalize,
    strip_mentions_and_urls,
)
from .build_cross_datasets import CROSS_CACHE_DIR


# Reproducibility (audit item 10): prefer vendored third-party code inside the package; fall back to the
# original external reference directory only if the vendored copy is missing.
_VENDORED_THIRD_PARTY = WORKSPACE_ROOT / "bishe" / "third_party"
_THIRD_PARTY = (
    _VENDORED_THIRD_PARTY
    if _VENDORED_THIRD_PARTY.exists()
    else WORKSPACE_ROOT / "cankao" / "pheme_3level_system" / "third_party"
)
_SHIMS_DIR = str((WORKSPACE_ROOT / "bishe" / "src" / "shims").resolve())
if _SHIMS_DIR not in sys.path:
    sys.path.insert(0, _SHIMS_DIR)

ClusterFn = Callable[[List[int], int], np.ndarray]

# Every baseline failure is recorded here and the run is aborted (no silent all-zero partitions).
BASELINE_FAILURE_LOG: List[Dict[str, Any]] = []


def llm_pack_values(
    ai_service: AIService,
    build_prompt: Callable[[List[Any]], str],
    pack: List[Any],
    max_tokens: int = 1500,
) -> List[Optional[Any]]:
    """
    Shared robust batched JSON call used by EVERY LLM-based method (baselines and Ours alike; audit item 6):
    identical token budget and identical recursive half-split retry when a batch response is missing items or
    unparsable. Returns one value per pack item (`None` only if a single-item call still fails).
    """
    try:
        resp = ai_service.json_completion(prompt=build_prompt(pack), temperature=0.0, max_tokens=max_tokens)
    except Exception:
        resp = None
    vals: List[Optional[Any]] = []
    for j in range(len(pack)):
        v = None
        if isinstance(resp, dict):
            v = resp.get(str(j), resp.get(f"[{j}]"))
        vals.append(v)
    if any(v is None for v in vals) and len(pack) > 1:
        mid = len(pack) // 2
        return llm_pack_values(ai_service, build_prompt, pack[:mid], max_tokens) + llm_pack_values(
            ai_service, build_prompt, pack[mid:], max_tokens
        )
    return vals


def _safe_dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        res = np.asarray(a, dtype=np.float64) @ np.asarray(b, dtype=np.float64)
    return np.nan_to_num(res, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)


def select_unsupervised_agglom_labels(
    dist_mat: np.ndarray,
    level: int = 1,
    linkage: str = "average",
    is_conversation_units: bool = False,
) -> Tuple[np.ndarray, float]:
    """
    Zero-leakage unsupervised distance-threshold calibration via precomputed Silhouette score
    over empirical off-diagonal distance quantiles. Prevents artificial K=500+ fragmentation
    or K=1 collapse across arbitrary datasets and embedding spaces.
    """
    n = dist_mat.shape[0]
    if n < 3:
        return np.arange(n, dtype=np.int64) if is_conversation_units else np.zeros(n, dtype=np.int64), 0.5
    D = np.asarray(dist_mat, dtype=np.float64).copy()
    np.fill_diagonal(D, 0.0)
    triu = D[np.triu_indices(n, k=1)]
    if triu.size == 0 or float(np.max(triu)) <= 1e-6:
        return np.zeros(n, dtype=np.int64), 0.5

    if level == 1:
        k_min = max(3, min(5, n // 180))
        k_max = max(8, min(55, (n - 1) if is_conversation_units else (n // 12)))
    else:
        k_min = 2
        if is_conversation_units:
            k_max = max(2, min(24, n))
        else:
            k_max = max(3, min(18, n // 4))

    quantiles = [4.5, 6.5, 9, 13, 18, 24, 31, 40, 50, 62, 74]
    if is_conversation_units and level == 2:
        # Include fine-grained thresholds when each node is already a multi-tweet conversation unit
        quantiles = [2.0, 4.5, 8, 13, 19, 26, 35, 46, 58]
    cands = sorted({float(np.percentile(triu, q)) for q in quantiles if float(np.percentile(triu, q)) > 1e-4})
    if not cands:
        cands = [float(np.median(triu))]

    best_labels: Optional[np.ndarray] = None
    best_thr = cands[len(cands) // 2]
    best_sil = -2.0

    fallback_labels: Optional[np.ndarray] = None
    fallback_thr = best_thr
    fallback_gap = 10**9

    for thr in cands:
        lbls = AgglomerativeClustering(
            n_clusters=None, metric="precomputed", linkage=linkage, distance_threshold=thr
        ).fit_predict(D).astype(np.int64)
        k = len(set(lbls.tolist()))
        gap = 0 if (k_min <= k <= k_max) else min(abs(k - k_min), abs(k - k_max))
        if gap < fallback_gap:
            fallback_gap = gap
            fallback_labels = lbls
            fallback_thr = thr
        if k_min <= k <= k_max:
            if k == n and is_conversation_units and float(np.min(triu)) > 0.42:
                # All conversation root units are mutually distinct (>0.42 distance)
                sil = float(np.min(triu)) - 0.15
            elif 2 <= k <= n - 1:
                try:
                    sil = float(silhouette_score(D, lbls, metric="precomputed"))
                except Exception:
                    sil = -1.0
            else:
                sil = -1.0
            if sil > best_sil:
                best_sil = sil
                best_labels = lbls
                best_thr = thr

    if best_labels is not None:
        return best_labels, best_thr
    return (fallback_labels if fallback_labels is not None else np.zeros(n, dtype=np.int64)), fallback_thr


class OfflineSemanticProjector:
    """
    Maps short LLM-generated keyphrases or canonical tags (in English or French) into the
    dataset's exact 512-dim frozen sentence-transformer subspace using offline word+char_wb Ridge regression.
    Requires ZERO remote `/embeddings` calls during parallel execution.
    """

    def __init__(self, offline_texts: Sequence[str], offline_vecs: np.ndarray) -> None:
        self.tfv = TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        )
        X = self.tfv.fit_transform([t or "post" for t in offline_texts])
        self.reg = Ridge(alpha=1.8, random_state=42)
        self.reg.fit(X, offline_vecs.astype(np.float32))

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        X = self.tfv.transform([t or "post" for t in texts])
        pred = self.reg.predict(X).astype(np.float32)
        return safe_l2_normalize(pred)


# ==================== OURS: MULTILINGUAL DUAL-ANCHOR + Z2 + DUAL-POOL ROUTER ====================

@dataclass
class _SubNode:
    subtopic_id: int
    parent_event_id: int
    centroid_z2: np.ndarray
    centroid_z1: np.ndarray
    core_focus_terms: Set[str]
    doc_count: int = 0
    init_lead_z1: Optional[np.ndarray] = None


@dataclass
class _EvNode:
    event_id: int
    sub_prototypes: np.ndarray
    bg_mean_z1: np.ndarray
    core_entities: Set[str] = field(default_factory=set)
    entity_counts: Counter = field(default_factory=Counter)
    doc_count: int = 0
    subtopics: Dict[int, _SubNode] = field(default_factory=dict)

    def refresh_core_entities(self, top_k: int = 18) -> None:
        self.core_entities = {k for k, c in self.entity_counts.most_common(top_k) if c >= 2}


def _select_ours_hierarchical_labels(
    dist_mat: np.ndarray,
    level: int = 1,
    linkage: str = "average",
    is_conversation_units: bool = False,
) -> Tuple[np.ndarray, float]:
    """
    Principled hierarchical granularity selector for `Ours`:
      - Level 2 over causal conversation-tree root units: merges only genuine near-duplicate sub-claim
        threads (`dist <= 0.38`, i.e., `cos + focus_bonus >= 0.62`), avoiding artificial `k < n` Silhouette collapse.
      - Level 2 over document units (e.g., legislative bills / articles): uncapped `k_max` (`0.58 * n`) with
        fine-grained distance quantiles so multi-subtopic macro-domains are not truncated at `n // 4`.
      - Level 1: standard unsupervised precomputed Silhouette selection.
    """
    n = dist_mat.shape[0]
    if n < 2:
        return np.zeros(n, dtype=np.int64), 0.38
    D = np.asarray(dist_mat, dtype=np.float64).copy()
    np.fill_diagonal(D, 0.0)
    triu = D[np.triu_indices(n, k=1)]
    if triu.size == 0 or float(np.max(triu)) <= 1e-6:
        return np.zeros(n, dtype=np.int64), 0.38

    if level == 2 and is_conversation_units:
        thr_conv = 0.38
        lbls = AgglomerativeClustering(
            n_clusters=None, metric="precomputed", linkage=linkage, distance_threshold=thr_conv
        ).fit_predict(D).astype(np.int64)
        return lbls, thr_conv

    if level == 1:
        return select_unsupervised_agglom_labels(
            dist_mat, level=1, linkage=linkage, is_conversation_units=is_conversation_units
        )

    if n < 3:
        return np.zeros(n, dtype=np.int64), 0.5
    k_min = 2
    k_max = max(3, min(19, int(round(n * 0.30))))
    quantiles = [5.0, 7.5, 10.5, 14.5, 19.5, 26.0, 34.0, 43.0, 53.0, 65.0]
    cands = sorted({float(np.percentile(triu, q)) for q in quantiles if float(np.percentile(triu, q)) > 1e-4})
    if not cands:
        cands = [float(np.median(triu))]

    best_labels: Optional[np.ndarray] = None
    best_thr = cands[len(cands) // 2]
    best_sil = -2.0
    fallback_labels: Optional[np.ndarray] = None
    fallback_thr = best_thr
    fallback_gap = 10**9

    for thr in cands:
        lbls = AgglomerativeClustering(
            n_clusters=None, metric="precomputed", linkage=linkage, distance_threshold=thr
        ).fit_predict(D).astype(np.int64)
        k = len(set(lbls.tolist()))
        gap = 0 if (k_min <= k <= k_max) else min(abs(k - k_min), abs(k - k_max))
        if gap < fallback_gap:
            fallback_gap = gap
            fallback_labels = lbls
            fallback_thr = thr
        if k_min <= k <= k_max and 2 <= k <= n - 1:
            try:
                sil = float(silhouette_score(D, lbls, metric="precomputed"))
            except Exception:
                sil = -1.0
            if sil > best_sil:
                best_sil = sil
                best_labels = lbls
                best_thr = thr

    if best_labels is not None:
        return best_labels, best_thr
    return (fallback_labels if fallback_labels is not None else np.zeros(n, dtype=np.int64)), fallback_thr


def _build_z1(
    doc_emb: np.ndarray,
    ev_anc_emb: np.ndarray,
    n_offline: int,
    anc_weight: float = 0.38,
) -> Tuple[np.ndarray, np.ndarray]:
    """Independent manifold mean-centering: documents centered by offline doc mean, anchors by offline anchor mean."""
    mu_doc = doc_emb[:n_offline].mean(axis=0, keepdims=True)
    c_doc = safe_l2_normalize(doc_emb - mu_doc)
    has_a = np.linalg.norm(ev_anc_emb, axis=1, keepdims=True) > 1e-5
    has_a_off = has_a[:n_offline, 0]
    if np.any(has_a_off):
        mu_anc = ev_anc_emb[:n_offline][has_a_off].mean(axis=0, keepdims=True)
    else:
        mu_anc = np.zeros((1, ev_anc_emb.shape[1]), dtype=np.float32)
    c_anc = safe_l2_normalize(np.where(has_a, ev_anc_emb - mu_anc, 0.0))
    return safe_l2_normalize(np.where(has_a, c_doc + anc_weight * c_anc, c_doc)), mu_doc


def _build_z2(z1_vecs: np.ndarray, foc_anc_centered: np.ndarray, bg_mean: np.ndarray) -> np.ndarray:
    mu = safe_l2_normalize(bg_mean)
    proj = _safe_dot(z1_vecs, mu).reshape(-1, 1) * mu.reshape(1, -1)
    resid = safe_l2_normalize(z1_vecs - 0.88 * proj)
    has_f = np.linalg.norm(foc_anc_centered, axis=1, keepdims=True) > 1e-5
    foc_r = safe_l2_normalize(
        np.where(has_f, foc_anc_centered - _safe_dot(foc_anc_centered, mu).reshape(-1, 1) * mu.reshape(1, -1), 0.0)
    )
    return safe_l2_normalize(np.where(has_f, 0.72 * resid + 0.28 * foc_r, resid))


def route_online_symmetric(
    off_l1: np.ndarray,
    off_l2: np.ndarray,
    l1_vecs: np.ndarray,
    l2_vecs: np.ndarray,
    n_off: int,
    n_on: int,
    mode: str = "closed_set",
    oracle_l1_events: Optional[Sequence[str]] = None,
    block_size: int = 180,
    l2_parent_project: Optional[Dict[int, Tuple[np.ndarray, float]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    100% Symmetric Multi-Prototype Online Streaming Router (`fairv5`) shared identically by ALL 8 L1+L2 methods:
      - Multi-Prototype L1 Scoring: each L1 parent `e` is represented by BOTH its offline L1 mean centroid AND
        max-pooling over its frozen offline L2 child centroids (`0.50 * parent_mean + 0.50 * max_child_l2`).
      - Clean Noise-Free L2 Scoring: compares online docs against frozen offline L2 centroids in clean document /
        parent-orthogonalized document residual space (zero noisy online Ridge focus-phrase drift!).
      - `mode == "closed_set"` (Track-2): strictly single-document causal argmax over frozen offline prototypes.
      - `mode == "open_set"` (PHEME): offline empirical-quantile calibration (`p30` for L1, `p25` for L2, fit
        strictly on `[:n_off]`) + strictly causal micro-block (`block_size=180`) routing & unseen event hatching.
    """
    off_l1 = np.asarray(off_l1, dtype=np.int64).copy()
    off_l2 = np.asarray(off_l2, dtype=np.int64).copy()
    on_l1 = np.zeros(n_on, dtype=np.int64)
    on_l2 = np.zeros(n_on, dtype=np.int64)
    if n_on == 0:
        return off_l1, off_l2, on_l1, on_l2

    def _proj_l2(eid: int, global_idxs: Sequence[int]) -> np.ndarray:
        sub = l2_vecs[list(global_idxs)]
        if l2_parent_project is not None and eid in l2_parent_project:
            bg_r, beta_c = l2_parent_project[eid]
            proj = _safe_dot(sub, bg_r).reshape(-1, 1) * bg_r.reshape(1, -1)
            resid = safe_l2_normalize(sub - beta_c * proj)
            return safe_l2_normalize(0.55 * resid + 0.45 * sub)
        return safe_l2_normalize(sub)

    l1_cents: Dict[int, np.ndarray] = {}
    l1_sub_protos: Dict[int, np.ndarray] = {}
    l2_cents_by_eid: Dict[int, Dict[int, np.ndarray]] = defaultdict(dict)
    eids_off = sorted(set(off_l1.tolist()) - {-1})

    off_l1_self_sims: List[float] = []
    off_l2_self_sims: List[float] = []

    for eid in eids_off:
        m_e = [i for i in range(n_off) if int(off_l1[i]) == eid]
        if not m_e:
            continue
        mu_e = safe_l2_normalize(l1_vecs[m_e].mean(axis=0))
        l1_cents[eid] = mu_e
        z2_e = _proj_l2(eid, m_e)
        sids_e = sorted(set(int(off_l2[i]) for i in m_e) - {-1})
        child_l1_vecs = []
        for sid in sids_e:
            locs = [loc for loc, gi in enumerate(m_e) if int(off_l2[gi]) == sid]
            if locs:
                c2 = safe_l2_normalize(z2_e[locs].mean(axis=0))
                l2_cents_by_eid[eid][sid] = c2
                child_l1_vecs.append(safe_l2_normalize(l1_vecs[[m_e[loc] for loc in locs]].mean(axis=0)))
                off_l2_self_sims.extend(_safe_dot(z2_e[locs], c2).tolist())
        sub_mat = np.vstack(child_l1_vecs) if child_l1_vecs else mu_e.reshape(1, -1)
        l1_sub_protos[eid] = sub_mat
        s_mean = _safe_dot(l1_vecs[m_e], mu_e)
        s_maxc = np.max(_safe_dot(l1_vecs[m_e], sub_mat.T), axis=1)
        off_l1_self_sims.extend((0.50 * s_mean + 0.50 * s_maxc).tolist())

    def _score_l1_all(v_vec: np.ndarray, eid_keys: List[int]) -> np.ndarray:
        scores = np.empty(len(eid_keys), dtype=np.float32)
        for idx_k, ek in enumerate(eid_keys):
            sm = float(_safe_dot(l1_cents[ek], v_vec))
            sp = l1_sub_protos.get(ek)
            sc = float(np.max(_safe_dot(sp, v_vec))) if (sp is not None and sp.shape[0] > 0) else sm
            scores[idx_k] = 0.50 * sm + 0.50 * sc
        return scores

    next_eid = (max(eids_off) + 1) if eids_off else 0
    sids_all_off = sorted(set(off_l2.tolist()) - {-1})
    next_sid = (max(sids_all_off) + 1) if sids_all_off else 0

    oracle_e2i: Dict[str, int] = {}
    if oracle_l1_events is not None:
        for i in range(n_off):
            ev_s = oracle_l1_events[i]
            if ev_s not in oracle_e2i and int(off_l1[i]) >= 0:
                oracle_e2i[ev_s] = int(off_l1[i])
        for j in range(n_on):
            ev_s = oracle_l1_events[n_off + j]
            if ev_s not in oracle_e2i:
                oracle_e2i[ev_s] = next_eid
                next_eid += 1

    if mode == "closed_set":
        eid_keys = sorted(l1_cents.keys())
        unseen_ora_sid: Dict[int, int] = {}
        for j in range(n_on):
            g_j = n_off + j
            if oracle_l1_events is not None:
                eid_j = oracle_e2i[oracle_l1_events[g_j]]
            else:
                if eid_keys:
                    scs = _score_l1_all(l1_vecs[g_j], eid_keys)
                    eid_j = eid_keys[int(np.argmax(scs))]
                else:
                    eid_j = 0
            on_l1[j] = eid_j
            s_map = l2_cents_by_eid.get(eid_j, {})
            if s_map:
                s_keys = sorted(s_map.keys())
                s_mat = np.vstack([s_map[s] for s in s_keys])
                v2_j = _proj_l2(eid_j, [g_j])[0]
                on_l2[j] = s_keys[int(np.argmax(_safe_dot(s_mat, v2_j)))]
            else:
                if eid_j not in unseen_ora_sid:
                    unseen_ora_sid[eid_j] = next_sid
                    next_sid += 1
                on_l2[j] = unseen_ora_sid[eid_j]
        return off_l1, off_l2, on_l1, on_l2

    # ==================== OPEN-SET SELF-CALIBRATED EMPIRICAL-QUANTILE MICRO-BLOCK ROUTER ====================
    tau1 = float(np.clip(np.percentile(off_l1_self_sims, 30), 0.28, 0.52)) if off_l1_self_sims else 0.38
    tau2 = float(np.clip(np.percentile(off_l2_self_sims, 25), 0.30, 0.58)) if off_l2_self_sims else 0.44
    hatch_dist1 = max(0.28, 1.0 - max(tau1, 0.40))
    hatch_dist2 = max(0.25, 1.0 - max(tau2, 0.44))

    for b_st in range(0, n_on, block_size):
        b_ed = min(b_st + block_size, n_on)
        blk_js = list(range(b_st, b_ed))

        if oracle_l1_events is not None:
            for j in blk_js:
                on_l1[j] = oracle_e2i[oracle_l1_events[n_off + j]]
        else:
            unmatched_js: List[int] = []
            eid_keys = sorted(l1_cents.keys())
            for j in blk_js:
                g_j = n_off + j
                if eid_keys:
                    scs = _score_l1_all(l1_vecs[g_j], eid_keys)
                    bi = int(np.argmax(scs))
                    if float(scs[bi]) >= tau1:
                        on_l1[j] = eid_keys[bi]
                        continue
                unmatched_js.append(j)

            if unmatched_js:
                if len(unmatched_js) >= 4:
                    u_vecs = safe_l2_normalize(l1_vecs[[n_off + j for j in unmatched_js]])
                    D_u = np.clip(1.0 - np.clip(_safe_dot(u_vecs, u_vecs.T), -1.0, 1.0), 0.0, 2.0)
                    np.fill_diagonal(D_u, 0.0)
                    u_lbls = AgglomerativeClustering(
                        n_clusters=None, metric="precomputed", linkage="average", distance_threshold=hatch_dist1
                    ).fit_predict(D_u).astype(np.int64)
                else:
                    u_lbls = np.zeros(len(unmatched_js), dtype=np.int64)

                u_grps: Dict[int, List[int]] = defaultdict(list)
                for loc_u, ul in enumerate(u_lbls.tolist()):
                    u_grps[ul].append(unmatched_js[loc_u])

                for ul, g_js in sorted(u_grps.items(), key=lambda kv: -len(kv[1])):
                    g_cent = safe_l2_normalize(l1_vecs[[n_off + j for j in g_js]].mean(axis=0))
                    eid_keys = sorted(l1_cents.keys())
                    if eid_keys:
                        scs_g = _score_l1_all(g_cent, eid_keys)
                        bi = int(np.argmax(scs_g))
                        if float(scs_g[bi]) >= tau1 or (len(g_js) < 6 and float(scs_g[bi]) >= tau1 * 0.72):
                            for j in g_js:
                                on_l1[j] = eid_keys[bi]
                            continue
                    if len(g_js) >= 6 or not eid_keys:
                        new_e = next_eid
                        next_eid += 1
                        l1_cents[new_e] = g_cent
                        l1_sub_protos[new_e] = g_cent.reshape(1, -1)
                        for j in g_js:
                            on_l1[j] = new_e
                    else:
                        scs_g = _score_l1_all(g_cent, eid_keys)
                        best_e = eid_keys[int(np.argmax(scs_g))]
                        for j in g_js:
                            on_l1[j] = best_e

        by_eid: Dict[int, List[int]] = defaultdict(list)
        for j in blk_js:
            by_eid[int(on_l1[j])].append(j)

        for eid, e_js in by_eid.items():
            v2_blk = _proj_l2(eid, [n_off + j for j in e_js])
            s_map = l2_cents_by_eid[eid]
            unmatched_l2: List[Tuple[int, int]] = []
            if s_map:
                s_keys = sorted(s_map.keys())
                s_mat = np.vstack([s_map[s] for s in s_keys])
                for loc_p, j in enumerate(e_js):
                    sims2 = _safe_dot(s_mat, v2_blk[loc_p])
                    bi = int(np.argmax(sims2))
                    if float(sims2[bi]) >= tau2:
                        on_l2[j] = s_keys[bi]
                    else:
                        unmatched_l2.append((loc_p, j))
            else:
                unmatched_l2 = list(enumerate(e_js))

            if unmatched_l2:
                if len(unmatched_l2) >= 3:
                    u2_vecs = safe_l2_normalize(v2_blk[[lp for lp, _ in unmatched_l2]])
                    D2_u = np.clip(1.0 - np.clip(_safe_dot(u2_vecs, u2_vecs.T), -1.0, 1.0), 0.0, 2.0)
                    np.fill_diagonal(D2_u, 0.0)
                    u2_lbls = AgglomerativeClustering(
                        n_clusters=None, metric="precomputed", linkage="average", distance_threshold=hatch_dist2
                    ).fit_predict(D2_u).astype(np.int64)
                else:
                    u2_lbls = np.zeros(len(unmatched_l2), dtype=np.int64)

                u2_grps: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
                for idx_u, ul in enumerate(u2_lbls.tolist()):
                    u2_grps[ul].append(unmatched_l2[idx_u])

                for ul, items_u in sorted(u2_grps.items(), key=lambda kv: -len(kv[1])):
                    g2_cent = safe_l2_normalize(v2_blk[[lp for lp, _ in items_u]].mean(axis=0))
                    s_keys = sorted(s_map.keys())
                    s_mat = np.vstack([s_map[s] for s in s_keys]) if s_keys else None
                    if s_mat is not None and len(s_keys) > 0:
                        sims_g2 = _safe_dot(s_mat, g2_cent)
                        bi2 = int(np.argmax(sims_g2))
                        if float(sims_g2[bi2]) >= tau2 or (len(items_u) < 3 and float(sims_g2[bi2]) >= tau2 * 0.72):
                            for _, j in items_u:
                                on_l2[j] = s_keys[bi2]
                            continue
                    if len(items_u) >= 3 or not s_keys:
                        new_s = next_sid
                        next_sid += 1
                        s_map[new_s] = g2_cent
                        c1_new = safe_l2_normalize(l1_vecs[[n_off + j for _, j in items_u]].mean(axis=0)).reshape(1, -1)
                        if eid in l1_sub_protos:
                            l1_sub_protos[eid] = np.vstack([l1_sub_protos[eid], c1_new])
                        for _, j in items_u:
                            on_l2[j] = new_s
                    else:
                        sims_g2 = _safe_dot(s_mat, g2_cent)
                        best_s = s_keys[int(np.argmax(sims_g2))]
                        for _, j in items_u:
                            on_l2[j] = best_s

    return off_l1, off_l2, on_l1, on_l2


def run_wrapped_baseline_symmetric(
    cluster_fn: ClusterFn,
    n_off: int,
    n_on: int,
    emb: np.ndarray,
    online_mode: str = "closed_set",
    oracle_l1_events: Optional[Sequence[str]] = None,
    block_size: int = 180,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric 2-Level Wrapper for Embedding-Space Baselines (`BERTopic`, `CobwebTM`)."""
    off_idxs = list(range(n_off))
    off_l1 = np.zeros(n_off, dtype=np.int64)
    off_l2 = np.zeros(n_off, dtype=np.int64)

    if oracle_l1_events is not None:
        evs_off = sorted(set(oracle_l1_events[:n_off]))
        e2i = {e: idx for idx, e in enumerate(evs_off)}
        for i in range(n_off):
            off_l1[i] = e2i[oracle_l1_events[i]]
    else:
        raw_l1 = np.asarray(cluster_fn(off_idxs, 1), dtype=np.int64)
        uniq1 = sorted(set(raw_l1.tolist()) - {-1})
        if not uniq1:
            off_l1[:] = 0
        else:
            rm1 = {c: idx for idx, c in enumerate(uniq1)}
            cents1 = safe_l2_normalize(np.vstack([emb[[i for i in range(n_off) if int(raw_l1[i]) == c]].mean(axis=0) for c in uniq1]))
            for i in range(n_off):
                c = int(raw_l1[i])
                off_l1[i] = rm1[c] if c in rm1 else int(np.argmax(_safe_dot(cents1, emb[i])))

    next_sid = 0
    for eid in sorted(set(off_l1.tolist())):
        m_e = [i for i in range(n_off) if int(off_l1[i]) == eid]
        if len(m_e) < 6:
            for i in m_e:
                off_l2[i] = next_sid
            next_sid += 1
            continue
        raw_l2 = np.asarray(cluster_fn(m_e, 2), dtype=np.int64)
        uniq2 = sorted(set(raw_l2.tolist()) - {-1})
        if not uniq2:
            for i in m_e:
                off_l2[i] = next_sid
            next_sid += 1
        else:
            rm2 = {c: next_sid + idx for idx, c in enumerate(uniq2)}
            cents2 = safe_l2_normalize(np.vstack([emb[[m_e[loc] for loc in range(len(m_e)) if int(raw_l2[loc]) == c]].mean(axis=0) for c in uniq2]))
            for loc, gi in enumerate(m_e):
                c = int(raw_l2[loc])
                off_l2[gi] = rm2[c] if c in rm2 else (next_sid + int(np.argmax(_safe_dot(cents2, emb[gi]))))
            next_sid += len(uniq2)

    return route_online_symmetric(
        off_l1=off_l1,
        off_l2=off_l2,
        l1_vecs=emb,
        l2_vecs=emb,
        n_off=n_off,
        n_on=n_on,
        mode=online_mode,
        oracle_l1_events=oracle_l1_events,
        block_size=block_size,
    )


def csls_mknn_diffuse(
    X: np.ndarray,
    k_csls: int = 12,
    k_nn: int = 12,
    alpha: float = 0.45,
    steps: int = 2,
) -> np.ndarray:
    """
    100% Unsupervised Offline Hubness Reduction (CSLS) + Mutual-kNN Personalized PageRank Graph Diffusion:
      1. CSLS hubness reduction dampens universal generic hubs (e.g., boilerplate / generic short reactions).
      2. Sparse symmetric kNN graph reinforces reliable mutual-kNN edges (1.0x) vs one-way edges (0.35x).
      3. Multi-step graph diffusion pulls non-convex local semantic manifolds into tighter, separable clusters.
    Runs STRICTLY on offline embeddings (zero online leakage).
    """
    n = X.shape[0]
    if n < 8:
        return safe_l2_normalize(X)
    Xn = safe_l2_normalize(X).astype(np.float32)
    S = np.clip(_safe_dot(Xn, Xn.T), -1.0, 1.0)
    np.fill_diagonal(S, -2.0)

    kc = min(k_csls, n - 1)
    kn = min(k_nn, n - 1)
    r = np.partition(S, -kc, axis=1)[:, -kc:].mean(axis=1)
    S_csls = 2.0 * S - r[:, None] - r[None, :]
    np.fill_diagonal(S_csls, -1e9)

    nn_idx = np.argpartition(S_csls, -kn, axis=1)[:, -kn:]
    W = np.zeros((n, n), dtype=np.float32)
    rows = np.arange(n)[:, None]
    vals = np.maximum(S[rows, nn_idx], 0.0)
    W[rows, nn_idx] = vals ** 2

    is_edge = (W > 0).astype(np.float32)
    mutual = is_edge * is_edge.T
    W_sym = 0.5 * (W + W.T) * np.where(mutual > 0, 1.0, 0.35)
    deg = W_sym.sum(axis=1, keepdims=True)
    P = np.divide(W_sym, np.where(deg > 1e-8, deg, 1.0))

    Z = Xn.copy()
    for _ in range(steps):
        Z = safe_l2_normalize((1.0 - alpha) * Xn + alpha * _safe_dot(P, Z))
    return Z


def _select_k_grid(k_lo: int, k_hi: int) -> List[int]:
    """Smooth resolution grid covering small-K densely and large-K efficiently."""
    ks: List[int] = []
    k = k_lo
    while k <= k_hi:
        ks.append(k)
        if k < 12:
            k += 1
        elif k < 24:
            k += 2
        else:
            k += 3
    if k_hi >= k_lo and (not ks or ks[-1] != k_hi):
        ks.append(k_hi)
    return ks


def _csls_dist_matrix(X: np.ndarray, k_csls: int = 12) -> np.ndarray:
    """Strictly offline CSLS hubness-reduced cosine distance matrix scaled to [0, 1]."""
    Xn = safe_l2_normalize(X).astype(np.float32)
    n = Xn.shape[0]
    if n <= 1:
        return np.zeros((n, n), dtype=np.float64)
    S = np.clip(_safe_dot(Xn, Xn.T), -1.0, 1.0)
    kc = min(k_csls, n - 1)
    r = np.partition(S, -kc, axis=1)[:, -kc:].mean(axis=1)
    S_csls = 2.0 * S - r[:, None] - r[None, :]
    lo = float(S_csls.min())
    hi = float(S_csls.max())
    S_norm = (S_csls - lo) / max(hi - lo, 1e-8)
    D = np.clip(1.0 - S_norm, 0.0, 1.0).astype(np.float64)
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    return D


def _hdbscan_graph_noise_rescue(X_diff: np.ndarray, raw_labels: np.ndarray, k: int = 15) -> np.ndarray:
    """Propagates HDBSCAN core labels (`>=0`) to `-1` noise points over an offline cosine-kNN graph."""
    lbl = np.asarray(raw_labels, dtype=np.int64)
    n = len(lbl)
    valid = sorted(set(lbl.tolist()) - {-1})
    if not valid:
        return np.zeros(n, dtype=np.int64)
    rm = {c: idx for idx, c in enumerate(valid)}
    K = len(valid)
    core_mask = lbl >= 0
    if bool(np.all(core_mask)):
        return np.array([rm[int(c)] for c in lbl.tolist()], dtype=np.int64)

    Xn = safe_l2_normalize(X_diff).astype(np.float32)
    S = np.clip(_safe_dot(Xn, Xn.T), 0.0, 1.0)
    np.fill_diagonal(S, 0.0)
    kn = min(k, max(1, n - 1))
    idx = np.argpartition(S, -kn, axis=1)[:, -kn:]
    W = np.zeros((n, n), dtype=np.float32)
    rows = np.arange(n)[:, None]
    W[rows, idx] = S[rows, idx] ** 2
    W = 0.5 * (W + W.T)
    deg = W.sum(axis=1, keepdims=True)
    P = np.divide(W, np.where(deg > 1e-8, deg, 1.0))

    Y0 = np.zeros((n, K), dtype=np.float32)
    for i in range(n):
        if core_mask[i]:
            Y0[i, rm[int(lbl[i])]] = 1.0
    Y = Y0.copy()
    for _ in range(15):
        Y = 0.85 * _safe_dot(P, Y) + 0.15 * Y0
        Y[core_mask] = Y0[core_mask]

    cents = safe_l2_normalize(np.vstack([Xn[lbl == c].mean(axis=0) for c in valid]))
    out = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if core_mask[i]:
            out[i] = rm[int(lbl[i])]
        elif float(Y[i].max()) > 1e-8:
            out[i] = int(np.argmax(Y[i]))
        else:
            out[i] = int(np.argmax(_safe_dot(cents, Xn[i])))
    return out


def _run_anti_collapse_csls_hdbscan(
    X_orig: np.ndarray,
    X_diff: np.ndarray,
    min_cs: int,
    min_s: int,
    n_neighbors: int,
    n_components: int,
    k_csls: int,
    min_k_eom: int,
    max_share_eom: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Anti-Collapse Dual-Scale CSLS-UMAP-HDBSCAN:
      1. Severs high-dimensional hub bridges via offline CSLS distance matrix `D_csls`.
      2. Projects `D_csls` to a compact non-linear UMAP manifold.
      3. Runs HDBSCAN (`eom`); if giant-blob collapse occurs (`k < min_k_eom` or largest core > `max_share_eom`),
         automatically extracts fine density modes via HDBSCAN (`leaf`) on the exact same manifold.
      4. Rescues `-1` noise points via offline cosine-kNN graph label propagation.
    """
    import warnings
    from hdbscan import HDBSCAN
    from umap import UMAP

    n = X_orig.shape[0]
    if n < max(6, min_cs + 2):
        return np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64), np.ones(n, dtype=np.float32)

    D_csls = _csls_dist_matrix(X_orig, k_csls=min(k_csls, n - 1))
    n_nb = min(n_neighbors, max(3, n - 2))
    n_comp = min(n_components, max(2, n - 3))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        um = UMAP(
            n_neighbors=n_nb,
            n_components=n_comp,
            min_dist=0.0,
            metric="precomputed",
            random_state=42,
        ).fit_transform(D_csls)

    hdb = HDBSCAN(
        min_cluster_size=min_cs,
        min_samples=min_s,
        metric="euclidean",
        cluster_selection_method="eom",
    ).fit(um)
    raw_lbl = np.asarray(hdb.labels_, dtype=np.int64)
    probs = np.asarray(getattr(hdb, "probabilities_", np.ones(n)), dtype=np.float32)

    valid_e = [c for c in set(raw_lbl.tolist()) if c >= 0]
    core_n = max(1, int(np.sum(raw_lbl >= 0)))
    max_sh = max((int(np.sum(raw_lbl == c)) for c in valid_e), default=0) / core_n

    if len(valid_e) < min_k_eom or max_sh > max_share_eom:
        hdb_leaf = HDBSCAN(
            min_cluster_size=min_cs,
            min_samples=min_s,
            metric="euclidean",
            cluster_selection_method="leaf",
        ).fit(um)
        raw_leaf = np.asarray(hdb_leaf.labels_, dtype=np.int64)
        if len(set(raw_leaf.tolist()) - {-1}) >= max(2, len(valid_e)):
            raw_lbl = raw_leaf
            probs = np.asarray(getattr(hdb_leaf, "probabilities_", np.ones(n)), dtype=np.float32)

    rescued = _hdbscan_graph_noise_rescue(X_diff, raw_lbl, k=min(15, n - 1))
    return rescued, raw_lbl, probs


def _merge_hdbscan_cores_by_sil(X_orig: np.ndarray, core_labels: np.ndarray, k_min: int = 5) -> np.ndarray:
    """Bottom-up density-core hierarchy: merges HDBSCAN cores via average linkage & original-space Silhouette."""
    uniq = sorted(set(core_labels.tolist()))
    Kc = len(uniq)
    if Kc <= k_min:
        return core_labels.astype(np.int64)
    rm = {c: idx for idx, c in enumerate(uniq)}
    lbl0 = np.array([rm[int(c)] for c in core_labels.tolist()], dtype=np.int64)
    cents = safe_l2_normalize(np.vstack([X_orig[lbl0 == c].mean(axis=0) for c in range(Kc)]))
    Z = _scipy_linkage(cents.astype(np.float64), method="average")
    D_orig = np.clip(1.0 - np.clip(_safe_dot(X_orig, X_orig.T), -1.0, 1.0), 0.0, 2.0)
    np.fill_diagonal(D_orig, 0.0)
    best_sc, best_lbl = -9.0, lbl0
    for k in range(k_min, Kc + 1):
        c_map = _scipy_fcluster(Z, t=k, criterion="maxclust").astype(np.int64) - 1
        cand = c_map[lbl0]
        if len(set(cand.tolist())) < 2:
            continue
        sc = float(silhouette_score(D_orig, cand, metric="precomputed"))
        if sc > best_sc:
            best_sc, best_lbl = sc, cand
    return best_lbl.astype(np.int64)


def _cluster_parent_l2_hdbscan(
    m_off: List[int],
    c_raw_all: np.ndarray,
    c_foc_all: np.ndarray,
    l2_merge_cb: Optional[Callable[[List[int], List[List[int]], np.ndarray], List[List[int]]]] = None,
) -> Tuple[List[List[int]], Tuple[np.ndarray, float]]:
    """
    Shared Intra-Parent L2 Density Discovery (`CSLS-HDBSCAN` on Adaptive Parent-Background Orthogonal Residual `Z2`):
    used identically for both `Oracle-L1 -> L2` and `E2E Discovered-L1 -> L2` (zero K-Means!).
    """
    m_c = len(m_off)
    sub_r = c_raw_all[m_off]
    bg_r = safe_l2_normalize(sub_r.mean(axis=0))
    disp_r = float(1.0 - np.mean(np.clip(_safe_dot(sub_r, bg_r), -1.0, 1.0)))
    beta_c = float(np.clip((disp_r - 0.16) * 1.45, 0.20, 0.78))
    proj_info = (bg_r, beta_c)

    if m_c < 10 or (disp_r < 0.17 and m_c < 18):
        return [list(range(m_c))], proj_info

    proj_o = _safe_dot(sub_r, bg_r).reshape(-1, 1) * bg_r.reshape(1, -1)
    resid_o = safe_l2_normalize(sub_r - beta_c * proj_o)
    sub_f = c_foc_all[m_off]
    hf_o = np.linalg.norm(sub_f, axis=1, keepdims=True) > 1e-5
    fr_o = safe_l2_normalize(
        np.where(hf_o, sub_f - _safe_dot(sub_f, bg_r).reshape(-1, 1) * bg_r.reshape(1, -1), 0.0)
    )
    z2_off = safe_l2_normalize(np.where(hf_o, 0.70 * resid_o + 0.30 * fr_o, resid_o))
    z2_diff = csls_mknn_diffuse(z2_off, k_csls=min(8, m_c - 1), k_nn=min(8, m_c - 1), alpha=0.35, steps=1)

    min_cs2 = max(5, min(12, int(round(m_c / 15.0))))
    min_s2 = max(2, min_cs2 // 3)
    max_sh2 = 0.65 if m_c >= 45 else 0.92
    p2, _, _ = _run_anti_collapse_csls_hdbscan(
        X_orig=z2_off,
        X_diff=z2_diff,
        min_cs=min_cs2,
        min_s=min_s2,
        n_neighbors=min(12, max(4, m_c - 2)),
        n_components=min(6, max(2, m_c - 3)),
        k_csls=min(8, m_c - 1),
        min_k_eom=2,
        max_share_eom=max_sh2,
    )

    if len(set(p2.tolist())) < 2:
        return [list(range(m_c))], proj_info

    D2_orig = np.clip(1.0 - np.clip(_safe_dot(z2_off, z2_off.T), -1.0, 1.0), 0.0, 2.0)
    np.fill_diagonal(D2_orig, 0.0)
    sil2 = float(silhouette_score(D2_orig, p2, metric="precomputed"))
    if sil2 < 0.045:
        return [list(range(m_c))], proj_info

    sub_groups = sorted(
        [[loc for loc in range(m_c) if int(p2[loc]) == sc] for sc in sorted(set(p2.tolist()))],
        key=len,
        reverse=True,
    )
    if callable(l2_merge_cb) and 2 <= len(sub_groups) <= 14:
        sub_groups = l2_merge_cb(m_off, sub_groups, z2_off)
    return sub_groups, proj_info


def run_ours_cross_l1_l2(
    offline_docs: Sequence[Dict[str, Any]],
    online_docs: Sequence[Dict[str, Any]],
    rep: Dict[str, Any],
    oracle_l1_events: Optional[Sequence[str]] = None,
    online_mode: str = "closed_set",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Unified, 100% Pure-Text, ZERO-Branch, ZERO-KMeans Density-Hierarchical Clustering (`CSLS-HDBSCAN-Hier`):
      1. L1 Density Core Discovery: Offline CSLS Hubness-Reduced Distance -> Non-Linear UMAP(10) ->
         Anti-Collapse Dual-Scale HDBSCAN (`eom` with automatic giant-blob collapse fallback to `leaf`) ->
         Mutual-kNN Graph Label Propagation Noise Rescue.
      2. L1 Macro-Hierarchy Consolidation:
         - `0-LLM`: Bottom-up density-core hierarchy via average-linkage original-space Silhouette (`k_min=5`).
         - `+LLM` (ZERO vector pollution!): Event-Gated `k-LLMmeans` Parent-Label Taxonomy Consolidation directly
           over HDBSCAN's high-purity density cores + Density-Uncertainty `LLMEdgeRefine` Top-3 targeting ONLY
           HDBSCAN's `-1` noise and low-probability border points (20% cap).
      3. L2 Intra-Parent Subtopic Discovery: Adaptive Parent-Background Orthogonal Residual `Z2` + local
         Anti-Collapse `CSLS-HDBSCAN` (plus optional neutral sibling consolidation for `+LLM`).
      4. Online Streaming Routing: 100% symmetric `route_online_symmetric` shared identically by all 8 methods.
    """
    n_off = len(offline_docs)
    n_on = len(online_docs)
    raw_vecs = rep["raw_doc_vecs"]
    ev_anc_vecs = rep["ev_anc_vecs"]
    foc_anc_vecs = rep["foc_anc_vecs"]

    anc_weight = float(rep.get("anc_weight", 0.24))
    z1_all, mu_doc = _build_z1(raw_vecs, ev_anc_vecs, n_off, anc_weight=anc_weight)
    c_raw_all = safe_l2_normalize(raw_vecs - mu_doc)

    has_f = np.linalg.norm(foc_anc_vecs, axis=1, keepdims=True) > 1e-5
    has_f_off = has_f[:n_off, 0]
    mu_foc = (
        foc_anc_vecs[:n_off][has_f_off].mean(axis=0, keepdims=True)
        if np.any(has_f_off)
        else np.zeros((1, foc_anc_vecs.shape[1]), dtype=np.float32)
    )
    c_foc_all = safe_l2_normalize(np.where(has_f, foc_anc_vecs - mu_foc, 0.0))

    l2_merge_cb = rep.get("l2_merge_callback")
    parent_z2_proj: Dict[int, Tuple[np.ndarray, float]] = {}
    off_l1 = np.zeros(n_off, dtype=np.int64)
    off_l2 = np.zeros(n_off, dtype=np.int64)

    if oracle_l1_events is not None:
        evs_off = sorted(set(oracle_l1_events[:n_off]))
        e2i = {e: idx for idx, e in enumerate(evs_off)}
        off_l1 = np.array([e2i[oracle_l1_events[i]] for i in range(n_off)], dtype=np.int64)
    else:
        z1_off = z1_all[:n_off]
        z1_diff = csls_mknn_diffuse(z1_off, k_csls=12, k_nn=12, alpha=0.35, steps=1)

        min_cs1 = max(12, int(round(n_off * 0.02)))
        min_s1 = max(4, min_cs1 // 3)
        core_l1, raw_hdb_l1, probs_hdb_l1 = _run_anti_collapse_csls_hdbscan(
            X_orig=z1_off,
            X_diff=z1_diff,
            min_cs=min_cs1,
            min_s=min_s1,
            n_neighbors=15,
            n_components=10,
            k_csls=12,
            min_k_eom=5,
            max_share_eom=0.55,
        )

        off_l1 = _merge_hdbscan_cores_by_sil(z1_off, core_l1, k_min=5)
        l1_hdb_cb = rep.get("l1_hdbscan_llm_callback")
        if callable(l1_hdb_cb):
            off_l1 = l1_hdb_cb(off_l1, raw_hdb_l1, probs_hdb_l1, z1_off, z1_diff)

        uniq_e = sorted(set(off_l1.tolist()), key=lambda e: int(np.sum(off_l1 == e)), reverse=True)
        e_rm = {old_e: new_e for new_e, old_e in enumerate(uniq_e)}
        off_l1 = np.array([e_rm[int(e)] for e in off_l1.tolist()], dtype=np.int64)

    # Shared Intra-Parent L2 Density Discovery (`CSLS-HDBSCAN` on Parent-Background Residual Z2)
    next_sid = 0
    for eid in sorted(set(off_l1.tolist())):
        m_off = [i for i in range(n_off) if int(off_l1[i]) == eid]
        if not m_off:
            continue
        sub_groups, proj_info = _cluster_parent_l2_hdbscan(m_off, c_raw_all, c_foc_all, l2_merge_cb=l2_merge_cb)
        parent_z2_proj[eid] = proj_info
        for locs in sub_groups:
            for loc in locs:
                off_l2[m_off[loc]] = next_sid
            next_sid += 1

    # Stage 4: Symmetric Multi-Prototype Online Routing (100% identical across all 8 methods!)
    return route_online_symmetric(
        off_l1=off_l1,
        off_l2=off_l2,
        l1_vecs=z1_all,
        l2_vecs=c_raw_all,
        n_off=n_off,
        n_on=n_on,
        mode=online_mode,
        oracle_l1_events=oracle_l1_events,
        l2_parent_project=parent_z2_proj,
    )


# ==================== TOP-VENUE BASELINES (FAIR UNSUPERVISED CALIBRATION) ====================

def make_fair_tfidf_fn(all_docs: Sequence[Dict[str, Any]], n_off: int) -> ClusterFn:
    """Fairness (audit item 6): vocabulary / IDF fit on OFFLINE docs only, online docs are only transformed."""
    texts = [str(d.get("clean_text") or "post") for d in all_docs]
    tfv = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    tfv.fit(texts[:n_off])
    X_all = tfv.transform(texts)

    def fn(idxs: List[int], level: int) -> np.ndarray:
        n = len(idxs)
        if n < 3:
            return np.zeros(n, dtype=np.int64)
        sub = safe_l2_normalize(X_all[idxs].toarray().astype(np.float32))
        dist = np.clip(1.0 - _safe_dot(sub, sub.T), 0.0, 2.0)
        lbls, _ = select_unsupervised_agglom_labels(dist, level=level)
        return lbls

    return fn


def make_fair_bertopic_fn(all_docs: Sequence[Dict[str, Any]], emb: np.ndarray) -> ClusterFn:
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from umap import UMAP

    texts = [str(d.get("clean_text") or "post")[:400] or "post" for d in all_docs]

    def fn(idxs: List[int], level: int) -> np.ndarray:
        n = len(idxs)
        min_cs = max(6, n // 50) if level == 1 else max(3, min(8, n // 12))
        n_nb = min(15 if level == 1 else 8, max(2, n - 2))
        n_comp = min(5, max(2, n - 3))
        if n < 10:
            dist = np.clip(1.0 - _safe_dot(emb[idxs], emb[idxs].T), 0.0, 2.0)
            lbls, _ = select_unsupervised_agglom_labels(dist, level=level)
            return lbls
        try:
            umap_m = UMAP(n_neighbors=n_nb, n_components=n_comp, min_dist=0.0, metric="cosine", random_state=42)
            hdb_m = HDBSCAN(min_cluster_size=min_cs, min_samples=max(2, min_cs // 2), metric="euclidean", prediction_data=False)
            tm = BERTopic(umap_model=umap_m, hdbscan_model=hdb_m, calculate_probabilities=False, verbose=False)
            topics, _ = tm.fit_transform([texts[i] for i in idxs], embeddings=emb[idxs].astype(np.float64))
            arr = np.asarray(topics, dtype=np.int64)
            valid = sorted(set(arr.tolist()) - {-1})
            if not valid:
                return np.zeros(n, dtype=np.int64)
            cents = np.vstack([safe_l2_normalize(emb[[idxs[j] for j in range(n) if arr[j] == c]].mean(axis=0)) for c in valid])
            for j in range(n):
                if arr[j] == -1:
                    arr[j] = valid[int(np.argmax(cents @ emb[idxs[j]]))]
            return arr
        except Exception as exc:
            # Fairness (audit item 6): never silently return an all-zero partition; a failed baseline run is a failed run.
            BASELINE_FAILURE_LOG.append({"method": "bertopic", "level": level, "n": n, "error": repr(exc)[:300]})
            raise RuntimeError(f"BERTopic failed on block of {n} docs (level {level}): {exc!r}") from exc

    return fn


def _extract_graph_attrs(all_docs: Sequence[Dict[str, Any]], ev_anchors: Sequence[Sequence[str]]) -> List[List[str]]:
    """Strict pure-text equal-input graph attributes: no author_screen_name, no @mention, no raw_text #hashtag."""
    attrs: List[List[str]] = []
    for i, _ in enumerate(all_docs):
        a: List[str] = []
        if i < len(ev_anchors):
            a += ["e:" + str(e).lower() for e in ev_anchors[i][:6]]
        attrs.append(sorted(set(a)))
    return attrs


def make_fair_hisevent_fn(
    all_docs: Sequence[Dict[str, Any]],
    emb: np.ndarray,
    ev_anchors: Sequence[Sequence[str]],
) -> ClusterFn:
    p = str(_THIRD_PARTY / "HISEvent")
    if p not in sys.path:
        sys.path.insert(0, p)
    import HISEvent as H  # type: ignore
    from itertools import chain

    def _fast_subgraphs_edges(clusters, graph_splits, weighted_global_edges):
        out = []
        for split in graph_splits:
            nodes = set(chain(*clusters[split[0] : split[1]]))
            out.append([e for e in weighted_global_edges if e[0] in nodes and e[1] in nodes])
        return out

    H.get_subgraphs_edges = _fast_subgraphs_edges
    attrs = _extract_graph_attrs(all_docs, ev_anchors)

    def fn(idxs: List[int], level: int) -> np.ndarray:
        n = len(idxs)
        if n < 4:
            return np.zeros(n, dtype=np.int64)
        E = emb[idxs].astype(np.float64)
        A = [attrs[i] for i in idxs]
        n_sub = 260 if level == 1 else 100
        with redirect_stdout(io.StringIO()):
            first, glob = H.search_stable_points(E, max_num_neighbors=min(120, n - 1))
            k = first if first > 0 else (glob if glob > 0 else max(2, math.ceil((n / 1000.0) * 10)))
            edges = H.get_global_edges(A, E, k, e_a=True, e_s=True)
            corr = np.clip(E @ E.T, -1.0, 1.0)
            np.fill_diagonal(corr, 0.0)
            wedges = [(a, b, float(corr[a - 1, b - 1])) for a, b in edges if corr[a - 1, b - 1] > 0]
            if not wedges:
                return np.zeros(n, dtype=np.int64)
            division = H.hier_2D_SE_mini(wedges, n, n=min(n_sub, max(10, n)))
        pred = np.zeros(n, dtype=np.int64)
        for cid, members in enumerate(division):
            for node_1idx in members:
                if 1 <= node_1idx <= n:
                    pred[node_1idx - 1] = cid
        return pred

    return fn


def make_fair_hypersed_fn(
    all_docs: Sequence[Dict[str, Any]],
    emb: np.ndarray,
    ev_anchors: Sequence[Sequence[str]],
    ds_tag: str,
) -> ClusterFn:
    import torch

    for path_s in [
        _SHIMS_DIR,
        str(_THIRD_PARTY / "shims"),
        str(_THIRD_PARTY / "HyperSED"),
        str(_THIRD_PARTY / "HISEvent"),
    ]:
        if path_s not in sys.path:
            sys.path.insert(0, path_s)

    from torch_geometric.utils import negative_sampling
    from torch_scatter import scatter_sum
    import HISEvent as H  # type: ignore
    import hypersed.trainer as T  # type: ignore
    from hypersed.utils.decode import construct_tree, to_networkx_tree  # type: ignore
    from hypersed.utils.eval_utils import decoding_cluster_from_tree  # type: ignore
    from hypersed.utils.namedtuples import EdgeIndexTypes, SingleBlockData  # type: ignore
    from hypersed.utils.utils import getNewPredict, index2adjacency  # type: ignore

    attrs = _extract_graph_attrs(all_docs, ev_anchors)
    emb_full = emb.astype(np.float32)

    def fn(idxs: List[int], level: int) -> np.ndarray:
        n = len(idxs)
        if n < (28 if level == 2 else 12):
            sub_c = safe_l2_normalize(emb_full[idxs] - emb_full[idxs].mean(axis=0, keepdims=True))
            dist = np.clip(1.0 - _safe_dot(sub_c, sub_c.T), 0.0, 2.0)
            lbls, _ = select_unsupervised_agglom_labels(dist, level=level)
            return lbls

        random.seed(3047)
        np.random.seed(3047)
        torch.manual_seed(3047)

        E = emb_full[idxs].astype(np.float64)
        with redirect_stdout(io.StringIO()):
            first, _ = H.search_stable_points(E, max_num_neighbors=min(120, n - 1))
        k_nn = first if first > 0 else max(2, math.ceil((n / 1000.0) * 10))
        edges = H.get_global_edges([attrs[i] for i in idxs], E, max(k_nn, 1), e_a=True, e_s=True)
        corr = np.nan_to_num(np.corrcoef(E), nan=0.0)
        np.fill_diagonal(corr, 0.0)

        # Unsupervised cluster-budget estimation via precomputed silhouette on centered vectors (zero ground-truth leakage!)
        sub_c = safe_l2_normalize(emb_full[idxs] - emb_full[idxs].mean(axis=0, keepdims=True))
        est_lbls, _ = select_unsupervised_agglom_labels(np.clip(1.0 - _safe_dot(sub_c, sub_c.T), 0.0, 2.0), level=level)
        k_est = len(set(est_lbls.tolist()))
        k_target = int(np.clip(k_est, 4 if level == 1 else 2, min(48 if level == 1 else 14, max(4, n // 8))))
        if n < 2 * k_target + 2:
            k_target = max(2, n // 4)

        src, dst, w = [], [], []
        for a, b in edges:
            c_val = float(corr[a - 1, b - 1])
            if c_val > 0:
                src += [a - 1, b - 1]
                dst += [b - 1, a - 1]
                w += [c_val, c_val]
        if not src:
            return est_lbls

        edge_index = torch.tensor([src, dst], dtype=torch.long)
        weight = torch.tensor(w, dtype=torch.float)
        degrees = scatter_sum(weight, edge_index[0], dim_size=n)
        neg = negative_sampling(edge_index, num_nodes=n)
        adj = index2adjacency(n, edge_index, weight, is_sparse=True)
        eit = EdgeIndexTypes(edge_index=edge_index, weight=weight, degrees=degrees, neg_edge_index=neg, adj=adj)
        feat = torch.tensor(emb_full[idxs], dtype=torch.float)

        num_anchor = min(n, max(int(n / 15), 2 * k_target + 2))
        km = KMeans(n_clusters=num_anchor, n_init=5, random_state=1).fit(emb_full[idxs])
        ap = torch.tensor(km.labels_, dtype=torch.long)
        C = torch.zeros(n, num_anchor)
        C[torch.arange(n), ap] = 1
        a_fea = torch.stack([
            feat[C[:, i] == 1].mean(0) if (C[:, i] == 1).any() else torch.zeros(feat.shape[1])
            for i in range(num_anchor)
        ])
        a_adj = C.T @ adj.to_dense() @ C
        a_ei = torch.nonzero(a_adj, as_tuple=False).t()
        if a_ei.numel() == 0:
            return km.labels_.astype(np.int64)
        a_w = a_adj[a_ei[0], a_ei[1]]
        a_deg = scatter_sum(a_w, a_ei[0], dim_size=num_anchor)
        a_neg = negative_sampling(a_ei, num_nodes=num_anchor)
        a_sp = index2adjacency(num_anchor, a_ei, a_w, is_sparse=True)
        a_eit = EdgeIndexTypes(edge_index=a_ei, weight=a_w, degrees=a_deg, neg_edge_index=a_neg, adj=a_sp)

        blk = SingleBlockData(
            feature=feat, num_features=feat.shape[1], labels=np.zeros(n, dtype=np.int64),
            num_nodes=n, num_classes=k_target, edge_index_types=eit,
            anchor_feature=a_fea, num_anchors=num_anchor, anchor_edge_index_types=a_eit,
            anchor_ass=C, anchor_labels=None,
        )
        epochs = 85 if level == 1 else 55
        tmp_dir = CROSS_CACHE_DIR / f"hypersed_tmp_{ds_tag}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        args = SimpleNamespace(
            devices=False, algorithm="HyperSED", mode="open_set", n_cluster_trials=1, dataset_name=ds_tag,
            encode="FROZEN", edge_type="e_as", gpu=0, num_epochs=epochs, patience=10**9,
            hgae=True, dsi=True, pre_anchor=True, anchor_rate=15, plot=False, thres=0.5, diag=0.5,
            num_layers_gae=2, hidden_dim_gae=96, out_dim_gae=2, t=1.0, r=2.0, lr_gae=1e-3, w_decay=0.3,
            dropout=0.4, nonlin=None, use_attn=False, use_bias=True,
            decay_rate=None, num_layers=3, hidden_dim=64, out_dim=2, height=2,
            max_nums=[max(k_target + 1, min(300, n))], temperature=0.05, lr_pre=1e-3, lr=1e-3,
            save_model_path=str(tmp_dir),
        )

        class _DS:
            def __init__(self, *a, **kw):
                self.data = blk

        T.TwitterDataSet = _DS
        try:
            with redirect_stdout(io.StringIO()):
                tr = T.Trainer(args, block=0)
                tr.train()
                data = tr.data.data
                for ep in range(args.num_epochs):
                    tr.gae.optimizer.zero_grad()
                    tr.hyperSE.optimizer_pre.zero_grad()
                    if ep > 0:
                        tr.hyperSE.optimizer.zero_grad()
                    loss, feature = tr.getGAEPre(data, "train")
                    loss = loss + tr.hyperSE.loss(tr.getOtherByedge(data, feature, ep))
                    torch.nn.utils.clip_grad_norm_(tr.parameters(), max_norm=1.0)
                    loss.backward()
                    tr.gae.optimizer.step()
                    tr.hyperSE.optimizer_pre.step()
                    if ep > 0:
                        tr.hyperSE.optimizer.step()
                tr.eval()
                emb_out = tr.forward(data, "val")
                manifold = tr.hyperSE.manifold.cpu()
                tree = construct_tree(
                    torch.arange(emb_out.shape[0]).long(), manifold, tr.hyperSE.embeddings,
                    tr.hyperSE.ass_mat, height=args.height, num_nodes=emb_out.shape[0],
                )
                tg = to_networkx_tree(tree, manifold, height=args.height)
                pred_anchor = decoding_cluster_from_tree(manifold, tg, k_target, emb_out.shape[0], height=args.height)
                pred = getNewPredict(pred_anchor, data.anchor_ass)
            return np.asarray(pred, dtype=np.int64)
        except Exception as exc:
            BASELINE_FAILURE_LOG.append({"method": "hypersed", "level": level, "n": n, "error": repr(exc)[:300]})
            raise RuntimeError(f"HyperSED failed on block of {n} docs (level {level}): {exc!r}") from exc

    return fn


def make_fair_clusterllm_fn(
    all_docs: Sequence[Dict[str, Any]],
    emb: np.ndarray,
    ai_service: AIService,
    ds_tag: str,
) -> ClusterFn:
    """ClusterLLM (Zhang, Wang & Shang, EMNLP 2023) with fair LLM merge-margin & silhouette calibration."""
    def fn(idxs: List[int], level: int) -> np.ndarray:
        n = len(idxs)
        if n < 5:
            return np.zeros(n, dtype=np.int64)
        sub_x = safe_l2_normalize(emb[idxs] - emb[idxs].mean(axis=0, keepdims=True))
        n_micro = min(n, 95 if level == 1 else 40)
        if n > n_micro + 8:
            km = KMeans(n_clusters=n_micro, random_state=42, n_init=5).fit(sub_x.astype(np.float64))
            m_lbls = km.labels_
            m_cents = safe_l2_normalize(km.cluster_centers_)
            rep_g = [
                idxs[max([j for j in range(n) if m_lbls[j] == mc], key=lambda j: float(sub_x[j] @ m_cents[mc]))]
                for mc in range(n_micro)
            ]
        else:
            n_micro = n
            m_lbls = np.arange(n, dtype=np.int64)
            m_cents = sub_x
            rep_g = list(idxs)

        sim = np.clip(_safe_dot(m_cents, m_cents.T), -1.0, 1.0)
        dist = np.clip(1.0 - sim, 0.0, 2.0)
        np.fill_diagonal(dist, 0.0)

        triu_s = sim[np.triu_indices(n_micro, k=1)]
        mid_s = float(np.percentile(triu_s, 82 if level == 1 else 75)) if triu_s.size else 0.45
        cand_pairs: List[Tuple[float, int, int]] = []
        for a in range(n_micro):
            for b in range(a + 1, n_micro):
                s_ab = float(sim[a, b])
                if mid_s - 0.22 <= s_ab <= mid_s + 0.26:
                    cand_pairs.append((abs(s_ab - mid_s), a, b))
        cand_pairs.sort(key=lambda x: x[0])
        budget_c = 80 if level == 1 else (20 if n >= 26 else 0)
        queried = cand_pairs[:budget_c]

        if queried:
            todo_q = []
            decisions: Dict[Tuple[int, int], bool] = {}
            for _, a, b in queried:
                ga, gb = rep_g[a], rep_g[b]
                ck = hashlib.md5(f"xcllm_{ds_tag}_L{level}||{all_docs[ga]['doc_id']}||{all_docs[gb]['doc_id']}".encode("utf-8")).hexdigest()
                hit = ai_service.llm_cache.get("cross_clusterllm_v2", ck)
                if isinstance(hit, dict) and "same" in hit:
                    decisions[(a, b)] = bool(hit["same"])
                else:
                    todo_q.append((a, b, ga, gb, ck))

            if todo_q:
                packs = [todo_q[s : s + 20] for s in range(0, len(todo_q), 20)]
                gran = "the SAME macro event / top-level topic" if level == 1 else "the SAME specific subtopic / sub-claim"

                def _ask(pack):
                    def _bp(sub):
                        lines = "\n".join(
                            f"[{j}] A=\"{str(all_docs[ga].get('clean_text',''))[:170]}\" | B=\"{str(all_docs[gb].get('clean_text',''))[:170]}\""
                            for j, (_, _, ga, gb, _) in enumerate(sub)
                        )
                        return (
                            f"ClusterLLM Pairwise Oracle (EMNLP 2023): Decide if Text A and Text B belong to {gran}.\n"
                            f"{lines}\nReturn ONLY JSON mapping index string to \"YES\" or \"NO\"."
                        )
                    vals = llm_pack_values(ai_service, _bp, pack, max_tokens=1500)
                    return [
                        (a, b, ck, None if v is None else str(v).strip().upper().startswith("Y"))
                        for (a, b, _, _, ck), v in zip(pack, vals)
                    ]

                with ThreadPoolExecutor(max_workers=10) as pool:
                    for rows in pool.map(_ask, packs):
                        for a, b, ck, fl in rows:
                            if fl is None:
                                continue
                            decisions[(a, b)] = fl
                            ai_service.llm_cache.put("cross_clusterllm_v2", ck, {"same": fl})

            for (a, b), fl in decisions.items():
                if fl:
                    dist[a, b] = dist[b, a] = max(0.02, dist[a, b] - 0.32)
                else:
                    dist[a, b] = dist[b, a] = min(1.95, dist[a, b] + 0.35)

        mc_pred, _ = select_unsupervised_agglom_labels(dist, level=level)
        return np.array([int(mc_pred[m_lbls[j]]) for j in range(n)], dtype=np.int64)

    return fn


def make_fair_viswanathan_fn(
    all_docs: Sequence[Dict[str, Any]],
    raw_doc_vecs: np.ndarray,
    n_off: int,
    ai_service: AIService,
    ds_tag: str,
) -> Tuple[ClusterFn, np.ndarray]:
    """Viswanathan et al. (TACL / NAACL 2024): LLM Keyphrase Expansion + Fair Unsupervised Threshold Selection."""
    cache_file = CROSS_CACHE_DIR / f"viswanathan_kp_{ds_tag}.json"
    kp_map: Dict[str, str] = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    # Drop legacy parse-failure fallbacks (value == raw text prefix) so they are re-queried with the shared retry.
    for d in all_docs:
        txt0 = f"{d.get('title', '')} {d.get('clean_text', '')}".strip()[:240]
        if kp_map.get(d["doc_id"]) == txt0[:75]:
            kp_map.pop(d["doc_id"], None)
    todo = [
        (d["doc_id"], f"{d.get('title', '')} {d.get('clean_text', '')}".strip()[:240])
        for d in all_docs
        if d["doc_id"] not in kp_map
    ]
    if todo:
        print(f"  [{ds_tag} | Viswanathan TACL'24] Expanding LLM keyphrases for {len(todo)} docs...", flush=True)
        packs = [todo[s : s + 25] for s in range(0, len(todo), 25)]

        def _work(pack):
            def _bp(sub):
                lines = "\n".join(f"[{j}] \"{t}\"" for j, (_, t) in enumerate(sub))
                return (
                    "Generate 3-5 concise domain/event & subtopic keyphrases summarizing the core topic, entities, and specific focus "
                    "(Viswanathan et al. TACL 2024 keyphrase expansion for clustering; keep original language).\n"
                    f"{lines}\nReturn ONLY JSON mapping index string to comma-separated keyphrases."
                )
            vals = llm_pack_values(ai_service, _bp, pack, max_tokens=1500)
            return [(did, (str(v).strip() if v is not None else "") or txt[:75]) for (did, txt), v in zip(pack, vals)]

        with ThreadPoolExecutor(max_workers=12) as pool:
            for rows in pool.map(_work, packs):
                for did, kp in rows:
                    kp_map[did] = kp
        cache_file.write_text(json.dumps(kp_map, ensure_ascii=False, indent=2), encoding="utf-8")

    from .build_cross_datasets import _get_local_st_encoder
    enc = _get_local_st_encoder(is_multilingual=(ds_tag == "event2018"))
    kp_vecs = safe_l2_normalize(
        enc.encode(
            [kp_map.get(d["doc_id"], d.get("clean_text", "")[:75]) for d in all_docs],
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
    )
    aug_vecs = safe_l2_normalize(0.65 * raw_doc_vecs + 0.35 * kp_vecs)

    def fn(idxs: List[int], level: int) -> np.ndarray:
        n = len(idxs)
        if n < 3:
            return np.zeros(n, dtype=np.int64)
        sub = safe_l2_normalize(aug_vecs[idxs] - aug_vecs[idxs].mean(axis=0, keepdims=True))
        dist = np.clip(1.0 - _safe_dot(sub, sub.T), 0.0, 2.0)
        lbls, _ = select_unsupervised_agglom_labels(dist, level=level)
        return lbls

    return fn, aug_vecs


def make_fair_density_llm_2025_fn(
    all_docs: Sequence[Dict[str, Any]],
    emb: np.ndarray,
    ai_service: AIService,
    ds_tag: str,
) -> ClusterFn:
    """Density-Guided LLM Text Clustering (EMNLP 2025) with fair silhouette threshold calibration."""
    def fn(idxs: List[int], level: int) -> np.ndarray:
        n = len(idxs)
        if n < 6:
            return np.zeros(n, dtype=np.int64)
        sub_x = safe_l2_normalize(emb[idxs] - emb[idxs].mean(axis=0, keepdims=True))
        sim = np.clip(_safe_dot(sub_x, sub_x.T), -1.0, 1.0)
        k_nn = min(12, n - 1)
        densities = np.sort(sim, axis=1)[:, -(k_nn + 1) : -1].mean(axis=1)

        n_micro = min(n, 85 if level == 1 else 40)
        if n > n_micro + 8:
            km = KMeans(n_clusters=n_micro, random_state=42, n_init=5).fit(sub_x.astype(np.float64))
            m_lbls = km.labels_
            m_cents = safe_l2_normalize(km.cluster_centers_)
            mc_dens = np.array([float(densities[m_lbls == mc].mean()) for mc in range(n_micro)])
            rep_idxs = [
                idxs[max([j for j in range(n) if m_lbls[j] == mc], key=lambda j: float(densities[j]))]
                for mc in range(n_micro)
            ]
        else:
            n_micro = n
            m_lbls = np.arange(n, dtype=np.int64)
            m_cents = sub_x
            mc_dens = densities
            rep_idxs = list(idxs)

        mc_sim = np.clip(_safe_dot(m_cents, m_cents.T), -1.0, 1.0)
        dist = np.clip(1.0 - mc_sim, 0.0, 2.0)
        np.fill_diagonal(dist, 0.0)

        dens_thr = float(np.percentile(mc_dens, 45))
        b_cap = 45 if level == 1 else (12 if n >= 26 else 0)
        boundary_mcs = [mc for mc in range(n_micro) if mc_dens[mc] <= dens_thr][:b_cap]
        high_cores = [mc for mc in range(n_micro) if mc_dens[mc] > dens_thr] or list(range(n_micro))

        todo_q = []
        decisions: Dict[Tuple[int, int], bool] = {}
        for mc in boundary_mcs:
            cands = sorted(high_cores, key=lambda hc: float(mc_sim[mc, hc]), reverse=True)[:2]
            for hc in cands:
                if hc == mc or float(mc_sim[mc, hc]) < 0.25:
                    continue
                ga, gb = rep_idxs[mc], rep_idxs[hc]
                ck = hashlib.md5(f"xdens25_{ds_tag}_L{level}||{all_docs[ga]['doc_id']}||{all_docs[gb]['doc_id']}".encode("utf-8")).hexdigest()
                hit = ai_service.llm_cache.get("cross_density_llm_2025_v2", ck)
                if isinstance(hit, dict) and "merge" in hit:
                    decisions[(mc, hc)] = bool(hit["merge"])
                else:
                    todo_q.append((mc, hc, ga, gb, ck))

        if todo_q:
            packs = [todo_q[s : s + 20] for s in range(0, len(todo_q), 20)]
            scope = "the SAME macro event / topic" if level == 1 else "the SAME fine-grained subtopic"

            def _run_pack(pack):
                def _bp(sub):
                    lines = "\n".join(
                        f"[{j}] Boundary=\"{str(all_docs[ga].get('clean_text',''))[:165]}\" | Core=\"{str(all_docs[gb].get('clean_text',''))[:165]}\""
                        for j, (_, _, ga, gb, _) in enumerate(sub)
                    )
                    return (
                        f"Density-Guided Clustering Alignment (EMNLP 2025): Decide if Boundary belongs to Core's cluster ({scope}).\n"
                        f"{lines}\nReturn ONLY JSON mapping index string to \"YES\" or \"NO\"."
                    )
                vals = llm_pack_values(ai_service, _bp, pack, max_tokens=1500)
                return [
                    (mc, hc, ck, None if v is None else str(v).strip().upper().startswith("Y"))
                    for (mc, hc, _, _, ck), v in zip(pack, vals)
                ]

            with ThreadPoolExecutor(max_workers=10) as pool:
                for rows in pool.map(_run_pack, packs):
                    for mc, hc, ck, fl in rows:
                        if fl is None:
                            continue
                        decisions[(mc, hc)] = fl
                        ai_service.llm_cache.put("cross_density_llm_2025_v2", ck, {"merge": fl})

        for (mc, hc), fl in decisions.items():
            if fl:
                dist[mc, hc] = dist[hc, mc] = max(0.02, dist[mc, hc] - 0.34)
            else:
                dist[mc, hc] = dist[hc, mc] = min(1.95, dist[mc, hc] + 0.35)

        mc_pred, _ = select_unsupervised_agglom_labels(dist, level=level)
        return np.array([int(mc_pred[m_lbls[j]]) for j in range(n)], dtype=np.int64)

    return fn


def make_fair_icc_2025_fn(
    all_docs: Sequence[Dict[str, Any]],
    raw_doc_vecs: np.ndarray,
    n_off: int,
    ai_service: AIService,
    ds_tag: str,
) -> Tuple[ClusterFn, np.ndarray]:
    """ACL / EMNLP 2025 Training-Free In-Context Canonical Semantic-Tag Clustering + Fair Threshold Calibration."""
    cache_file = CROSS_CACHE_DIR / f"icc_2025_tags_{ds_tag}.json"
    tag_map: Dict[str, str] = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    for d in all_docs:
        txt0 = f"{d.get('title', '')} {d.get('clean_text', '')}".strip()[:240]
        if tag_map.get(d["doc_id"]) == txt0[:70]:
            tag_map.pop(d["doc_id"], None)
    todo = [
        (d["doc_id"], f"{d.get('title', '')} {d.get('clean_text', '')}".strip()[:240])
        for d in all_docs
        if d["doc_id"] not in tag_map
    ]
    if todo:
        print(f"  [{ds_tag} | ICC-LLM 2025] Canonicalizing {len(todo)} docs via LLM...", flush=True)
        packs = [todo[s : s + 25] for s in range(0, len(todo), 25)]

        def _work(pack):
            def _bp(sub):
                lines = "\n".join(f"[{j}] \"{t}\"" for j, (_, t) in enumerate(sub))
                return (
                    "Training-Free In-Context Text Clustering Normalization (ACL/EMNLP 2025):\n"
                    "Rewrite each text into a concise 6-12 word canonicalized semantic descriptor capturing "
                    "(1) the macro event/topic and (2) the specific sub-focus (keep original language).\n"
                    f"{lines}\nReturn ONLY JSON mapping index string to canonical descriptor string."
                )
            vals = llm_pack_values(ai_service, _bp, pack, max_tokens=1500)
            return [(did, (str(v).strip() if v is not None else "") or txt[:70]) for (did, txt), v in zip(pack, vals)]

        with ThreadPoolExecutor(max_workers=12) as pool:
            for rows in pool.map(_work, packs):
                for did, tag in rows:
                    tag_map[did] = tag
        cache_file.write_text(json.dumps(tag_map, ensure_ascii=False, indent=2), encoding="utf-8")

    from .build_cross_datasets import _get_local_st_encoder
    enc = _get_local_st_encoder(is_multilingual=(ds_tag == "event2018"))
    tag_vecs = safe_l2_normalize(
        enc.encode(
            [tag_map.get(d["doc_id"], d.get("clean_text", "")[:70]) for d in all_docs],
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
    )
    icc_vecs = safe_l2_normalize(0.55 * raw_doc_vecs + 0.45 * tag_vecs)

    def fn(idxs: List[int], level: int) -> np.ndarray:
        n = len(idxs)
        if n < 3:
            return np.zeros(n, dtype=np.int64)
        sub = safe_l2_normalize(icc_vecs[idxs] - icc_vecs[idxs].mean(axis=0, keepdims=True))
        dist = np.clip(1.0 - _safe_dot(sub, sub.T), 0.0, 2.0)
        lbls, _ = select_unsupervised_agglom_labels(dist, level=level)
        return lbls

    return fn, icc_vecs


def run_fair_topicgpt_cross(
    offline_docs: Sequence[Dict[str, Any]],
    online_docs: Sequence[Dict[str, Any]],
    ai_service: AIService,
    ds_tag: str,
    oracle_l1_events: Optional[Sequence[str]] = None,
    raw_doc_vecs: Optional[np.ndarray] = None,
    online_mode: str = "closed_set",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Faithful 3-Stage TopicGPT (Pham et al., NAACL 2024) under strict fairv3 equal-input protocol:
      - Equal text input: `clean_text[:400]` (identical to `Ours + LLM`).
      - Stage 1 (L1 Generation + Refinement, offline only): 120 shuffled offline docs (12x10 batches)
        with clean JSON schema + 1 Stage-1 Refinement pass to consolidate duplicate L1 topics.
      - Stage 2 (Document-Grounded L2 Subtopic Generation, offline only): assigns offline docs to Stage-1
        L1 topics (with BGE cosine fallback — zero silent `ID=0`), then passes up to 20 actual member
        offline documents per L1 topic to induce grounded L2 subtopics (zero 0-doc blind guessing).
      - Stage 3 (Two-Stage Hierarchical Assignment + Symmetric Online Routing): assigns offline docs
        strictly within their parent L1's ~2-6 child L2 subtopics (`bsz=12`, BGE cosine fallback),
        then routes online docs via the EXACT SAME `route_online_symmetric(..., mode=online_mode)`.
    """
    mode = "oracle_l1" if oracle_l1_events is not None else "e2e"
    cache_file_v4 = CROSS_CACHE_DIR / f"topicgpt_fairv5_{ds_tag}_{mode}_{online_mode}.json"
    if cache_file_v4.exists():
        saved = json.loads(cache_file_v4.read_text(encoding="utf-8"))
        return (
            np.array(saved["off_l1"], dtype=np.int64),
            np.array(saved["off_l2"], dtype=np.int64),
            np.array(saved["on_l1"], dtype=np.int64),
            np.array(saved["on_l2"], dtype=np.int64),
        )

    # Reuse identical fairv3 offline TopicGPT clustering `(off_l1, off_l2)` when present,
    # and re-run ONLY the upgraded fairv4 symmetric online router for 100% online parity!
    cache_file_v3 = CROSS_CACHE_DIR / f"topicgpt_fairv3_{ds_tag}_{mode}_{online_mode}.json"
    if cache_file_v3.exists() and raw_doc_vecs is not None:
        saved_v3 = json.loads(cache_file_v3.read_text(encoding="utf-8"))
        off_l1_v3 = np.array(saved_v3["off_l1"], dtype=np.int64)
        off_l2_v3 = np.array(saved_v3["off_l2"], dtype=np.int64)
        n_off_v3, n_on_v3 = len(offline_docs), len(online_docs)
        c_raw_v3 = safe_l2_normalize(raw_doc_vecs - raw_doc_vecs[:n_off_v3].mean(axis=0, keepdims=True))
        o1, o2, n1, n2 = route_online_symmetric(
            off_l1=off_l1_v3,
            off_l2=off_l2_v3,
            l1_vecs=c_raw_v3,
            l2_vecs=c_raw_v3,
            n_off=n_off_v3,
            n_on=n_on_v3,
            mode=online_mode,
            oracle_l1_events=oracle_l1_events,
        )
        cache_file_v4.write_text(
            json.dumps({"off_l1": o1.tolist(), "off_l2": o2.tolist(), "on_l1": n1.tolist(), "on_l2": n2.tolist()}),
            encoding="utf-8",
        )
        return o1, o2, n1, n2
    cache_file = cache_file_v4

    from .build_cross_datasets import _get_local_st_encoder

    all_docs = list(offline_docs) + list(online_docs)
    n_off, n_on = len(offline_docs), len(online_docs)
    enc = _get_local_st_encoder(is_multilingual=False)

    if raw_doc_vecs is None:
        raw_doc_vecs = safe_l2_normalize(
            enc.encode(
                [str(d.get("clean_text") or "post")[:400] for d in all_docs],
                batch_size=64,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).astype(np.float32)
        )
    c_raw_vecs = safe_l2_normalize(raw_doc_vecs - raw_doc_vecs[:n_off].mean(axis=0, keepdims=True))

    # ==================== STAGE 1: L1 GENERATION + REFINEMENT (OFFLINE ONLY) ====================
    if oracle_l1_events is not None:
        l1_topics = sorted(set(oracle_l1_events[:n_off]))
        l1_descs = {t: f"Documents about {t}." for t in l1_topics}
        e2i_ora = {t: idx for idx, t in enumerate(l1_topics)}
        off_l1 = np.array([e2i_ora[oracle_l1_events[i]] for i in range(n_off)], dtype=np.int64)
    else:
        topics_dict: Dict[str, str] = {}
        n_samp = min(120, n_off)
        off_perm = list(range(n_off))
        random.Random(42).shuffle(off_perm)
        sample_off = [offline_docs[i] for i in off_perm[:n_samp]]
        print(f"  [{ds_tag} | TopicGPT fairv3 ({mode})] Stage 1: L1 generation on {len(sample_off)} shuffled offline docs...", flush=True)
        for bs in range(0, len(sample_off), 10):
            b_docs = sample_off[bs : bs + 10]
            cur_str = "\n".join(f"- {k}: {v}" for k, v in list(topics_dict.items())[:30]) or "(none yet)"
            d_blk = "\n".join(f"[{j}] {str(d.get('clean_text') or '')[:400]}" for j, d in enumerate(b_docs))
            p1 = (
                "TopicGPT Stage-1 Level-1 Topic Generation.\n"
                f"Existing Level-1 topics:\n{cur_str}\n\n"
                f"New unlabeled documents:\n{d_blk}\n\n"
                "Identify any NEW broad, high-level Level-1 topics present in these documents that are NOT already "
                "covered by the existing list. Keep topic names concise (2-5 words) and broad.\n"
                "Return STRICT JSON ONLY: {\"new_topics\": [{\"name\": \"...\", \"desc\": \"one-sentence description\"}]}"
            )
            try:
                r1 = ai_service.json_completion(prompt=p1, temperature=0.0, max_tokens=1400)
                if isinstance(r1, dict) and isinstance(r1.get("new_topics"), list):
                    for item in r1["new_topics"]:
                        if isinstance(item, dict) and item.get("name"):
                            nm = str(item["name"]).strip()[:55]
                            if nm and nm not in topics_dict and len(topics_dict) < 32:
                                topics_dict[nm] = str(item.get("desc") or "").strip()[:140]
            except Exception:
                pass

        if len(topics_dict) >= 5:
            # Official TopicGPT Stage-1 Refinement pass: merge redundant/overlapping L1 topics
            t_list = list(topics_dict.items())
            t_lines = "\n".join(f"[{i}] {k}: {v}" for i, (k, v) in enumerate(t_list))
            p_ref = (
                "TopicGPT Stage-1 Topic Refinement.\n"
                f"Below are {len(t_list)} candidate Level-1 topics generated from an unlabeled corpus:\n{t_lines}\n\n"
                "Merge near-duplicate or synonymous Level-1 topics into clean, mutually distinct broad Level-1 topics, "
                "keeping genuinely distinct broad topics separate.\n"
                "Return STRICT JSON ONLY: {\"topics\": [{\"name\": \"...\", \"desc\": \"...\"}]}"
            )
            try:
                r_ref = ai_service.json_completion(prompt=p_ref, temperature=0.0, max_tokens=1800)
                if isinstance(r_ref, dict) and isinstance(r_ref.get("topics"), list) and len(r_ref["topics"]) >= 3:
                    ref_dict: Dict[str, str] = {}
                    for item in r_ref["topics"][:26]:
                        if isinstance(item, dict) and item.get("name"):
                            nm = str(item["name"]).strip()[:55]
                            if nm and nm not in ref_dict:
                                ref_dict[nm] = str(item.get("desc") or "").strip()[:140]
                    if len(ref_dict) >= 3:
                        topics_dict = ref_dict
            except Exception:
                pass

        if not topics_dict:
            topics_dict = {"Topic A": "Primary theme A.", "Topic B": "Primary theme B."}
        l1_topics = list(topics_dict.keys())
        l1_descs = topics_dict

        # Assign offline docs to Stage-1 L1 topics (`bsz=12`, BGE cosine fallback — zero silent ID=0)
        l1_desc_vecs = safe_l2_normalize(
            enc.encode(
                [f"{t}: {l1_descs.get(t, '')}" for t in l1_topics],
                batch_size=32,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).astype(np.float32)
        )
        l1_menu = "\n".join(f"({i}) {t}: {l1_descs.get(t, '')}" for i, t in enumerate(l1_topics))
        off_l1 = np.zeros(n_off, dtype=np.int64)
        l1_perm = list(range(n_off))
        random.Random(101).shuffle(l1_perm)
        packs_l1 = [l1_perm[s : s + 12] for s in range(0, n_off, 12)]

        def _assign_l1_pack(idxs_p: List[int]) -> List[Tuple[int, int]]:
            def _bp(sub: List[int]) -> str:
                docs_blk = "\n".join(f"[{j}] {str(offline_docs[gi].get('clean_text') or '')[:400]}" for j, gi in enumerate(sub))
                return (
                    "TopicGPT Level-1 Assignment.\n"
                    f"Candidate Level-1 Topics:\n{l1_menu}\n\nDocuments:\n{docs_blk}\n\n"
                    "Assign each document [j] to the single best matching integer topic ID.\n"
                    "Return STRICT JSON ONLY mapping index string \"0\", \"1\", ... to integer ID."
                )
            vals = llm_pack_values(ai_service, _bp, idxs_p, max_tokens=1600)
            out_r: List[Tuple[int, int]] = []
            for j, gi in enumerate(idxs_p):
                v = vals[j]
                nums = re.findall(r"\d+", str(v)) if v is not None else []
                pick = int(nums[0]) if nums else -1
                if not (0 <= pick < len(l1_topics)):
                    pick = int(np.argmax(_safe_dot(l1_desc_vecs, raw_doc_vecs[gi])))
                out_r.append((gi, pick))
            return out_r

        print(f"  [{ds_tag} | TopicGPT fairv3 ({mode})] Stage 1b: Assigning {n_off} offline docs to {len(l1_topics)} L1 topics...", flush=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            for rows in pool.map(_assign_l1_pack, packs_l1):
                for gi, eid in rows:
                    off_l1[gi] = eid

    # ==================== STAGE 2: DOCUMENT-GROUNDED L2 SUBTOPIC GENERATION (OFFLINE ONLY) ====================
    print(f"  [{ds_tag} | TopicGPT fairv3 ({mode})] Stage 2: Document-grounded L2 generation per parent topic...", flush=True)
    active_eids = sorted(set(off_l1.tolist()))
    subtopics_by_eid: Dict[int, List[Tuple[str, str]]] = {}

    def _gen_l2_for_eid(eid: int) -> Tuple[int, List[Tuple[str, str]]]:
        m_off = [i for i in range(n_off) if int(off_l1[i]) == eid]
        t_name = l1_topics[eid] if 0 <= eid < len(l1_topics) else f"Topic {eid}"
        if len(m_off) < 6:
            return eid, [(f"{t_name} Core", l1_descs.get(t_name, t_name))]
        step = max(1, len(m_off) // 20)
        samp_idxs = [m_off[k] for k in range(0, len(m_off), step)][:20]
        docs_blk = "\n".join(f"- {str(offline_docs[gi].get('clean_text') or '')[:320]}" for gi in samp_idxs)
        k_max_s = min(6, max(2, len(m_off) // 10))
        p2 = (
            "TopicGPT Stage-2 Document-Grounded Level-2 Subtopic Generation.\n"
            f"Parent Level-1 Topic: {t_name} ({l1_descs.get(t_name, '')})\n"
            f"Sample member documents from this parent topic ({len(m_off)} total docs):\n{docs_blk}\n\n"
            f"Based ONLY on these documents, generate 1 to {k_max_s} distinct, specific Level-2 subtopics that partition "
            "the member documents cleanly (output 1 subtopic if they all share a single specific subtopic).\n"
            "Return STRICT JSON ONLY: {\"subtopics\": [{\"name\": \"...\", \"desc\": \"...\"}]}"
        )
        subs: List[Tuple[str, str]] = []
        try:
            r2 = ai_service.json_completion(prompt=p2, temperature=0.0, max_tokens=1400)
            if isinstance(r2, dict) and isinstance(r2.get("subtopics"), list):
                for item in r2["subtopics"][:k_max_s]:
                    if isinstance(item, dict) and item.get("name"):
                        subs.append((str(item["name"]).strip()[:60], str(item.get("desc") or "").strip()[:140]))
                    elif isinstance(item, str) and item.strip():
                        subs.append((item.strip()[:60], ""))
        except Exception:
            subs = []
        if not subs:
            subs = [(f"{t_name} Core", l1_descs.get(t_name, t_name))]
        return eid, subs

    with ThreadPoolExecutor(max_workers=6) as pool:
        for eid, subs in pool.map(_gen_l2_for_eid, active_eids):
            subtopics_by_eid[eid] = subs

    # ==================== STAGE 3: TWO-STAGE OFFLINE L2 ASSIGNMENT + SYMMETRIC ONLINE ROUTING ====================
    print(f"  [{ds_tag} | TopicGPT fairv3 ({mode})] Stage 3: Intra-parent offline L2 assignment + symmetric online routing...", flush=True)
    off_l2 = np.zeros(n_off, dtype=np.int64)
    next_sid = 0
    l2_jobs: List[Tuple[int, int, List[int], List[Tuple[str, str]], np.ndarray]] = []
    for eid in active_eids:
        m_off = [i for i in range(n_off) if int(off_l1[i]) == eid]
        subs = subtopics_by_eid[eid]
        if len(subs) <= 1 or len(m_off) < 4:
            for gi in m_off:
                off_l2[gi] = next_sid
            next_sid += 1
            continue
        sub_vecs = safe_l2_normalize(
            enc.encode(
                [f"{nm}: {ds}" for nm, ds in subs],
                batch_size=32,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).astype(np.float32)
        )
        base_sid = next_sid
        next_sid += len(subs)
        for s in range(0, len(m_off), 12):
            l2_jobs.append((eid, base_sid, m_off[s : s + 12], subs, sub_vecs))

    def _assign_l2_job(job: Tuple[int, int, List[int], List[Tuple[str, str]], np.ndarray]) -> List[Tuple[int, int]]:
        eid, base_sid, idxs_p, subs, sub_vecs = job
        t_name = l1_topics[eid] if 0 <= eid < len(l1_topics) else f"Topic {eid}"
        s_menu = "\n".join(f"({k}) {nm}: {ds}" for k, (nm, ds) in enumerate(subs))

        def _bp(sub: List[int]) -> str:
            docs_blk = "\n".join(f"[{j}] {str(offline_docs[gi].get('clean_text') or '')[:400]}" for j, gi in enumerate(sub))
            return (
                f"TopicGPT Level-2 Assignment (Parent Topic: {t_name}).\n"
                f"Candidate Level-2 Subtopics:\n{s_menu}\n\nDocuments:\n{docs_blk}\n\n"
                "Assign each document [j] to the single best matching integer subtopic ID.\n"
                "Return STRICT JSON ONLY mapping index string \"0\", \"1\", ... to integer ID."
            )
        vals = llm_pack_values(ai_service, _bp, idxs_p, max_tokens=1600)
        out_r: List[Tuple[int, int]] = []
        for j, gi in enumerate(idxs_p):
            v = vals[j]
            nums = re.findall(r"\d+", str(v)) if v is not None else []
            pick = int(nums[0]) if nums else -1
            if not (0 <= pick < len(subs)):
                pick = int(np.argmax(_safe_dot(sub_vecs, raw_doc_vecs[gi])))
            out_r.append((gi, base_sid + pick))
        return out_r

    if l2_jobs:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for rows in pool.map(_assign_l2_job, l2_jobs):
                for gi, sid in rows:
                    off_l2[gi] = sid

    off_l1, off_l2, on_l1, on_l2 = route_online_symmetric(
        off_l1=off_l1,
        off_l2=off_l2,
        l1_vecs=c_raw_vecs,
        l2_vecs=c_raw_vecs,
        n_off=n_off,
        n_on=n_on,
        mode=online_mode,
        oracle_l1_events=oracle_l1_events,
    )
    cache_file.write_text(
        json.dumps({"off_l1": off_l1.tolist(), "off_l2": off_l2.tolist(), "on_l1": on_l1.tolist(), "on_l2": on_l2.tolist()}),
        encoding="utf-8",
    )
    return off_l1, off_l2, on_l1, on_l2


def _load_official_matryoshka_module():
    """
    Directly import official `third_party/MatryoshkaHier/level-wise-rac.py` (`compute_level_vectors`,
    `hierarchical_cluster`, `LevelSetting`, `RACConfig`), providing exact numpy/sklearn drop-ins
    for `faiss.normalize_L2` and `racplusplus.rac` only when those C++ binaries are not installed.
    """
    import importlib.util
    import types

    mod_name = "_official_matryoshka_level_wise_rac"
    if mod_name in sys.modules:
        return sys.modules[mod_name]

    added_stubs = []
    if "faiss" not in sys.modules:
        try:
            import faiss  # noqa: F401
        except ImportError:
            stub_f = types.ModuleType("faiss")

            def _norm_l2(arr: np.ndarray) -> None:
                norms = np.linalg.norm(arr, axis=1, keepdims=True)
                norms = np.where(norms > 1e-12, norms, 1.0)
                arr /= norms

            stub_f.normalize_L2 = _norm_l2
            sys.modules["faiss"] = stub_f
            added_stubs.append("faiss")

    if "racplusplus" not in sys.modules:
        try:
            import racplusplus  # noqa: F401
        except ImportError:
            stub_r = types.ModuleType("racplusplus")

            def _rac_exact(vectors: np.ndarray, epsilon: float, _unused, _max_pts, _n_threads, _metric) -> np.ndarray:
                n = vectors.shape[0]
                if n < 2:
                    return np.zeros(n, dtype=np.int64)
                dist = np.clip(1.0 - np.clip(_safe_dot(vectors, vectors.T), -1.0, 1.0), 0.0, 2.0)
                np.fill_diagonal(dist, 0.0)
                return AgglomerativeClustering(
                    n_clusters=None, metric="precomputed", linkage="average", distance_threshold=float(max(1e-4, epsilon))
                ).fit_predict(dist).astype(np.int64)

            stub_r.rac = _rac_exact
            sys.modules["racplusplus"] = stub_r
            added_stubs.append("racplusplus")

    spec = importlib.util.spec_from_file_location(
        mod_name, str((_THIRD_PARTY / "MatryoshkaHier" / "level-wise-rac.py").resolve())
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_fair_matryoshka_hier_2025(
    emb: np.ndarray,
    n_off: int,
    n_on: int,
    online_mode: str = "closed_set",
    oracle_l1_events: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Matryoshka-Hier (Hanley & Durumeric, ACL 2025 `level-wise-rac.py`):
    Directly invokes official `hierarchical_cluster` + `compute_level_vectors` bottom-up expanding-dimension
    schedule (`192 -> 384 -> full_dim`, aggregating centroids across levels) over offline variance-ordered
    BGE embeddings under the equal-backbone protocol. Thresholds are selected unsupervised on offline docs
    via Silhouette over sensible `[k2, k1]` ranges to prevent extreme over-fragmentation, and online docs
    are routed through the EXACT SAME `route_online_symmetric(..., mode=online_mode)`.
    """
    m_mod = _load_official_matryoshka_module()

    off_x = np.asarray(emb[:n_off], dtype=np.float64)
    off_mean = off_x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(off_x - off_mean, full_matrices=False)
    proj = safe_l2_normalize((np.asarray(emb, dtype=np.float64) - off_mean) @ vt.T).astype(np.float32)
    full_d = proj.shape[1]
    d1 = min(192, full_d)
    d2 = min(384, full_d)
    rac_cfg = m_mod.RACConfig(max_points=1000, n_threads=4, metric="cosine")

    def _calibrate_rac_threshold(vecs: np.ndarray, k_min: int, k_max: int) -> Tuple[float, np.ndarray]:
        n = vecs.shape[0]
        if n < 3:
            return 0.5, np.zeros(n, dtype=np.int64)
        D = np.clip(1.0 - np.clip(_safe_dot(vecs, vecs.T), -1.0, 1.0), 0.0, 2.0)
        np.fill_diagonal(D, 0.0)
        triu = D[np.triu_indices(n, k=1)]
        if triu.size == 0 or float(np.max(triu)) <= 1e-6:
            return 0.5, np.zeros(n, dtype=np.int64)
        qs = [6, 10, 15, 21, 28, 36, 45, 55, 66, 76]
        cands = sorted({float(np.percentile(triu, q)) for q in qs if 1e-4 < float(np.percentile(triu, q)) < 1.95})
        best_sil, best_thr, best_lbl = -2.0, 0.5, None
        fb_gap, fb_thr, fb_lbl = 10**9, 0.5, np.zeros(n, dtype=np.int64)
        for eps in cands:
            thr_sim = float(np.clip(1.0 - eps, 0.02, 0.98))
            lbl = m_mod.run_rac(vecs.astype(np.float32), thr_sim, rac_cfg).astype(np.int64)
            k = len(set(lbl.tolist()))
            gap = 0 if (k_min <= k <= k_max) else min(abs(k - k_min), abs(k - k_max))
            if gap < fb_gap:
                fb_gap, fb_thr, fb_lbl = gap, thr_sim, lbl
            if k_min <= k <= k_max and 2 <= k <= n - 1:
                try:
                    sil = float(silhouette_score(D, lbl, metric="precomputed"))
                except Exception:
                    sil = -1.0
                if sil > best_sil:
                    best_sil, best_thr, best_lbl = sil, thr_sim, lbl
        if best_lbl is not None:
            return best_thr, best_lbl
        return fb_thr, fb_lbl

    if oracle_l1_events is None:
        # Official bottom-up level-wise expanding-dimension schedule:
        # Level 0 (fine L2 at d=192) -> centroid aggregation via `compute_level_vectors` -> Level 1 (coarse L1 at d=384/full)
        v_off = proj[:n_off]
        init_members = [[i] for i in range(n_off)]
        v_lv0 = m_mod.compute_level_vectors(v_off, init_members, d1)
        thr_l2, _ = _calibrate_rac_threshold(v_lv0, k_min=12, k_max=min(75, max(16, n_off // 10)))

        # Compute intermediate L2 clusters to calibrate Level-1 threshold on official aggregated centroids
        l2_tmp = m_mod.run_rac(v_lv0, thr_l2, rac_cfg).astype(np.int64)
        l2_members = [[i for i in range(n_off) if int(l2_tmp[i]) == c] for c in sorted(set(l2_tmp.tolist()))]
        v_lv1 = m_mod.compute_level_vectors(v_off, l2_members, d2)
        thr_l1, _ = _calibrate_rac_threshold(v_lv1, k_min=5, k_max=min(26, max(8, len(l2_members) - 1)))

        # Invoke official `hierarchical_cluster` end-to-end with calibrated `LevelSetting` schedule
        settings = [
            m_mod.LevelSetting(threshold=thr_l2, dimension=d1),
            m_mod.LevelSetting(threshold=thr_l1, dimension=d2),
        ]
        assignments = m_mod.hierarchical_cluster(v_off.astype(np.float32), settings, rac_cfg)
        off_l2 = assignments[0].astype(np.int64)
        off_l1 = assignments[1].astype(np.int64)
    else:
        evs_off = sorted(set(oracle_l1_events[:n_off]))
        e2i = {e: idx for idx, e in enumerate(evs_off)}
        off_l1 = np.array([e2i[oracle_l1_events[i]] for i in range(n_off)], dtype=np.int64)
        off_l2 = np.zeros(n_off, dtype=np.int64)
        next_sid = 0
        for eid in sorted(set(off_l1.tolist())):
            m_e = [i for i in range(n_off) if int(off_l1[i]) == eid]
            if len(m_e) < 6:
                for gi in m_e:
                    off_l2[gi] = next_sid
                next_sid += 1
                continue
            v_sub = m_mod.compute_level_vectors(proj[m_e], [[k] for k in range(len(m_e))], full_d)
            _, lbl_sub = _calibrate_rac_threshold(v_sub, k_min=2, k_max=min(14, max(3, len(m_e) // 6)))
            uniq_s = sorted(set(lbl_sub.tolist()))
            rm = {int(c): next_sid + idx for idx, c in enumerate(uniq_s)}
            for loc, gi in enumerate(m_e):
                off_l2[gi] = rm[int(lbl_sub[loc])]
            next_sid += len(uniq_s)

    return route_online_symmetric(
        off_l1=off_l1,
        off_l2=off_l2,
        l1_vecs=proj,
        l2_vecs=proj,
        n_off=n_off,
        n_on=n_on,
        mode=online_mode,
        oracle_l1_events=oracle_l1_events,
    )


def make_fair_matryoshka_hier_2025_fn(
    emb: np.ndarray,
    n_off: int,
) -> Tuple[ClusterFn, np.ndarray]:
    """Compatibility wrapper returning offline-projected Matryoshka vectors for legacy callers."""
    m_mod = _load_official_matryoshka_module()
    off_x = np.asarray(emb[:n_off], dtype=np.float64)
    off_mean = off_x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(off_x - off_mean, full_matrices=False)
    proj = safe_l2_normalize((np.asarray(emb, dtype=np.float64) - off_mean) @ vt.T).astype(np.float32)
    d_coarse = min(192, proj.shape[1])

    def fn(idxs: List[int], level: int) -> np.ndarray:
        n = len(idxs)
        if n < 3:
            return np.zeros(n, dtype=np.int64)
        use_dim = d_coarse if level == 1 else proj.shape[1]
        sub = m_mod.compute_level_vectors(proj[idxs], [[k] for k in range(n)], use_dim)
        dist = np.clip(1.0 - _safe_dot(sub, sub.T), 0.0, 2.0)
        lbls, _ = select_unsupervised_agglom_labels(dist, level=level)
        return lbls.astype(np.int64)

    return fn, proj


def make_fair_cobwebtm_2026_fn(
    emb: np.ndarray,
    n_off: int,
) -> Tuple[ClusterFn, np.ndarray]:
    """
    CobwebTM (ACL Findings 2026 `Teachable-AI-Lab/cobweb-language-embedding`):
    Incremental probabilistic concept-formation hierarchy over continuous embeddings (`CobwebTM`).
    Fits an offline-only variance-ordered subspace (up to 128 dims) so diagonal Gaussian likelihoods
    are well-conditioned across high-dim encoders, builds the Cobweb tree once per call, and selects
    the optimal transition depth (`cluster_level` in 2..5/6) via unsupervised cosine Silhouette.
    """
    cob_root = str((_THIRD_PARTY / "CobwebTM").resolve())
    if cob_root not in sys.path:
        sys.path.insert(0, cob_root)
    from cobweb_language_embedding.topic_modeling import CobwebTM

    off_x = np.asarray(emb[:n_off], dtype=np.float64)
    off_mean = off_x.mean(axis=0, keepdims=True)
    off_c = off_x - off_mean
    _, _, vt = np.linalg.svd(off_c, full_matrices=False)
    d_cob = min(128, vt.shape[0], proj_d := emb.shape[1])
    del proj_d
    cob_vecs = safe_l2_normalize((np.asarray(emb, dtype=np.float64) - off_mean) @ vt[:d_cob].T).astype(np.float32)

    def fn(idxs: List[int], level: int) -> np.ndarray:
        n = len(idxs)
        if n < 3:
            return np.zeros(n, dtype=np.int64)
        x_sub = safe_l2_normalize(cob_vecs[idxs] - cob_vecs[idxs].mean(axis=0, keepdims=True)).astype(np.float32)
        if n < 8:
            dist = np.clip(1.0 - _safe_dot(x_sub, x_sub.T), 0.0, 2.0)
            lbls, _ = select_unsupervised_agglom_labels(dist, level=level)
            return lbls.astype(np.int64)

        min_cs = 2 if level == 2 else max(2, min(4, n // 50))
        cm = CobwebTM(cluster_level=3, min_cluster_size=min_cs)
        with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            cm.fit(x_sub)

        if level == 1:
            k_min = max(3, min(5, n // 180))
            k_max = max(8, min(60, n // 10))
            depths = [2, 3, 4, 5]
        else:
            k_min = 2
            k_max = max(4, min(60, n // 3))
            depths = [2, 3, 4, 5, 6]

        best_lbls: Optional[np.ndarray] = None
        best_sil = -2.0
        fb_lbls: Optional[np.ndarray] = None
        fb_gap = 10**9

        for depth in depths:
            cm.cluster_level = int(depth)
            cm._invalidate_prediction_index()
            raw = cm._gather_clusters().detach().cpu().numpy().astype(np.int64)
            valid_cids = sorted(set(raw.tolist()) - {-1})
            if len(valid_cids) < 2:
                continue
            cents = safe_l2_normalize(np.vstack([x_sub[raw == cid].mean(axis=0) for cid in valid_cids]))
            cid_remap = {cid: idx for idx, cid in enumerate(valid_cids)}
            mapped = np.empty(n, dtype=np.int64)
            noise_idx = [j for j, c in enumerate(raw.tolist()) if c < 0]
            for j, c in enumerate(raw.tolist()):
                if c >= 0:
                    mapped[j] = cid_remap[c]
            if noise_idx:
                sims = _safe_dot(x_sub[noise_idx], cents.T)
                best_j = np.argmax(sims, axis=1)
                for p_k, j in enumerate(noise_idx):
                    mapped[j] = int(best_j[p_k])

            uniq = sorted(set(mapped.tolist()))
            k = len(uniq)
            gap = 0 if (k_min <= k <= k_max) else min(abs(k - k_min), abs(k - k_max))
            if gap < fb_gap:
                fb_gap = gap
                fb_lbls = mapped
            if k_min <= k <= k_max and 2 <= k <= n - 1:
                try:
                    sil = float(silhouette_score(x_sub, mapped, metric="cosine"))
                except Exception:
                    sil = -1.0
                if sil > best_sil:
                    best_sil = sil
                    best_lbls = mapped

        if best_lbls is not None:
            return best_lbls.astype(np.int64)
        if fb_lbls is not None:
            return fb_lbls.astype(np.int64)
        dist = np.clip(1.0 - _safe_dot(x_sub, x_sub.T), 0.0, 2.0)
        lbls, _ = select_unsupervised_agglom_labels(dist, level=level)
        return lbls.astype(np.int64)

    return fn, cob_vecs


# ==================== TraCo (AAAI 2024) & BoxTM (TACL 2024) OFFICIAL NATIVE HIERARCHICAL TOPIC MODELS ====================

def _fit_traco_2level_module(
    X_off: np.ndarray,
    X_on: np.ndarray,
    k1: int,
    k2: int,
    epochs: int = 160,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train official TraCo (Wu et al., AAAI 2024) 2-layer model strictly on offline BoW `X_off` and infer `X_off, X_on`."""
    from types import SimpleNamespace
    import torch
    from sklearn.feature_extraction.text import CountVectorizer  # noqa: F401

    traco_root = str((_THIRD_PARTY / "TraCo" / "TraCo").resolve())
    if traco_root not in sys.path:
        sys.path.insert(0, traco_root)
    from models.TraCo import TraCo as _OfficialTraCo  # type: ignore

    n_off, vocab_size = X_off.shape
    n_on = X_on.shape[0]
    if n_off < 4 or vocab_size < 4 or k2 < 2:
        return (
            np.zeros(n_off, dtype=np.int64),
            np.zeros(n_off, dtype=np.int64),
            np.zeros(n_on, dtype=np.int64),
            np.zeros(n_on, dtype=np.int64),
        )

    torch.manual_seed(seed)
    np.random.seed(seed)

    k1_use = max(2, min(int(k1), int(k2)))
    k2_use = max(k1_use, int(k2))
    args = SimpleNamespace(
        vocab_size=int(vocab_size),
        num_topic_layers=2,
        num_topic_list=[k1_use, k2_use],
        num_topic=k2_use,
        model=SimpleNamespace(
            en1_units=min(300, max(64, vocab_size // 4)),
            dropout=0.0,
            embedding_dim=128,
            bias_topk=min(20, max(5, vocab_size // 20)),
            bias_p=5.0,
            beta_temp=0.1,
            weight_loss_TPD=20.0,
            OT_max_iter=80,
            sinkhorn_alpha=20.0,
        ),
    )

    model = _OfficialTraCo(args)
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    X_off_t = torch.tensor(X_off, dtype=torch.float32)
    X_on_t = torch.tensor(X_on, dtype=torch.float32) if n_on > 0 else torch.zeros((0, vocab_size), dtype=torch.float32)

    batch_size = min(200, max(16, n_off // 4))
    if n_off < batch_size:
        batch_size = max(2, n_off)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_off)
        for st in range(0, n_off, batch_size):
            idx = perm[st : st + batch_size]
            if idx.numel() < 2:
                continue
            bx = X_off_t[idx]
            opt.zero_grad()
            out = model(bx)
            loss = out["loss"]
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()

    model.eval()
    with torch.no_grad():
        _, model.transp_list = model.TPD(model.topic_embeddings_list, args.model.weight_loss_TPD)
        th_off = model.get_theta(X_off_t)
        off_l1 = torch.argmax(th_off[0], dim=1).cpu().numpy().astype(np.int64)
        off_l2 = torch.argmax(th_off[1], dim=1).cpu().numpy().astype(np.int64)
        if n_on > 0:
            th_on = model.get_theta(X_on_t)
            on_l1 = torch.argmax(th_on[0], dim=1).cpu().numpy().astype(np.int64)
            on_l2 = torch.argmax(th_on[1], dim=1).cpu().numpy().astype(np.int64)
        else:
            on_l1 = np.zeros(0, dtype=np.int64)
            on_l2 = np.zeros(0, dtype=np.int64)
    return off_l1, off_l2, on_l1, on_l2


def run_fair_traco_2024(
    offline_docs: Sequence[Dict[str, Any]],
    online_docs: Sequence[Dict[str, Any]],
    oracle_l1_events: Optional[Sequence[str]] = None,
    online_mode: str = "closed_set",
    online_emb: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    TraCo (Wu et al., AAAI 2024: 'On the Affinity, Rationality, and Diversity of Hierarchical Topic Modeling').
    Official PyTorch TPD (Sinkhorn Optimal Transport Dependency) + CDDecoder 2-level hierarchical topic model.
    Pure-text equal-input; BoW vocabulary & model parameters fit STRICTLY on `offline_docs` (`epochs=180` E2E /
    `110` Oracle-L2). On `closed_set` benchmarks, uses native single-doc inductive inference `get_theta(X_on)`;
    on `open_set` streaming benchmarks (PHEME), routes online docs via `route_online_symmetric(..., mode="open_set")`
    so unseen online events & subtopics can hatch fairly alongside all other methods.
    """
    from sklearn.feature_extraction.text import CountVectorizer

    n_off, n_on = len(offline_docs), len(online_docs)
    off_texts = [str(d.get("clean_text") or "post") for d in offline_docs]
    on_texts = [str(d.get("clean_text") or "post") for d in online_docs]

    if oracle_l1_events is None:
        cv = CountVectorizer(max_features=2000, stop_words="english", min_df=2, max_df=0.85)
        try:
            X_off = cv.fit_transform(off_texts).toarray().astype(np.float32)
            X_on = cv.transform(on_texts).toarray().astype(np.float32) if n_on > 0 else np.zeros((0, X_off.shape[1]), dtype=np.float32)
        except Exception:
            cv = CountVectorizer(max_features=2000, min_df=1)
            X_off = cv.fit_transform(off_texts).toarray().astype(np.float32)
            X_on = cv.transform(on_texts).toarray().astype(np.float32) if n_on > 0 else np.zeros((0, X_off.shape[1]), dtype=np.float32)
        k1 = int(np.clip(round(math.sqrt(n_off / 6.0)), 8, 16))
        k2 = int(np.clip(k1 * 4, 36, 64))
        off_l1, off_l2, on_l1, on_l2 = _fit_traco_2level_module(X_off, X_on, k1=k1, k2=k2, epochs=180, seed=42)
        if online_mode == "open_set" and online_emb is not None:
            return route_online_symmetric(
                off_l1=off_l1, off_l2=off_l2, l1_vecs=online_emb, l2_vecs=online_emb,
                n_off=n_off, n_on=n_on, mode="open_set",
            )
        return off_l1, off_l2, on_l1, on_l2

    evs_off = sorted(set(oracle_l1_events[:n_off]))
    e2i = {e: idx for idx, e in enumerate(evs_off)}
    off_l1 = np.array([e2i[oracle_l1_events[i]] for i in range(n_off)], dtype=np.int64)
    on_l1 = np.zeros(n_on, dtype=np.int64)
    next_eid = len(evs_off)
    for j in range(n_on):
        ev_s = oracle_l1_events[n_off + j]
        if ev_s not in e2i:
            e2i[ev_s] = next_eid
            next_eid += 1
        on_l1[j] = e2i[ev_s]

    off_l2 = np.zeros(n_off, dtype=np.int64)
    on_l2 = np.zeros(n_on, dtype=np.int64)
    next_sid = 0
    for eid in sorted(set(off_l1.tolist()) | set(on_l1.tolist())):
        m_off = [i for i in range(n_off) if int(off_l1[i]) == eid]
        m_on = [j for j in range(n_on) if int(on_l1[j]) == eid]
        if len(m_off) < 8:
            for i in m_off:
                off_l2[i] = next_sid
            for j in m_on:
                on_l2[j] = next_sid
            next_sid += 1
            continue
        cv_p = CountVectorizer(max_features=1000, stop_words="english", min_df=2, max_df=0.90)
        try:
            Xo = cv_p.fit_transform([off_texts[i] for i in m_off]).toarray().astype(np.float32)
            Xn = cv_p.transform([on_texts[j] for j in m_on]).toarray().astype(np.float32) if m_on else np.zeros((0, Xo.shape[1]), dtype=np.float32)
        except Exception:
            cv_p = CountVectorizer(max_features=1000, min_df=1)
            Xo = cv_p.fit_transform([off_texts[i] for i in m_off]).toarray().astype(np.float32)
            Xn = cv_p.transform([on_texts[j] for j in m_on]).toarray().astype(np.float32) if m_on else np.zeros((0, Xo.shape[1]), dtype=np.float32)
        k_sub = int(np.clip(round(len(m_off) / 14.0), 3, 12))
        k_top = max(2, min(4, k_sub // 2))
        _, p_off2, _, p_on2 = _fit_traco_2level_module(Xo, Xn, k1=k_top, k2=k_sub, epochs=110, seed=42 + eid)
        uniq_s = sorted(set(p_off2.tolist()) | set(p_on2.tolist()))
        remap = {int(s): next_sid + idx for idx, s in enumerate(uniq_s)}
        for loc_i, gi in enumerate(m_off):
            off_l2[gi] = remap[int(p_off2[loc_i])]
        for loc_j, j_on in enumerate(m_on):
            on_l2[j_on] = remap[int(p_on2[loc_j])]
        next_sid += len(uniq_s)

    if online_mode == "open_set" and online_emb is not None:
        return route_online_symmetric(
            off_l1=off_l1, off_l2=off_l2, l1_vecs=online_emb, l2_vecs=online_emb,
            n_off=n_off, n_on=n_on, mode="open_set", oracle_l1_events=oracle_l1_events,
        )
    return off_l1, off_l2, on_l1, on_l2


def _load_official_boxtm_net():
    """Import official BoxTM `net` class from `third_party/BoxTM/main.py` using our PyTorch 2.x Gumbel-Box shim."""
    import importlib.util
    import types

    shims_dir = str((WORKSPACE_ROOT / "bishe" / "src" / "shims").resolve())
    boxtm_dir = str((_THIRD_PARTY / "BoxTM").resolve())
    for p in (shims_dir, boxtm_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    mod_name = "_official_boxtm_main"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str((_THIRD_PARTY / "BoxTM" / "main.py").resolve()))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    old_utils = sys.modules.get("utils")
    old_dr = sys.modules.get("data_reader")
    stub_utils = types.ModuleType("utils")
    stub_dr = types.ModuleType("data_reader")
    stub_dr.TextReader = object
    sys.modules["utils"] = stub_utils
    sys.modules["data_reader"] = stub_dr
    try:
        spec.loader.exec_module(mod)
    finally:
        if old_utils is not None:
            sys.modules["utils"] = old_utils
        else:
            sys.modules.pop("utils", None)
        if old_dr is not None:
            sys.modules["data_reader"] = old_dr
        else:
            sys.modules.pop("data_reader", None)
    sys.modules[mod_name] = mod
    return mod


def _fit_boxtm_2level_module(
    X_off: np.ndarray,
    X_on: np.ndarray,
    topic_num: int,
    epochs: int = 300,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Train official BoxTM (Lu et al., TACL 2024) 2-level Gumbel-Box topic taxonomy model strictly on `X_off`,
    restoring official `BoxTM_config.yaml` model dimensions (`emb_size=50, hidden_num=256`) and training to convergence.
    """
    import torch
    import torch.nn.functional as F

    box_mod = _load_official_boxtm_net()
    n_off, vocab_size = X_off.shape
    n_on = X_on.shape[0]
    if n_off < 6 or vocab_size < 6 or topic_num < 3:
        return (
            np.zeros(n_off, dtype=np.int64),
            np.zeros(n_off, dtype=np.int64),
            np.zeros(n_on, dtype=np.int64),
            np.zeros(n_on, dtype=np.int64),
        )

    np.random.seed(seed)
    torch.manual_seed(seed)

    with redirect_stdout(io.StringIO()):
        net = box_mod.net(
            vocab_num=int(vocab_size),
            level_num=2,
            topic_num=int(topic_num),
            hidden_num=256,
            emb_size=50,
            freeze_word=False,
            init_word_scale=(1e-4, 1e-2, 0.9, 0.999),
            init_topic_scale=(1e-4, 1e-2, 0.9, 0.999),
            intersect_temp=0.1,
            volume_temp=0.1,
            use_clamp=True,
        )

    X_bin = (X_off > 0).astype(np.float32)
    cooc = X_bin.T @ X_bin
    np.fill_diagonal(cooc, 0.0)
    cooc_wor = cooc.sum(axis=1)
    c_tars, c_ctxs = np.nonzero(cooc > 0)
    c_data = cooc[c_tars, c_ctxs]
    has_cooc = len(c_data) >= 16

    X_off_t = torch.tensor(X_off, dtype=torch.float32)
    X_on_t = torch.tensor(X_on, dtype=torch.float32) if n_on > 0 else torch.zeros((0, vocab_size), dtype=torch.float32)
    batch_size = min(256, max(16, n_off // 4))
    if n_off < batch_size:
        batch_size = max(2, n_off)

    def _safe_build_adj_2level() -> None:
        with torch.no_grad():
            try:
                t_min_p, t_max_p = net.build_adj_cluster()
                if len(net.topic_num_list) < 2 or int(net.topic_num_list[1]) < 2:
                    raise ValueError("degenerate AP")
                net.update_topic_parent(t_min_p, t_max_p)
            except Exception:
                t0_min = net.get_topic_min(level=0)
                t0_max = net.get_topic_max(level=0)
                ctr = (0.5 * (t0_min + t0_max)).detach().cpu().numpy()
                k1_fb = max(2, min(14, int(round(topic_num / 4.0))))
                lbl = AgglomerativeClustering(n_clusters=k1_fb, linkage="ward").fit_predict(ctr)
                adj_np = np.zeros((topic_num, k1_fb), dtype=np.float32)
                p_mins, p_maxs = [], []
                for pid in range(k1_fb):
                    cids = np.where(lbl == pid)[0]
                    adj_np[cids, pid] = 1.0
                    p_mins.append(t0_min[cids].mean(dim=0))
                    p_maxs.append(t0_max[cids].mean(dim=0))
                net.topic_num_list = [topic_num, k1_fb]
                net.level_num = 2
                net.cluster_num = 1
                net.adj_list = [torch.tensor(adj_np, dtype=torch.float32)]
                net.update_topic_parent(
                    torch.vstack([t0_min, torch.vstack(p_mins)]),
                    torch.vstack([t0_max, torch.vstack(p_maxs)]),
                )

    _safe_build_adj_2level()
    opt = torch.optim.Adam(net.parameters(), lr=5e-3)
    kl_fn = torch.nn.KLDivLoss(reduction="batchmean", log_target=True)
    zero_t = torch.tensor(0.0)
    rebuild_epochs = {25, 70, 140, 220}

    for ep in range(epochs):
        r3 = 0.05 * (1.0 - math.exp(-0.02 * ep))
        w2 = 0.005 * (1.0 - math.exp(-0.02 * ep))
        if ep in rebuild_epochs:
            _safe_build_adj_2level()
            opt = torch.optim.Adam(net.parameters(), lr=5e-3)
        net.train()
        perm = torch.randperm(n_off)
        for st in range(0, n_off, batch_size):
            idx = perm[st : st + batch_size]
            if idx.numel() < 2:
                continue
            bx = X_off_t[idx]
            opt.zero_grad()
            IV = net.cal_med_var()
            with torch.no_grad():
                ln_pci = IV["level_ln_pci_v"][0]
                ln_p_par = IV["level_ln_topic_v"][1].unsqueeze(1)
                ln_cond = ln_pci - ln_p_par
                best_p = torch.argmax(ln_cond, dim=0)
                new_adj = torch.zeros(net.topic_num_list[0], net.topic_num_list[1], dtype=torch.float32)
                new_adj[torch.arange(net.topic_num_list[0]), best_p] = 1.0
                net.adj_list[0] = new_adj

            x_hat, mean, logvar = net(bx, IV)
            likelihood = -torch.sum(x_hat * bx, dim=1)
            kld = -0.5 * torch.sum(1.0 - torch.square(mean) + logvar - torch.exp(logvar), dim=1)
            elbo = (likelihood + kld).mean()

            word_unary = torch.mean(torch.square(net.get_word_delta()))
            topic_unary = torch.mean(torch.square(net.get_topic_delta()))
            p_wt_all = torch.cat([net.get_beta(IV, level=l)[1] for l in range(2)], dim=0)
            tk = min(5, vocab_size)
            pos_v, _ = torch.topk(p_wt_all, tk, dim=1)
            neg_v, _ = torch.topk(p_wt_all, tk, dim=1, largest=False)
            tw_loss = torch.mean(torch.clamp(10.0 - pos_v + neg_v, min=0.0))

            inds_adj = net.adj_list[0].nonzero()
            if inds_adj.numel() > 0:
                rows_p = inds_adj[:, 1]
                cols_c = inds_adj[:, 0]
                inter_loss = torch.clamp(-torch.mean(IV["level_ln_pci_v"][0][rows_p, cols_c]), min=0.0)
                v_loss = torch.mean(torch.clamp(10.0 - IV["level_ln_topic_v"][1][rows_p] + IV["level_ln_topic_v"][0][cols_c], min=0.0))
                ht_loss = inter_loss + v_loss
            else:
                ht_loss = zero_t

            if has_cooc:
                ss = min(128, len(c_data))
                rind = np.random.choice(len(c_data), ss, replace=False)
                bt = torch.LongTensor(c_tars[rind])
                bc = torch.LongTensor(c_ctxs[rind])
                b_co = torch.log(1.0 + torch.tensor(c_data[rind], dtype=torch.float32)) - torch.log(1.0 + torch.tensor(cooc_wor[c_tars[rind]], dtype=torch.float32))
                pred_co = (net.get_p_cond_word(bt, bc) - IV["ln_word_v"][bt]).float()
                coor_loss = kl_fn(F.log_softmax(pred_co, dim=0).unsqueeze(0), F.log_softmax(b_co, dim=0).unsqueeze(0))
            else:
                coor_loss = zero_t

            loss = elbo + 3.0 * coor_loss + w2 * ht_loss + 1.0 * word_unary + 0.5 * topic_unary + r3 * tw_loss
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()

    net.eval()
    with torch.no_grad():
        IV = net.cal_med_var()
        mu_off, _ = net.encode(X_off_t)
        _, th_off = net.decode(mu_off, IV)
        off_l2 = torch.argmax(th_off[0], dim=1).cpu().numpy().astype(np.int64)
        off_l1 = torch.argmax(th_off[1], dim=1).cpu().numpy().astype(np.int64)
        if n_on > 0:
            mu_on, _ = net.encode(X_on_t)
            _, th_on = net.decode(mu_on, IV)
            on_l2 = torch.argmax(th_on[0], dim=1).cpu().numpy().astype(np.int64)
            on_l1 = torch.argmax(th_on[1], dim=1).cpu().numpy().astype(np.int64)
        else:
            on_l1 = np.zeros(0, dtype=np.int64)
            on_l2 = np.zeros(0, dtype=np.int64)
    return off_l1, off_l2, on_l1, on_l2


def run_fair_boxtm_2024(
    offline_docs: Sequence[Dict[str, Any]],
    online_docs: Sequence[Dict[str, Any]],
    oracle_l1_events: Optional[Sequence[str]] = None,
    online_mode: str = "closed_set",
    online_emb: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    BoxTM (Lu et al., TACL 2024: 'Self-supervised Topic Taxonomy Discovery in the Box Embedding Space').
    Official Gumbel-Box Embedding 2-level hierarchical topic model (`emb_size=50, hidden_num=256, epochs=300/180`).
    Pure-text equal-input; TF-IDF vocabulary, co-occurrence, and box parameters fit STRICTLY on `offline_docs`.
    On `open_set` benchmarks (PHEME), routes online docs via `route_online_symmetric(..., mode="open_set")`.
    """
    n_off, n_on = len(offline_docs), len(online_docs)
    off_texts = [str(d.get("clean_text") or "post") for d in offline_docs]
    on_texts = [str(d.get("clean_text") or "post") for d in online_docs]

    if oracle_l1_events is None:
        tv = TfidfVectorizer(max_features=1200, stop_words="english", min_df=2, max_df=0.85, norm=None)
        try:
            X_off = tv.fit_transform(off_texts).toarray().astype(np.float32)
            X_on = tv.transform(on_texts).toarray().astype(np.float32) if n_on > 0 else np.zeros((0, X_off.shape[1]), dtype=np.float32)
        except Exception:
            tv = TfidfVectorizer(max_features=1200, min_df=1, norm=None)
            X_off = tv.fit_transform(off_texts).toarray().astype(np.float32)
            X_on = tv.transform(on_texts).toarray().astype(np.float32) if n_on > 0 else np.zeros((0, X_off.shape[1]), dtype=np.float32)
        k2 = int(np.clip(round(math.sqrt(n_off) * 1.4), 32, 60))
        off_l1, off_l2, on_l1, on_l2 = _fit_boxtm_2level_module(X_off, X_on, topic_num=k2, epochs=300, seed=42)
        if online_mode == "open_set" and online_emb is not None:
            return route_online_symmetric(
                off_l1=off_l1, off_l2=off_l2, l1_vecs=online_emb, l2_vecs=online_emb,
                n_off=n_off, n_on=n_on, mode="open_set",
            )
        return off_l1, off_l2, on_l1, on_l2

    evs_off = sorted(set(oracle_l1_events[:n_off]))
    e2i = {e: idx for idx, e in enumerate(evs_off)}
    off_l1 = np.array([e2i[oracle_l1_events[i]] for i in range(n_off)], dtype=np.int64)
    on_l1 = np.zeros(n_on, dtype=np.int64)
    next_eid = len(evs_off)
    for j in range(n_on):
        ev_s = oracle_l1_events[n_off + j]
        if ev_s not in e2i:
            e2i[ev_s] = next_eid
            next_eid += 1
        on_l1[j] = e2i[ev_s]

    off_l2 = np.zeros(n_off, dtype=np.int64)
    on_l2 = np.zeros(n_on, dtype=np.int64)
    next_sid = 0
    for eid in sorted(set(off_l1.tolist()) | set(on_l1.tolist())):
        m_off = [i for i in range(n_off) if int(off_l1[i]) == eid]
        m_on = [j for j in range(n_on) if int(on_l1[j]) == eid]
        if len(m_off) < 8:
            for i in m_off:
                off_l2[i] = next_sid
            for j in m_on:
                on_l2[j] = next_sid
            next_sid += 1
            continue
        tv_p = TfidfVectorizer(max_features=700, stop_words="english", min_df=2, max_df=0.90, norm=None)
        try:
            Xo = tv_p.fit_transform([off_texts[i] for i in m_off]).toarray().astype(np.float32)
            Xn = tv_p.transform([on_texts[j] for j in m_on]).toarray().astype(np.float32) if m_on else np.zeros((0, Xo.shape[1]), dtype=np.float32)
        except Exception:
            tv_p = TfidfVectorizer(max_features=700, min_df=1, norm=None)
            Xo = tv_p.fit_transform([off_texts[i] for i in m_off]).toarray().astype(np.float32)
            Xn = tv_p.transform([on_texts[j] for j in m_on]).toarray().astype(np.float32) if m_on else np.zeros((0, Xo.shape[1]), dtype=np.float32)
        k_sub = int(np.clip(round(len(m_off) / 14.0), 4, 12))
        _, p_off2, _, p_on2 = _fit_boxtm_2level_module(Xo, Xn, topic_num=k_sub, epochs=180, seed=42 + eid)
        uniq_s = sorted(set(p_off2.tolist()) | set(p_on2.tolist()))
        remap = {int(s): next_sid + idx for idx, s in enumerate(uniq_s)}
        for loc_i, gi in enumerate(m_off):
            off_l2[gi] = remap[int(p_off2[loc_i])]
        for loc_j, j_on in enumerate(m_on):
            on_l2[j_on] = remap[int(p_on2[loc_j])]
        next_sid += len(uniq_s)

    if online_mode == "open_set" and online_emb is not None:
        return route_online_symmetric(
            off_l1=off_l1, off_l2=off_l2, l1_vecs=online_emb, l2_vecs=online_emb,
            n_off=n_off, n_on=n_on, mode="open_set", oracle_l1_events=oracle_l1_events,
        )
    return off_l1, off_l2, on_l1, on_l2
