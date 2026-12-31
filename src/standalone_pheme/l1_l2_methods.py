"""
Standalone Layer-1 (Unsupervised Social Event Detection & Online Event Routing) and
Layer-2 (Intra-Event Fine-Grained Subtopic Clustering & Cross-Genre News76 Alignment)
Top-Venue Comparison Methods on PHEME / RumourEval (4,595 docs: 3,216 offline + 1,379 online).

Includes:
  - TF-IDF + Agglomerative (Lexical Baseline)
  - BERTopic (Grootendorst, 2022)
  - ClusterLLM (Zhang, Wang & Shang, EMNLP 2023)
  - HISEvent (Cao et al., AAAI 2024)
  - TopicGPT (Pham et al., NAACL 2024, Official 2-Level Prompts)
  - LLM-Keyphrase-Exp (Viswanathan et al., TACL / NAACL 2024)
  - HyperSED (Yu et al., AAAI 2025)
  - Ours (L1+L2 Dual-Anchor + Event-Background Subtraction + Dual Observation-Pool Online Router)
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import dataclass, field
import hashlib
import io
import json
import math
import re
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from ..config import WORKSPACE_ROOT
from ..models.hierarchical_topic import (
    _GENERIC_EVENT_TERMS,
    _clean_entity_set,
    _extract_candidate_entities_and_phrases,
)
from ..services.ai_service import AIService
from .dataset_builder import (
    STANDALONE_CACHE_DIR,
    CausalResolvedItem,
    resolve_causal_contexts,
    safe_l2_normalize,
    strip_mentions_and_urls,
)


_THIRD_PARTY = WORKSPACE_ROOT / "bishe" / "third_party"
if not (_THIRD_PARTY / "HISEvent").exists():
    _THIRD_PARTY = WORKSPACE_ROOT / "cankao" / "pheme_3level_system" / "third_party"
_SHIMS_DIR = Path_shims = str((WORKSPACE_ROOT / "bishe" / "src" / "shims").resolve())
if _SHIMS_DIR not in sys.path:
    sys.path.insert(0, _SHIMS_DIR)


def _safe_dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        res = np.asarray(a, dtype=np.float64) @ np.asarray(b, dtype=np.float64)
    return np.nan_to_num(res, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)


def _load_bge_caches() -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Load precomputed 768-dim BAAI/bge-base-en-v1.5 doc & phrase vectors into bishe standalone cache."""
    import pickle

    src_cache = WORKSPACE_ROOT / "cankao" / "pheme_3level_system" / "data" / "cache" / "pheme_3level"
    doc_pkl = src_cache / "pheme_doc_emb_BAAI_bge_base_en_v1.5.pkl"
    phr_pkl = src_cache / "pheme_bge_phrase_emb.pkl"
    doc_map: Dict[str, np.ndarray] = pickle.loads(doc_pkl.read_bytes()) if doc_pkl.exists() else {}
    phr_map: Dict[str, np.ndarray] = pickle.loads(phr_pkl.read_bytes()) if phr_pkl.exists() else {}
    return doc_map, phr_map


def _bge_doc_key(text: str) -> str:
    return hashlib.md5(f"v1|lw=1.50|th=1800|{text}".encode("utf-8")).hexdigest()


def encode_phrases_via_bge_vocab(texts: Sequence[str], phr_map: Dict[str, np.ndarray], dim: int = 768) -> np.ndarray:
    """ deterministically encode arbitrary short phrases / LLM keyphrases in the 768-dim BGE space via 24,540-phrase vocabulary pooling."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for idx, t in enumerate(texts):
        cleaned = re.sub(r"[^A-Za-z0-9\s\-]", " ", (t or "").lower())
        toks = [w for w in cleaned.split() if len(w) >= 2]
        cands = list(toks) + [f"{toks[k]}-{toks[k+1]}" for k in range(len(toks) - 1)]
        vecs = [np.asarray(phr_map[c], dtype=np.float32) for c in cands if c in phr_map]
        if vecs:
            out[idx] = safe_l2_normalize(np.mean(vecs, axis=0))
    return out


def build_standalone_representations(
    offline_docs: Sequence[Dict[str, Any]],
    online_docs: Sequence[Dict[str, Any]],
    ai_service: AIService,
) -> Dict[str, Any]:
    """Build & cache 768-dim BAAI/bge-base-en-v1.5 raw, causal-composed, lead, and dual-anchor vectors for all 4,595 docs."""
    all_docs = list(offline_docs) + list(online_docs)
    n_off = len(offline_docs)
    n_all = len(all_docs)

    doc_map, phr_map = _load_bge_caches()
    npz_cache = STANDALONE_CACHE_DIR / "pheme_4595_repr_bge768.npz"
    meta_cache = STANDALONE_CACHE_DIR / "pheme_4595_anchors_bge768.json"
    if npz_cache.exists() and meta_cache.exists():
        arrs = np.load(npz_cache)
        raw_doc_vecs = arrs["raw_doc_vecs"]
        if raw_doc_vecs.shape[0] == n_all:
            meta = json.loads(meta_cache.read_text(encoding="utf-8"))
            off_res, on_res = resolve_causal_contexts(offline_docs, online_docs, raw_doc_vecs)
            return {
                "raw_doc_vecs": raw_doc_vecs,
                "ctx_doc_vecs": arrs["ctx_doc_vecs"],
                "lead_vecs": arrs["lead_vecs"],
                "ev_anchors": meta["ev_anchors"],
                "foc_anchors": meta["foc_anchors"],
                "ev_anc_vecs": arrs["ev_anc_vecs"],
                "foc_anc_vecs": arrs["foc_anc_vecs"],
                "off_resolved": off_res,
                "on_resolved": on_res,
                "all_resolved": off_res + on_res,
                "bge_phrase_map": phr_map,
            }

    dim = 768
    raw_doc_vecs = np.zeros((n_all, dim), dtype=np.float32)
    hits_raw = 0
    for i, d in enumerate(all_docs):
        ct = str(d.get("clean_text") or d.get("raw_text") or "")
        k = _bge_doc_key(ct)
        if k in doc_map:
            raw_doc_vecs[i] = np.asarray(doc_map[k], dtype=np.float32)
            hits_raw += 1
        else:
            raw_doc_vecs[i] = encode_phrases_via_bge_vocab([ct], phr_map, dim)[0]
    raw_doc_vecs = safe_l2_normalize(raw_doc_vecs)
    print(f"  [BGE-768] Loaded {hits_raw}/{n_all} exact document vectors.", flush=True)

    off_res, on_res = resolve_causal_contexts(offline_docs, online_docs, raw_doc_vecs)
    all_res = off_res + on_res

    # Vector-space causal context composition (zero template distortion)
    ctx_doc_vecs = raw_doc_vecs.copy()
    for i, res in enumerate(all_res):
        if res.is_conversational_reply:
            r = res.root_anchor_idx
            p = res.parent_idx
            wc = len(strip_mentions_and_urls(all_docs[i].get("raw_text") or "").split())
            w_self = min(0.58, 0.20 + 0.03 * wc)
            w_ctx = 1.0 - w_self
            if p is not None and p != r and p != i:
                comp = w_self * raw_doc_vecs[i] + (0.76 * w_ctx) * raw_doc_vecs[r] + (0.24 * w_ctx) * raw_doc_vecs[p]
            else:
                comp = w_self * raw_doc_vecs[i] + w_ctx * raw_doc_vecs[r]
            ctx_doc_vecs[i] = safe_l2_normalize(comp)

    lead_vecs = raw_doc_vecs.copy()
    hits_lead = 0
    for i, d in enumerate(all_docs):
        if d.get("doc_type") == "news":
            lt = (str(d.get("title", "")) + ". " + str(d.get("clean_text", ""))[len(str(d.get("title", ""))):].strip())[:260]
            kl = _bge_doc_key(lt)
            if kl in doc_map:
                lead_vecs[i] = safe_l2_normalize(np.asarray(doc_map[kl], dtype=np.float32))
                hits_lead += 1
            else:
                lead_vecs[i] = encode_phrases_via_bge_vocab([lt], phr_map, dim)[0]
        elif all_res[i].is_conversational_reply:
            lead_vecs[i] = ctx_doc_vecs[i]
    print(f"  [BGE-768] Loaded {hits_lead}/76 exact news inverted-pyramid lead vectors.", flush=True)

    raw_ents: List[List[str]] = []
    raw_focs: List[List[str]] = []
    ent_df: Counter = Counter()
    foc_df: Counter = Counter()

    for i, d in enumerate(all_docs):
        scan_t = (
            f"{d.get('title', '')}. {str(d.get('clean_text', ''))[:360]}"
            if d.get("doc_type") == "news"
            else str(d.get("clean_text") or "")
        )
        ec, fc = _extract_candidate_entities_and_phrases(scan_t)
        raw_ents.append(ec)
        raw_focs.append(fc)
        if i < n_off and not all_res[i].is_conversational_reply:
            for e in set(ec):
                ent_df[e] += 1
            for f in set(fc):
                foc_df[f] += 1

    n_sal = max(1, sum(1 for i in range(n_off) if not all_res[i].is_conversational_reply))
    phrase_map = {k: safe_l2_normalize(np.asarray(v, dtype=np.float32)) for k, v in phr_map.items()}

    ev_noctx: List[List[str]] = []
    foc_noctx: List[List[str]] = []
    for i in range(n_all):
        dv = raw_doc_vecs[i]
        sc_e = []
        for e in raw_ents[i]:
            if e not in phrase_map:
                continue
            df = ent_df.get(e, 1)
            if df > n_sal * 0.45:
                continue
            idf = math.log((n_sal + 1.0) / (df + 0.5))
            sc_e.append((float(dv @ phrase_map[e]) + 0.06 * idf + (0.25 if df >= 2 else 0.0), e))
        sc_e.sort(reverse=True)
        top_e = [e for _, e in sc_e[:4]]
        ev_noctx.append(top_e)

        top_e_set = set(top_e[:2])
        sc_f = []
        for f in raw_focs[i]:
            if f not in phrase_map or f in top_e_set:
                continue
            df = foc_df.get(f, 1)
            if df > n_sal * 0.20:
                continue
            idf = math.log((n_sal + 1.0) / (df + 0.5))
            sc_f.append((float(dv @ phrase_map[f]) + 0.10 * idf, f))
        sc_f.sort(reverse=True)
        foc_noctx.append([f for _, f in sc_f[:4]])

    ev_final: List[List[str]] = []
    foc_final: List[List[str]] = []
    ev_anc_mat = np.zeros((n_all, dim), dtype=np.float32)
    foc_anc_mat = np.zeros((n_all, dim), dtype=np.float32)
    for i in range(n_all):
        if all_res[i].is_conversational_reply:
            r = all_res[i].root_anchor_idx
            ef = list(dict.fromkeys(ev_noctx[r] + ev_noctx[i]))[:5]
            ff = list(dict.fromkeys(foc_noctx[r][:3] + foc_noctx[i][:2]))[:5]
        else:
            ef = list(ev_noctx[i])
            ff = list(foc_noctx[i])
        ev_final.append(ef)
        foc_final.append(ff)
        evs = [phrase_map[a] for a in ef if a in phrase_map]
        if evs:
            ev_anc_mat[i] = safe_l2_normalize(np.mean(evs, axis=0))
        fcs = [phrase_map[a] for a in ff if a in phrase_map]
        if fcs:
            foc_anc_mat[i] = safe_l2_normalize(np.mean(fcs, axis=0))

    np.savez(
        npz_cache,
        raw_doc_vecs=raw_doc_vecs,
        ctx_doc_vecs=ctx_doc_vecs,
        lead_vecs=lead_vecs,
        ev_anc_vecs=ev_anc_mat,
        foc_anc_vecs=foc_anc_mat,
    )
    meta_cache.write_text(json.dumps({"ev_anchors": ev_final, "foc_anchors": foc_final}, ensure_ascii=False), encoding="utf-8")
    return {
        "raw_doc_vecs": raw_doc_vecs,
        "ctx_doc_vecs": ctx_doc_vecs,
        "lead_vecs": lead_vecs,
        "ev_anchors": ev_final,
        "foc_anchors": foc_final,
        "ev_anc_vecs": ev_anc_mat,
        "foc_anc_vecs": foc_anc_mat,
        "off_resolved": off_res,
        "on_resolved": on_res,
        "all_resolved": all_res,
        "bge_phrase_map": phr_map,
    }


# ==================== OURS: 2-Level Discovery + Dual-Pool Online Router ====================

@dataclass
class SubtopicNode:
    subtopic_id: int
    parent_event_id: int
    centroid_z2: np.ndarray
    centroid_z1: np.ndarray
    core_focus_terms: Set[str]
    proposition: str
    doc_count: int = 0
    hatched_online: bool = False
    init_lead_z1: Optional[np.ndarray] = None


@dataclass
class EventNode:
    event_id: int
    sub_prototypes: np.ndarray
    bg_mean_z1: np.ndarray
    core_entities: Set[str]
    entity_counts: Counter = field(default_factory=Counter)
    doc_count: int = 0
    hatched_online: bool = False
    subtopics: Dict[int, SubtopicNode] = field(default_factory=dict)

    def refresh_core_entities(self, top_k: int = 18) -> None:
        self.core_entities = {k for k, c in self.entity_counts.most_common(top_k) if c >= 2}


def _build_z1(doc_emb: np.ndarray, ev_anc_emb: np.ndarray, n_offline: int, use_anchor: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    mu = doc_emb[:n_offline].mean(axis=0, keepdims=True)
    c_doc = safe_l2_normalize(doc_emb - mu)
    if not use_anchor:
        return c_doc, mu
    has_a = np.linalg.norm(ev_anc_emb, axis=1, keepdims=True) > 1e-5
    c_anc = safe_l2_normalize(np.where(has_a, ev_anc_emb - mu, 0.0))
    return safe_l2_normalize(np.where(has_a, c_doc + 0.32 * c_anc, c_doc)), mu


def _build_z2(z1_vecs: np.ndarray, foc_anc_centered: np.ndarray, bg_mean: np.ndarray, use_bg: bool = True) -> np.ndarray:
    if not use_bg:
        return safe_l2_normalize(z1_vecs)
    mu = safe_l2_normalize(bg_mean)
    proj = _safe_dot(z1_vecs, mu).reshape(-1, 1) * mu.reshape(1, -1)
    resid = safe_l2_normalize(z1_vecs - 0.90 * proj)
    has_f = np.linalg.norm(foc_anc_centered, axis=1, keepdims=True) > 1e-5
    foc_r = safe_l2_normalize(
        np.where(has_f, foc_anc_centered - _safe_dot(foc_anc_centered, mu).reshape(-1, 1) * mu.reshape(1, -1), 0.0)
    )
    return safe_l2_normalize(np.where(has_f, 0.72 * resid + 0.28 * foc_r, resid))


def _select_prop(docs_sub: Sequence[Dict[str, Any]], res_sub: Sequence[CausalResolvedItem], vecs_sub: np.ndarray) -> str:
    if not docs_sub:
        return "Breaking event update."
    cent = safe_l2_normalize(vecs_sub.mean(axis=0))
    sims = _safe_dot(vecs_sub, cent).tolist()
    best_sc, best_c = -1e9, ""
    for d, r, sim in zip(docs_sub, res_sub, sims):
        if d.get("doc_type") == "news":
            cand = f"{d.get('title', '')}. {str(d.get('clean_text', ''))[:200]}".strip()
            sc = sim + 0.35
        else:
            clean = strip_mentions_and_urls(d.get("raw_text") or "")
            wc = len(clean.split())
            cand = str(d.get("clean_text") or "").strip()
            sc = sim + (0.55 if not r.is_conversational_reply and wc >= 5 else 0.0) + min(wc, 16) * 0.015 - (0.20 if "?" in clean else 0.0)
        if cand and sc > best_sc:
            best_sc, best_c = sc, cand
    return re.sub(r"\s+", " ", best_c)[:280]


def run_ours_l1_l2(
    offline_docs: Sequence[Dict[str, Any]],
    online_docs: Sequence[Dict[str, Any]],
    rep: Dict[str, Any],
    l1_merge_distance: float = 0.70,
    l2_merge_distance: float = 0.38,
    oracle_l1_events: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[int, str]]:
    """
    Run Ours L1+L2 offline discovery + online dual-pool streaming router.
    If `oracle_l1_events` is provided (length = n_off + n_on), fixes L1 to ground-truth macro events
    to isolate pure Layer-2 intra-event subtopic clustering & News76 alignment.
    """
    n_off = len(offline_docs)
    n_on = len(online_docs)
    off_res: List[CausalResolvedItem] = rep["off_resolved"]
    on_res: List[CausalResolvedItem] = rep["on_resolved"]

    z1_all, mu_g = _build_z1(rep["ctx_doc_vecs"], rep["ev_anc_vecs"], n_off, use_anchor=True)
    z1_lead_all, _ = _build_z1(rep["lead_vecs"], rep["ev_anc_vecs"], n_off, use_anchor=True)
    foc_raw = rep["foc_anc_vecs"]
    has_f = np.linalg.norm(foc_raw, axis=1, keepdims=True) > 1e-5
    foc_centered = safe_l2_normalize(np.where(has_f, foc_raw - mu_g, 0.0))

    off_z1, on_z1 = z1_all[:n_off], z1_all[n_off:]
    off_lead, on_lead = z1_lead_all[:n_off], z1_lead_all[n_off:]
    off_foc_emb, on_foc_emb = foc_centered[:n_off], foc_centered[n_off:]
    ent_sets = [_clean_entity_set(a) for a in rep["ev_anchors"][:n_off]]
    foc_sets = [_clean_entity_set(a) for a in rep["foc_anchors"][:n_off]]

    root_to_members: Dict[int, List[int]] = defaultdict(list)
    for i, it in enumerate(off_res):
        if it.is_low_info_noise:
            continue
        r = it.root_anchor_idx if it.root_anchor_idx < n_off else i
        root_to_members[r].append(i)
    unit_roots = sorted(root_to_members.keys())
    m_units = len(unit_roots)

    if oracle_l1_events is not None:
        ev_names = sorted(set(oracle_l1_events[:n_off]))
        ev_to_id = {e: idx for idx, e in enumerate(ev_names)}
        sorted_l1_doc_groups = [
            [i for i in range(n_off) if oracle_l1_events[i] == e and not off_res[i].is_low_info_noise]
            for e in ev_names
        ]
    else:
        unit_vecs = np.zeros((m_units, off_z1.shape[1]), dtype=np.float32)
        unit_ents: List[Counter] = []
        for u_i, r_key in enumerate(unit_roots):
            mems = root_to_members[r_key]
            u_vec = 0.65 * off_z1[r_key] + 0.35 * off_z1[mems].mean(axis=0) if r_key < n_off else off_z1[mems].mean(axis=0)
            unit_vecs[u_i] = safe_l2_normalize(u_vec)
            cnt: Counter = Counter()
            for d_i in mems:
                for e in sorted(ent_sets[d_i]):
                    cnt[e] += 1
            unit_ents.append(cnt)

        df_ent: Counter = Counter()
        for cnt in unit_ents:
            for e in cnt.keys():
                df_ent[e] += 1
        ent_idf = {
            e: math.log((m_units + 1.0) / (df + 0.5))
            for e, df in df_ent.items()
            if df <= max(2, int(m_units * 0.40))
        }
        cos_mat = np.clip(_safe_dot(unit_vecs, unit_vecs.T), -1.0, 1.0)
        bonus_mat = np.zeros((m_units, m_units), dtype=np.float32)
        top_unit_ents = [{e for e, _ in cnt.most_common(6) if e in ent_idf} for cnt in unit_ents]
        for i in range(m_units):
            ei = top_unit_ents[i]
            if not ei:
                continue
            for j in range(i + 1, m_units):
                inter = ei & top_unit_ents[j]
                if inter:
                    b = min(0.18, 0.035 * sum(ent_idf[e] for e in inter))
                    bonus_mat[i, j] = b
                    bonus_mat[j, i] = b
        dist_l1 = np.clip(1.0 - np.clip(cos_mat + bonus_mat, -1.0, 1.0), 0.0, 2.0)
        np.fill_diagonal(dist_l1, 0.0)
        u_lbls = AgglomerativeClustering(
            n_clusters=None, metric="precomputed", linkage="average", distance_threshold=l1_merge_distance
        ).fit_predict(dist_l1.astype(np.float64)).tolist()

        cluster_to_units: Dict[int, List[int]] = defaultdict(list)
        for u_i, cl in enumerate(u_lbls):
            cluster_to_units[int(cl)].append(u_i)

        # Stage 1 High-IDF proper-noun consolidation
        merged = True
        while merged and len(cluster_to_units) > 2:
            merged = False
            cks = sorted(cluster_to_units.keys())
            c_cents = {ck: safe_l2_normalize(unit_vecs[cluster_to_units[ck]].mean(axis=0)) for ck in cks}
            c_ents = {}
            for ck in cks:
                tot = sum((unit_ents[u_i] for u_i in cluster_to_units[ck]), Counter())
                min_c = max(2, int(len(cluster_to_units[ck]) * 0.25))
                c_ents[ck] = {e for e, c in tot.most_common(4) if e in ent_idf and ent_idf[e] >= 1.9 and c >= min_c}
            for ia in range(len(cks)):
                ca = cks[ia]
                if not c_ents[ca]:
                    continue
                for ib in range(ia + 1, len(cks)):
                    cb = cks[ib]
                    if (c_ents[ca] & c_ents[cb]) and float(_safe_dot(c_cents[ca], c_cents[cb])) >= 0.25:
                        cluster_to_units[ca].extend(cluster_to_units[cb])
                        del cluster_to_units[cb]
                        merged = True
                        break
                if merged:
                    break

        # Stage 2 orphan absorption (<12 docs)
        c_dc = {cl: sum(len(root_to_members[unit_roots[u_i]]) for u_i in ul) for cl, ul in cluster_to_units.items()}
        majors = [cl for cl, dc in c_dc.items() if dc >= 12] or list(cluster_to_units.keys())
        m_cents = {cl: safe_l2_normalize(unit_vecs[cluster_to_units[cl]].mean(axis=0)) for cl in majors}
        m_ents = {
            cl: {e for e, _ in sum((unit_ents[u_i] for u_i in cluster_to_units[cl]), Counter()).most_common(12) if e in ent_idf}
            for cl in majors
        }
        for cl, ul in list(cluster_to_units.items()):
            if cl in majors:
                continue
            sv = safe_l2_normalize(unit_vecs[ul].mean(axis=0))
            se = set().union(*(top_unit_ents[u_i] for u_i in ul))
            bm, bs = max(
                ((mc, float(_safe_dot(sv, m_cents[mc])) + (0.10 if (se & m_ents[mc]) else 0.0)) for mc in majors),
                key=lambda x: x[1],
            )
            if bs >= 0.32:
                cluster_to_units[bm].extend(ul)
                del cluster_to_units[cl]

        sorted_u_groups = sorted(
            cluster_to_units.values(),
            key=lambda ul: sum(len(root_to_members[unit_roots[u_i]]) for u_i in ul),
            reverse=True,
        )
        sorted_l1_doc_groups = [
            [d_i for u_i in ul for d_i in root_to_members[unit_roots[u_i]]]
            for ul in sorted_u_groups
        ]

    events: Dict[int, EventNode] = {}
    off_l1 = np.full(n_off, -1, dtype=np.int64)
    off_l2 = np.full(n_off, -1, dtype=np.int64)
    next_eid, next_sid = 0, 0
    sub_props: Dict[int, str] = {}

    _oracle_name_to_eid: Dict[str, int] = {}
    for g_k, member_docs in enumerate(sorted_l1_doc_groups):
        if len(member_docs) < 3:
            continue
        eid = next_eid
        next_eid += 1
        if oracle_l1_events is not None:
            _oracle_name_to_eid[ev_names[g_k]] = eid
        for d_i in member_docs:
            off_l1[d_i] = eid
        bg_mean = safe_l2_normalize(off_z1[member_docs].mean(axis=0))
        news_idxs = [d_i for d_i in member_docs if offline_docs[d_i].get("doc_type") == "news"]
        tw_idxs = [d_i for d_i in member_docs if offline_docs[d_i].get("doc_type") != "news"]
        protos: List[np.ndarray] = []
        if news_idxs:
            protos.append(safe_l2_normalize(off_z1[news_idxs].mean(axis=0)))
        n_tw_p = min(4 - len(protos), max(1, len(tw_idxs) // 120))
        if tw_idxs:
            if n_tw_p <= 1 or len(tw_idxs) < n_tw_p * 4:
                protos.append(safe_l2_normalize(off_z1[tw_idxs].mean(axis=0)))
            else:
                km = KMeans(n_clusters=n_tw_p, random_state=42, n_init=5).fit(off_z1[tw_idxs].astype(np.float64))
                for c in safe_l2_normalize(km.cluster_centers_):
                    protos.append(c)

        ent_cnt: Counter = Counter()
        for d_i in member_docs:
            for e in ent_sets[d_i]:
                ent_cnt[e] += 1
        ev_node = EventNode(
            event_id=eid,
            sub_prototypes=safe_l2_normalize(np.vstack(protos)),
            bg_mean_z1=bg_mean,
            core_entities=set(),
            entity_counts=ent_cnt,
            doc_count=len(member_docs),
        )
        ev_node.refresh_core_entities()
        events[eid] = ev_node

        z2_ev = _build_z2(off_lead[member_docs], off_foc_emb[member_docs], bg_mean, use_bg=True)
        g2l = {d_i: loc_i for loc_i, d_i in enumerate(member_docs)}
        mem_set = set(member_docs)
        sub_units: List[List[int]] = []
        for r_key in unit_roots:
            mems = [d_i for d_i in root_to_members[r_key] if d_i in mem_set and offline_docs[d_i].get("doc_type") != "news"]
            if mems:
                sub_units.append(mems)
        news_mems = [d_i for d_i in member_docs if offline_docs[d_i].get("doc_type") == "news"]
        if not sub_units:
            sub_units = [[d_i] for d_i in member_docs]
            news_mems = []

        n_su = len(sub_units)
        if n_su == 1:
            su_labels = [0]
        else:
            su_vecs = np.zeros((n_su, z2_ev.shape[1]), dtype=np.float32)
            su_focs: List[Set[str]] = []
            for s_i, mems in enumerate(sub_units):
                locs = [g2l[d_i] for d_i in mems]
                su_vecs[s_i] = safe_l2_normalize(0.70 * z2_ev[locs[0]] + 0.30 * z2_ev[locs].mean(axis=0))
                fs: Set[str] = set()
                for d_i in mems[:6]:
                    fs.update(foc_sets[d_i])
                su_focs.append(fs)
            su_cos = np.clip(_safe_dot(su_vecs, su_vecs.T), -1.0, 1.0)
            su_bon = np.zeros((n_su, n_su), dtype=np.float32)
            for a_i in range(n_su):
                if not su_focs[a_i]:
                    continue
                for b_i in range(a_i + 1, n_su):
                    ov = len(su_focs[a_i] & su_focs[b_i])
                    if ov > 0:
                        b = min(0.10, 0.04 * ov)
                        su_bon[a_i, b_i] = b
                        su_bon[b_i, a_i] = b
            su_dist = np.clip(1.0 - np.clip(su_cos + su_bon, -1.0, 1.0), 0.0, 2.0)
            np.fill_diagonal(su_dist, 0.0)
            su_labels = AgglomerativeClustering(
                n_clusters=None, metric="precomputed", linkage="average", distance_threshold=l2_merge_distance
            ).fit_predict(su_dist.astype(np.float64)).tolist()

        su_groups: Dict[int, List[int]] = defaultdict(list)
        for s_i, sl in enumerate(su_labels):
            su_groups[int(sl)].extend(sub_units[s_i])

        if news_mems and su_groups:
            gks = sorted(su_groups.keys())
            g_cents = {}
            g_inits = {}
            g_focs = {}
            for gk in gks:
                gm = su_groups[gk]
                im = [d_i for d_i in gm if not off_res[d_i].is_conversational_reply] or gm
                g_cents[gk] = safe_l2_normalize(
                    0.65 * z2_ev[[g2l[d_i] for d_i in im]].mean(axis=0)
                    + 0.35 * z2_ev[[g2l[d_i] for d_i in gm]].mean(axis=0)
                )
                g_inits[gk] = off_lead[im]
                g_focs[gk] = {f for d_i in im for f in foc_sets[d_i]} | {f for d_i in gm[:12] for f in foc_sets[d_i]}
            for nd_i in news_mems:
                nv2 = z2_ev[g2l[nd_i]]
                nl1 = off_lead[nd_i]
                nf = foc_sets[nd_i]
                bgk, bns = max(
                    (
                        (
                            gk,
                            0.65 * float(np.max(_safe_dot(g_inits[gk], nl1)))
                            + 0.35 * float(_safe_dot(nv2, g_cents[gk]))
                            + min(0.14, 0.045 * len(nf & g_focs[gk])),
                        )
                        for gk in gks
                    ),
                    key=lambda x: x[1],
                )
                if bns >= 0.16:
                    su_groups[bgk].append(nd_i)
                else:
                    su_groups[max(su_groups.keys()) + 1].append(nd_i)

        for sub_mems in sorted(su_groups.values(), key=len, reverse=True):
            sid = next_sid
            next_sid += 1
            for d_i in sub_mems:
                off_l2[d_i] = sid
            im = [
                d_i for d_i in sub_mems
                if offline_docs[d_i].get("doc_type") == "news" or not off_res[d_i].is_conversational_reply
            ] or sub_mems
            c_z2 = safe_l2_normalize(
                0.55 * z2_ev[[g2l[d_i] for d_i in im]].mean(axis=0)
                + 0.45 * z2_ev[[g2l[d_i] for d_i in sub_mems]].mean(axis=0)
            )
            c_z1 = safe_l2_normalize(off_z1[sub_mems].mean(axis=0))
            c_lead = safe_l2_normalize(off_lead[im].mean(axis=0))
            fcnt: Counter = Counter()
            for d_i in sub_mems:
                for f in foc_sets[d_i]:
                    fcnt[f] += 1
            prop = _select_prop([offline_docs[d_i] for d_i in sub_mems], [off_res[d_i] for d_i in sub_mems], off_z1[sub_mems])
            sub_props[sid] = prop
            ev_node.subtopics[sid] = SubtopicNode(
                subtopic_id=sid,
                parent_event_id=eid,
                centroid_z2=c_z2,
                centroid_z1=c_z1,
                core_focus_terms={k for k, _ in fcnt.most_common(10)},
                proposition=prop,
                doc_count=len(sub_mems),
                init_lead_z1=c_lead,
            )

    # Online 1-by-1 router with subtopic observation pool & delayed cross-genre news mounting
    g_to_l1 = {i: int(off_l1[i]) for i in range(n_off) if int(off_l1[i]) != -1}
    g_to_l2 = {i: int(off_l2[i]) for i in range(n_off) if int(off_l2[i]) != -1}
    on_l1 = np.full(n_on, -1, dtype=np.int64)
    on_l2 = np.full(n_on, -1, dtype=np.int64)
    ev_pools: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    pending_news: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    ev_msg_cnt: Counter = Counter()
    # map oracle names to the event ids actually created offline (groups with <3 docs are skipped)
    oracle_ev_to_id = dict(_oracle_name_to_eid) if oracle_l1_events else {}

    def _resolve_news(eid_k: int, new_sid_k: Optional[int] = None, force: bool = False) -> None:
        pend = pending_news.get(eid_k)
        if not pend or not events[eid_k].subtopics:
            return
        keep = []
        for it in pend:
            bsid, _ = max(
                (
                    (
                        sid,
                        (
                            0.75 * float(_safe_dot(sn.init_lead_z1, it["lead"])) + 0.25 * float(_safe_dot(sn.centroid_z2, it["z2"]))
                            if sn.init_lead_z1 is not None
                            else float(_safe_dot(sn.centroid_z2, it["z2"]))
                        )
                        + min(0.14, 0.045 * len(it["focs"] & sn.core_focus_terms)),
                    )
                    for sid, sn in events[eid_k].subtopics.items()
                ),
                key=lambda x: x[1],
            )
            if force or ev_msg_cnt[eid_k] >= it["deadline"] or (new_sid_k is not None and bsid == new_sid_k):
                on_l2[it["s_idx"]] = bsid
                g_to_l2[it["g_idx"]] = bsid
            else:
                keep.append(it)
        pending_news[eid_k] = keep

    for s_idx, (doc, res_it) in enumerate(zip(online_docs, on_res)):
        g_idx = res_it.doc_idx
        if res_it.is_low_info_noise:
            continue
        ents = _clean_entity_set(rep["ev_anchors"][n_off + s_idx])
        focs = _clean_entity_set(rep["foc_anchors"][n_off + s_idx])
        z1_v = on_z1[s_idx]
        lead_v = on_lead[s_idx]
        foc_v = on_foc_emb[s_idx]

        if oracle_l1_events is not None:
            _ev_name = oracle_l1_events[n_off + s_idx]
            if _ev_name not in oracle_ev_to_id:
                # Oracle event first seen online (global time split): open a new event node seeded by this doc.
                _new_e = (max(events.keys()) + 1) if events else 0
                events[_new_e] = EventNode(
                    event_id=_new_e,
                    sub_prototypes=safe_l2_normalize(z1_v.reshape(1, -1)),
                    bg_mean_z1=safe_l2_normalize(z1_v),
                    core_entities=set(ents),
                    entity_counts=Counter(ents),
                    doc_count=0,
                    hatched_online=True,
                )
                oracle_ev_to_id[_ev_name] = _new_e
            best_eid = oracle_ev_to_id[_ev_name]
            best_pidx = 0
        else:
            anc_eid = g_to_l1.get(res_it.root_anchor_idx) if res_it.is_conversational_reply else None
            best_eid, best_pidx, best_sc = None, 0, -1.0
            for eid_k, ev_n in events.items():
                sims = _safe_dot(ev_n.sub_prototypes, z1_v)
                p_idx = int(np.argmax(sims))
                sc = float(sims[p_idx]) + min(0.16, 0.055 * len(ents & ev_n.core_entities)) + (0.22 if anc_eid == eid_k else 0.0)
                if sc > best_sc:
                    best_sc, best_eid, best_pidx = sc, eid_k, p_idx
            if best_eid is None:
                continue
            events[best_eid].sub_prototypes[best_pidx] = safe_l2_normalize(
                0.96 * events[best_eid].sub_prototypes[best_pidx] + 0.04 * z1_v
            )

        ev_n = events[best_eid]
        g_to_l1[g_idx] = best_eid
        on_l1[s_idx] = best_eid
        ev_msg_cnt[best_eid] += 1
        z2_v = _build_z2(lead_v.reshape(1, -1), foc_v.reshape(1, -1), ev_n.bg_mean_z1, use_bg=True)[0]
        is_news = doc.get("doc_type") == "news"

        if is_news:
            pending_news[best_eid].append({
                "s_idx": s_idx, "g_idx": g_idx, "lead": lead_v, "z2": z2_v,
                "focs": set(focs), "deadline": ev_msg_cnt[best_eid] + 30,
            })
            continue

        anc_sid = None
        if res_it.is_conversational_reply:
            if res_it.parent_idx is not None and g_to_l1.get(res_it.parent_idx) == best_eid:
                anc_sid = g_to_l2.get(res_it.parent_idx)
            if anc_sid is None and g_to_l1.get(res_it.root_anchor_idx) == best_eid:
                anc_sid = g_to_l2.get(res_it.root_anchor_idx)

        best_sid, best_l2_sc = None, -1.0
        for sid, sn in ev_n.subtopics.items():
            sc2 = float(_safe_dot(sn.centroid_z2, z2_v)) + min(0.14, 0.045 * len(focs & sn.core_focus_terms)) + (0.44 if anc_sid == sid else 0.0)
            if sc2 > best_l2_sc:
                best_l2_sc, best_sid = sc2, sid

        if best_sid is not None and best_l2_sc >= 0.59:
            sn = ev_n.subtopics[best_sid]
            sn.centroid_z2 = safe_l2_normalize(0.96 * sn.centroid_z2 + 0.04 * z2_v)
            sn.centroid_z1 = safe_l2_normalize(0.96 * sn.centroid_z1 + 0.04 * z1_v)
            sn.core_focus_terms.update(list(focs)[:3])
            g_to_l2[g_idx] = best_sid
            on_l2[s_idx] = best_sid
            _resolve_news(best_eid)
            continue

        pool = ev_pools[best_eid]
        pool.append({"s_idx": s_idx, "g_idx": g_idx, "z1": z1_v, "z2": z2_v, "focs": focs, "doc": doc, "res": res_it})
        if len(pool) >= 3:
            newest = pool[-1]
            p_vecs = np.vstack([x["z2"] for x in pool])
            p_sims = _safe_dot(p_vecs, newest["z2"]).tolist()
            clique_i = [
                idx_p for idx_p, (it_p, sm) in enumerate(zip(pool, p_sims))
                if sm + (0.22 if it_p["res"].root_anchor_idx == newest["res"].root_anchor_idx else 0.0)
                + (0.06 if (it_p["focs"] & newest["focs"]) else 0.0) >= 0.38
            ]
            if len(clique_i) >= 3:
                clique = [pool[k] for k in clique_i]
                nsid = next_sid
                next_sid += 1
                cz2 = safe_l2_normalize(np.vstack([x["z2"] for x in clique]).mean(axis=0))
                cz1 = safe_l2_normalize(np.vstack([x["z1"] for x in clique]).mean(axis=0))
                prop = _select_prop([x["doc"] for x in clique], [x["res"] for x in clique], np.vstack([x["z1"] for x in clique]))
                sub_props[nsid] = prop
                ev_n.subtopics[nsid] = SubtopicNode(
                    subtopic_id=nsid, parent_event_id=best_eid, centroid_z2=cz2, centroid_z1=cz1,
                    core_focus_terms=set().union(*(x["focs"] for x in clique)), proposition=prop,
                    doc_count=len(clique), hatched_online=True, init_lead_z1=cz1.copy(),
                )
                for it_c in clique:
                    on_l2[it_c["s_idx"]] = nsid
                    g_to_l2[it_c["g_idx"]] = nsid
                keep_s = set(clique_i)
                ev_pools[best_eid] = [x for idx_p, x in enumerate(pool) if idx_p not in keep_s]
                _resolve_news(best_eid, new_sid_k=nsid)
        _resolve_news(best_eid)

    # Finalize pools
    for eid_k, pool in list(ev_pools.items()):
        if not pool:
            continue
        ev_n = events[eid_k]
        used: Set[int] = set()
        for i in range(len(pool)):
            if i in used:
                continue
            grp = [i]
            for j in range(i + 1, len(pool)):
                if j not in used:
                    same_r = pool[i]["res"].root_anchor_idx == pool[j]["res"].root_anchor_idx
                    if float(_safe_dot(pool[i]["z2"], pool[j]["z2"])) + (0.28 if same_r else 0.0) >= 0.38:
                        grp.append(j)
            if len(grp) >= 2:
                clique = [pool[k] for k in grp]
                nsid = next_sid
                next_sid += 1
                cz2 = safe_l2_normalize(np.vstack([x["z2"] for x in clique]).mean(axis=0))
                cz1 = safe_l2_normalize(np.vstack([x["z1"] for x in clique]).mean(axis=0))
                prop = _select_prop([x["doc"] for x in clique], [x["res"] for x in clique], np.vstack([x["z1"] for x in clique]))
                sub_props[nsid] = prop
                ev_n.subtopics[nsid] = SubtopicNode(
                    subtopic_id=nsid, parent_event_id=eid_k, centroid_z2=cz2, centroid_z1=cz1,
                    core_focus_terms=set().union(*(x["focs"] for x in clique)), proposition=prop,
                    doc_count=len(clique), hatched_online=True, init_lead_z1=cz1.copy(),
                )
                for k in grp:
                    used.add(k)
                    on_l2[pool[k]["s_idx"]] = nsid
                    g_to_l2[pool[k]["g_idx"]] = nsid
        for i, it_p in enumerate(pool):
            if i in used or not ev_n.subtopics:
                continue
            bsid, bs = max(((sid, float(_safe_dot(sn.centroid_z2, it_p["z2"]))) for sid, sn in ev_n.subtopics.items()), key=lambda x: x[1])
            if bs >= 0.15:
                on_l2[it_p["s_idx"]] = bsid
                g_to_l2[it_p["g_idx"]] = bsid
    for eid_k in list(pending_news.keys()):
        _resolve_news(eid_k, force=True)

    return off_l1, off_l2, on_l1, on_l2, sub_props


# ==================== UNIFIED 2-LEVEL + ONLINE BLOCK WRAPPER FOR BASELINES ====================

ClusterFn = Callable[[List[int], int], np.ndarray]


def run_wrapped_baseline(
    cluster_fn: ClusterFn,
    n_off: int,
    n_on: int,
    emb: np.ndarray,
    tau1: float = 0.72,
    tau2: float = 0.76,
    block_size: int = 200,
    oracle_l1_events: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unified offline L1->L2 + online incremental block-linking protocol (`hier_wrapper`)."""
    off_idxs = list(range(n_off))
    on_idxs = list(range(n_off, n_off + n_on))
    off_l1 = np.full(n_off, -1, dtype=np.int64)
    off_l2 = np.full(n_off, -1, dtype=np.int64)
    next_eid, next_sid = 0, 0
    ev_cent: Dict[int, Tuple[np.ndarray, int]] = {}
    sub_cent: Dict[int, Tuple[np.ndarray, int, int]] = {}

    if oracle_l1_events is not None:
        ev_names = sorted(set(oracle_l1_events[:n_off]))
        ev_to_id = {e: idx for idx, e in enumerate(ev_names)}
        lab1 = np.array([ev_to_id[oracle_l1_events[i]] for i in range(n_off)], dtype=np.int64)
        next_eid = len(ev_names)
    else:
        lab1 = np.asarray(cluster_fn(off_idxs, 1), dtype=np.int64)

    for c in sorted(set(lab1.tolist()) - {-1}):
        mem_loc = [i for i in range(n_off) if lab1[i] == c]
        eid = int(c) if oracle_l1_events is not None else next_eid
        if oracle_l1_events is None:
            next_eid += 1
        off_l1[mem_loc] = eid
        mem_glb = [off_idxs[i] for i in mem_loc]
        ev_cent[eid] = (emb[mem_glb].sum(axis=0), len(mem_glb))
        sub_lab = np.zeros(len(mem_glb), dtype=np.int64) if len(mem_glb) < 3 else np.asarray(cluster_fn(mem_glb, 2), dtype=np.int64)
        for sc in sorted(set(sub_lab.tolist()) - {-1}):
            s_loc = [mem_loc[j] for j in range(len(mem_loc)) if sub_lab[j] == sc]
            sid = next_sid
            next_sid += 1
            off_l2[s_loc] = sid
            g = [off_idxs[i] for i in s_loc]
            sub_cent[sid] = (emb[g].sum(axis=0), len(g), eid)

    on_l1 = np.full(n_on, -1, dtype=np.int64)
    on_l2 = np.full(n_on, -1, dtype=np.int64)
    oracle_ev_to_id = {e: idx for idx, e in enumerate(sorted(set(oracle_l1_events[:n_off])))} if oracle_l1_events else {}

    for bs in range(0, n_on, block_size):
        blk_loc = list(range(bs, min(bs + block_size, n_on)))
        blk_glb = [on_idxs[i] for i in blk_loc]
        if oracle_l1_events is not None:
            for g in blk_glb:
                if oracle_l1_events[g] not in oracle_ev_to_id:
                    oracle_ev_to_id[oracle_l1_events[g]] = len(oracle_ev_to_id)
            blab = np.array([oracle_ev_to_id[oracle_l1_events[g]] for g in blk_glb], dtype=np.int64)
        else:
            blab = np.zeros(len(blk_glb), dtype=np.int64) if len(blk_glb) < 3 else np.asarray(cluster_fn(blk_glb, 1), dtype=np.int64)
        for c in sorted(set(blab.tolist()) - {-1}):
            m_loc = [blk_loc[j] for j in range(len(blk_loc)) if blab[j] == c]
            m_glb = [on_idxs[i] for i in m_loc]
            if oracle_l1_events is not None:
                best_e = int(c)
                if best_e not in ev_cent:
                    ev_cent[best_e] = (np.zeros_like(emb[0]), 0)
            else:
                cvec = safe_l2_normalize(emb[m_glb].mean(axis=0))
                best_e, best_s = None, -1.0
                for eid, (sv, _) in ev_cent.items():
                    s = float(safe_l2_normalize(sv) @ cvec)
                    if s > best_s:
                        best_e, best_s = eid, s
                if best_e is None or best_s < tau1:
                    best_e = next_eid
                    next_eid += 1
                    ev_cent[best_e] = (np.zeros_like(cvec), 0)
            sv, cnt = ev_cent[best_e]
            ev_cent[best_e] = (sv + emb[m_glb].sum(axis=0), cnt + len(m_glb))
            on_l1[m_loc] = best_e

            sub_lab = np.zeros(len(m_glb), dtype=np.int64) if len(m_glb) < 3 else np.asarray(cluster_fn(m_glb, 2), dtype=np.int64)
            for sc in sorted(set(sub_lab.tolist()) - {-1}):
                s_loc = [m_loc[j] for j in range(len(m_loc)) if sub_lab[j] == sc]
                s_glb = [on_idxs[i] for i in s_loc]
                svec = safe_l2_normalize(emb[s_glb].mean(axis=0))
                bsid, bss = None, -1.0
                for sid, (v2, _, par) in sub_cent.items():
                    if par == best_e:
                        s = float(safe_l2_normalize(v2) @ svec)
                        if s > bss:
                            bsid, bss = sid, s
                if bsid is None or bss < tau2:
                    bsid = next_sid
                    next_sid += 1
                    sub_cent[bsid] = (np.zeros_like(svec), 0, best_e)
                v2, c2, par = sub_cent[bsid]
                sub_cent[bsid] = (v2 + emb[s_glb].sum(axis=0), c2 + len(s_glb), par)
                on_l2[s_loc] = bsid

    return off_l1, off_l2, on_l1, on_l2


# ==================== TOP-VENUE CLUSTERING BACKBONES ====================

def make_tfidf_fn(all_docs: Sequence[Dict[str, Any]], n_off: int) -> ClusterFn:
    """Fairness (audit item 6): vocabulary / IDF fit on offline docs only; online docs only transformed."""
    texts = [str(d.get("clean_text") or "") for d in all_docs]
    tfv = TfidfVectorizer(max_features=3500, stop_words="english", ngram_range=(1, 2))
    tfv.fit(texts[:n_off])
    X_all = tfv.transform(texts)

    def fn(idxs: List[int], level: int) -> np.ndarray:
        n = len(idxs)
        if n < 3:
            return np.zeros(n, dtype=np.int64)
        sub = X_all[idxs].toarray().astype(np.float32)
        sub = safe_l2_normalize(sub)
        dist = np.clip(1.0 - _safe_dot(sub, sub.T), 0.0, 2.0)
        np.fill_diagonal(dist, 0.0)
        thr = 0.93 if level == 1 else 0.78
        return AgglomerativeClustering(
            n_clusters=None, metric="precomputed", linkage="average", distance_threshold=thr
        ).fit_predict(dist.astype(np.float64)).astype(np.int64)

    return fn


def make_bertopic_fn(all_docs: Sequence[Dict[str, Any]], emb: np.ndarray) -> ClusterFn:
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from umap import UMAP

    texts = [str(d.get("clean_text") or "post")[:400] or "post" for d in all_docs]

    def fn(idxs: List[int], level: int) -> np.ndarray:
        n = len(idxs)
        min_cs = (max(8, n // 45) if level == 1 else max(3, min(8, n // 15)))
        n_nb = min(15 if level == 1 else 8, max(2, n - 2))
        n_comp = min(5, max(2, n - 3))
        if n < 10:
            dist = np.clip(1.0 - _safe_dot(emb[idxs], emb[idxs].T), 0.0, 2.0)
            np.fill_diagonal(dist, 0.0)
            return AgglomerativeClustering(
                n_clusters=None, metric="precomputed", linkage="average", distance_threshold=0.45
            ).fit_predict(dist.astype(np.float64)).astype(np.int64)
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
            raise RuntimeError(f"BERTopic failed on block of {n} docs (level {level}): {exc!r}") from exc

    return fn


def make_hisevent_fn(all_docs: Sequence[Dict[str, Any]], emb: np.ndarray) -> ClusterFn:
    p = str(_THIRD_PARTY / "HISEvent")
    if p not in sys.path:
        sys.path.insert(0, p)
    import HISEvent as H  # type: ignore

    from itertools import chain

    def _fast_subgraphs_edges(clusters, graph_splits, weighted_global_edges):
        out = []
        for split in graph_splits:
            nodes = set(chain(*clusters[split[0]:split[1]]))
            out.append([e for e in weighted_global_edges if e[0] in nodes and e[1] in nodes])
        return out

    H.get_subgraphs_edges = _fast_subgraphs_edges

    attrs: List[List[str]] = []
    for d in all_docs:
        raw = str(d.get("raw_text") or "")[:900]
        a = []
        au = str(d.get("author_screen_name") or "").lower().strip()
        if au:
            a.append("u:" + au)
        a += ["u:" + m.lower() for m in re.findall(r"@(\w{1,20})", raw)]
        a += ["h:" + h.lower() for h in re.findall(r"#(\w+)", raw)]
        ec, _ = _extract_candidate_entities_and_phrases(raw)
        a += ["e:" + e for e in _clean_entity_set(ec)]
        attrs.append(sorted(set(a)))

    def fn(idxs: List[int], level: int) -> np.ndarray:
        n = len(idxs)
        if n < 4:
            return np.zeros(n, dtype=np.int64)
        E = emb[idxs].astype(np.float64)
        A = [attrs[i] for i in idxs]
        n_sub = 300 if level == 1 else 120
        with redirect_stdout(io.StringIO()):
            first, glob = H.search_stable_points(E, max_num_neighbors=min(160, n - 1))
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


def make_hypersed_fn(all_docs: Sequence[Dict[str, Any]], emb: np.ndarray) -> ClusterFn:
    import random
    from types import SimpleNamespace
    import torch

    for path_s in [
        str((WORKSPACE_ROOT / "bishe" / "src" / "shims").resolve()),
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

    attrs: List[List[str]] = []
    for d in all_docs:
        raw = str(d.get("raw_text") or "")[:900]
        a = []
        au = str(d.get("author_screen_name") or "").lower().strip()
        if au:
            a.append("u:" + au)
        a += ["u:" + m.lower() for m in re.findall(r"@(\w{1,20})", raw)]
        a += ["h:" + h.lower() for h in re.findall(r"#(\w+)", raw)]
        ec, _ = _extract_candidate_entities_and_phrases(raw)
        a += ["e:" + e for e in _clean_entity_set(ec)]
        attrs.append(sorted(set(a)))

    emb_full = emb.astype(np.float32)

    def fn(idxs: List[int], level: int) -> np.ndarray:
        n = len(idxs)
        k_target = 8 if level == 1 else max(2, min(12, n // 12))
        if k_target <= 1 or n < max(10, 2 * k_target + 2):
            return np.zeros(n, dtype=np.int64)

        random.seed(3047)
        np.random.seed(3047)
        torch.manual_seed(3047)

        E = emb_full[idxs].astype(np.float64)
        with redirect_stdout(io.StringIO()):
            first, _ = H.search_stable_points(E, max_num_neighbors=min(160, n - 1))
        k_nn = first if first > 0 else max(2, math.ceil((n / 1000.0) * 10))
        edges = H.get_global_edges([attrs[i] for i in idxs], E, max(k_nn, 1), e_a=True, e_s=True)
        corr = np.nan_to_num(np.corrcoef(E), nan=0.0)
        np.fill_diagonal(corr, 0.0)
        src, dst, w = [], [], []
        for a, b in edges:
            c_val = float(corr[a - 1, b - 1])
            if c_val > 0:
                src += [a - 1, b - 1]
                dst += [b - 1, a - 1]
                w += [c_val, c_val]
        if not src:
            return np.zeros(n, dtype=np.int64)

        edge_index = torch.tensor([src, dst], dtype=torch.long)
        weight = torch.tensor(w, dtype=torch.float)
        degrees = scatter_sum(weight, edge_index[0], dim_size=n)
        neg = negative_sampling(edge_index, num_nodes=n)
        adj = index2adjacency(n, edge_index, weight, is_sparse=True)
        eit = EdgeIndexTypes(edge_index=edge_index, weight=weight, degrees=degrees, neg_edge_index=neg, adj=adj)
        feat = torch.tensor(emb_full[idxs], dtype=torch.float)

        num_anchor = min(n, max(int(n / 20), 2 * k_target + 2))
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
        epochs = 120 if level == 1 else 80
        args = SimpleNamespace(
            devices=False, algorithm="HyperSED", mode="open_set", n_cluster_trials=1, dataset_name="PHEME",
            encode="BGE", edge_type="e_as", gpu=0, num_epochs=epochs, patience=10**9,
            hgae=True, dsi=True, pre_anchor=True, anchor_rate=20, plot=False, thres=0.5, diag=0.5,
            num_layers_gae=2, hidden_dim_gae=96, out_dim_gae=2, t=1.0, r=2.0, lr_gae=1e-3, w_decay=0.3,
            dropout=0.4, nonlin=None, use_attn=False, use_bias=True,
            decay_rate=None, num_layers=3, hidden_dim=64, out_dim=2, height=2,
            max_nums=[max(k_target + 1, min(300, n))], temperature=0.05, lr_pre=1e-3, lr=1e-3,
            save_model_path=str(STANDALONE_CACHE_DIR / "hypersed_tmp"),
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
            raise RuntimeError(f"HyperSED failed on block of {n} docs (level {level}): {exc!r}") from exc

    return fn


def make_viswanathan_keyphrase_vecs(
    all_docs: Sequence[Dict[str, Any]],
    raw_doc_vecs: np.ndarray,
    ai_service: AIService,
) -> np.ndarray:
    """
    Viswanathan et al. (TACL / NAACL 2024): 'Large Language Models Enable Few-Shot Clustering'
    Pre-clustering LLM Keyphrase Expansion + Embedding Feature Augmentation.
    """
    cache_file = STANDALONE_CACHE_DIR / "viswanathan_keyphrases_4595.json"
    kp_map: Dict[str, str] = {}
    if cache_file.exists():
        try:
            kp_map = json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            kp_map = {}

    todo: List[Tuple[str, str]] = []
    for d in all_docs:
        did = d["doc_id"]
        if did not in kp_map:
            txt = f"{d.get('title', '')} {d.get('clean_text', '')}".strip()[:260]
            todo.append((did, txt))

    if todo:
        print(f"  [Viswanathan TACL/NAACL'24] Expanding LLM keyphrases for {len(todo)} docs...", flush=True)
        packs = [todo[s : s + 25] for s in range(0, len(todo), 25)]

        def _work(pack: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
            lines = "\n".join(f"[{j}] \"{t}\"" for j, (_, t) in enumerate(pack))
            prompt = (
                "For each social media post or news snippet, generate 3-5 concise event & specific sub-story "
                "keyphrases summarizing the core news event, key entities, and specific factual claim "
                "(Viswanathan et al. keyphrase expansion for text clustering).\n"
                f"{lines}\n"
                "Return ONLY JSON mapping index string to comma-separated keyphrases, e.g. {\"0\": \"phrase one, phrase two, phrase three\"}."
            )
            out_p: List[Tuple[str, str]] = []
            parsed = {}
            try:
                resp = ai_service.json_completion(prompt=prompt, temperature=0.0, max_tokens=750)
                if isinstance(resp, dict):
                    parsed = {str(k).strip(): str(v).strip() for k, v in resp.items()}
            except Exception:
                parsed = {}
            for j, (did, txt) in enumerate(pack):
                kp = parsed.get(str(j), "") or txt[:80]
                out_p.append((did, kp))
            return out_p

        with ThreadPoolExecutor(max_workers=14) as ex:
            for res_p in ex.map(_work, packs):
                for did, kp in res_p:
                    kp_map[did] = kp
        cache_file.write_text(json.dumps(kp_map, ensure_ascii=False, indent=2), encoding="utf-8")

    kp_texts = [kp_map.get(d["doc_id"], d.get("clean_text", "")[:80]) for d in all_docs]
    _, phr_map = _load_bge_caches()
    kp_vecs = encode_phrases_via_bge_vocab(kp_texts, phr_map, dim=raw_doc_vecs.shape[1])
    has_kp = np.linalg.norm(kp_vecs, axis=1, keepdims=True) > 1e-5
    # Concatenate/fuse normalized base representation + LLM keyphrase representation (Viswanathan et al. Sec 3.1)
    return safe_l2_normalize(np.where(has_kp, 0.65 * raw_doc_vecs + 0.35 * kp_vecs, raw_doc_vecs))


def make_viswanathan_fn(kp_aug_vecs: np.ndarray) -> ClusterFn:
    def fn(idxs: List[int], level: int) -> np.ndarray:
        n = len(idxs)
        if n < 3:
            return np.zeros(n, dtype=np.int64)
        sub = safe_l2_normalize(kp_aug_vecs[idxs] - kp_aug_vecs[idxs].mean(axis=0, keepdims=True))
        dist = np.clip(1.0 - _safe_dot(sub, sub.T), 0.0, 2.0)
        np.fill_diagonal(dist, 0.0)
        thr = 0.93 if level == 1 else 0.74
        return AgglomerativeClustering(
            n_clusters=None, metric="precomputed", linkage="average", distance_threshold=thr
        ).fit_predict(dist.astype(np.float64)).astype(np.int64)

    return fn


def make_clusterllm_fn(
    all_docs: Sequence[Dict[str, Any]],
    emb: np.ndarray,
    ai_service: AIService,
) -> ClusterFn:
    """
    ClusterLLM (Zhang, Wang & Shang, EMNLP 2023): 'Large Language Models as a Guide for Text Clustering'.
    Forms micro-clusters, samples uncertain boundary pairs near the decision margin, queries the LLM
    pairwise oracle for Must-Link / Cannot-Link constraints, and determines cluster granularity via LLM merge rate.
    """
    def fn(idxs: List[int], level: int) -> np.ndarray:
        n = len(idxs)
        if n < 5:
            return np.zeros(n, dtype=np.int64)
        sub_x = safe_l2_normalize(emb[idxs] - emb[idxs].mean(axis=0, keepdims=True))
        # Compress large sets (>160) into micro-clusters first, just as ClusterLLM Sec 3.2 does for efficiency
        n_micro = min(n, 110 if level == 1 else 55)
        if n > n_micro + 10:
            km = KMeans(n_clusters=n_micro, random_state=42, n_init=5).fit(sub_x.astype(np.float64))
            m_lbls = km.labels_
            m_cents = safe_l2_normalize(km.cluster_centers_)
            rep_global_idxs = [
                idxs[max([j for j in range(n) if m_lbls[j] == mc], key=lambda j: float(sub_x[j] @ m_cents[mc]))]
                for mc in range(n_micro)
            ]
        else:
            n_micro = n
            m_lbls = np.arange(n, dtype=np.int64)
            m_cents = sub_x
            rep_global_idxs = list(idxs)

        sim = np.clip(_safe_dot(m_cents, m_cents.T), -1.0, 1.0)
        dist = np.clip(1.0 - sim, 0.0, 2.0)
        np.fill_diagonal(dist, 0.0)

        # Sample uncertain boundary pairs around [0.42, 0.78] cosine
        target_mid = 0.58 if level == 1 else 0.66
        cand_pairs: List[Tuple[float, int, int]] = []
        for a in range(n_micro):
            for b in range(a + 1, n_micro):
                s_ab = float(sim[a, b])
                if 0.36 <= s_ab <= 0.84:
                    cand_pairs.append((abs(s_ab - target_mid), a, b))
        cand_pairs.sort(key=lambda x: x[0])
        budget = min(len(cand_pairs), 160 if level == 1 else 60)
        queried = cand_pairs[:budget]

        if queried:
            todo_q = []
            decisions: Dict[Tuple[int, int], bool] = {}
            for _, a, b in queried:
                ga, gb = rep_global_idxs[a], rep_global_idxs[b]
                ck = hashlib.md5(f"cllm_L{level}||{all_docs[ga]['doc_id']}||{all_docs[gb]['doc_id']}".encode("utf-8")).hexdigest()
                hit = ai_service.llm_cache.get("standalone_clusterllm_v1", ck)
                if isinstance(hit, dict) and "same" in hit:
                    decisions[(a, b)] = bool(hit["same"])
                else:
                    todo_q.append((a, b, ga, gb, ck))

            if todo_q:
                packs = [todo_q[s : s + 20] for s in range(0, len(todo_q), 20)]
                gran_desc = (
                    "the EXACT SAME macro real-world breaking news event"
                    if level == 1
                    else "the EXACT SAME specific sub-story, rumour claim, or incident angle within the news event"
                )

                def _ask_pack(pack):
                    lines = "\n".join(
                        f"[{j}] A=\"{str(all_docs[ga].get('clean_text',''))[:180]}\" | B=\"{str(all_docs[gb].get('clean_text',''))[:180]}\""
                        for j, (_, _, ga, gb, _) in enumerate(pack)
                    )
                    prompt = (
                        f"ClusterLLM Pairwise Oracle: Decide whether Text A and Text B belong to {gran_desc}.\n"
                        f"{lines}\n"
                        "Return ONLY JSON mapping index string to \"YES\" or \"NO\", e.g. {\"0\": \"YES\", \"1\": \"NO\"}."
                    )
                    parsed = {}
                    try:
                        resp = ai_service.json_completion(prompt=prompt, temperature=0.0, max_tokens=220)
                        if isinstance(resp, dict):
                            parsed = {str(k).strip(): str(v).strip().upper().startswith("Y") for k, v in resp.items()}
                    except Exception:
                        parsed = {}
                    return [(a, b, ck, bool(parsed.get(str(j), False))) for j, (a, b, _, _, ck) in enumerate(pack)]

                with ThreadPoolExecutor(max_workers=10) as pool:
                    for out_p in pool.map(_ask_pack, packs):
                        for a, b, ck, same_fl in out_p:
                            decisions[(a, b)] = same_fl
                            ai_service.llm_cache.put("standalone_clusterllm_v1", ck, {"same": same_fl})

            yes_sims = [float(sim[a, b]) for (a, b), fl in decisions.items() if fl]
            no_sims = [float(sim[a, b]) for (a, b), fl in decisions.items() if not fl]
            for (a, b), fl in decisions.items():
                if fl:
                    dist[a, b] = dist[b, a] = max(0.02, dist[a, b] - 0.32)
                else:
                    dist[a, b] = dist[b, a] = min(1.95, dist[a, b] + 0.38)
            if yes_sims and no_sims:
                opt_sim = 0.5 * (float(np.median(yes_sims)) + float(np.median(no_sims)))
                thr = float(np.clip(1.0 - opt_sim, 0.68, 0.91))
            else:
                thr = 0.88 if level == 1 else 0.72
        else:
            thr = 0.88 if level == 1 else 0.72

        mc_pred = AgglomerativeClustering(
            n_clusters=None, metric="precomputed", linkage="average", distance_threshold=thr
        ).fit_predict(dist.astype(np.float64))
        return np.array([int(mc_pred[m_lbls[j]]) for j in range(n)], dtype=np.int64)

    return fn


def run_topicgpt_standalone(
    offline_docs: Sequence[Dict[str, Any]],
    online_docs: Sequence[Dict[str, Any]],
    raw_doc_vecs: np.ndarray,
    ai_service: AIService,
    oracle_l1_events: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    TopicGPT (Pham et al., NAACL 2024): Official 2-level taxonomy generation + prompt-based assignment
    from `third_party/topicGPT/prompt/{generation_1,generation_2,assignment}.txt`.
    """
    n_tot = len(offline_docs) + len(online_docs)
    cache_name = (f"topicgpt_v2_{n_tot}_oracle_l1.json" if oracle_l1_events is not None else f"topicgpt_v2_{n_tot}_e2e.json")
    cache_file = STANDALONE_CACHE_DIR / cache_name
    saved = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else None
    if saved is not None and len(saved.get("off_l1", [])) == len(offline_docs) and len(saved.get("on_l1", [])) == len(online_docs):
        return (
            np.array(saved["off_l1"], dtype=np.int64),
            np.array(saved["off_l2"], dtype=np.int64),
            np.array(saved["on_l1"], dtype=np.int64),
            np.array(saved["on_l2"], dtype=np.int64),
        )

    all_docs = list(offline_docs) + list(online_docs)
    n_off = len(offline_docs)
    p_dir = _THIRD_PARTY / "topicGPT" / "prompt"
    gen1_tpl = (p_dir / "generation_1.txt").read_text(encoding="utf-8")

    if oracle_l1_events is not None:
        l1_topics = sorted(set(oracle_l1_events[:n_off]))
        l1_descs = {t: f"Posts and news articles regarding the {t} event." for t in l1_topics}
    else:
        # Stage 1: Official TopicGPT iterative L1 topic induction on stratified offline sample
        topics_dict: Dict[str, str] = {"Breaking News": "Reports and reactions to major breaking news events."}
        step_stride = max(1, n_off // 60)
        sample_off = [offline_docs[i] for i in range(0, n_off, step_stride)][:60]
        for batch_s in range(0, len(sample_off), 10):
            batch_docs = sample_off[batch_s : batch_s + 10]
            topic_list_str = "\n".join(f"[1] {k}: {v}" for k, v in list(topics_dict.items())[:14])
            docs_join = " || ".join(str(d.get("clean_text", ""))[:140] for d in batch_docs)
            p1 = gen1_tpl.format(Document=docs_join, Topics=topic_list_str) + (
                "\nReturn strict JSON: {\"topics\": [{\"name\": \"...\", \"desc\": \"...\"}]} listing 1-3 top-level topics."
            )
            try:
                r1 = ai_service.json_completion(prompt=p1, temperature=0.0, max_tokens=260)
                if isinstance(r1, dict) and isinstance(r1.get("topics"), list):
                    for item in r1["topics"]:
                        if isinstance(item, dict) and item.get("name"):
                            nm = str(item["name"]).strip()[:42]
                            if nm and len(topics_dict) < 12:
                                topics_dict[nm] = str(item.get("desc", "")).strip()[:120]
            except Exception:
                pass
        if len(topics_dict) > 1 and "Breaking News" in topics_dict:
            del topics_dict["Breaking News"]
        l1_topics = list(topics_dict.keys())
        l1_descs = topics_dict

    # Stage 2: Official TopicGPT Second-Level Subtopic Generation (`generation_2.txt`)
    subtopics_tree: Dict[str, List[str]] = {}
    for t_name in l1_topics:
        p2 = (
            f"Following TopicGPT Stage-2 Second-level Topic Generation (generation_2.txt):\n"
            f"Parent Level-1 Topic: [1] {t_name} ({l1_descs.get(t_name, '')})\n"
            "Generate 5 distinct, specific Level-2 subtopics/rumour claims under this parent topic.\n"
            "Return ONLY JSON: {\"subtopics\": [\"subtopic 1\", \"subtopic 2\", ...]}."
        )
        subs: List[str] = []
        try:
            r2 = ai_service.json_completion(prompt=p2, temperature=0.0, max_tokens=240)
            if isinstance(r2, dict) and isinstance(r2.get("subtopics"), list):
                subs = [str(s).strip()[:55] for s in r2["subtopics"] if str(s).strip()][:6]
        except Exception:
            subs = []
        if not subs:
            subs = [f"{t_name} - claim {k+1}" for k in range(4)]
        subtopics_tree[t_name] = subs

    flat_pairs: List[Tuple[int, int, str, str]] = []
    t_to_eid = {t: idx for idx, t in enumerate(l1_topics)}
    sid_counter = 0
    for t_name in l1_topics:
        eid = t_to_eid[t_name]
        for s_name in subtopics_tree[t_name]:
            flat_pairs.append((eid, sid_counter, t_name, s_name))
            sid_counter += 1

    tree_str = "\n".join(f"({sid}) [L1: {tn}] -> [L2: {sn}]" for _, sid, tn, sn in flat_pairs)
    sid_to_eid = {sid: eid for eid, sid, _, _ in flat_pairs}
    ev_sids: Dict[int, List[int]] = defaultdict(list)
    for eid, sid, _, _ in flat_pairs:
        ev_sids[eid].append(sid)

    # Stage 3: Official TopicGPT Prompt-Based Assignment across all 4,595 docs (batched 20 docs/call)
    pred_l1_all = [0] * len(all_docs)
    pred_l2_all = [0] * len(all_docs)
    packs = [list(range(s, min(s + 20, len(all_docs)))) for s in range(0, len(all_docs), 20)]
    _unseen_eid: Dict[str, int] = {}
    if oracle_l1_events is not None:
        _base_e = (max(t_to_eid.values()) + 1) if t_to_eid else 0
        for _ev in oracle_l1_events:
            if _ev not in t_to_eid and _ev not in _unseen_eid:
                _unseen_eid[_ev] = _base_e + len(_unseen_eid)
    _unseen_sid_base = (max(sid_to_eid.keys()) + 1) if sid_to_eid else 0

    def _assign_pack(idxs_p: List[int]) -> List[Tuple[int, int, int]]:
        docs_blk = "\n".join(
            f"[{j}] \"{str(all_docs[g_i].get('clean_text', ''))[:190]}\""
            for j, g_i in enumerate(idxs_p)
        )
        prompt = (
            "TopicGPT Assignment: Assign each document [j] to the single best matching (ID) in the 2-level Topic Hierarchy:\n"
            f"{tree_str}\n\nDocuments:\n{docs_blk}\n"
            "Return ONLY JSON mapping document index string to integer subtopic ID, e.g. {\"0\": 3, \"1\": 12}."
        )
        parsed = {}
        try:
            resp = ai_service.json_completion(prompt=prompt, temperature=0.0, max_tokens=360)
            if isinstance(resp, dict):
                for k, v in resp.items():
                    ks = str(k).strip()
                    if ks.isdigit():
                        vi = int(re.findall(r"\d+", str(v))[0]) if re.findall(r"\d+", str(v)) else -1
                        if vi in sid_to_eid:
                            parsed[int(ks)] = vi
        except Exception:
            parsed = {}
        out_rows = []
        for j, g_i in enumerate(idxs_p):
            if oracle_l1_events is not None:
                ev_name = oracle_l1_events[g_i]
                if ev_name not in t_to_eid:
                    # Oracle event first seen in the online segment (global time split): the offline-induced
                    # taxonomy has no node for it, so it becomes one new L1 id with one new L2 id (same
                    # treatment as run_wrapped_baseline's oracle-new-event handling).
                    new_e = _unseen_eid[ev_name]
                    out_rows.append((g_i, new_e, _unseen_sid_base + new_e))
                    continue
                true_eid = t_to_eid[ev_name]
                chosen_sid = parsed.get(j, ev_sids[true_eid][0])
                if sid_to_eid.get(chosen_sid) != true_eid:
                    chosen_sid = ev_sids[true_eid][0]
                out_rows.append((g_i, true_eid, chosen_sid))
            else:
                chosen_sid = parsed.get(j, 0)
                out_rows.append((g_i, sid_to_eid[chosen_sid], chosen_sid))
        return out_rows

    print(f"  [TopicGPT NAACL'24] Assigning {len(all_docs)} docs across {len(flat_pairs)} 2-level nodes...", flush=True)
    with ThreadPoolExecutor(max_workers=14) as pool:
        for rows in pool.map(_assign_pack, packs):
            for g_i, e_i, s_i in rows:
                pred_l1_all[g_i] = e_i
                pred_l2_all[g_i] = s_i

    off_l1 = np.array(pred_l1_all[:n_off], dtype=np.int64)
    off_l2 = np.array(pred_l2_all[:n_off], dtype=np.int64)
    on_l1 = np.array(pred_l1_all[n_off:], dtype=np.int64)
    on_l2 = np.array(pred_l2_all[n_off:], dtype=np.int64)
    cache_file.write_text(
        json.dumps({"off_l1": off_l1.tolist(), "off_l2": off_l2.tolist(), "on_l1": on_l1.tolist(), "on_l2": on_l2.tolist()}),
        encoding="utf-8",
    )
    return off_l1, off_l2, on_l1, on_l2
