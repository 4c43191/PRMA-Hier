"""
Paper Table & Figure Gap-Fill Supplement (Zero New LLM API Calls — 100% Local Cache / 0-LLM):
  Part A (§5.3 Table 3 & Figure 3 — M0-M5 Block Evolution):
    Computes M0 (offline L1 Hung, offline E2E ARI, offline ORA ARI) and M1-M5 per-block evolution
    (E2E Hyb, ORA Hyb, E2E Block ARI, ORA Block ARI) across all 3 benchmarks for all 6 paper baselines:
      `BERTopic`, `Matryoshka-Hier`, `TopicGPT`, `HISEvent`, `k-LLMmeans`, `PRMA-Hier (Ours)`.
    Reports both `b180_5blocks` ([0:180],[180:360],[360:540],[540:720],[720:n_on]) and `equal_5blocks`.

  Part B (§5.6 Figure 6 — Cross-Backbone Plug-in PRMA for HISEvent & k-LLMmeans):
    Evaluates `Base -> +PRMA` (both Scenario A distilled offline PRMA space & Scenario B self-fitted PRMA)
    across all 3 benchmarks using the exact `eval_pair` definition from `run_plugin_universality.py`,
    reporting `E2E Hyb`, `ORA ARI`, `ORA Hyb`, `ORA UnseenPur`, and full metrics.

  Part C (§5.7 Table 6(a) — CrisisNLP-Full 9,941-tweet Natural Unbalanced Stream for HISEvent):
    Evaluates recursive 2-level `HISEvent` on `CrisisNLP_natural_full` (N=9,941: off=6,959 / on=2,982)
    under both `block_180` and `strict_1doc_causal`, reporting `L1 Pur, L1 Hung, L1 On, E2E NMI, E2E ARI,
    E2E Hyb, ORA NMI, ORA ARI, ORA Hyb`.

Usage:
  python -m open_set_hier_prma.run_supp_paper_tables_gapfill
"""
from __future__ import annotations

from collections import Counter
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import sys
import time
import warnings
from typing import Any, Dict, List, Sequence, Tuple

warnings.filterwarnings("ignore")
import numpy as np
from sklearn.metrics import adjusted_rand_score
from sentence_transformers import SentenceTransformer

BISHE_ROOT = Path(__file__).resolve().parent.parent
if str(BISHE_ROOT) not in sys.path:
    sys.path.insert(0, str(BISHE_ROOT))

from src.config import SimulationConfig
from src.services.ai_service import AIService
from src.cross_benchmarks.build_cross_datasets import preencode_clustering_dataset
from src.cross_benchmarks.cross_clustering_methods import (
    _extract_graph_attrs,
    make_fair_bertopic_fn,
    route_online_symmetric,
    run_fair_matryoshka_hier_2025,
    run_fair_topicgpt_cross,
    run_wrapped_baseline_symmetric,
    safe_l2_normalize,
)
from src.standalone_pheme.metrics_3level import (
    compute_hungarian_accuracy,
    evaluate_three_level_results,
    online_strict_correctness,
)
from open_set_hier_prma.datasets import build_crisisnlp_open, load_all_open_set_benchmarks
from open_set_hier_prma.graph_se import build_2dse_micro_atoms
from open_set_hier_prma.prma_hier import (
    assign_l1_abstaining_knn,
    fit_parent_invariant_residual_metric_alignment,
    induce_persp_l1_schema,
    infer_unsupervised_perspective,
    offline_knn_supermajority_denoise,
    run_semantic_aspect_l2,
    spherical_centroid_cosine_consolidate,
)
from open_set_hier_prma.run_plugin_universality import eval_pair
from open_set_hier_prma.run_supp_2026_baselines import _kllmmeans_cluster, _select_k_unsupervised
from open_set_hier_prma.run_supp_natural_unbalanced_stream import eval_both_regimes

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# FAST EXACT HISEVENT (FLOAT32 ADJACENCY FOR LARGE N=6,959 MEMORY EFFICIENCY)
# ==============================================================================
def hisevent_cluster_subset_memlight(
    docs_sub: Sequence[Dict[str, Any]],
    vecs_sub: np.ndarray,
    anchors_sub: Sequence[Sequence[str]],
    level: int = 1,
    n_sub: int = 100,
) -> np.ndarray:
    n = len(docs_sub)
    if n < 6:
        return np.zeros(n, dtype=np.int64)

    p = str(BISHE_ROOT / "third_party" / "HISEvent")
    if p not in sys.path:
        sys.path.insert(0, p)
    import HISEvent as H  # type: ignore

    attrs = _extract_graph_attrs(docs_sub, anchors_sub)
    E32 = vecs_sub.astype(np.float32)
    # Row-standardized vectors so Pearson correlation == dot product (fast & low memory even for n=6,959)
    Ec = E32 - E32.mean(axis=1, keepdims=True)
    En = np.linalg.norm(Ec, axis=1, keepdims=True)
    En = np.where(En > 1e-12, En, 1.0)
    Ez = Ec / En

    corr = np.clip(Ez @ Ez.T, -1.0, 1.0)
    np.fill_diagonal(corr, 0.0)
    max_k = min(120 if level == 1 else 40, n - 1)
    # Use argpartition to avoid full O(n^2 log n) sort for n=6,959
    top_idx = np.argpartition(corr, -max_k, axis=1)[:, -max_k:]
    # Sort only the top max_k neighbors per row in descending order
    row_arange = np.arange(n)[:, None]
    top_vals = corr[row_arange, top_idx]
    ord_local = np.argsort(-top_vals, axis=1)
    top_sorted = top_idx[row_arange, ord_local]
    top_sorted_vals = top_vals[row_arange, ord_local]

    deg = np.zeros(n, dtype=np.float64)
    seen_e = set()
    all_1d: List[float] = []
    for k_step in range(max_k):
        dst = top_sorted[:, k_step]
        ws = top_sorted_vals[:, k_step]
        for s in range(n):
            w = float(ws[s])
            if w > 0.0:
                d = int(dst[s])
                ek = (s, d) if s < d else (d, s)
                if ek not in seen_e:
                    seen_e.add(ek)
                    deg[s] += w
                    deg[d] += w
        vol = float(deg.sum())
        if vol > 1e-12:
            nz = deg[deg > 0]
            se1 = float(-np.sum((nz / vol) * np.log2(nz / vol)))
        else:
            se1 = 0.0
        all_1d.append(se1)
    stable = [i for i in range(1, len(all_1d) - 1) if all_1d[i] < all_1d[i - 1] and all_1d[i] < all_1d[i + 1]]
    k_opt = (stable[0] + 1) if stable else max(2, math.ceil((n / 1000.0) * 10))

    # Build cosine-weighted edges (e_s union e_a, identical to HISEvent.get_global_edges)
    sim = np.clip(E32 @ E32.T, -1.0, 1.0)
    np.fill_diagonal(sim, 0.0)
    adj_full = np.zeros((n, n), dtype=np.float32)

    # e_s: k_opt nearest correlation neighbors
    for k_step in range(min(k_opt, max_k)):
        dst = top_sorted[:, k_step]
        ws = top_sorted_vals[:, k_step]
        mask = ws > 0.0
        us = np.where(mask)[0]
        vs = dst[mask]
        sw = np.maximum(0.0, sim[us, vs])
        adj_full[us, vs] = sw
        adj_full[vs, us] = sw

    # e_a: shared pure-text attribute pairs (identical to HISEvent.get_graph_edges)
    attr_nodes: Dict[str, List[int]] = {}
    for i, al in enumerate(attrs):
        for a in al:
            attr_nodes.setdefault(a, []).append(i)
    for nodes in attr_nodes.values():
        if 2 <= len(nodes) <= n:
            arr = np.array(nodes, dtype=np.int64)
            sub_s = np.maximum(0.0, sim[np.ix_(arr, arr)])
            np.fill_diagonal(sub_s, 0.0)
            adj_full[np.ix_(arr, arr)] = np.maximum(adj_full[np.ix_(arr, arr)], sub_s)

    del corr, sim

    def _min_2d_se_block(c_list: List[List[int]]) -> List[List[int]]:
        m = len(c_list)
        if m <= 1:
            return c_list
        nodes = [x for cl in c_list for x in cl]
        idx_arr = np.array(nodes, dtype=np.int64)
        sub_A = adj_full[np.ix_(idx_arr, idx_arr)]
        c_of_loc = np.empty(len(nodes), dtype=np.int64)
        pos = 0
        for ci, cl in enumerate(c_list):
            c_of_loc[pos : pos + len(cl)] = ci
            pos += len(cl)
        W = np.zeros((m, m), dtype=np.float64)
        nz_u, nz_v = np.nonzero(sub_A)
        if len(nz_u) == 0:
            return c_list
        np.add.at(W, (c_of_loc[nz_u], c_of_loc[nz_v]), sub_A[nz_u, nz_v])
        vol_tot = float(W.sum())
        if vol_tot <= 1e-12:
            return c_list
        inv_vol = 1.0 / vol_tot

        vols = W.sum(axis=1).copy()
        cuts = (vols - np.diag(W)).copy()
        active = list(range(m))
        cur_c = [list(cl) for cl in c_list]

        while len(active) > 1:
            best_dse = 0.0
            best_pair = (-1, -1)
            k_act = len(active)
            for ia in range(k_act):
                a = active[ia]
                va = vols[a]
                if va <= 1e-12:
                    continue
                ga = cuts[a]
                for ib in range(ia + 1, k_act):
                    b = active[ib]
                    wab = W[a, b]
                    if wab <= 1e-12:
                        continue
                    vb = vols[b]
                    if vb <= 1e-12:
                        continue
                    gb = cuts[b]
                    vm = va + vb
                    gm = ga + gb - 2.0 * wab
                    dse = (
                        (-gm * inv_vol * math.log2(vm * inv_vol) if gm > 1e-15 else 0.0)
                        - (-ga * inv_vol * math.log2(va * inv_vol) if ga > 1e-15 else 0.0)
                        - (-gb * inv_vol * math.log2(vb * inv_vol) if gb > 1e-15 else 0.0)
                        - (va * inv_vol) * math.log2(va / vm)
                        - (vb * inv_vol) * math.log2(vb / vm)
                    )
                    if dse < best_dse:
                        best_dse = dse
                        best_pair = (a, b)
            if best_dse >= -1e-12:
                break
            a, b = best_pair
            W[a, :] += W[b, :]
            W[:, a] += W[:, b]
            vols[a] += vols[b]
            cuts[a] = vols[a] - W[a, a]
            cur_c[a] = cur_c[a] + cur_c[b]
            active.remove(b)
        return [cur_c[a] for a in active]

    clusters: List[List[int]] = [[i] for i in range(n)]
    step_n = min(n_sub, max(20, n))
    while True:
        n_c = len(clusters)
        splits = [(s, min(s + step_n, n_c)) for s in range(0, n_c, step_n)]
        last_n = n_c
        new_clusters: List[List[int]] = []
        for s, e in splits:
            new_clusters.extend(_min_2d_se_block(clusters[s:e]))
        clusters = new_clusters
        if len(splits) == 1:
            break
        if len(clusters) == last_n:
            step_n *= 2

    pred = np.zeros(n, dtype=np.int64)
    for cid, members in enumerate(clusters):
        for u in members:
            pred[u] = cid
    return pred


# ==============================================================================
# M0-M5 BLOCK EVOLUTION EVALUATOR
# ==============================================================================
def compute_m0_m5_evolution(
    off_d: Sequence[Dict[str, Any]],
    on_d: Sequence[Dict[str, Any]],
    e2e_tuple: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ora_tuple: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    raw_vecs: np.ndarray,
) -> Dict[str, Any]:
    n_off, n_on = len(off_d), len(on_d)
    o1, o2, on1, on2 = e2e_tuple
    oo1, oo2, oon1, oon2 = ora_tuple

    off_ev = [d["eval_only"]["level1_event"] for d in off_d]
    off_l2_gt = [d["eval_only"]["level2_thread_id"] for d in off_d]
    on_l2_gt = [d["eval_only"]["level2_thread_id"] for d in on_d]

    me = evaluate_three_level_results(off_d, on_d, o1, o2, [None] * n_off, on1, on2, [None] * n_on, raw_vecs)
    mo = evaluate_three_level_results(off_d, on_d, oo1, oo2, [None] * n_off, oon1, oon2, [None] * n_on, raw_vecs)["level2_subtopics"]

    _, l2_ok_e = online_strict_correctness(off_d, on_d, o1, o2, on1, on2)
    _, l2_ok_o = online_strict_correctness(off_d, on_d, oo1, oo2, oon1, oon2)
    ok_e = np.array(l2_ok_e, dtype=np.float64)
    ok_o = np.array(l2_ok_o, dtype=np.float64)

    # Verify exact match with overall online_hybrid_subtopic_routing_acc
    assert abs(float(ok_e.mean()) - float(me["level2_subtopics"]["online_hybrid_subtopic_routing_acc"])) < 1e-9
    assert abs(float(ok_o.mean()) - float(mo["online_hybrid_subtopic_routing_acc"])) < 1e-9

    m0 = {
        "L1_Hung": float(me["level1_offline"]["hungarian_acc"]),
        "L1_NMI": float(me["level1_offline"]["nmi"]),
        "E2E_ARI_M0": float(adjusted_rand_score(off_l2_gt, o2)),
        "ORA_ARI_M0": float(adjusted_rand_score(off_l2_gt, oo2)),
        "E2E_ARI_Overall": float(me["level2_subtopics"]["overall_subtopic_ari"]),
        "ORA_ARI_Overall": float(mo["overall_subtopic_ari"]),
        "E2E_Hyb_Overall": float(me["level2_subtopics"]["online_hybrid_subtopic_routing_acc"]),
        "ORA_Hyb_Overall": float(mo["online_hybrid_subtopic_routing_acc"]),
    }

    def _slice_blocks(ranges: List[Tuple[int, int]]) -> Dict[str, Dict[str, float]]:
        out_b: Dict[str, Dict[str, float]] = {}
        for bi, (s, e) in enumerate(ranges, start=1):
            gt_b = on_l2_gt[s:e]
            out_b[f"M{bi}"] = {
                "n_docs": int(e - s),
                "E2E_Hyb": float(ok_e[s:e].mean()),
                "ORA_Hyb": float(ok_o[s:e].mean()),
                "E2E_Block_ARI": float(adjusted_rand_score(gt_b, on2[s:e])),
                "ORA_Block_ARI": float(adjusted_rand_score(gt_b, oon2[s:e])),
            }
        return out_b

    # Convention 1: Router block_size=180 boundaries merged into 5 blocks M1..M5
    r_b180 = [(0, 180), (180, 360), (360, 540), (540, 720), (720, n_on)]
    # Convention 2: 5 equal chronological splits of n_on
    eq_chunks = np.array_split(np.arange(n_on), 5)
    r_eq5 = [(int(c[0]), int(c[-1]) + 1) for c in eq_chunks]

    return {
        "M0": m0,
        "b180_5blocks": _slice_blocks(r_b180),
        "equal_5blocks": _slice_blocks(r_eq5),
    }


def _build_hisevent_offline_tree(
    all_docs: Sequence[Dict[str, Any]],
    vecs_l1: np.ndarray,
    vecs_l2: np.ndarray,
    anchors_all: Sequence[Sequence[str]],
    n_off: int,
    off_l1_ora: np.ndarray,
    fixed_off_l1: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    off_l1 = (
        fixed_off_l1.copy()
        if fixed_off_l1 is not None
        else hisevent_cluster_subset_memlight(all_docs[:n_off], vecs_l1[:n_off], anchors_all[:n_off], level=1, n_sub=100)
    )

    def _rec_l2(p_l1: np.ndarray) -> np.ndarray:
        off_l2 = np.zeros(n_off, dtype=np.int64)
        nsid = 0
        for eid in sorted(set(p_l1.tolist())):
            ms = [i for i in range(n_off) if int(p_l1[i]) == eid]
            if len(ms) < 8:
                for gi in ms:
                    off_l2[gi] = nsid
                nsid += 1
                continue
            sub_lbl = hisevent_cluster_subset_memlight(
                [all_docs[i] for i in ms], vecs_l2[ms], [anchors_all[i] for i in ms], level=2, n_sub=100
            )
            uniq = sorted(set(sub_lbl.tolist()))
            remap = {u: nsid + k for k, u in enumerate(uniq)}
            for loc, gi in enumerate(ms):
                off_l2[gi] = remap[int(sub_lbl[loc])]
            nsid += len(uniq)
        return off_l2

    return off_l1, _rec_l2(off_l1), _rec_l2(off_l1_ora)


def _build_kllmmeans_offline_tree(
    ds_name: str,
    off_texts: Sequence[str],
    c_off: np.ndarray,
    off_l1_ora: np.ndarray,
    ai: AIService,
    bge_enc: SentenceTransformer,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_off = len(off_texts)
    k1 = _select_k_unsupervised(c_off, k_min=5, k_max=16, seed=42)
    off_l1, _ = _kllmmeans_cluster(
        off_texts, c_off, k1, ai, bge_enc, cache_prefix=f"{ds_name}_l1", force_context_length=12, max_llm_iter=3
    )

    def _rec_l2(p_l1: np.ndarray, tag: str) -> np.ndarray:
        off_l2 = np.zeros(n_off, dtype=np.int64)
        nsid = 0
        for eid in sorted(set(p_l1.tolist())):
            ms = [i for i in range(n_off) if int(p_l1[i]) == eid]
            if len(ms) < 10:
                for gi in ms:
                    off_l2[gi] = nsid
                nsid += 1
                continue
            sub_x = safe_l2_normalize(c_off[ms] - c_off[ms].mean(axis=0, keepdims=True))
            k2 = _select_k_unsupervised(sub_x, k_min=2, k_max=min(8, max(2, len(ms) // 18)), seed=42 + eid)
            sub_lbl, _ = _kllmmeans_cluster(
                [off_texts[i] for i in ms],
                sub_x,
                k2,
                ai,
                bge_enc,
                cache_prefix=f"{ds_name}_{tag}_p{eid}",
                force_context_length=10,
                max_llm_iter=2,
                random_state=42 + eid,
            )
            uniq = sorted(set(sub_lbl.tolist()))
            remap = {u: nsid + k for k, u in enumerate(uniq)}
            for loc, gi in enumerate(ms):
                off_l2[gi] = remap[int(sub_lbl[loc])]
            nsid += len(uniq)
        return off_l2

    return off_l1, _rec_l2(off_l1, "e2e"), _rec_l2(off_l1_ora, "ora")


def main() -> None:
    t_start = time.time()
    ai = AIService(SimulationConfig())
    bge_enc = SentenceTransformer("BAAI/bge-base-en-v1.5")

    dss = ["crisislext26_en_open", "crisisnlp_en_open", "humaid_en_open"]
    out_all: Dict[str, Any] = {
        "partA_m0_m5_evolution": {"datasets": {}, "macro_avg": {}},
        "partB_plugin_hisevent_kllmmeans": {"datasets": {}, "macro_avg": {}},
        "partC_crisisnlp_full_hisevent": {},
    }

    # ==========================================================================
    # PARTS A & B across all 3 standard open-set benchmarks
    # ==========================================================================
    m6_order = ["bertopic", "matryoshka_2025", "topicgpt", "hisevent_2024", "kllmmeans_iclr26", "prma_hier_ours"]

    for ds_name, off_d, on_d in load_all_open_set_benchmarks(seed=42):
        print(f"\n==================== PARTS A & B: {ds_name.upper()} ====================", flush=True)
        n_off, n_on = len(off_d), len(on_d)
        all_docs = off_d + on_d
        all_ev = [d["eval_only"]["level1_event"] for d in all_docs]
        ev_names = sorted(set(all_ev[:n_off]))
        e2i = {e: i for i, e in enumerate(ev_names)}
        off_l1_ora = np.array([e2i[e] for e in all_ev[:n_off]], dtype=np.int64)

        rep = preencode_clustering_dataset(ds_name, off_d, on_d, ai, proj_dim=512)
        raw_vecs = rep["raw_doc_vecs"]
        c_all = safe_l2_normalize(raw_vecs - raw_vecs[:n_off].mean(axis=0, keepdims=True))
        c_off = c_all[:n_off]
        off_texts = [str(d.get("clean_text") or "") for d in off_d]
        anchors_all = rep["ev_anchors"]

        # 1. Cached PRMA-Hier offline tree + distilled PRMA spaces (0 LLM calls)
        atoms, atom_lines = build_2dse_micro_atoms(c_off, off_texts, max_atoms=36)
        persp = infer_unsupervised_perspective(ds_name, atom_lines, ai)
        l1_pairs, _ = induce_persp_l1_schema(ds_name, atoms, atom_lines, persp, ai)
        off_l1_raw, _ = assign_l1_abstaining_knn(ds_name, off_d, c_off, raw_vecs, l1_pairs, persp["level1_axis"], ai, bge_enc, bsz=24)
        off_l1_pre = offline_knn_supermajority_denoise(off_l1_raw, c_off, k_nn=15, rho=0.85)
        off_l1_cons = spherical_centroid_cosine_consolidate(off_l1_pre, c_off, tau=0.55)
        off_l1_m2 = offline_knn_supermajority_denoise(off_l1_cons, c_off, k_nn=15, rho=0.85)
        off_l2_m2_e, _ = run_semantic_aspect_l2(ds_name, "e2e", off_l1_m2, off_d, c_off, raw_vecs, persp["level2_axis"], ai, bge_enc)
        off_l2_m2_o, _ = run_semantic_aspect_l2(ds_name, "ora", off_l1_ora, off_d, c_off, raw_vecs, persp["level2_axis"], ai, bge_enc)
        z_prma_e = fit_parent_invariant_residual_metric_alignment(c_all, off_l1_m2, off_l2_m2_e, n_off, lam=2.5)
        z_prma_o = fit_parent_invariant_residual_metric_alignment(c_all, off_l1_ora, off_l2_m2_o, n_off, lam=2.5)

        e_prma = route_online_symmetric(off_l1_m2, off_l2_m2_e, c_all, z_prma_e, n_off, n_on, mode="open_set")
        o_prma = route_online_symmetric(off_l1_ora, off_l2_m2_o, c_all, z_prma_o, n_off, n_on, mode="open_set", oracle_l1_events=all_ev)

        # 2. Existing 3 paper baselines for M0-M5 consistency
        bt_fn = make_fair_bertopic_fn(all_docs, raw_vecs)
        e_bt = run_wrapped_baseline_symmetric(bt_fn, n_off, n_on, c_all, online_mode="open_set")
        o_bt = run_wrapped_baseline_symmetric(bt_fn, n_off, n_on, c_all, online_mode="open_set", oracle_l1_events=all_ev)

        e_ma = run_fair_matryoshka_hier_2025(raw_vecs, n_off, n_on, online_mode="open_set")
        o_ma = run_fair_matryoshka_hier_2025(raw_vecs, n_off, n_on, online_mode="open_set", oracle_l1_events=all_ev)

        e_tg = run_fair_topicgpt_cross(off_d, on_d, ai, ds_name, raw_doc_vecs=raw_vecs, online_mode="open_set")
        o_tg = run_fair_topicgpt_cross(off_d, on_d, ai, ds_name, raw_doc_vecs=raw_vecs, online_mode="open_set", oracle_l1_events=all_ev)

        # 3. HISEvent (recursive 2-level) — Base + PRMA plug-in (Scenario A distilled & Scenario B self-fitted)
        hi_l1, hi_l2_e, hi_l2_o = _build_hisevent_offline_tree(all_docs, raw_vecs, raw_vecs, anchors_all, n_off, off_l1_ora)
        e_hi = route_online_symmetric(hi_l1, hi_l2_e, c_all, c_all, n_off, n_on, mode="open_set")
        o_hi = route_online_symmetric(off_l1_ora, hi_l2_o, c_all, c_all, n_off, n_on, mode="open_set", oracle_l1_events=all_ev)

        # HISEvent + PRMA (Scenario A: distilled PRMA space, exact same protocol as BERTopic/CobwebTM in run_plugin_universality.py)
        _, hi_l2_e_ps, _ = _build_hisevent_offline_tree(all_docs, raw_vecs, z_prma_e, anchors_all, n_off, off_l1_ora, fixed_off_l1=hi_l1)
        _, _, hi_l2_o_ps = _build_hisevent_offline_tree(all_docs, raw_vecs, z_prma_o, anchors_all, n_off, off_l1_ora, fixed_off_l1=hi_l1)
        e_hi_ps = route_online_symmetric(hi_l1, hi_l2_e_ps, c_all, z_prma_e, n_off, n_on, mode="open_set")
        o_hi_ps = route_online_symmetric(off_l1_ora, hi_l2_o_ps, c_all, z_prma_o, n_off, n_on, mode="open_set", oracle_l1_events=all_ev)
        # HISEvent + PRMA (pure routing only on existing tree + distilled space)
        e_hi_pr = route_online_symmetric(hi_l1, hi_l2_e, c_all, z_prma_e, n_off, n_on, mode="open_set")
        o_hi_pr = route_online_symmetric(off_l1_ora, hi_l2_o, c_all, z_prma_o, n_off, n_on, mode="open_set", oracle_l1_events=all_ev)
        # HISEvent + Self-fitted PRMA (Scenario B)
        z_hi_se = fit_parent_invariant_residual_metric_alignment(c_all, hi_l1, hi_l2_e, n_off, lam=2.5)
        z_hi_so = fit_parent_invariant_residual_metric_alignment(c_all, off_l1_ora, hi_l2_o, n_off, lam=2.5)
        e_hi_sf = route_online_symmetric(hi_l1, hi_l2_e, c_all, z_hi_se, n_off, n_on, mode="open_set")
        o_hi_sf = route_online_symmetric(off_l1_ora, hi_l2_o, c_all, z_hi_so, n_off, n_on, mode="open_set", oracle_l1_events=all_ev)

        # 4. k-LLMmeans (ICLR'26, recursive 2-level, 100% cached!) — Base + PRMA plug-in
        kl_l1, kl_l2_e, kl_l2_o = _build_kllmmeans_offline_tree(ds_name, off_texts, c_off, off_l1_ora, ai, bge_enc)
        e_kl = route_online_symmetric(kl_l1, kl_l2_e, c_all, c_all, n_off, n_on, mode="open_set")
        o_kl = route_online_symmetric(off_l1_ora, kl_l2_o, c_all, c_all, n_off, n_on, mode="open_set", oracle_l1_events=all_ev)

        # k-LLMmeans + PRMA (Scenario A: re-cluster L2 on PRMA space using fast KMeans with cached k-LLMmeans K + route on PRMA space)
        def _recluster_km_l2(p_l1: np.ndarray, orig_l2: np.ndarray, z_all: np.ndarray) -> np.ndarray:
            from sklearn.cluster import KMeans
            out_l2 = np.zeros(n_off, dtype=np.int64)
            nsid = 0
            for eid in sorted(set(p_l1.tolist())):
                ms = [i for i in range(n_off) if int(p_l1[i]) == eid]
                k_orig = len(set(orig_l2[ms].tolist()))
                if len(ms) < 10 or k_orig <= 1:
                    for gi in ms:
                        out_l2[gi] = nsid
                    nsid += 1
                    continue
                sub_z = safe_l2_normalize(z_all[ms] - z_all[ms].mean(axis=0, keepdims=True))
                lbl = KMeans(n_clusters=k_orig, init="k-means++", n_init=5, random_state=42 + eid).fit_predict(sub_z)
                uniq = sorted(set(lbl.tolist()))
                remap = {u: nsid + k for k, u in enumerate(uniq)}
                for loc, gi in enumerate(ms):
                    out_l2[gi] = remap[int(lbl[loc])]
                nsid += len(uniq)
            return out_l2

        kl_l2_e_ps = _recluster_km_l2(kl_l1, kl_l2_e, z_prma_e)
        kl_l2_o_ps = _recluster_km_l2(off_l1_ora, kl_l2_o, z_prma_o)
        e_kl_ps = route_online_symmetric(kl_l1, kl_l2_e_ps, c_all, z_prma_e, n_off, n_on, mode="open_set")
        o_kl_ps = route_online_symmetric(off_l1_ora, kl_l2_o_ps, c_all, z_prma_o, n_off, n_on, mode="open_set", oracle_l1_events=all_ev)
        # Pure routing plug-in on original k-LLMmeans tree
        e_kl_pr = route_online_symmetric(kl_l1, kl_l2_e, c_all, z_prma_e, n_off, n_on, mode="open_set")
        o_kl_pr = route_online_symmetric(off_l1_ora, kl_l2_o, c_all, z_prma_o, n_off, n_on, mode="open_set", oracle_l1_events=all_ev)
        # Self-fitted PRMA (Scenario B: fitted purely on k-LLMmeans' own offline tree!)
        z_kl_se = fit_parent_invariant_residual_metric_alignment(c_all, kl_l1, kl_l2_e, n_off, lam=2.5)
        z_kl_so = fit_parent_invariant_residual_metric_alignment(c_all, off_l1_ora, kl_l2_o, n_off, lam=2.5)
        e_kl_sf = route_online_symmetric(kl_l1, kl_l2_e, c_all, z_kl_se, n_off, n_on, mode="open_set")
        o_kl_sf = route_online_symmetric(off_l1_ora, kl_l2_o, c_all, z_kl_so, n_off, n_on, mode="open_set", oracle_l1_events=all_ev)

        # ---- Record Part A (M0-M5 Evolution) ----
        pairs_a = {
            "bertopic": (e_bt, o_bt),
            "matryoshka_2025": (e_ma, o_ma),
            "topicgpt": (e_tg, o_tg),
            "hisevent_2024": (e_hi, o_hi),
            "kllmmeans_iclr26": (e_kl, o_kl),
            "prma_hier_ours": (e_prma, o_prma),
        }
        ds_a = {}
        print("  [Part A: M0-M5 Evolution (b180_5blocks)]", flush=True)
        for mk in m6_order:
            ev_res = compute_m0_m5_evolution(off_d, on_d, pairs_a[mk][0], pairs_a[mk][1], raw_vecs)
            ds_a[mk] = ev_res
            m0 = ev_res["M0"]
            b5 = ev_res["b180_5blocks"]
            ora_seq = "/".join(f"{b5[f'M{i}']['ORA_Hyb']*100:4.1f}" for i in range(1, 6))
            e2e_seq = "/".join(f"{b5[f'M{i}']['E2E_Hyb']*100:4.1f}" for i in range(1, 6))
            print(
                f"    {mk:17s} | M0(L1={m0['L1_Hung']*100:5.2f}%, E2E_ARI={m0['E2E_ARI_M0']:.3f}, ORA_ARI={m0['ORA_ARI_M0']:.3f}) | "
                f"M1-M5 E2E_Hyb=[{e2e_seq}] | ORA_Hyb=[{ora_seq}]",
                flush=True,
            )
        out_all["partA_m0_m5_evolution"]["datasets"][ds_name] = ds_a

        # ---- Record Part B (Plug-in PRMA for HISEvent & k-LLMmeans) ----
        ds_b = {
            "hisevent_2024": {
                "orig": eval_pair(off_d, on_d, raw_vecs, e_hi, o_hi, all_ev),
                "plus_prma_space": eval_pair(off_d, on_d, raw_vecs, e_hi_ps, o_hi_ps, all_ev),
                "plus_prma_routing_only": eval_pair(off_d, on_d, raw_vecs, e_hi_pr, o_hi_pr, all_ev),
                "plus_self_fitted_prma": eval_pair(off_d, on_d, raw_vecs, e_hi_sf, o_hi_sf, all_ev),
            },
            "kllmmeans_iclr26": {
                "orig": eval_pair(off_d, on_d, raw_vecs, e_kl, o_kl, all_ev),
                "plus_prma_space": eval_pair(off_d, on_d, raw_vecs, e_kl_ps, o_kl_ps, all_ev),
                "plus_prma_routing_only": eval_pair(off_d, on_d, raw_vecs, e_kl_pr, o_kl_pr, all_ev),
                "plus_self_fitted_prma": eval_pair(off_d, on_d, raw_vecs, e_kl_sf, o_kl_sf, all_ev),
            },
        }
        out_all["partB_plugin_hisevent_kllmmeans"]["datasets"][ds_name] = ds_b
        print("  [Part B: Cross-Backbone PRMA Plug-in]", flush=True)
        for bk in ("hisevent_2024", "kllmmeans_iclr26"):
            o0 = ds_b[bk]["orig"]
            ps = ds_b[bk]["plus_prma_space"]
            sf = ds_b[bk]["plus_self_fitted_prma"]
            print(
                f"    {bk:17s} | +PRMA(Space): E2E_Hyb {o0['E2E_Hyb']*100:5.2f}%->{ps['E2E_Hyb']*100:5.2f}% | "
                f"ORA_ARI {o0['ORA_ARI']:.3f}->{ps['ORA_ARI']:.3f} | ORA_Hyb {o0['ORA_Hyb']*100:5.2f}%->{ps['ORA_Hyb']*100:5.2f}% | "
                f"UnseenPur {o0['ORA_UnseenPur']*100:5.2f}%->{ps['ORA_UnseenPur']*100:5.2f}%",
                flush=True,
            )
            print(
                f"    {bk:17s} | +PRMA(Self ): E2E_Hyb {o0['E2E_Hyb']*100:5.2f}%->{sf['E2E_Hyb']*100:5.2f}% | "
                f"ORA_ARI {o0['ORA_ARI']:.3f}->{sf['ORA_ARI']:.3f} | ORA_Hyb {o0['ORA_Hyb']*100:5.2f}%->{sf['ORA_Hyb']*100:5.2f}% | "
                f"UnseenPur {o0['ORA_UnseenPur']*100:5.2f}%->{sf['ORA_UnseenPur']*100:5.2f}%",
                flush=True,
            )

    # Macro-averages for Part A & Part B
    for mk in m6_order:
        m0_avg = {
            k: float(np.mean([out_all["partA_m0_m5_evolution"]["datasets"][d][mk]["M0"][k] for d in dss]))
            for k in ["L1_Hung", "L1_NMI", "E2E_ARI_M0", "ORA_ARI_M0", "E2E_ARI_Overall", "ORA_ARI_Overall", "E2E_Hyb_Overall", "ORA_Hyb_Overall"]
        }
        b_avg: Dict[str, Any] = {}
        for conv in ("b180_5blocks", "equal_5blocks"):
            b_avg[conv] = {
                f"M{bi}": {
                    k: float(np.mean([out_all["partA_m0_m5_evolution"]["datasets"][d][mk][conv][f"M{bi}"][k] for d in dss]))
                    for k in ["E2E_Hyb", "ORA_Hyb", "E2E_Block_ARI", "ORA_Block_ARI"]
                }
                for bi in range(1, 6)
            }
        out_all["partA_m0_m5_evolution"]["macro_avg"][mk] = {"M0": m0_avg, **b_avg}

    for bk in ("hisevent_2024", "kllmmeans_iclr26"):
        out_all["partB_plugin_hisevent_kllmmeans"]["macro_avg"][bk] = {}
        for mode in ("orig", "plus_prma_space", "plus_prma_routing_only", "plus_self_fitted_prma"):
            keys = list(out_all["partB_plugin_hisevent_kllmmeans"]["datasets"][dss[0]][bk][mode].keys())
            out_all["partB_plugin_hisevent_kllmmeans"]["macro_avg"][bk][mode] = {
                k: float(np.mean([out_all["partB_plugin_hisevent_kllmmeans"]["datasets"][d][bk][mode][k] for d in dss]))
                for k in keys
            }

    # ==========================================================================
    # PART C (§5.7 Table 6(a) — HISEvent on CrisisNLP-Full N=9,941)
    # ==========================================================================
    print("\n==================== PART C: HISEVENT ON CRISISNLP-FULL (N=9,941) ====================", flush=True)
    tc = time.time()
    off_f, on_f = build_crisisnlp_open(max_per_event=999999, seed=42)
    n_off_f, n_on_f = len(off_f), len(on_f)
    all_f = off_f + on_f
    all_ev_f = [d["eval_only"]["level1_event"] for d in all_f]
    ev_f_names = sorted(set(all_ev_f[:n_off_f]))
    e2i_f = {e: i for i, e in enumerate(ev_f_names)}
    off_l1_ora_f = np.array([e2i_f[e] for e in all_ev_f[:n_off_f]], dtype=np.int64)

    rep_f = preencode_clustering_dataset("crisisnlp_natural_full", off_f, on_f, ai, proj_dim=512)
    raw_f = rep_f["raw_doc_vecs"]
    c_all_f = safe_l2_normalize(raw_f - raw_f[:n_off_f].mean(axis=0, keepdims=True))
    hi_l1_f, hi_l2_ef, hi_l2_of = _build_hisevent_offline_tree(
        all_f, raw_f, raw_f, rep_f["ev_anchors"], n_off_f, off_l1_ora_f
    )
    res_hi_f = eval_both_regimes(
        off_f, on_f, raw_f, hi_l1_f, hi_l2_ef, c_all_f, c_all_f, off_l1_ora_f, hi_l2_of, c_all_f, c_all_f, all_ev_f
    )
    res_hi_f["elapsed_s"] = round(time.time() - tc, 1)
    out_all["partC_crisisnlp_full_hisevent"] = res_hi_f
    r180 = res_hi_f["block_180"]
    r1 = res_hi_f["strict_1doc_causal"]
    print(
        f"  [HISEvent CrisisNLP-Full {res_hi_f['elapsed_s']}s]\n"
        f"    block_180  : L1_Pur={r180['l1_purity']*100:5.2f}% L1_Hung={r180['l1_hung']*100:5.2f}% L1_On={r180['l1_on']*100:5.2f}% | "
        f"E2E(NMI={r180['e2e_nmi']:.3f}, ARI={r180['e2e_ari']:.3f}, Hyb={r180['e2e_hyb']*100:5.2f}%) | "
        f"ORA(NMI={r180['ora_nmi']:.3f}, ARI={r180['ora_ari']:.3f}, Hyb={r180['ora_hyb']*100:5.2f}%)\n"
        f"    strict_1doc: L1_On={r1['l1_on']*100:5.2f}% | E2E(ARI={r1['e2e_ari']:.3f}, Hyb={r1['e2e_hyb']*100:5.2f}%) | "
        f"ORA(ARI={r1['ora_ari']:.3f}, Hyb={r1['ora_hyb']*100:5.2f}%)",
        flush=True,
    )

    # Also update supp_natural_unbalanced_crisisnlp.json with hisevent_2024 cleanly
    nat_path = RESULTS_DIR / "supp_natural_unbalanced_crisisnlp.json"
    if nat_path.exists():
        nat_data = json.loads(nat_path.read_text(encoding="utf-8"))
        nat_data["methods"]["hisevent_2024"] = {k: v for k, v in res_hi_f.items() if k in ("block_180", "strict_1doc_causal")}
        nat_path.write_text(json.dumps(nat_data, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print crisp macro-avg summaries
    print("\n================ MACRO-AVG PART A: M0-M5 (b180_5blocks) ================", flush=True)
    for mk in m6_order:
        a = out_all["partA_m0_m5_evolution"]["macro_avg"][mk]
        m0, b5 = a["M0"], a["b180_5blocks"]
        es = " | ".join(f"M{i}:{b5[f'M{i}']['E2E_Hyb']*100:4.1f}%/{b5[f'M{i}']['ORA_Hyb']*100:4.1f}%/{b5[f'M{i}']['ORA_Block_ARI']:.3f}" for i in range(1, 6))
        print(f"  {mk:17s} | M0({m0['L1_Hung']*100:5.2f}%/{m0['E2E_ARI_M0']:.3f}/{m0['ORA_ARI_M0']:.3f}) | {es}", flush=True)

    print("\n================ MACRO-AVG PART B: PRMA PLUG-IN ================", flush=True)
    for bk in ("hisevent_2024", "kllmmeans_iclr26"):
        b = out_all["partB_plugin_hisevent_kllmmeans"]["macro_avg"][bk]
        for mode in ("orig", "plus_prma_space", "plus_prma_routing_only", "plus_self_fitted_prma"):
            m = b[mode]
            print(
                f"  {bk:17s} {mode:22s} | E2E_Hyb={m['E2E_Hyb']*100:5.2f}% | ORA_ARI={m['ORA_ARI']:.3f} | "
                f"ORA_Hyb={m['ORA_Hyb']*100:5.2f}% | ORA_UnseenPur={m['ORA_UnseenPur']*100:5.2f}%",
                flush=True,
            )

    dst = RESULTS_DIR / "supp_paper_tables_gapfill.json"
    dst.write_text(json.dumps(out_all, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone in {time.time()-t_start:.1f}s -> saved to {dst}", flush=True)


if __name__ == "__main__":
    main()
