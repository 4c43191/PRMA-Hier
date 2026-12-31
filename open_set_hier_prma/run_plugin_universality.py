"""
Cross-Baseline Plug-and-Play Universality Experiment for PRMA
across 6 Diverse Baselines x 3 Benchmarks (18 Settings):
  1. `BERTopic`        (Density UMAP+HDBSCAN)
  2. `TraCo`           (AAAI'24 Neural Optimal-Transport Topic Model)
  3. `TopicGPT`        (NAACL'24 LLM Hierarchical Topic Model)
  4. `Matryoshka-Hier` (ACL'25 Nested Representation Clustering)
  5. `CobwebTM`        (ACL-F'26 Incremental Concept Tree)
  6. `Ours 0-LLM`      (Pure Geometric Backbone)

Tests:
  - Self-Fitted PRMA on each baseline's own discovered offline tree (0 extra LLM calls)
  - Distilled Offline PRMA Aspect Space as a universal Level-2 representation plug-in (0 online LLM calls)

Usage:
  python -m open_set_hier_prma.run_plugin_universality
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
import time
import warnings
from typing import Any, Callable, Dict, List, Sequence, Tuple

warnings.filterwarnings("ignore")
import numpy as np
from sentence_transformers import SentenceTransformer

BISHE_ROOT = Path(__file__).resolve().parent.parent
if str(BISHE_ROOT) not in sys.path:
    sys.path.insert(0, str(BISHE_ROOT))

from src.config import SimulationConfig
from src.services.ai_service import AIService
from src.cross_benchmarks.build_cross_datasets import preencode_clustering_dataset
from src.cross_benchmarks.cross_clustering_methods import (
    make_fair_bertopic_fn,
    make_fair_cobwebtm_2026_fn,
    route_online_symmetric,
    run_fair_matryoshka_hier_2025,
    run_fair_topicgpt_cross,
    run_fair_traco_2024,
    run_ours_cross_l1_l2,
    run_wrapped_baseline_symmetric,
    safe_l2_normalize,
)
from src.standalone_pheme.metrics_3level import evaluate_three_level_results
from open_set_hier_prma.datasets import load_all_open_set_benchmarks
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

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def eval_pair(
    off_d: Sequence[Dict[str, Any]],
    on_d: Sequence[Dict[str, Any]],
    raw_vecs: np.ndarray,
    e2e_tuple: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ora_tuple: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    all_ev: List[str],
) -> Dict[str, float]:
    n_off, n_on = len(off_d), len(on_d)
    o1, o2, on1, on2 = e2e_tuple
    oo1, oo2, oon1, oon2 = ora_tuple
    me = evaluate_three_level_results(off_d, on_d, o1, o2, [None] * n_off, on1, on2, [None] * n_on, raw_vecs)
    mo = evaluate_three_level_results(
        off_d, on_d, oo1, oo2, [None] * n_off, oon1, oon2, [None] * n_on, raw_vecs
    )["level2_subtopics"]

    off_ev_set = set(all_ev[:n_off])
    unseen_on_idx = [j for j in range(n_on) if all_ev[n_off + j] not in off_ev_set]

    def _unseen_pur(pred_on2: np.ndarray) -> float:
        if not unseen_on_idx:
            return 0.0
        gt = [on_d[j]["eval_only"]["level2_thread_id"] for j in unseen_on_idx]
        pr = [int(pred_on2[j]) for j in unseen_on_idx]
        tot_ok = sum(Counter([gt[k] for k, c in enumerate(pr) if c == cid]).most_common(1)[0][1] for cid in set(pr))
        return float(tot_ok) / len(unseen_on_idx)

    return {
        "L1_NMI": float(me["level1_offline"]["nmi"]),
        "L1_Hung": float(me["level1_offline"]["hungarian_acc"]),
        "L1_On": float(me["level1_online"]["online_event_routing_acc"]),
        "E2E_NMI": float(me["level2_subtopics"]["overall_subtopic_nmi"]),
        "E2E_ARI": float(me["level2_subtopics"]["overall_subtopic_ari"]),
        "E2E_Pur": float(me["level2_subtopics"]["overall_subtopic_purity"]),
        "E2E_Hyb": float(me["level2_subtopics"]["online_hybrid_subtopic_routing_acc"]),
        "E2E_UnseenPur": _unseen_pur(on2),
        "ORA_NMI": float(mo["overall_subtopic_nmi"]),
        "ORA_ARI": float(mo["overall_subtopic_ari"]),
        "ORA_Pur": float(mo["overall_subtopic_purity"]),
        "ORA_Hyb": float(mo["online_hybrid_subtopic_routing_acc"]),
        "ORA_UnseenPur": _unseen_pur(oon2),
    }


def run_custom_l1_with_baseline_l2(
    custom_off_l1: np.ndarray,
    cluster_fn: Callable[[List[int], int], np.ndarray],
    l1_vecs: np.ndarray,
    l2_vecs: np.ndarray,
    n_off: int,
    n_on: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    off_l2 = np.zeros(n_off, dtype=np.int64)
    nsid = 0
    for eid in sorted(set(custom_off_l1.tolist())):
        m_off = [i for i in range(n_off) if int(custom_off_l1[i]) == eid]
        if len(m_off) <= 2:
            for gi in m_off:
                off_l2[gi] = nsid
            nsid += 1
        else:
            sub_lbl = cluster_fn(m_off, 2)
            for s in sorted(set(sub_lbl.tolist())):
                for loc, gi in enumerate(m_off):
                    if int(sub_lbl[loc]) == s:
                        off_l2[gi] = nsid
                nsid += 1
    return route_online_symmetric(
        off_l1=custom_off_l1, off_l2=off_l2, l1_vecs=l1_vecs, l2_vecs=l2_vecs, n_off=n_off, n_on=n_on, mode="open_set"
    )


def main() -> None:
    ai = AIService(SimulationConfig())
    bge_enc = SentenceTransformer("BAAI/bge-base-en-v1.5")

    out_path = RESULTS_DIR / "plugin_universal_space_6baselines.json"
    out_all: Dict[str, Any] = {}

    for ds_name, off_d, on_d in load_all_open_set_benchmarks(seed=42):
        print(f"\n==================== UNIVERSAL PRMA PLUGIN: {ds_name.upper()} ====================", flush=True)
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

        atoms, atom_lines = build_2dse_micro_atoms(c_off, off_texts, max_atoms=36)
        persp = infer_unsupervised_perspective(ds_name, atom_lines, ai)
        l1_pairs, _ = induce_persp_l1_schema(ds_name, atoms, atom_lines, persp, ai)
        off_l1_raw, _ = assign_l1_abstaining_knn(
            ds_name, off_d, c_off, raw_vecs, l1_pairs, persp["level1_axis"], ai, bge_enc, bsz=24
        )
        off_l1_pre = offline_knn_supermajority_denoise(off_l1_raw, c_off, k_nn=15, rho=0.85)
        off_l1_cons = spherical_centroid_cosine_consolidate(off_l1_pre, c_off, tau=0.55)
        off_l1_m2 = offline_knn_supermajority_denoise(off_l1_cons, c_off, k_nn=15, rho=0.85)

        off_l2_m2_e, _ = run_semantic_aspect_l2(
            ds_name, "e2e", off_l1_m2, off_d, c_off, raw_vecs, persp["level2_axis"], ai, bge_enc
        )
        z_prma_e = fit_parent_invariant_residual_metric_alignment(c_all, off_l1_m2, off_l2_m2_e, n_off, lam=2.5)
        off_l2_m2_o, _ = run_semantic_aspect_l2(
            ds_name, "ora", off_l1_ora, off_d, c_off, raw_vecs, persp["level2_axis"], ai, bge_enc
        )
        z_prma_o = fit_parent_invariant_residual_metric_alignment(c_all, off_l1_ora, off_l2_m2_o, n_off, lam=2.5)

        bt_fn_raw = make_fair_bertopic_fn(all_docs, raw_vecs)
        bt_fn_prma_e = make_fair_bertopic_fn(all_docs, z_prma_e)
        bt_fn_prma_o = make_fair_bertopic_fn(all_docs, z_prma_o)
        cob_fn_raw, cob_v_raw = make_fair_cobwebtm_2026_fn(raw_vecs, n_off)
        c_cob_raw = safe_l2_normalize(cob_v_raw - cob_v_raw[:n_off].mean(axis=0, keepdims=True))
        cob_fn_prma_e, _ = make_fair_cobwebtm_2026_fn(z_prma_e, n_off)
        cob_fn_prma_o, _ = make_fair_cobwebtm_2026_fn(z_prma_o, n_off)

        ds_res = {}
        for bkey in ["bertopic", "traco_2024", "topicgpt", "matryoshka_2025", "cobwebtm_2026", "ours_0llm"]:
            t0 = time.time()
            if bkey == "bertopic":
                e0 = run_wrapped_baseline_symmetric(bt_fn_raw, n_off, n_on, c_all, online_mode="open_set")
                o0 = run_wrapped_baseline_symmetric(bt_fn_raw, n_off, n_on, c_all, online_mode="open_set", oracle_l1_events=all_ev)
                ep = run_custom_l1_with_baseline_l2(e0[0], bt_fn_prma_e, c_all, z_prma_e, n_off, n_on)
                op_t = run_wrapped_baseline_symmetric(bt_fn_prma_o, n_off, n_on, z_prma_o, online_mode="open_set", oracle_l1_events=all_ev)
                op = route_online_symmetric(op_t[0], op_t[1], c_all, z_prma_o, n_off, n_on, mode="open_set", oracle_l1_events=all_ev)
            elif bkey == "traco_2024":
                e0 = run_fair_traco_2024(off_d, on_d, online_mode="open_set", online_emb=c_all)
                o0 = run_fair_traco_2024(off_d, on_d, online_mode="open_set", online_emb=c_all, oracle_l1_events=all_ev)
                ep = route_online_symmetric(e0[0], e0[1], c_all, z_prma_e, n_off, n_on, mode="open_set")
                op = route_online_symmetric(o0[0], o0[1], c_all, z_prma_o, n_off, n_on, mode="open_set", oracle_l1_events=all_ev)
            elif bkey == "topicgpt":
                e0 = run_fair_topicgpt_cross(off_d, on_d, ai, ds_name, raw_doc_vecs=raw_vecs, online_mode="open_set")
                o0 = run_fair_topicgpt_cross(off_d, on_d, ai, ds_name, raw_doc_vecs=raw_vecs, online_mode="open_set", oracle_l1_events=all_ev)
                ve_tg = fit_parent_invariant_residual_metric_alignment(c_all, e0[0], e0[1], n_off, lam=2.5)
                vo_tg = fit_parent_invariant_residual_metric_alignment(c_all, o0[0], o0[1], n_off, lam=2.5)
                ep = route_online_symmetric(e0[0], e0[1], c_all, ve_tg, n_off, n_on, mode="open_set")
                op = route_online_symmetric(o0[0], o0[1], c_all, vo_tg, n_off, n_on, mode="open_set", oracle_l1_events=all_ev)
            elif bkey == "matryoshka_2025":
                e0 = run_fair_matryoshka_hier_2025(raw_vecs, n_off, n_on, online_mode="open_set")
                o0 = run_fair_matryoshka_hier_2025(raw_vecs, n_off, n_on, online_mode="open_set", oracle_l1_events=all_ev)
                ep_m = run_fair_matryoshka_hier_2025(z_prma_e, n_off, n_on, online_mode="open_set")
                ep = route_online_symmetric(e0[0], ep_m[1], c_all, z_prma_e, n_off, n_on, mode="open_set")
                op_m = run_fair_matryoshka_hier_2025(z_prma_o, n_off, n_on, online_mode="open_set", oracle_l1_events=all_ev)
                op = route_online_symmetric(op_m[0], op_m[1], c_all, z_prma_o, n_off, n_on, mode="open_set", oracle_l1_events=all_ev)
            elif bkey == "cobwebtm_2026":
                e0 = run_wrapped_baseline_symmetric(cob_fn_raw, n_off, n_on, c_cob_raw, online_mode="open_set")
                o0 = run_wrapped_baseline_symmetric(cob_fn_raw, n_off, n_on, c_cob_raw, online_mode="open_set", oracle_l1_events=all_ev)
                ep = run_custom_l1_with_baseline_l2(e0[0], cob_fn_prma_e, c_cob_raw, z_prma_e, n_off, n_on)
                op_t = run_wrapped_baseline_symmetric(cob_fn_prma_o, n_off, n_on, z_prma_o, online_mode="open_set", oracle_l1_events=all_ev)
                op = route_online_symmetric(op_t[0], op_t[1], c_cob_raw, z_prma_o, n_off, n_on, mode="open_set", oracle_l1_events=all_ev)
            else:
                e0 = run_ours_cross_l1_l2(off_d, on_d, rep, online_mode="open_set")
                o0 = run_ours_cross_l1_l2(off_d, on_d, rep, online_mode="open_set", oracle_l1_events=all_ev)
                rep_e = dict(rep, raw_doc_vecs=z_prma_e, doc_vecs=z_prma_e[:, : min(512, z_prma_e.shape[1])])
                rep_o = dict(rep, raw_doc_vecs=z_prma_o, doc_vecs=z_prma_o[:, : min(512, z_prma_o.shape[1])])
                ep_t = run_ours_cross_l1_l2(off_d, on_d, rep_e, online_mode="open_set")
                ep = route_online_symmetric(e0[0], ep_t[1], c_all, z_prma_e, n_off, n_on, mode="open_set")
                op = run_ours_cross_l1_l2(off_d, on_d, rep_o, online_mode="open_set", oracle_l1_events=all_ev)

            m0 = eval_pair(off_d, on_d, raw_vecs, e0, o0, all_ev)
            mp = eval_pair(off_d, on_d, raw_vecs, ep, op, all_ev)
            ds_res[bkey] = {"orig": m0, "plus_prma_space": mp}
            print(
                f"  [{bkey:15s} {time.time()-t0:4.1f}s] "
                f"ORA_ARI: {m0['ORA_ARI']:.3f}->{mp['ORA_ARI']:.3f} ({mp['ORA_ARI']-m0['ORA_ARI']:+.3f}) | "
                f"ORA_Hyb: {m0['ORA_Hyb']*100:5.2f}%->{mp['ORA_Hyb']*100:5.2f}% ({(mp['ORA_Hyb']-m0['ORA_Hyb'])*100:+5.2f}%)",
                flush=True,
            )
        out_all[ds_name] = ds_res
        out_path.write_text(json.dumps(out_all, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
