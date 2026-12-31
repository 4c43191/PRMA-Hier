"""
Supplement Experiment 2 (Response to Review Point #3):
Natural Unbalanced Unsubsampled Stream Stress Test on `CrisisNLP_natural_full`
(ZERO per-event subsampling / ZERO `max_per_event` cap, N=9,941 raw tweets: 6,959 offline / 2,982 online,
preserving the full 4.1x natural event-size imbalance from 543 to 2,232 tweets, strictly sorted by
Twitter Snowflake tweet_id).

Evaluates `BERTopic`, `Matryoshka-Hier (ACL'25)`, `CobwebTM (ACL-F'26)`, `Ours 0-LLM`,
`PRMA-Hier (w/o PRMA)`, and `PRMA-Hier (Ours)` under BOTH:
  - Shared micro-block open-set router (`block_size=180`)
  - Strict single-document causal router (`block_size=1`, zero future lookahead)

Usage:
  python -m open_set_hier_prma.run_supp_natural_unbalanced_stream
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
import time
import warnings
from typing import Any, Dict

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
    run_ours_cross_l1_l2,
    run_wrapped_baseline_symmetric,
    safe_l2_normalize,
)
from src.standalone_pheme.metrics_3level import evaluate_three_level_results
from open_set_hier_prma.datasets import build_crisisnlp_open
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
from open_set_hier_prma.run_supp_streaming_granularity import route_online_strict_1doc_causal

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def eval_both_regimes(
    off_d, on_d, raw_vecs, ol1, ol2, v1e, v2e, ool1, ool2, v1o, v2o, all_ev
) -> Dict[str, Dict[str, float]]:
    n_off, n_on = len(off_d), len(on_d)
    out = {}
    for rname in ("block_180", "strict_1doc_causal"):
        if rname == "block_180":
            o1, o2, on1, on2 = route_online_symmetric(ol1, ol2, v1e, v2e, n_off, n_on, mode="open_set", block_size=180)
            oo1, oo2, oon1, oon2 = route_online_symmetric(ool1, ool2, v1o, v2o, n_off, n_on, mode="open_set", oracle_l1_events=all_ev, block_size=180)
        else:
            o1, o2, on1, on2 = route_online_strict_1doc_causal(ol1, ol2, v1e, v2e, n_off, n_on)
            oo1, oo2, oon1, oon2 = route_online_strict_1doc_causal(ool1, ool2, v1o, v2o, n_off, n_on, oracle_l1_events=all_ev)
        me = evaluate_three_level_results(off_d, on_d, o1, o2, [None]*n_off, on1, on2, [None]*n_on, raw_vecs)
        mo = evaluate_three_level_results(off_d, on_d, oo1, oo2, [None]*n_off, oon1, oon2, [None]*n_on, raw_vecs)["level2_subtopics"]
        out[rname] = {
            "l1_k": int(me["level1_offline"]["n_discovered_events"]),
            "l1_nmi": float(me["level1_offline"]["nmi"]),
            "l1_ari": float(me["level1_offline"]["ari"]),
            "l1_purity": float(me["level1_offline"]["event_purity"]),
            "l1_hung": float(me["level1_offline"]["hungarian_acc"]),
            "l1_on": float(me["level1_online"]["online_event_routing_acc"]),
            "e2e_k": int(me["level2_subtopics"]["n_total_discovered_subtopics"]),
            "e2e_nmi": float(me["level2_subtopics"]["overall_subtopic_nmi"]),
            "e2e_ari": float(me["level2_subtopics"]["overall_subtopic_ari"]),
            "e2e_purity": float(me["level2_subtopics"]["overall_subtopic_purity"]),
            "e2e_hyb": float(me["level2_subtopics"]["online_hybrid_subtopic_routing_acc"]),
            "ora_k": int(mo["n_total_discovered_subtopics"]),
            "ora_nmi": float(mo["overall_subtopic_nmi"]),
            "ora_ari": float(mo["overall_subtopic_ari"]),
            "ora_purity": float(mo["overall_subtopic_purity"]),
            "ora_hyb": float(mo["online_hybrid_subtopic_routing_acc"]),
        }
    return out


def main() -> None:
    ai = AIService(SimulationConfig())
    bge_enc = SentenceTransformer("BAAI/bge-base-en-v1.5")

    ds_name = "crisisnlp_natural_full"
    off_d, on_d = build_crisisnlp_open(max_per_event=999999, seed=42)
    n_off, n_on = len(off_d), len(on_d)
    all_docs = off_d + on_d
    all_ev = [d["eval_only"]["level1_event"] for d in all_docs]
    ev_names = sorted(set(all_ev[:n_off]))
    e2i = {e: i for i, e in enumerate(ev_names)}
    off_l1_ora = np.array([e2i[e] for e in all_ev[:n_off]], dtype=np.int64)

    cnt_all = Counter(all_ev)
    print(
        f"\n==================== NATURAL UNBALANCED STREAM: {ds_name.upper()} ====================\n"
        f"  N={len(all_docs)} (off={n_off}, on={n_on}) | Imbalance ratio={max(cnt_all.values())/min(cnt_all.values()):.2f}x "
        f"(min={min(cnt_all.values())}, max={max(cnt_all.values())})\n"
        f"  Offline events ({len(set(all_ev[:n_off]))}), Online events ({len(set(all_ev[n_off:]))}), Unseen online={sorted(set(all_ev[n_off:])-set(all_ev[:n_off]))}",
        flush=True,
    )

    rep = preencode_clustering_dataset(ds_name, off_d, on_d, ai, proj_dim=512)
    raw_vecs = rep["raw_doc_vecs"]
    c_all = safe_l2_normalize(raw_vecs - raw_vecs[:n_off].mean(axis=0, keepdims=True))
    c_off = c_all[:n_off]
    off_texts = [str(d.get("clean_text") or "") for d in off_d]

    out_path = RESULTS_DIR / "supp_natural_unbalanced_crisisnlp.json"
    res: Dict[str, Any] = {
        "meta": {
            "n_total": len(all_docs), "n_off": n_off, "n_on": n_on,
            "imbalance_ratio": round(max(cnt_all.values()) / min(cnt_all.values()), 2),
            "event_counts": dict(cnt_all),
            "k1_off": len(set(all_ev[:n_off])), "k1_all": len(set(all_ev)),
            "k2_off": len(set(d["eval_only"]["level2_thread_id"] for d in off_d)),
            "k2_all": len(set(d["eval_only"]["level2_thread_id"] for d in all_docs)),
        },
        "methods": {},
    }

    # 1. BERTopic
    t0 = time.time()
    bt_fn = make_fair_bertopic_fn(all_docs, raw_vecs)
    e_bt = run_wrapped_baseline_symmetric(bt_fn, n_off, n_on, c_all, online_mode="open_set")
    o_bt = run_wrapped_baseline_symmetric(bt_fn, n_off, n_on, c_all, online_mode="open_set", oracle_l1_events=all_ev)
    res["methods"]["bertopic"] = eval_both_regimes(off_d, on_d, raw_vecs, e_bt[0], e_bt[1], c_all, c_all, o_bt[0], o_bt[1], c_all, c_all, all_ev)
    print(f"  [bertopic         {time.time()-t0:5.1f}s] b180 L1={res['methods']['bertopic']['block_180']['l1_hung']*100:5.2f}% E2E_ARI={res['methods']['bertopic']['block_180']['e2e_ari']:.3f} ORA_Hyb={res['methods']['bertopic']['block_180']['ora_hyb']*100:5.2f}% | 1doc ORA_Hyb={res['methods']['bertopic']['strict_1doc_causal']['ora_hyb']*100:5.2f}%", flush=True)

    # 2. Matryoshka-Hier
    t0 = time.time()
    e_ma = run_fair_matryoshka_hier_2025(raw_vecs, n_off, n_on, online_mode="open_set")
    o_ma = run_fair_matryoshka_hier_2025(raw_vecs, n_off, n_on, online_mode="open_set", oracle_l1_events=all_ev)
    res["methods"]["matryoshka_2025"] = eval_both_regimes(off_d, on_d, raw_vecs, e_ma[0], e_ma[1], c_all, c_all, o_ma[0], o_ma[1], c_all, c_all, all_ev)
    print(f"  [matryoshka_2025  {time.time()-t0:5.1f}s] b180 L1={res['methods']['matryoshka_2025']['block_180']['l1_hung']*100:5.2f}% E2E_ARI={res['methods']['matryoshka_2025']['block_180']['e2e_ari']:.3f} ORA_Hyb={res['methods']['matryoshka_2025']['block_180']['ora_hyb']*100:5.2f}% | 1doc ORA_Hyb={res['methods']['matryoshka_2025']['strict_1doc_causal']['ora_hyb']*100:5.2f}%", flush=True)

    # 3. CobwebTM
    t0 = time.time()
    cob_fn, cob_vecs = make_fair_cobwebtm_2026_fn(raw_vecs, n_off)
    c_cob = safe_l2_normalize(cob_vecs - cob_vecs[:n_off].mean(axis=0, keepdims=True))
    e_cb = run_wrapped_baseline_symmetric(cob_fn, n_off, n_on, c_cob, online_mode="open_set")
    o_cb = run_wrapped_baseline_symmetric(cob_fn, n_off, n_on, c_cob, online_mode="open_set", oracle_l1_events=all_ev)
    res["methods"]["cobwebtm_2026"] = eval_both_regimes(off_d, on_d, raw_vecs, e_cb[0], e_cb[1], c_cob, c_cob, o_cb[0], o_cb[1], c_cob, c_cob, all_ev)
    print(f"  [cobwebtm_2026    {time.time()-t0:5.1f}s] b180 L1={res['methods']['cobwebtm_2026']['block_180']['l1_hung']*100:5.2f}% E2E_ARI={res['methods']['cobwebtm_2026']['block_180']['e2e_ari']:.3f} ORA_Hyb={res['methods']['cobwebtm_2026']['block_180']['ora_hyb']*100:5.2f}% | 1doc ORA_Hyb={res['methods']['cobwebtm_2026']['strict_1doc_causal']['ora_hyb']*100:5.2f}%", flush=True)

    # 4. Ours 0-LLM
    t0 = time.time()
    e_0l = run_ours_cross_l1_l2(off_d, on_d, rep, online_mode="open_set")
    o_0l = run_ours_cross_l1_l2(off_d, on_d, rep, online_mode="open_set", oracle_l1_events=all_ev)
    res["methods"]["ours_0llm"] = eval_both_regimes(off_d, on_d, raw_vecs, e_0l[0], e_0l[1], c_all, c_all, o_0l[0], o_0l[1], c_all, c_all, all_ev)
    print(f"  [ours_0llm        {time.time()-t0:5.1f}s] b180 L1={res['methods']['ours_0llm']['block_180']['l1_hung']*100:5.2f}% E2E_ARI={res['methods']['ours_0llm']['block_180']['e2e_ari']:.3f} ORA_Hyb={res['methods']['ours_0llm']['block_180']['ora_hyb']*100:5.2f}% | 1doc ORA_Hyb={res['methods']['ours_0llm']['strict_1doc_causal']['ora_hyb']*100:5.2f}%", flush=True)
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    # 5 & 6. PRMA-Hier (w/o PRMA & Full PRMA-Hier, exact same tau=0.55, lam=2.5, zero tuning!)
    t0 = time.time()
    atoms, atom_lines = build_2dse_micro_atoms(c_off, off_texts, max_atoms=36)
    persp = infer_unsupervised_perspective(ds_name, atom_lines, ai)
    l1_pairs, _ = induce_persp_l1_schema(ds_name, atoms, atom_lines, persp, ai)
    off_l1_raw, _ = assign_l1_abstaining_knn(ds_name, off_d, c_off, raw_vecs, l1_pairs, persp["level1_axis"], ai, bge_enc, bsz=24)
    off_l1_pre = offline_knn_supermajority_denoise(off_l1_raw, c_off, k_nn=15, rho=0.85)
    off_l1_cons = spherical_centroid_cosine_consolidate(off_l1_pre, c_off, tau=0.55)
    off_l1_m2 = offline_knn_supermajority_denoise(off_l1_cons, c_off, k_nn=15, rho=0.85)

    off_l2_e, _ = run_semantic_aspect_l2(ds_name, "e2e", off_l1_m2, off_d, c_off, raw_vecs, persp["level2_axis"], ai, bge_enc)
    off_l2_o, _ = run_semantic_aspect_l2(ds_name, "ora", off_l1_ora, off_d, c_off, raw_vecs, persp["level2_axis"], ai, bge_enc)
    z_prma_e = fit_parent_invariant_residual_metric_alignment(c_all, off_l1_m2, off_l2_e, n_off, lam=2.5)
    z_prma_o = fit_parent_invariant_residual_metric_alignment(c_all, off_l1_ora, off_l2_o, n_off, lam=2.5)

    res["methods"]["prma_wo_prma"] = eval_both_regimes(off_d, on_d, raw_vecs, off_l1_m2, off_l2_e, c_all, c_all, off_l1_ora, off_l2_o, c_all, c_all, all_ev)
    res["methods"]["prma_hier_ours"] = eval_both_regimes(off_d, on_d, raw_vecs, off_l1_m2, off_l2_e, c_all, z_prma_e, off_l1_ora, off_l2_o, c_all, z_prma_o, all_ev)
    dt = time.time() - t0
    for mk in ("prma_wo_prma", "prma_hier_ours"):
        r180 = res["methods"][mk]["block_180"]
        r1 = res["methods"][mk]["strict_1doc_causal"]
        print(f"  [{mk:16s} {dt:5.1f}s] b180 L1={r180['l1_hung']*100:5.2f}% E2E_ARI={r180['e2e_ari']:.3f} E2E_Hyb={r180['e2e_hyb']*100:5.2f}% ORA_ARI={r180['ora_ari']:.3f} ORA_Hyb={r180['ora_hyb']*100:5.2f}% | 1doc E2E_Hyb={r1['e2e_hyb']*100:5.2f}% ORA_Hyb={r1['ora_hyb']*100:5.2f}%", flush=True)
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved natural unbalanced stream results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
