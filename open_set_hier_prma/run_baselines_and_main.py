"""
Complete 8-Method Main Comparison Runner for Open-Set Hierarchical Stream Clustering
across `CrisisLexT26_en_open`, `CrisisNLP_en_open`, and `HumAID_en_open`:
  - 7 Official Baselines: BERTopic, TraCo (AAAI'24), BoxTM (TACL'24), TopicGPT (NAACL'24),
    Matryoshka-Hier (ACL'25), CobwebTM (ACL-F'26), Ours 0-LLM
  - Ours: PRMA-Hier (100% Zero-Branch, tau=0.55, lam=2.5)

Usage:
  python -m open_set_hier_prma.run_baselines_and_main              # Run all 8 methods (resumes from saved JSON)
  python -m open_set_hier_prma.run_baselines_and_main --prma-only  # Fast verification of PRMA-Hier vs archived baselines
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import warnings
from typing import Any, Dict, Sequence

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
    run_fair_boxtm_2024,
    run_fair_matryoshka_hier_2025,
    run_fair_topicgpt_cross,
    run_fair_traco_2024,
    run_ours_cross_l1_l2,
    run_wrapped_baseline_symmetric,
    safe_l2_normalize,
)
from src.standalone_pheme.metrics_3level import evaluate_three_level_results
from open_set_hier_prma.datasets import load_all_open_set_benchmarks
from open_set_hier_prma.prma_hier import run_prma_hier

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_one_method(
    ds_name: str,
    m_key: str,
    off_d: Sequence[Dict[str, Any]],
    on_d: Sequence[Dict[str, Any]],
    rep: Dict[str, Any],
    c_all: np.ndarray,
    ai: AIService,
    bge_enc: SentenceTransformer,
    oracle_l1_events=None,
):
    n_off, n_on = len(off_d), len(on_d)
    all_docs = list(off_d) + list(on_d)
    raw_vecs = rep["raw_doc_vecs"]

    if m_key == "prma_hier_ours":
        return run_prma_hier(
            ds_name, off_d, on_d, raw_vecs, ai, bge_enc, tau=0.55, lam=2.5, oracle_l1_events=oracle_l1_events
        )
    if m_key == "ours_0llm":
        return run_ours_cross_l1_l2(off_d, on_d, rep, online_mode="open_set", oracle_l1_events=oracle_l1_events)
    if m_key == "bertopic":
        return run_wrapped_baseline_symmetric(
            make_fair_bertopic_fn(all_docs, raw_vecs),
            n_off,
            n_on,
            c_all,
            online_mode="open_set",
            oracle_l1_events=oracle_l1_events,
        )
    if m_key == "traco_2024":
        return run_fair_traco_2024(
            off_d, on_d, online_mode="open_set", online_emb=c_all, oracle_l1_events=oracle_l1_events
        )
    if m_key == "boxtm_2024":
        return run_fair_boxtm_2024(
            off_d, on_d, online_mode="open_set", online_emb=c_all, oracle_l1_events=oracle_l1_events
        )
    if m_key == "topicgpt":
        return run_fair_topicgpt_cross(
            off_d,
            on_d,
            ai,
            ds_name,
            raw_doc_vecs=raw_vecs,
            online_mode="open_set",
            oracle_l1_events=oracle_l1_events,
        )
    if m_key == "matryoshka_2025":
        return run_fair_matryoshka_hier_2025(
            raw_vecs, n_off, n_on, online_mode="open_set", oracle_l1_events=oracle_l1_events
        )
    if m_key == "cobwebtm_2026":
        cob_fn, cob_vecs = make_fair_cobwebtm_2026_fn(raw_vecs, n_off)
        c_cob = safe_l2_normalize(cob_vecs - cob_vecs[:n_off].mean(axis=0, keepdims=True))
        return run_wrapped_baseline_symmetric(
            cob_fn, n_off, n_on, c_cob, online_mode="open_set", oracle_l1_events=oracle_l1_events
        )
    raise ValueError(f"Unknown method: {m_key}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prma-only", action="store_true", help="Re-verify PRMA-Hier against archived 7 baselines.")
    parser.add_argument("--force", action="store_true", help="Recompute even if cached in results JSON.")
    args = parser.parse_args()

    ai = AIService(SimulationConfig())
    bge_enc = SentenceTransformer("BAAI/bge-base-en-v1.5")

    out_path = RESULTS_DIR / "main_comparison_3bench.json"
    all_out: Dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    baselines = [
        "bertopic",
        "traco_2024",
        "boxtm_2024",
        "topicgpt",
        "matryoshka_2025",
        "cobwebtm_2026",
        "ours_0llm",
    ]
    run_keys = ["prma_hier_ours"] if args.prma_only else baselines + ["prma_hier_ours"]

    tot_wins, tot_cols = 0, 0
    for ds_name, off_d, on_d in load_all_open_set_benchmarks(seed=42):
        n_off, n_on = len(off_d), len(on_d)
        all_docs = off_d + on_d
        all_ev = [d["eval_only"]["level1_event"] for d in all_docs]
        rep = preencode_clustering_dataset(ds_name, off_d, on_d, ai, proj_dim=512)
        raw_vecs = rep["raw_doc_vecs"]
        c_all = safe_l2_normalize(raw_vecs - raw_vecs[:n_off].mean(axis=0, keepdims=True))

        ds_res = all_out.setdefault(
            ds_name,
            {
                "meta": {
                    "n_off": n_off,
                    "n_on": n_on,
                    "k1_off": len(set(all_ev[:n_off])),
                    "k1_all": len(set(all_ev)),
                    "k2_off": len(set(d["eval_only"]["level2_thread_id"] for d in off_d)),
                    "k2_all": len(set(d["eval_only"]["level2_thread_id"] for d in all_docs)),
                },
                "methods": {},
            },
        )

        print(f"\n==================== {ds_name.upper()} ====================", flush=True)
        for m_key in run_keys:
            if (not args.force) and (m_key != "prma_hier_ours") and (m_key in ds_res["methods"]):
                continue
            t0 = time.time()
            o1, o2, on1, on2 = run_one_method(ds_name, m_key, off_d, on_d, rep, c_all, ai, bge_enc)
            oo1, oo2, oon1, oon2 = run_one_method(
                ds_name, m_key, off_d, on_d, rep, c_all, ai, bge_enc, oracle_l1_events=all_ev
            )
            me = evaluate_three_level_results(off_d, on_d, o1, o2, [None] * n_off, on1, on2, [None] * n_on, raw_vecs)
            mo = evaluate_three_level_results(
                off_d, on_d, oo1, oo2, [None] * n_off, oon1, oon2, [None] * n_on, raw_vecs
            )["level2_subtopics"]
            dt = time.time() - t0
            row = {
                "elapsed_s": round(dt, 1),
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
            ds_res["methods"][m_key] = row
            out_path.write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f"  [{m_key:15s} {dt:5.1f}s] L1(K={row['l1_k']:2d} {row['l1_nmi']:.3f}/{row['l1_ari']:.3f}/"
                f"{row['l1_purity']*100:5.2f}%/{row['l1_hung']*100:5.2f}%/{row['l1_on']*100:5.2f}%) | "
                f"E2E(K={row['e2e_k']:3d} {row['e2e_nmi']:.3f}/{row['e2e_ari']:.3f}/{row['e2e_purity']*100:5.2f}%/{row['e2e_hyb']*100:5.2f}%) | "
                f"ORA(K={row['ora_k']:3d} {row['ora_nmi']:.3f}/{row['ora_ari']:.3f}/{row['ora_purity']*100:5.2f}%/{row['ora_hyb']*100:5.2f}%)",
                flush=True,
            )

        if all(k in ds_res["methods"] for k in baselines + ["prma_hier_ours"]):
            ours = ds_res["methods"]["prma_hier_ours"]
            b7 = [ds_res["methods"][k] for k in baselines]
            cols = [
                "l1_nmi", "l1_ari", "l1_purity", "l1_hung", "l1_on",
                "e2e_nmi", "e2e_ari", "e2e_purity", "e2e_hyb",
                "ora_nmi", "ora_ari", "ora_purity", "ora_hyb",
            ]
            w = sum(ours[c] > max(x[c] for x in b7) for c in cols)
            tot_wins += w
            tot_cols += len(cols)
            print(f"  => [{ds_name}] PRMA-Hier strictly beats all 7 baselines on {w}/{len(cols)} metrics!", flush=True)

    if tot_cols > 0:
        print(f"\n================ PRMA-HIER 3-BENCH SCORECARD: {tot_wins} / {tot_cols} #1 ================", flush=True)


if __name__ == "__main__":
    main()
