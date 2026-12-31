"""
Supplement Experiment (P1-4b): Natural Unbalanced Unsubsampled Stream Stress Test
on BOTH remaining full corpora (`CrisisLex-Full`, N=10,680, 1.29x; `HumAID-Full`, N=13,278, 5.66x),
completing the full 3-benchmark unsubsampled stress test alongside `CrisisNLP-Full` (N=9,941, 4.11x)!

Exact same protocol as `run_supp_natural_unbalanced_stream.py` (ZERO per-event subsampling,
strictly sorted by Twitter Snowflake tweet_id, 70% offline / 30% online, `block_size=180` AND
`strict_1doc_causal`):
  - `BERTopic`
  - `Matryoshka-Hier` (ACL'25)
  - `HISEvent` (AAAI'24, recursive 2-level)
  - `PRMA-Hier (w/o PRMA)`
  - `PRMA-Hier (Ours, tau=0.55, lam=2.5, zero tuning)`

Usage:
  python -m open_set_hier_prma.run_supp_full_unbalanced_2bench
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
    route_online_symmetric,
    run_fair_matryoshka_hier_2025,
    run_wrapped_baseline_symmetric,
    safe_l2_normalize,
)
from src.standalone_pheme.metrics_3level import evaluate_three_level_results
from open_set_hier_prma.datasets import build_crisislext26_open, build_humaid_open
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
from open_set_hier_prma.run_supp_natural_unbalanced_stream import eval_both_regimes
from open_set_hier_prma.run_supp_sed_l1_baselines import _hisevent_cluster_subset

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_hisevent_2level_labels(off_d, raw_vecs_off, anchors_off, off_l1_ora):
    n_off = len(off_d)
    off_l1 = _hisevent_cluster_subset(off_d, raw_vecs_off, anchors_off, level=1, n_sub=100)

    def _recurse(p_l1):
        off_l2 = np.zeros(n_off, dtype=np.int64)
        ns = 0
        for eid in sorted(set(p_l1.tolist())):
            ms = [i for i in range(n_off) if int(p_l1[i]) == eid]
            if len(ms) < 8:
                for gi in ms:
                    off_l2[gi] = ns
                ns += 1
                continue
            sub_lbl = _hisevent_cluster_subset(
                [off_d[i] for i in ms], raw_vecs_off[ms], [anchors_off[i] for i in ms], level=2, n_sub=100
            )
            uniq = sorted(set(sub_lbl.tolist()))
            remap = {u: ns + k for k, u in enumerate(uniq)}
            for loc, gi in enumerate(ms):
                off_l2[gi] = remap[int(sub_lbl[loc])]
            ns += len(uniq)
        return off_l2

    return off_l1, _recurse(off_l1), _recurse(off_l1_ora)


def main() -> None:
    ai = AIService(SimulationConfig())
    bge_enc = SentenceTransformer("BAAI/bge-base-en-v1.5")

    out_path = RESULTS_DIR / "supp_full_unbalanced_2bench.json"
    all_out: Dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    targets = [
        ("crisislex_natural_full", build_crisislext26_open),
        ("humaid_natural_full", build_humaid_open),
    ]

    for ds_name, loader_fn in targets:
        off_d, on_d = loader_fn(max_per_event=999999, seed=42)
        n_off, n_on = len(off_d), len(on_d)
        all_docs = off_d + on_d
        all_ev = [d["eval_only"]["level1_event"] for d in all_docs]
        ev_names = sorted(set(all_ev[:n_off]))
        e2i = {e: i for i, e in enumerate(ev_names)}
        off_l1_ora = np.array([e2i[e] for e in all_ev[:n_off]], dtype=np.int64)
        cnt_all = Counter(all_ev)

        print(
            f"\n==================== FULL UNBALANCED STREAM: {ds_name.upper()} ====================\n"
            f"  N={len(all_docs)} (off={n_off}, on={n_on}) | Imbalance={max(cnt_all.values())/min(cnt_all.values()):.2f}x "
            f"(min={min(cnt_all.values())}, max={max(cnt_all.values())}) | Unseen={sorted(set(all_ev[n_off:])-set(all_ev[:n_off]))}",
            flush=True,
        )

        rep = preencode_clustering_dataset(ds_name, off_d, on_d, ai, proj_dim=512)
        raw_vecs = rep["raw_doc_vecs"]
        c_all = safe_l2_normalize(raw_vecs - raw_vecs[:n_off].mean(axis=0, keepdims=True))
        c_off = c_all[:n_off]
        off_texts = [str(d.get("clean_text") or "") for d in off_d]

        res = all_out.setdefault(
            ds_name,
            {
                "meta": {
                    "n_total": len(all_docs), "n_off": n_off, "n_on": n_on,
                    "imbalance_ratio": round(max(cnt_all.values()) / min(cnt_all.values()), 2),
                    "event_counts": dict(cnt_all),
                    "k1_off": len(set(all_ev[:n_off])), "k1_all": len(set(all_ev)),
                    "k2_off": len(set(d["eval_only"]["level2_thread_id"] for d in off_d)),
                    "k2_all": len(set(d["eval_only"]["level2_thread_id"] for d in all_docs)),
                },
                "methods": {},
            },
        )

        # 1. BERTopic
        if "bertopic" not in res["methods"]:
            t0 = time.time()
            bt_fn = make_fair_bertopic_fn(all_docs, raw_vecs)
            e_bt = run_wrapped_baseline_symmetric(bt_fn, n_off, n_on, c_all, online_mode="open_set")
            o_bt = run_wrapped_baseline_symmetric(bt_fn, n_off, n_on, c_all, online_mode="open_set", oracle_l1_events=all_ev)
            res["methods"]["bertopic"] = eval_both_regimes(off_d, on_d, raw_vecs, e_bt[0], e_bt[1], c_all, c_all, o_bt[0], o_bt[1], c_all, c_all, all_ev)
            r180 = res["methods"]["bertopic"]["block_180"]
            print(f"  [bertopic         {time.time()-t0:5.1f}s] b180 L1_On={r180['l1_on']*100:5.2f}% E2E_ARI={r180['e2e_ari']:.3f} E2E_Hyb={r180['e2e_hyb']*100:5.2f}% ORA_ARI={r180['ora_ari']:.3f} ORA_Hyb={r180['ora_hyb']*100:5.2f}%", flush=True)
            out_path.write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf-8")

        # 2. Matryoshka-Hier
        if "matryoshka_2025" not in res["methods"]:
            t0 = time.time()
            e_ma = run_fair_matryoshka_hier_2025(raw_vecs, n_off, n_on, online_mode="open_set")
            o_ma = run_fair_matryoshka_hier_2025(raw_vecs, n_off, n_on, online_mode="open_set", oracle_l1_events=all_ev)
            res["methods"]["matryoshka_2025"] = eval_both_regimes(off_d, on_d, raw_vecs, e_ma[0], e_ma[1], c_all, c_all, o_ma[0], o_ma[1], c_all, c_all, all_ev)
            r180 = res["methods"]["matryoshka_2025"]["block_180"]
            print(f"  [matryoshka_2025  {time.time()-t0:5.1f}s] b180 L1_On={r180['l1_on']*100:5.2f}% E2E_ARI={r180['e2e_ari']:.3f} E2E_Hyb={r180['e2e_hyb']*100:5.2f}% ORA_ARI={r180['ora_ari']:.3f} ORA_Hyb={r180['ora_hyb']*100:5.2f}%", flush=True)
            out_path.write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf-8")

        # 3. HISEvent (AAAI'24, recursive 2-level)
        if "hisevent_2024" not in res["methods"]:
            t0 = time.time()
            hi_l1, hi_l2e, hi_l2o = run_hisevent_2level_labels(off_d, raw_vecs[:n_off], rep["ev_anchors"][:n_off], off_l1_ora)
            res["methods"]["hisevent_2024"] = eval_both_regimes(off_d, on_d, raw_vecs, hi_l1, hi_l2e, c_all, c_all, off_l1_ora, hi_l2o, c_all, c_all, all_ev)
            r180 = res["methods"]["hisevent_2024"]["block_180"]
            print(f"  [hisevent_2024    {time.time()-t0:5.1f}s] b180 L1_On={r180['l1_on']*100:5.2f}% E2E_ARI={r180['e2e_ari']:.3f} E2E_Hyb={r180['e2e_hyb']*100:5.2f}% ORA_ARI={r180['ora_ari']:.3f} ORA_Hyb={r180['ora_hyb']*100:5.2f}%", flush=True)
            out_path.write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf-8")

        # 4 & 5. PRMA-Hier (w/o PRMA & Full PRMA-Hier, zero tuning: tau=0.55, lam=2.5)
        if "prma_hier_ours" not in res["methods"]:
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
                print(
                    f"  [{mk:16s} {dt:5.1f}s] b180 L1_On={r180['l1_on']*100:5.2f}% E2E_ARI={r180['e2e_ari']:.3f} E2E_Hyb={r180['e2e_hyb']*100:5.2f}% "
                    f"ORA_ARI={r180['ora_ari']:.3f} ORA_Hyb={r180['ora_hyb']*100:5.2f}% | 1doc ORA_Hyb={r1['ora_hyb']*100:5.2f}%",
                    flush=True,
                )
            out_path.write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nALL FULL UNBALANCED 2-BENCH DONE -> saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
