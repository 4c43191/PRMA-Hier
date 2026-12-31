"""
Second & Third Frozen Sentence Encoder Validation for Stage-3 PRMA
(Addresses reviewer concern on single-encoder external validity: BGE-only).

Protocol (Strictly Zero-LLM, Zero-Tuning):
  - Reuses the exact cached offline L1/L2 semantic trees (`off_l1`, `off_l2_e`, `off_l1_ora`, `off_l2_o`).
  - Re-encodes all 3 open-set benchmarks (CrisisLexT26, CrisisNLP, HumAID) with completely distinct
    frozen open-source sentence encoders:
      1. `intfloat/e5-base-v2` (contrastive E5 family, 768-dim, standard `"passage: "` prefix)
      2. `sentence-transformers/all-mpnet-base-v2` (MPNet architecture, 768-dim)
  - Re-runs the full Stage-3 controlled linear/subspace operator suite (`Raw`, `ZCA_Whitening`,
    `LEACE`, `LDA_Global`, `LDA_WithinParent`, `Ridge_Global`, `IA_Global`, `Ridge_WithinParent`,
    `PRMA_Ours` with fixed lam=2.5 — zero per-encoder tuning!) strictly on the new encoder's
    offline-centered geometry `c_all_new` (`vecs - vecs[:n_off].mean(0)`).
  - Computes Exact McNemar's test + Paired Bootstrap (B=2000) 95% CI & p-values via
    `online_strict_correctness` (asserting `< 1e-9` match to `ORA_Hyb` / `E2E_Hyb`).

Usage:
  python -m open_set_hier_prma.run_supp_second_encoder_prma
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import warnings
from typing import Any, Dict, List

warnings.filterwarnings("ignore")
import numpy as np
from sentence_transformers import SentenceTransformer

BISHE_ROOT = Path(__file__).resolve().parent.parent
if str(BISHE_ROOT) not in sys.path:
    sys.path.insert(0, str(BISHE_ROOT))

from src.config import SimulationConfig
from src.services.ai_service import AIService
from src.cross_benchmarks.build_cross_datasets import preencode_clustering_dataset
from src.cross_benchmarks.cross_clustering_methods import route_online_symmetric, safe_l2_normalize
from src.standalone_pheme.metrics_3level import evaluate_three_level_results, online_strict_correctness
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
from open_set_hier_prma.run_supp_prma_vs_linear_and_lambda import (
    fit_global_identity_anchored,
    fit_lda_alignment,
    fit_leace_parent_erasure,
    fit_standard_ridge,
    fit_zca_whitening,
    paired_significance,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
EMB_CACHE_DIR = Path(__file__).resolve().parent / "embeddings"
EMB_CACHE_DIR.mkdir(parents=True, exist_ok=True)

ENCODERS = [
    ("e5_base_v2", "intfloat/e5-base-v2", "passage: "),
    ("all_mpnet_base_v2", "sentence-transformers/all-mpnet-base-v2", ""),
]

LINEAR_METHODS = [
    "Raw_Encoder",
    "ZCA_Whitening",
    "LEACE",
    "LDA_Global",
    "LDA_WithinParent",
    "Ridge_Global",
    "IA_Global",
    "Ridge_WithinParent",
    "PRMA_Ours",
]


def _encode_cached(slug: str, model_id: str, prefix: str, ds_name: str, texts: List[str], model: SentenceTransformer) -> np.ndarray:
    cdir = EMB_CACHE_DIR / slug
    cdir.mkdir(parents=True, exist_ok=True)
    cpath = cdir / f"{ds_name}.npy"
    if cpath.exists():
        arr = np.load(cpath)
        if arr.shape[0] == len(texts):
            return arr.astype(np.float32)
    inp = [f"{prefix}{(t or 'post')[:400]}" for t in texts]
    vecs = model.encode(inp, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    vecs = safe_l2_normalize(np.asarray(vecs, dtype=np.float32))
    np.save(cpath, vecs)
    return vecs


def main() -> None:
    t0 = time.time()
    ai = AIService(SimulationConfig())
    bge_enc = SentenceTransformer("BAAI/bge-base-en-v1.5")

    # 1. Load datasets & recover exact cached offline trees once (0 LLM calls)
    tree_cache: Dict[str, Dict[str, Any]] = {}
    for ds_name, off_d, on_d in load_all_open_set_benchmarks(seed=42):
        n_off, n_on = len(off_d), len(on_d)
        all_docs = off_d + on_d
        all_ev = [d["eval_only"]["level1_event"] for d in all_docs]
        ev_names = sorted(set(all_ev[:n_off]))
        e2i = {e: i for i, e in enumerate(ev_names)}
        off_l1_ora = np.array([e2i[e] for e in all_ev[:n_off]], dtype=np.int64)

        rep = preencode_clustering_dataset(ds_name, off_d, on_d, ai, proj_dim=512)
        raw_bge = rep["raw_doc_vecs"]
        c_bge_off = safe_l2_normalize(raw_bge - raw_bge[:n_off].mean(axis=0, keepdims=True))[:n_off]
        off_texts = [str(d.get("clean_text") or "") for d in off_d]

        atoms, atom_lines = build_2dse_micro_atoms(c_bge_off, off_texts, max_atoms=36)
        persp = infer_unsupervised_perspective(ds_name, atom_lines, ai)
        l1_pairs, _ = induce_persp_l1_schema(ds_name, atoms, atom_lines, persp, ai)
        off_l1_raw, _ = assign_l1_abstaining_knn(ds_name, off_d, c_bge_off, raw_bge, l1_pairs, persp["level1_axis"], ai, bge_enc, bsz=24)
        off_l1_pre = offline_knn_supermajority_denoise(off_l1_raw, c_bge_off, k_nn=15, rho=0.85)
        off_l1_cons = spherical_centroid_cosine_consolidate(off_l1_pre, c_bge_off, tau=0.55)
        off_l1 = offline_knn_supermajority_denoise(off_l1_cons, c_bge_off, k_nn=15, rho=0.85)
        off_l2_e, _ = run_semantic_aspect_l2(ds_name, "e2e", off_l1, off_d, c_bge_off, raw_bge, persp["level2_axis"], ai, bge_enc)
        off_l2_o, _ = run_semantic_aspect_l2(ds_name, "ora", off_l1_ora, off_d, c_bge_off, raw_bge, persp["level2_axis"], ai, bge_enc)

        tree_cache[ds_name] = {
            "off_d": off_d,
            "on_d": on_d,
            "all_docs": all_docs,
            "all_ev": all_ev,
            "n_off": n_off,
            "n_on": n_on,
            "off_l1": off_l1,
            "off_l2_e": off_l2_e,
            "off_l1_ora": off_l1_ora,
            "off_l2_o": off_l2_o,
        }
    del bge_enc

    out: Dict[str, Any] = {"encoders": {}}
    dss = ["crisislext26_en_open", "crisisnlp_en_open", "humaid_en_open"]

    for slug, model_id, prefix in ENCODERS:
        print(f"\n==================== ENCODER: {model_id} ({slug}) ====================", flush=True)
        enc = SentenceTransformer(model_id)
        enc_res: Dict[str, Any] = {"model_id": model_id, "prefix": prefix, "datasets": {}, "significance": {}, "macro_avg": {}}

        pooled_masks_ora: Dict[str, List[np.ndarray]] = {m: [] for m in LINEAR_METHODS}
        pooled_masks_e2e: Dict[str, List[np.ndarray]] = {m: [] for m in LINEAR_METHODS}
        pooled_pred_ora: Dict[str, List[np.ndarray]] = {m: [] for m in LINEAR_METHODS}
        pooled_pred_e2e: Dict[str, List[np.ndarray]] = {m: [] for m in LINEAR_METHODS}
        pooled_gt_on: List[str] = []

        for ds_name in dss:
            tc = tree_cache[ds_name]
            off_d, on_d = tc["off_d"], tc["on_d"]
            n_off, n_on = tc["n_off"], tc["n_on"]
            all_ev = tc["all_ev"]
            off_l1, off_l2_e = tc["off_l1"], tc["off_l2_e"]
            off_l1_ora, off_l2_o = tc["off_l1_ora"], tc["off_l2_o"]
            texts = [str(d.get("clean_text") or "") for d in tc["all_docs"]]
            gt_on = [d["eval_only"]["level2_thread_id"] for d in on_d]
            pooled_gt_on.extend([f"{ds_name}::{g}" for g in gt_on])

            raw_new = _encode_cached(slug, model_id, prefix, ds_name, texts, enc)
            c_all = safe_l2_normalize(raw_new - raw_new[:n_off].mean(axis=0, keepdims=True))

            def _make(mname: str, ol1: np.ndarray, ol2: np.ndarray) -> np.ndarray:
                if mname == "Raw_Encoder":
                    return c_all
                if mname == "ZCA_Whitening":
                    return fit_zca_whitening(c_all, n_off, eps=1e-2)
                if mname == "LEACE":
                    return fit_leace_parent_erasure(c_all, ol1, n_off, eps=1e-4)
                if mname == "LDA_Global":
                    return fit_lda_alignment(c_all, ol1, ol2, n_off, within_parent=False)
                if mname == "LDA_WithinParent":
                    return fit_lda_alignment(c_all, ol1, ol2, n_off, within_parent=True)
                if mname == "Ridge_Global":
                    return fit_standard_ridge(c_all, ol1, ol2, n_off, within_parent=False, lam=2.5)
                if mname == "IA_Global":
                    return fit_global_identity_anchored(c_all, ol2, n_off, lam=2.5)
                if mname == "Ridge_WithinParent":
                    return fit_standard_ridge(c_all, ol1, ol2, n_off, within_parent=True, lam=2.5)
                if mname == "PRMA_Ours":
                    return fit_parent_invariant_residual_metric_alignment(c_all, ol1, ol2, n_off, lam=2.5)
                raise ValueError(mname)

            print(f"  --- {ds_name} ---", flush=True)
            ds_rows: Dict[str, Any] = {}
            ds_mo: Dict[str, np.ndarray] = {}
            ds_me: Dict[str, np.ndarray] = {}
            ds_po: Dict[str, np.ndarray] = {}
            ds_pe: Dict[str, np.ndarray] = {}
            offset = len(pooled_masks_ora["PRMA_Ours"]) * 10000

            for mname in LINEAR_METHODS:
                ve = _make(mname, off_l1, off_l2_e)
                vo = _make(mname, off_l1_ora, off_l2_o)
                o1, o2, on1, on2 = route_online_symmetric(off_l1, off_l2_e, c_all, ve, n_off, n_on, mode="open_set")
                oo1, oo2, oon1, oon2 = route_online_symmetric(off_l1_ora, off_l2_o, c_all, vo, n_off, n_on, mode="open_set", oracle_l1_events=all_ev)
                me = evaluate_three_level_results(off_d, on_d, o1, o2, [None]*n_off, on1, on2, [None]*n_on, raw_new)
                mo = evaluate_three_level_results(off_d, on_d, oo1, oo2, [None]*n_off, oon1, oon2, [None]*n_on, raw_new)["level2_subtopics"]
                row = {
                    "E2E_NMI": float(me["level2_subtopics"]["overall_subtopic_nmi"]),
                    "E2E_ARI": float(me["level2_subtopics"]["overall_subtopic_ari"]),
                    "E2E_Pur": float(me["level2_subtopics"]["overall_subtopic_purity"]),
                    "E2E_Hyb": float(me["level2_subtopics"]["online_hybrid_subtopic_routing_acc"]),
                    "ORA_NMI": float(mo["overall_subtopic_nmi"]),
                    "ORA_ARI": float(mo["overall_subtopic_ari"]),
                    "ORA_Pur": float(mo["overall_subtopic_purity"]),
                    "ORA_Hyb": float(mo["online_hybrid_subtopic_routing_acc"]),
                }
                ds_rows[mname] = row
                _, l2_ok_o = online_strict_correctness(off_d, on_d, oo1, oo2, oon1, oon2)
                _, l2_ok_e = online_strict_correctness(off_d, on_d, o1, o2, on1, on2)
                mask_o = np.array(l2_ok_o, dtype=np.int64)
                mask_e = np.array(l2_ok_e, dtype=np.int64)
                assert abs(float(mask_o.mean()) - row["ORA_Hyb"]) < 1e-9
                assert abs(float(mask_e.mean()) - row["E2E_Hyb"]) < 1e-9
                ds_mo[mname], ds_me[mname] = mask_o, mask_e
                ds_po[mname], ds_pe[mname] = oon2, on2
                pooled_masks_ora[mname].append(mask_o)
                pooled_masks_e2e[mname].append(mask_e)
                pooled_pred_ora[mname].append(oon2 + offset)
                pooled_pred_e2e[mname].append(on2 + offset)
                print(
                    f"    {mname:20s} | E2E(NMI={row['E2E_NMI']:.3f}, ARI={row['E2E_ARI']:.3f}, Pur={row['E2E_Pur']*100:5.2f}%, Hyb={row['E2E_Hyb']*100:5.2f}%) | "
                    f"ORA(NMI={row['ORA_NMI']:.3f}, ARI={row['ORA_ARI']:.3f}, Pur={row['ORA_Pur']*100:5.2f}%, Hyb={row['ORA_Hyb']*100:5.2f}%)",
                    flush=True,
                )

            enc_res["datasets"][ds_name] = ds_rows
            enc_res["significance"][ds_name] = {
                mname: {
                    "ORA": paired_significance(ds_mo["PRMA_Ours"], ds_mo[mname], gt_on, ds_po["PRMA_Ours"], ds_po[mname]),
                    "E2E": paired_significance(ds_me["PRMA_Ours"], ds_me[mname], gt_on, ds_pe["PRMA_Ours"], ds_pe[mname]),
                }
                for mname in LINEAR_METHODS if mname != "PRMA_Ours"
            }

        # Pooled significance & macro-average
        pm_o = np.concatenate(pooled_masks_ora["PRMA_Ours"])
        pm_e = np.concatenate(pooled_masks_e2e["PRMA_Ours"])
        pp_o = np.concatenate(pooled_pred_ora["PRMA_Ours"])
        pp_e = np.concatenate(pooled_pred_e2e["PRMA_Ours"])
        enc_res["significance"]["pooled_3bench"] = {}
        print(f"  [POOLED 3-BENCH SIGNIFICANCE | {slug} | N_on={len(pm_o)}]", flush=True)
        for mname in LINEAR_METHODS:
            avg = {k: float(np.mean([enc_res["datasets"][d][mname][k] for d in dss])) for k in ["E2E_NMI","E2E_ARI","E2E_Pur","E2E_Hyb","ORA_NMI","ORA_ARI","ORA_Pur","ORA_Hyb"]}
            enc_res["macro_avg"][mname] = avg
            if mname != "PRMA_Ours":
                so = paired_significance(pm_o, np.concatenate(pooled_masks_ora[mname]), pooled_gt_on, pp_o, np.concatenate(pooled_pred_ora[mname]))
                se = paired_significance(pm_e, np.concatenate(pooled_masks_e2e[mname]), pooled_gt_on, pp_e, np.concatenate(pooled_pred_e2e[mname]))
                enc_res["significance"]["pooled_3bench"][mname] = {"ORA": so, "E2E": se}
                print(
                    f"    PRMA vs {mname:18s} | ORA_Hyb: {so['hyb_diff']*100:+6.2f}% p={so['mcnemar_p']:.2e} OnARI={so['on_ari_diff']:+.3f} | "
                    f"E2E_Hyb: {se['hyb_diff']*100:+6.2f}% p={se['mcnemar_p']:.2e}",
                    flush=True,
                )

        print(f"  [3-BENCH MACRO-AVG | {slug}]", flush=True)
        for mname in LINEAR_METHODS:
            a = enc_res["macro_avg"][mname]
            print(
                f"    {mname:20s} | E2E({a['E2E_NMI']:.3f}/{a['E2E_ARI']:.3f}/{a['E2E_Pur']*100:5.2f}%/{a['E2E_Hyb']*100:5.2f}%) | "
                f"ORA({a['ORA_NMI']:.3f}/{a['ORA_ARI']:.3f}/{a['ORA_Pur']*100:5.2f}%/{a['ORA_Hyb']*100:5.2f}%)",
                flush=True,
            )

        out["encoders"][slug] = enc_res
        del enc

    dst = RESULTS_DIR / "supp_second_encoder_prma_3bench.json"
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone in {time.time()-t0:.1f}s -> saved to {dst}", flush=True)


if __name__ == "__main__":
    main()
