"""
Supplement Experiments:
  1. PRMA vs Classical Linear / Subspace Alignment Baselines (strictly offline [:n_off], 0 online LLM):
     - `Raw_BGE`           : No metric alignment (identity I)
     - `ZCA_Whitening`     : Offline regularized ZCA whitening (Su et al., 2021)
     - `LEACE`             : Exact closed-form Least-Squares Concept Erasure of offline parents (Belrose et al., NeurIPS 2023)
     - `LDA_Global`        : Regularized Fisher LDA (Ledoit-Wolf shrinkage) on offline L2 pseudo-labels
     - `LDA_WithinParent`  : Regularized Fisher LDA fitted on within-parent centered residuals R
     - `Ridge_Global`      : Standard 0-anchored Ridge regression (min ||X W - M||_F^2 + lam ||W||_F^2)
     - `Ridge_WithinParent`: Standard 0-anchored Ridge on within-parent residuals (NO identity anchor!)
     - `IA_Global`         : Identity-anchored alignment WITHOUT within-parent centering (Global-IASMA)
     - `PRMA_Ours`         : Parent-Invariant Residual Metric Alignment (within-parent centering + identity anchor)
  2. Lambda Sensitivity Curve across 12 values:
     lam in [0.1, 0.25, 0.5, 1.0, 1.5, 2.5, 4.0, 6.0, 10.0, 20.0, 50.0, inf(Raw)]
  3. Statistical Significance Tests (Paired Bootstrap B=2000 95% CI & two-sided p-value + Exact McNemar's test
     on paired online routing decisions across all 3 datasets individually & pooled N_on=2,682).

Usage:
  python -m open_set_hier_prma.run_supp_prma_vs_linear_and_lambda
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
import time
import warnings
from typing import Any, Dict, List, Tuple

warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import binomtest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import adjusted_rand_score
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

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 1. STRICTLY-OFFLINE LINEAR / SUBSPACE ALIGNMENT METHODS (ALL FIT ON [:n_off])
# ==============================================================================
def _within_parent_residuals(X_off: np.ndarray, off_l1: np.ndarray, off_l2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    R = np.zeros_like(X_off, dtype=np.float64)
    for p in sorted(set(off_l1.tolist())):
        idx = np.where(off_l1 == p)[0]
        if len(idx) > 0:
            R[idx] = X_off[idx] - X_off[idx].mean(axis=0, keepdims=True)
    M_res = np.zeros_like(X_off, dtype=np.float64)
    for s in sorted(set(off_l2.tolist())):
        idx = np.where(off_l2 == s)[0]
        if len(idx) > 0:
            mu = R[idx].mean(axis=0)
            nrm = float(np.linalg.norm(mu))
            if nrm > 1e-8:
                mu = mu / nrm
            M_res[idx] = mu
    return R, M_res


def _global_targets(X_off: np.ndarray, off_l2: np.ndarray) -> np.ndarray:
    M_off = np.zeros_like(X_off, dtype=np.float64)
    for s in sorted(set(off_l2.tolist())):
        idx = np.where(off_l2 == s)[0]
        if len(idx) > 0:
            mu = X_off[idx].mean(axis=0)
            nrm = float(np.linalg.norm(mu))
            if nrm > 1e-8:
                mu = mu / nrm
            M_off[idx] = mu
    return M_off


def fit_zca_whitening(c_all: np.ndarray, n_off: int, eps: float = 1e-2) -> np.ndarray:
    """Regularized ZCA Whitening strictly fitted on offline embeddings."""
    X_off = c_all[:n_off].astype(np.float64)
    mu = X_off.mean(axis=0, keepdims=True)
    Xc = X_off - mu
    cov = (Xc.T @ Xc) / max(1, n_off)
    evals, evecs = np.linalg.eigh(cov)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(evals, 0.0) + eps)
    W_zca = (evecs * inv_sqrt[None, :]) @ evecs.T
    Z = (c_all.astype(np.float64) - mu) @ W_zca
    return safe_l2_normalize(Z.astype(np.float32))


def fit_leace_parent_erasure(c_all: np.ndarray, off_l1: np.ndarray, n_off: int, eps: float = 1e-4) -> np.ndarray:
    """
    Exact closed-form LEACE (Belrose et al., NeurIPS 2023) linearly erasing the offline parent-identity
    concept P (`off_l1`) such that Cov(X_erased, one_hot(P)) = 0 with minimal L2 distortion in Mahalanobis metric.
    """
    X_off = c_all[:n_off].astype(np.float64)
    mu_x = X_off.mean(axis=0, keepdims=True)
    Xc = X_off - mu_x

    uniq_p = sorted(set(off_l1.tolist()))
    k_p = len(uniq_p)
    if k_p <= 1:
        return c_all.copy()
    p2i = {p: i for i, p in enumerate(uniq_p)}
    Y = np.zeros((n_off, k_p), dtype=np.float64)
    for i, p in enumerate(off_l1.tolist()):
        Y[i, p2i[p]] = 1.0
    Yc = Y - Y.mean(axis=0, keepdims=True)

    Sigma_xx = (Xc.T @ Xc) / max(1, n_off)
    Sigma_xz = (Xc.T @ Yc) / max(1, n_off)

    evals, evecs = np.linalg.eigh(Sigma_xx)
    evals_pos = np.maximum(evals, 0.0) + eps
    W_inv_half = (evecs * (1.0 / np.sqrt(evals_pos))[None, :]) @ evecs.T
    W_half = (evecs * np.sqrt(evals_pos)[None, :]) @ evecs.T

    # Whitened cross-covariance M = Sigma_xx^{-1/2} Sigma_xz
    M = W_inv_half @ Sigma_xz
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    rank = int(np.sum(s > 1e-7))
    if rank == 0:
        return c_all.copy()
    U_r = U[:, :rank]
    P_M = U_r @ U_r.T
    # Oblique erasure projection P_LEACE = I - Sigma_xx^{1/2} P_M Sigma_xx^{-1/2} (column-vector)
    # For row vectors x^T: x_erased^T = x^T P_LEACE^T = x^T (I - Sigma_xx^{-1/2} P_M Sigma_xx^{1/2})
    # Wait: verify Cov(X_c W_row, Y_c) = W_row^T Sigma_xz = (I - Sigma_xx^{1/2} P_M Sigma_xx^{-1/2}) Sigma_xz
    # = Sigma_xz - Sigma_xx^{1/2} P_M M = Sigma_xz - Sigma_xx^{1/2} M = Sigma_xz - Sigma_xz = 0!
    d = X_off.shape[1]
    W_row = np.eye(d, dtype=np.float64) - W_inv_half @ P_M @ W_half
    Z = (c_all.astype(np.float64) - mu_x) @ W_row + mu_x
    return safe_l2_normalize(Z.astype(np.float32))


def fit_lda_alignment(
    c_all: np.ndarray,
    off_l1: np.ndarray,
    off_l2: np.ndarray,
    n_off: int,
    within_parent: bool = False,
) -> np.ndarray:
    """Regularized Fisher LDA (Ledoit-Wolf automatic shrinkage) on offline L2 pseudo-labels."""
    X_off = c_all[:n_off].astype(np.float64)
    if within_parent:
        X_fit, _ = _within_parent_residuals(X_off, off_l1, off_l2)
    else:
        X_fit = X_off
    # Filter singleton classes for LDA stability
    cnt = Counter(off_l2.tolist())
    keep = np.array([cnt[int(y)] >= 2 for y in off_l2], dtype=bool)
    if keep.sum() < 10 or len(set(off_l2[keep].tolist())) < 2:
        return c_all.copy()
    lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto")
    lda.fit(X_fit[keep], off_l2[keep])
    Z = lda.transform(c_all.astype(np.float64))
    return safe_l2_normalize(Z.astype(np.float32))


def fit_standard_ridge(
    c_all: np.ndarray,
    off_l1: np.ndarray,
    off_l2: np.ndarray,
    n_off: int,
    within_parent: bool = False,
    lam: float = 2.5,
) -> np.ndarray:
    """Standard 0-anchored Ridge Regression (min ||X W - M||_F^2 + lam ||W||_F^2, NO identity anchor!)."""
    X_off = c_all[:n_off].astype(np.float64)
    d = X_off.shape[1]
    if within_parent:
        X_fit, M_fit = _within_parent_residuals(X_off, off_l1, off_l2)
    else:
        X_fit = X_off
        M_fit = _global_targets(X_off, off_l2)
    A = X_fit.T @ X_fit + lam * np.eye(d, dtype=np.float64)
    B = X_fit.T @ M_fit
    W = np.linalg.solve(A, B)
    return safe_l2_normalize((c_all.astype(np.float64) @ W).astype(np.float32))


def fit_global_identity_anchored(
    c_all: np.ndarray,
    off_l2: np.ndarray,
    n_off: int,
    lam: float = 2.5,
) -> np.ndarray:
    """Identity-anchored alignment WITHOUT within-parent centering (Global-IASMA)."""
    X_off = c_all[:n_off].astype(np.float64)
    d = X_off.shape[1]
    M_off = _global_targets(X_off, off_l2)
    A = X_off.T @ X_off + lam * np.eye(d, dtype=np.float64)
    B = X_off.T @ M_off + lam * np.eye(d, dtype=np.float64)
    W = np.linalg.solve(A, B)
    return safe_l2_normalize((c_all.astype(np.float64) @ W).astype(np.float32))


# ==============================================================================
# 2. PER-DOC ONLINE CORRECTNESS & SIGNIFICANCE TESTS (MCNEMAR + BOOTSTRAP)
# ==============================================================================
def _fast_ari(gt_ids: np.ndarray, pred_ids: np.ndarray, n_gt: int, n_pred: int) -> float:
    """Exact Adjusted Rand Index using integer bincount contingency table (100% identical to sklearn)."""
    n = len(gt_ids)
    if n < 2:
        return 1.0
    comb_n = n * (n - 1) / 2.0
    a = np.bincount(gt_ids, minlength=n_gt).astype(np.float64)
    b = np.bincount(pred_ids, minlength=n_pred).astype(np.float64)
    joint = np.bincount(gt_ids * n_pred + pred_ids, minlength=n_gt * n_pred).astype(np.float64)
    sum_comb_c = float(np.sum(joint * (joint - 1.0) * 0.5))
    sum_comb_a = float(np.sum(a * (a - 1.0) * 0.5))
    sum_comb_b = float(np.sum(b * (b - 1.0) * 0.5))
    expected = sum_comb_a * sum_comb_b / comb_n
    max_idx = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_idx - expected
    if abs(denom) < 1e-12:
        return 1.0 if abs(sum_comb_c - expected) < 1e-12 else 0.0
    return (sum_comb_c - expected) / denom


def paired_significance(
    mask_ours: np.ndarray,
    mask_base: np.ndarray,
    gt_on: List[str],
    pred_ours: np.ndarray,
    pred_base: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Exact McNemar test on strict per-doc online hybrid routing correctness + paired bootstrap 95% CI & p-value on Hyb & Online ARI."""
    b = int(np.sum((mask_ours == 1) & (mask_base == 0)))
    c = int(np.sum((mask_ours == 0) & (mask_base == 1)))
    p_mcnemar = float(binomtest(b, b + c, 0.5, alternative="two-sided").pvalue) if (b + c) > 0 else 1.0

    _, gt_ids = np.unique(np.array(gt_on), return_inverse=True)
    _, po_ids = np.unique(pred_ours, return_inverse=True)
    _, pb_ids = np.unique(pred_base, return_inverse=True)
    n_gt, n_po, n_pb = int(gt_ids.max()) + 1, int(po_ids.max()) + 1, int(pb_ids.max()) + 1

    # Sanity check exact agreement with sklearn ARI on the full sample
    ari_o_ref = float(adjusted_rand_score(gt_ids, po_ids))
    ari_b_ref = float(adjusted_rand_score(gt_ids, pb_ids))
    assert abs(_fast_ari(gt_ids, po_ids, n_gt, n_po) - ari_o_ref) < 1e-9

    rng = np.random.default_rng(seed)
    n = len(mask_ours)
    diffs_hyb = np.empty(n_boot, dtype=np.float64)
    diffs_ari = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs_hyb[bi] = float(mask_ours[idx].mean() - mask_base[idx].mean())
        diffs_ari[bi] = _fast_ari(gt_ids[idx], po_ids[idx], n_gt, n_po) - _fast_ari(gt_ids[idx], pb_ids[idx], n_gt, n_pb)

    def _ci_p(arr: np.ndarray):
        lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
        p_two = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
        return round(float(arr.mean()), 4), [round(lo, 4), round(hi, 4)], round(min(1.0, p_two), 6)

    dh_mean, dh_ci, dh_p = _ci_p(diffs_hyb)
    da_mean, da_ci, da_p = _ci_p(diffs_ari)
    return {
        "mcnemar_b_ours_only": b,
        "mcnemar_c_base_only": c,
        "mcnemar_p": p_mcnemar,
        "hyb_diff": round(float(mask_ours.mean() - mask_base.mean()), 4),
        "hyb_boot_ci95": dh_ci,
        "hyb_boot_p": dh_p,
        "on_ari_diff": round(ari_o_ref - ari_b_ref, 4),
        "on_ari_boot_ci95": da_ci,
        "on_ari_boot_p": da_p,
    }


def main() -> None:
    t_all = time.time()
    ai = AIService(SimulationConfig())
    bge_enc = SentenceTransformer("BAAI/bge-base-en-v1.5")

    out_path = RESULTS_DIR / "supp_prma_vs_linear_and_lambda.json"
    out: Dict[str, Any] = {
        "part1_linear_baselines": {},
        "part2_lambda_sensitivity": {},
        "part3_significance": {},
    }

    linear_methods = [
        "Raw_BGE",
        "ZCA_Whitening",
        "LEACE",
        "LDA_Global",
        "LDA_WithinParent",
        "Ridge_Global",
        "Ridge_WithinParent",
        "IA_Global",
        "PRMA_Ours",
    ]
    lambda_grid = [0.1, 0.25, 0.5, 1.0, 1.5, 2.5, 4.0, 6.0, 10.0, 20.0, 50.0, None]  # None = inf (Raw BGE)

    pooled_masks_ora: Dict[str, List[np.ndarray]] = {m: [] for m in linear_methods}
    pooled_masks_e2e: Dict[str, List[np.ndarray]] = {m: [] for m in linear_methods}
    pooled_gt_on: List[str] = []
    pooled_pred_ora: Dict[str, List[np.ndarray]] = {m: [] for m in linear_methods}
    pooled_pred_e2e: Dict[str, List[np.ndarray]] = {m: [] for m in linear_methods}

    for ds_name, off_d, on_d in load_all_open_set_benchmarks(seed=42):
        print(f"\n==================== {ds_name.upper()} ====================", flush=True)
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

        # Exact cached offline tree (0 LLM calls!)
        atoms, atom_lines = build_2dse_micro_atoms(c_off, off_texts, max_atoms=36)
        persp = infer_unsupervised_perspective(ds_name, atom_lines, ai)
        l1_pairs, _ = induce_persp_l1_schema(ds_name, atoms, atom_lines, persp, ai)
        off_l1_raw, _ = assign_l1_abstaining_knn(ds_name, off_d, c_off, raw_vecs, l1_pairs, persp["level1_axis"], ai, bge_enc, bsz=24)
        off_l1_pre = offline_knn_supermajority_denoise(off_l1_raw, c_off, k_nn=15, rho=0.85)
        off_l1_cons = spherical_centroid_cosine_consolidate(off_l1_pre, c_off, tau=0.55)
        off_l1 = offline_knn_supermajority_denoise(off_l1_cons, c_off, k_nn=15, rho=0.85)

        off_l2_e, _ = run_semantic_aspect_l2(ds_name, "e2e", off_l1, off_d, c_off, raw_vecs, persp["level2_axis"], ai, bge_enc)
        off_l2_o, _ = run_semantic_aspect_l2(ds_name, "ora", off_l1_ora, off_d, c_off, raw_vecs, persp["level2_axis"], ai, bge_enc)

        def _make_vecs(mname: str, ol1: np.ndarray, ol2: np.ndarray) -> np.ndarray:
            if mname == "Raw_BGE":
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
            if mname == "Ridge_WithinParent":
                return fit_standard_ridge(c_all, ol1, ol2, n_off, within_parent=True, lam=2.5)
            if mname == "IA_Global":
                return fit_global_identity_anchored(c_all, ol2, n_off, lam=2.5)
            if mname == "PRMA_Ours":
                return fit_parent_invariant_residual_metric_alignment(c_all, ol1, ol2, n_off, lam=2.5)
            raise ValueError(mname)

        # ---- PART 1: PRMA vs Classical Linear/Subspace Baselines ----
        ds_p1: Dict[str, Any] = {}
        ds_masks_ora: Dict[str, np.ndarray] = {}
        ds_masks_e2e: Dict[str, np.ndarray] = {}
        ds_pred_ora: Dict[str, np.ndarray] = {}
        ds_pred_e2e: Dict[str, np.ndarray] = {}
        gt_on = [d["eval_only"]["level2_thread_id"] for d in on_d]
        pooled_gt_on.extend([f"{ds_name}::{g}" for g in gt_on])

        print("  [Part 1: PRMA vs Whitening / LEACE / LDA / Standard Ridge / Global-IA]", flush=True)
        for mname in linear_methods:
            ve = _make_vecs(mname, off_l1, off_l2_e)
            vo = _make_vecs(mname, off_l1_ora, off_l2_o)
            o1, o2, on1, on2 = route_online_symmetric(off_l1, off_l2_e, c_all, ve, n_off, n_on, mode="open_set")
            oo1, oo2, oon1, oon2 = route_online_symmetric(off_l1_ora, off_l2_o, c_all, vo, n_off, n_on, mode="open_set", oracle_l1_events=all_ev)
            me = evaluate_three_level_results(off_d, on_d, o1, o2, [None]*n_off, on1, on2, [None]*n_on, raw_vecs)
            mo = evaluate_three_level_results(off_d, on_d, oo1, oo2, [None]*n_off, oon1, oon2, [None]*n_on, raw_vecs)["level2_subtopics"]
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
            ds_p1[mname] = row
            _, l2_ok_o = online_strict_correctness(off_d, on_d, oo1, oo2, oon1, oon2)
            _, l2_ok_e = online_strict_correctness(off_d, on_d, o1, o2, on1, on2)
            mask_o = np.array(l2_ok_o, dtype=np.int64)
            mask_e = np.array(l2_ok_e, dtype=np.int64)
            assert abs(float(mask_o.mean()) - row["ORA_Hyb"]) < 1e-9, f"ORA_Hyb mismatch: {mask_o.mean()} vs {row['ORA_Hyb']}"
            assert abs(float(mask_e.mean()) - row["E2E_Hyb"]) < 1e-9, f"E2E_Hyb mismatch: {mask_e.mean()} vs {row['E2E_Hyb']}"
            ds_masks_ora[mname] = mask_o
            ds_masks_e2e[mname] = mask_e
            ds_pred_ora[mname] = oon2
            ds_pred_e2e[mname] = on2
            # Offset IDs for pooled ARI computation
            offset = len(pooled_masks_ora[mname]) * 10000
            pooled_masks_ora[mname].append(ds_masks_ora[mname])
            pooled_masks_e2e[mname].append(ds_masks_e2e[mname])
            pooled_pred_ora[mname].append(oon2 + offset)
            pooled_pred_e2e[mname].append(on2 + offset)
            print(
                f"    {mname:20s} | E2E(NMI={row['E2E_NMI']:.3f}, ARI={row['E2E_ARI']:.3f}, Pur={row['E2E_Pur']*100:5.2f}%, Hyb={row['E2E_Hyb']*100:5.2f}%) | "
                f"ORA(NMI={row['ORA_NMI']:.3f}, ARI={row['ORA_ARI']:.3f}, Pur={row['ORA_Pur']*100:5.2f}%, Hyb={row['ORA_Hyb']*100:5.2f}%)",
                flush=True,
            )
        out["part1_linear_baselines"][ds_name] = ds_p1

        # ---- PART 3a: Per-dataset Significance Tests (PRMA_Ours vs every linear baseline) ----
        ds_sig: Dict[str, Any] = {}
        for mname in linear_methods:
            if mname == "PRMA_Ours":
                continue
            ds_sig[mname] = {
                "ORA": paired_significance(ds_masks_ora["PRMA_Ours"], ds_masks_ora[mname], gt_on, ds_pred_ora["PRMA_Ours"], ds_pred_ora[mname]),
                "E2E": paired_significance(ds_masks_e2e["PRMA_Ours"], ds_masks_e2e[mname], gt_on, ds_pred_e2e["PRMA_Ours"], ds_pred_e2e[mname]),
            }
        out["part3_significance"][ds_name] = ds_sig

        # ---- PART 2: Lambda Sensitivity Curve ----
        print("  [Part 2: Lambda Sensitivity Curve]", flush=True)
        ds_lam: Dict[str, Any] = {}
        for lam in lambda_grid:
            lkey = "inf_raw" if lam is None else str(lam)
            ve = c_all if lam is None else fit_parent_invariant_residual_metric_alignment(c_all, off_l1, off_l2_e, n_off, lam=float(lam))
            vo = c_all if lam is None else fit_parent_invariant_residual_metric_alignment(c_all, off_l1_ora, off_l2_o, n_off, lam=float(lam))
            o1, o2, on1, on2 = route_online_symmetric(off_l1, off_l2_e, c_all, ve, n_off, n_on, mode="open_set")
            oo1, oo2, oon1, oon2 = route_online_symmetric(off_l1_ora, off_l2_o, c_all, vo, n_off, n_on, mode="open_set", oracle_l1_events=all_ev)
            me = evaluate_three_level_results(off_d, on_d, o1, o2, [None]*n_off, on1, on2, [None]*n_on, raw_vecs)
            mo = evaluate_three_level_results(off_d, on_d, oo1, oo2, [None]*n_off, oon1, oon2, [None]*n_on, raw_vecs)["level2_subtopics"]
            r = {
                "E2E_NMI": float(me["level2_subtopics"]["overall_subtopic_nmi"]),
                "E2E_ARI": float(me["level2_subtopics"]["overall_subtopic_ari"]),
                "E2E_Pur": float(me["level2_subtopics"]["overall_subtopic_purity"]),
                "E2E_Hyb": float(me["level2_subtopics"]["online_hybrid_subtopic_routing_acc"]),
                "ORA_NMI": float(mo["overall_subtopic_nmi"]),
                "ORA_ARI": float(mo["overall_subtopic_ari"]),
                "ORA_Pur": float(mo["overall_subtopic_purity"]),
                "ORA_Hyb": float(mo["online_hybrid_subtopic_routing_acc"]),
            }
            ds_lam[lkey] = r
            print(
                f"    lam={lkey:7s} | E2E(ARI={r['E2E_ARI']:.3f}, Hyb={r['E2E_Hyb']*100:5.2f}%) | "
                f"ORA(ARI={r['ORA_ARI']:.3f}, Pur={r['ORA_Pur']*100:5.2f}%, Hyb={r['ORA_Hyb']*100:5.2f}%)",
                flush=True,
            )
        out["part2_lambda_sensitivity"][ds_name] = ds_lam

    # ---- PART 3b: Pooled 3-Dataset Significance Tests (N_on = 2,682) ----
    pooled_sig: Dict[str, Any] = {}
    pm_ours_o = np.concatenate(pooled_masks_ora["PRMA_Ours"])
    pm_ours_e = np.concatenate(pooled_masks_e2e["PRMA_Ours"])
    pp_ours_o = np.concatenate(pooled_pred_ora["PRMA_Ours"])
    pp_ours_e = np.concatenate(pooled_pred_e2e["PRMA_Ours"])
    print(f"\n================ POOLED 3-DATASET SIGNIFICANCE (N_on={len(pm_ours_o)}) ================", flush=True)
    for mname in linear_methods:
        if mname == "PRMA_Ours":
            continue
        sig_o = paired_significance(pm_ours_o, np.concatenate(pooled_masks_ora[mname]), pooled_gt_on, pp_ours_o, np.concatenate(pooled_pred_ora[mname]))
        sig_e = paired_significance(pm_ours_e, np.concatenate(pooled_masks_e2e[mname]), pooled_gt_on, pp_ours_e, np.concatenate(pooled_pred_e2e[mname]))
        pooled_sig[mname] = {"ORA": sig_o, "E2E": sig_e}
        print(
            f"  PRMA vs {mname:18s} | ORA_Hyb: {sig_o['hyb_diff']*100:+6.2f}% CI95={sig_o['hyb_boot_ci95']} McNemar p={sig_o['mcnemar_p']:.2e} | "
            f"E2E_Hyb: {sig_e['hyb_diff']*100:+6.2f}% CI95={sig_e['hyb_boot_ci95']} McNemar p={sig_e['mcnemar_p']:.2e}",
            flush=True,
        )
    out["part3_significance"]["pooled_3bench"] = pooled_sig

    # Macro-average summary for Part 1 & Part 2
    dss = ["crisislext26_en_open", "crisisnlp_en_open", "humaid_en_open"]
    print("\n================ 3-DATASET MACRO-AVG: PART 1 (PRMA vs LINEAR BASELINES) ================", flush=True)
    for mname in linear_methods:
        avg = {k: float(np.mean([out["part1_linear_baselines"][d][mname][k] for d in dss])) for k in ["E2E_NMI","E2E_ARI","E2E_Pur","E2E_Hyb","ORA_NMI","ORA_ARI","ORA_Pur","ORA_Hyb"]}
        print(
            f"  {mname:20s} | E2E({avg['E2E_NMI']:.3f}/{avg['E2E_ARI']:.3f}/{avg['E2E_Pur']*100:5.2f}%/{avg['E2E_Hyb']*100:5.2f}%) | "
            f"ORA({avg['ORA_NMI']:.3f}/{avg['ORA_ARI']:.3f}/{avg['ORA_Pur']*100:5.2f}%/{avg['ORA_Hyb']*100:5.2f}%)",
            flush=True,
        )
    print("\n================ 3-DATASET MACRO-AVG: PART 2 (LAMBDA SENSITIVITY) ================", flush=True)
    for lam in lambda_grid:
        lkey = "inf_raw" if lam is None else str(lam)
        avg = {k: float(np.mean([out["part2_lambda_sensitivity"][d][lkey][k] for d in dss])) for k in ["E2E_NMI","E2E_ARI","E2E_Pur","E2E_Hyb","ORA_NMI","ORA_ARI","ORA_Pur","ORA_Hyb"]}
        print(
            f"  lam={lkey:7s} | E2E({avg['E2E_NMI']:.3f}/{avg['E2E_ARI']:.3f}/{avg['E2E_Pur']*100:5.2f}%/{avg['E2E_Hyb']*100:5.2f}%) | "
            f"ORA({avg['ORA_NMI']:.3f}/{avg['ORA_ARI']:.3f}/{avg['ORA_Pur']*100:5.2f}%/{avg['ORA_Hyb']*100:5.2f}%)",
            flush=True,
        )

    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone in {time.time()-t_all:.1f}s -> saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
