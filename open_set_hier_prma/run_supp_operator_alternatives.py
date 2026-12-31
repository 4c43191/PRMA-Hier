"""
Mechanistic Operator Alternatives & Online Inference Comparison (0 LLM Calls, Fixed lam=2.5):
  Group 1a: Matrix Scalar Interpolation
            W_beta = (1 - beta) * W*_zero + beta * I_d
            beta in {0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0}
  Group 1b: Feature-Level Skip-Connection
            z_x = norm((1 - beta) * norm(c_x W*_zero) + beta * c_x)
            beta in {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9}
  Group 2 : Hard-SVD Subspace Split (AlphaEdit-style)
            W_r^hard = V_{1:r} diag(sigma_k / (sigma_k^2 + lam)) U_{1:r}^T M_res + (I_d - V_{1:r} V_{1:r}^T)
            r in {16, 32, 64, 96, 128, 192, 256, 384}
  Group 3 : Orthogonal Procrustes Alignment (MUSE-style)
            (1) Pure Orthogonal: SVD(R^T M_res) -> U_P V_P^T
            (2) Identity-Anchored Orthogonal: SVD(R^T M_res + lam * I_d) -> U_P V_P^T, lam in {0.5, 2.5, 10.0}
  Group 4 : Input/Target Centering Decoupling + Symmetric PSD Mahalanobis Operator (lam=2.5)
            (1) Target-Residual Only: (C, M_res) + Identity Anchor
            (2) Input-Residual Only : (R, M_glob) + Identity Anchor
            (3) Global IA Reference : (C, M_glob) + Identity Anchor
            (4) Symmetric Mahalanobis: W_sym = (S_W^sub + lam I)^{-1/2} (S_B^{sub|p} + lam I)^{1/2}
  Group 5 : Online Inference Parent-Centroid Subtraction (lam=2.5)
            z_x^sub = norm((c_x - mu_hat_{e_hat}) W*) vs. default norm(c_x W*)
            Tests both:
              - `5a_sub_parent_both_off_on` (both offline & online subtract causal parent centroid)
              - `5b_sub_parent_online_only` (offline uses c_i W*, online uses (c_x - mu_hat_{e_hat}) W*)

All operators are fitted strictly offline on `[:n_off]` using the exact cached PRMA-Hier offline trees,
evaluated via identical `route_online_symmetric(block_size=180)` and `metrics_3level.py`, with exact
pooled (N_on=2,682) Exact McNemar & Paired Bootstrap (B=2000) p-values vs. PRMA (Ours).

Usage:
  python -m open_set_hier_prma.run_supp_operator_alternatives
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys
import time
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

warnings.filterwarnings("ignore")
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sentence_transformers import SentenceTransformer

BISHE_ROOT = Path(__file__).resolve().parent.parent
if str(BISHE_ROOT) not in sys.path:
    sys.path.insert(0, str(BISHE_ROOT))

from src.config import SimulationConfig
from src.services.ai_service import AIService
from src.cross_benchmarks.build_cross_datasets import preencode_clustering_dataset
from src.cross_benchmarks.cross_clustering_methods import _safe_dot, route_online_symmetric, safe_l2_normalize
from src.standalone_pheme.metrics_3level import evaluate_three_level_results, online_strict_correctness
from open_set_hier_prma.datasets import load_all_open_set_benchmarks
from open_set_hier_prma.graph_se import build_2dse_micro_atoms
from open_set_hier_prma.prma_hier import (
    assign_l1_abstaining_knn,
    induce_persp_l1_schema,
    infer_unsupervised_perspective,
    offline_knn_supermajority_denoise,
    run_semantic_aspect_l2,
    spherical_centroid_cosine_consolidate,
)
from open_set_hier_prma.run_supp_prma_vs_linear_and_lambda import paired_significance

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# OFFLINE PRIMITIVE MATRICES (C, R, M_res, M_glob, W_zero, W_prma, SVD(R))
# ==============================================================================
def build_offline_primitives(
    c_all: np.ndarray,
    off_l1: np.ndarray,
    off_l2: np.ndarray,
    n_off: int,
    lam: float = 2.5,
) -> Dict[str, Any]:
    C = c_all[:n_off].astype(np.float64)
    d = C.shape[1]
    eye = np.eye(d, dtype=np.float64)

    R = np.zeros_like(C)
    for p in sorted(set(off_l1.tolist())):
        idx = np.where(off_l1 == p)[0]
        if len(idx) > 0:
            R[idx] = C[idx] - C[idx].mean(axis=0, keepdims=True)

    M_res = np.zeros_like(C)
    M_glob = np.zeros_like(C)
    R_bar_sub = np.zeros_like(C)
    for s in sorted(set(off_l2.tolist())):
        idx = np.where(off_l2 == s)[0]
        if len(idx) > 0:
            mu_r = R[idx].mean(axis=0)
            R_bar_sub[idx] = mu_r
            nr = float(np.linalg.norm(mu_r))
            M_res[idx] = mu_r / nr if nr > 1e-8 else mu_r

            mu_g = C[idx].mean(axis=0)
            ng = float(np.linalg.norm(mu_g))
            M_glob[idx] = mu_g / ng if ng > 1e-8 else mu_g

    RtR = R.T @ R
    RtMres = R.T @ M_res
    W_zero = np.linalg.solve(RtR + lam * eye, RtMres)
    W_prma = np.linalg.solve(RtR + lam * eye, RtMres + lam * eye)

    U_r, s_r, Vt_r = np.linalg.svd(R, full_matrices=False)
    V_r = Vt_r.T  # (d, min(n_off, d))

    # Scatter matrices for Group 4 (3) Symmetric Mahalanobis: R^T R = S_W^sub + S_B^{sub|p}
    E_sub = R - R_bar_sub
    S_W_sub = E_sub.T @ E_sub
    S_B_sub = R_bar_sub.T @ R_bar_sub

    return {
        "C": C,
        "R": R,
        "M_res": M_res,
        "M_glob": M_glob,
        "RtR": RtR,
        "RtMres": RtMres,
        "W_zero": W_zero,
        "W_prma": W_prma,
        "U_r": U_r,
        "s_r": s_r,
        "V_r": V_r,
        "S_W_sub": S_W_sub,
        "S_B_sub": S_B_sub,
        "d": d,
    }


def _mat_pow_sym(A: np.ndarray, power: float) -> np.ndarray:
    vals, vecs = np.linalg.eigh(0.5 * (A + A.T))
    vals = np.maximum(vals, 1e-10)
    return (vecs * (vals ** power)) @ vecs.T


def make_operator_vectors(
    spec: str,
    c_all: np.ndarray,
    prim: Dict[str, Any],
    lam: float = 2.5,
) -> np.ndarray:
    X_all = c_all.astype(np.float64)
    d = prim["d"]
    eye = np.eye(d, dtype=np.float64)

    if spec == "PRMA_Ours":
        return safe_l2_normalize(X_all @ prim["W_prma"]).astype(np.float32)

    # Group 1a: Matrix scalar interpolation W_beta = (1 - beta) W_zero + beta I
    if spec.startswith("1a_interp_b"):
        beta = float(spec.split("_b")[1])
        W = (1.0 - beta) * prim["W_zero"] + beta * eye
        return safe_l2_normalize(X_all @ W).astype(np.float32)

    # Group 1b: Feature-level skip-connection norm((1-beta)*norm(c_x W_zero) + beta * c_x)
    if spec.startswith("1b_skip_b"):
        beta = float(spec.split("_b")[1])
        z_zero = safe_l2_normalize(X_all @ prim["W_zero"])
        return safe_l2_normalize((1.0 - beta) * z_zero + beta * X_all).astype(np.float32)

    # Group 2: Hard-SVD Split (AlphaEdit-style)
    if spec.startswith("2_hardsvd_r"):
        r = min(int(spec.split("_r")[1]), len(prim["s_r"]))
        U_1 = prim["U_r"][:, :r]
        s_1 = prim["s_r"][:r]
        V_1 = prim["V_r"][:, :r]
        coef = s_1 / (s_1 * s_1 + lam)
        W_top = (V_1 * coef[None, :]) @ (U_1.T @ prim["M_res"])
        W_null = eye - V_1 @ V_1.T
        W = W_top + W_null
        return safe_l2_normalize(X_all @ W).astype(np.float32)

    # Group 3: Orthogonal Procrustes Alignment
    if spec == "3_procrustes_pure":
        Up, _, Vpt = np.linalg.svd(prim["RtMres"], full_matrices=False)
        W = Up @ Vpt
        return safe_l2_normalize(X_all @ W).astype(np.float32)

    if spec.startswith("3_procrustes_ia_l"):
        lam_p = float(spec.split("_l")[1])
        Up, _, Vpt = np.linalg.svd(prim["RtMres"] + lam_p * eye, full_matrices=False)
        W = Up @ Vpt
        return safe_l2_normalize(X_all @ W).astype(np.float32)

    # Group 4: Input/Target Centering Decoupling + Symmetric PSD Mahalanobis
    if spec == "4a_target_res_only":
        C = prim["C"]
        W = np.linalg.solve(C.T @ C + lam * eye, C.T @ prim["M_res"] + lam * eye)
        return safe_l2_normalize(X_all @ W).astype(np.float32)

    if spec == "4b_input_res_only":
        W = np.linalg.solve(prim["RtR"] + lam * eye, prim["R"].T @ prim["M_glob"] + lam * eye)
        return safe_l2_normalize(X_all @ W).astype(np.float32)

    if spec == "4c_global_ia":
        C = prim["C"]
        W = np.linalg.solve(C.T @ C + lam * eye, C.T @ prim["M_glob"] + lam * eye)
        return safe_l2_normalize(X_all @ W).astype(np.float32)

    if spec == "4d_sym_mahalanobis":
        W_inv_sqrt = _mat_pow_sym(prim["S_W_sub"] + lam * eye, -0.5)
        B_sqrt = _mat_pow_sym(prim["S_B_sub"] + lam * eye, 0.5)
        W = W_inv_sqrt @ B_sqrt
        return safe_l2_normalize(X_all @ W).astype(np.float32)

    raise ValueError(f"Unknown operator spec: {spec}")


# ==============================================================================
# GROUP 5: CAUSAL ONLINE PARENT-CENTROID SUBTRACTION ROUTER (EXACT L1 PARITY)
# ==============================================================================
def route_online_with_parent_subtraction(
    off_l1: np.ndarray,
    off_l2: np.ndarray,
    c_all: np.ndarray,
    W_prma: np.ndarray,
    n_off: int,
    n_on: int,
    oracle_l1_events: Optional[Sequence[str]] = None,
    subtract_offline_too: bool = True,
    block_size: int = 180,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Reuses the exact L1 routing (`on_l1`) produced by `route_online_symmetric` on `c_all`
    (zero L1 discrepancy), then performs strictly causal per-block L2 routing where every online
    document subtracts its causally estimated parent centroid `mu_hat_{e_hat}` (offline + up-to-current-block
    members of `e_hat`, zero future-block lookahead) before projecting through `W*`:
        z_x^sub = norm((c_x - mu_hat_{e_hat}) @ W*)
    """
    # Step 1: Obtain exact L1 routing identical to default `route_online_symmetric`
    z_default = safe_l2_normalize(c_all.astype(np.float64) @ W_prma).astype(np.float32)
    o1_ref, _, on1_ref, _ = route_online_symmetric(
        off_l1, off_l2, c_all, z_default, n_off, n_on, mode="open_set", oracle_l1_events=oracle_l1_events, block_size=block_size
    )

    off_l1_c = np.asarray(off_l1, dtype=np.int64).copy()
    off_l2_c = np.asarray(off_l2, dtype=np.int64).copy()
    on_l1 = on1_ref.copy()
    on_l2 = np.zeros(n_on, dtype=np.int64)

    X_all = c_all.astype(np.float64)
    # Causal running sum & count of raw `c_x` per parent cluster `eid` (initialized strictly from offline)
    par_sum: Dict[int, np.ndarray] = {}
    par_cnt: Dict[int, int] = {}
    l2_cents_by_eid: Dict[int, Dict[int, np.ndarray]] = defaultdict(dict)
    off_l2_self_sims: List[float] = []

    for eid in sorted(set(off_l1_c.tolist()) - {-1}):
        m_e = [i for i in range(n_off) if int(off_l1_c[i]) == eid]
        if not m_e:
            continue
        par_sum[eid] = X_all[m_e].sum(axis=0)
        par_cnt[eid] = len(m_e)
        mu_e = par_sum[eid] / par_cnt[eid]
        if subtract_offline_too:
            z2_e = safe_l2_normalize((X_all[m_e] - mu_e[None, :]) @ W_prma).astype(np.float32)
        else:
            z2_e = z_default[m_e]
        for sid in sorted(set(int(off_l2_c[i]) for i in m_e) - {-1}):
            locs = [loc for loc, gi in enumerate(m_e) if int(off_l2_c[gi]) == sid]
            if locs:
                c2 = safe_l2_normalize(z2_e[locs].mean(axis=0))
                l2_cents_by_eid[eid][sid] = c2
                off_l2_self_sims.extend(_safe_dot(z2_e[locs], c2).tolist())

    tau2 = float(np.clip(np.percentile(off_l2_self_sims, 25), 0.30, 0.58)) if off_l2_self_sims else 0.44
    hatch_dist2 = max(0.25, 1.0 - max(tau2, 0.44))
    sids_off = sorted(set(off_l2_c.tolist()) - {-1})
    next_sid = (max(sids_off) + 1) if sids_off else 0

    for b_st in range(0, n_on, block_size):
        b_ed = min(b_st + block_size, n_on)
        by_eid: Dict[int, List[int]] = defaultdict(list)
        for j in range(b_st, b_ed):
            by_eid[int(on_l1[j])].append(j)

        for eid, e_js in by_eid.items():
            g_idxs = [n_off + j for j in e_js]
            # Strictly causal update of parent centroid using ONLY offline + up-to-current-block docs
            if eid not in par_sum:
                par_sum[eid] = X_all[g_idxs].sum(axis=0)
                par_cnt[eid] = len(g_idxs)
            else:
                par_sum[eid] = par_sum[eid] + X_all[g_idxs].sum(axis=0)
                par_cnt[eid] += len(g_idxs)
            mu_hat = par_sum[eid] / max(1, par_cnt[eid])

            v2_blk = safe_l2_normalize((X_all[g_idxs] - mu_hat[None, :]) @ W_prma).astype(np.float32)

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
                if len(unmatched_l2) >= 4:
                    u2_v = v2_blk[[loc_p for loc_p, _ in unmatched_l2]]
                    D_u2 = np.clip(1.0 - np.clip(_safe_dot(u2_v, u2_v.T), -1.0, 1.0), 0.0, 2.0)
                    np.fill_diagonal(D_u2, 0.0)
                    u2_lbls = AgglomerativeClustering(
                        n_clusters=None, metric="precomputed", linkage="average", distance_threshold=hatch_dist2
                    ).fit_predict(D_u2).astype(np.int64)
                else:
                    u2_lbls = np.zeros(len(unmatched_l2), dtype=np.int64)

                u2_grps: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
                for idx_u, ul in enumerate(u2_lbls.tolist()):
                    u2_grps[ul].append(unmatched_l2[idx_u])

                for _, pairs in sorted(u2_grps.items(), key=lambda kv: -len(kv[1])):
                    g2_cent = safe_l2_normalize(v2_blk[[lp for lp, _ in pairs]].mean(axis=0))
                    if s_map:
                        s_keys = sorted(s_map.keys())
                        s_mat = np.vstack([s_map[s] for s in s_keys])
                        sims_g = _safe_dot(s_mat, g2_cent)
                        bi = int(np.argmax(sims_g))
                        if float(sims_g[bi]) >= tau2 or (len(pairs) < 4 and float(sims_g[bi]) >= tau2 * 0.72):
                            for _, j in pairs:
                                on_l2[j] = s_keys[bi]
                            continue
                    if len(pairs) >= 4 or not s_map:
                        new_s = next_sid
                        next_sid += 1
                        s_map[new_s] = g2_cent
                        for _, j in pairs:
                            on_l2[j] = new_s
                    else:
                        s_keys = sorted(s_map.keys())
                        s_mat = np.vstack([s_map[s] for s in s_keys])
                        bi = int(np.argmax(_safe_dot(s_mat, g2_cent)))
                        for _, j in pairs:
                            on_l2[j] = s_keys[bi]

    return o1_ref, off_l2_c, on_l1, on_l2


def main() -> None:
    t0 = time.time()
    ai = AIService(SimulationConfig())
    bge_enc = SentenceTransformer("BAAI/bge-base-en-v1.5")

    dss = ["crisislext26_en_open", "crisisnlp_en_open", "humaid_en_open"]

    specs_1a = [f"1a_interp_b{b}" for b in [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]]
    specs_1b = [f"1b_skip_b{b}" for b in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]]
    specs_2 = [f"2_hardsvd_r{r}" for r in [16, 32, 64, 96, 128, 192, 256, 384]]
    specs_3 = ["3_procrustes_pure", "3_procrustes_ia_l0.5", "3_procrustes_ia_l2.5", "3_procrustes_ia_l10.0"]
    specs_4 = ["4a_target_res_only", "4b_input_res_only", "4c_global_ia", "4d_sym_mahalanobis"]
    specs_5 = ["5a_sub_parent_both_off_on", "5b_sub_parent_online_only"]
    all_specs = ["PRMA_Ours"] + specs_1a + specs_1b + specs_2 + specs_3 + specs_4 + specs_5

    per_ds: Dict[str, Dict[str, Any]] = {d: {} for d in dss}
    pooled_mo: Dict[str, List[np.ndarray]] = {s: [] for s in all_specs}
    pooled_me: Dict[str, List[np.ndarray]] = {s: [] for s in all_specs}
    pooled_po: Dict[str, List[np.ndarray]] = {s: [] for s in all_specs}
    pooled_pe: Dict[str, List[np.ndarray]] = {s: [] for s in all_specs}
    pooled_gt: List[str] = []

    for ds_idx, (ds_name, off_d, on_d) in enumerate(load_all_open_set_benchmarks(seed=42)):
        print(f"\n==================== {ds_name.upper()} ====================", flush=True)
        n_off, n_on = len(off_d), len(on_d)
        all_docs = off_d + on_d
        all_ev = [d["eval_only"]["level1_event"] for d in all_docs]
        ev_names = sorted(set(all_ev[:n_off]))
        e2i = {e: i for i, e in enumerate(ev_names)}
        off_l1_ora = np.array([e2i[e] for e in all_ev[:n_off]], dtype=np.int64)
        gt_on = [d["eval_only"]["level2_thread_id"] for d in on_d]
        pooled_gt.extend([f"{ds_name}::{g}" for g in gt_on])
        offset = ds_idx * 10000

        rep = preencode_clustering_dataset(ds_name, off_d, on_d, ai, proj_dim=512)
        raw_vecs = rep["raw_doc_vecs"]
        c_all = safe_l2_normalize(raw_vecs - raw_vecs[:n_off].mean(axis=0, keepdims=True))
        c_off = c_all[:n_off]
        off_texts = [str(d.get("clean_text") or "") for d in off_d]

        # Cached offline tree (0 LLM calls)
        atoms, atom_lines = build_2dse_micro_atoms(c_off, off_texts, max_atoms=36)
        persp = infer_unsupervised_perspective(ds_name, atom_lines, ai)
        l1_pairs, _ = induce_persp_l1_schema(ds_name, atoms, atom_lines, persp, ai)
        off_l1_raw, _ = assign_l1_abstaining_knn(ds_name, off_d, c_off, raw_vecs, l1_pairs, persp["level1_axis"], ai, bge_enc, bsz=24)
        off_l1_pre = offline_knn_supermajority_denoise(off_l1_raw, c_off, k_nn=15, rho=0.85)
        off_l1_cons = spherical_centroid_cosine_consolidate(off_l1_pre, c_off, tau=0.55)
        off_l1 = offline_knn_supermajority_denoise(off_l1_cons, c_off, k_nn=15, rho=0.85)
        off_l2_e, _ = run_semantic_aspect_l2(ds_name, "e2e", off_l1, off_d, c_off, raw_vecs, persp["level2_axis"], ai, bge_enc)
        off_l2_o, _ = run_semantic_aspect_l2(ds_name, "ora", off_l1_ora, off_d, c_off, raw_vecs, persp["level2_axis"], ai, bge_enc)

        prim_e = build_offline_primitives(c_all, off_l1, off_l2_e, n_off, lam=2.5)
        prim_o = build_offline_primitives(c_all, off_l1_ora, off_l2_o, n_off, lam=2.5)

        for spec in all_specs:
            if spec in specs_5:
                sub_off = (spec == "5a_sub_parent_both_off_on")
                o1, o2, on1, on2 = route_online_with_parent_subtraction(
                    off_l1, off_l2_e, c_all, prim_e["W_prma"], n_off, n_on, oracle_l1_events=None, subtract_offline_too=sub_off
                )
                oo1, oo2, oon1, oon2 = route_online_with_parent_subtraction(
                    off_l1_ora, off_l2_o, c_all, prim_o["W_prma"], n_off, n_on, oracle_l1_events=all_ev, subtract_offline_too=sub_off
                )
            else:
                ve = make_operator_vectors(spec, c_all, prim_e, lam=2.5)
                vo = make_operator_vectors(spec, c_all, prim_o, lam=2.5)
                o1, o2, on1, on2 = route_online_symmetric(off_l1, off_l2_e, c_all, ve, n_off, n_on, mode="open_set")
                oo1, oo2, oon1, oon2 = route_online_symmetric(off_l1_ora, off_l2_o, c_all, vo, n_off, n_on, mode="open_set", oracle_l1_events=all_ev)

            me = evaluate_three_level_results(off_d, on_d, o1, o2, [None] * n_off, on1, on2, [None] * n_on, raw_vecs)
            mo = evaluate_three_level_results(off_d, on_d, oo1, oo2, [None] * n_off, oon1, oon2, [None] * n_on, raw_vecs)["level2_subtopics"]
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
            per_ds[ds_name][spec] = row
            _, l2_ok_o = online_strict_correctness(off_d, on_d, oo1, oo2, oon1, oon2)
            _, l2_ok_e = online_strict_correctness(off_d, on_d, o1, o2, on1, on2)
            mo_arr = np.array(l2_ok_o, dtype=np.int64)
            me_arr = np.array(l2_ok_e, dtype=np.int64)
            assert abs(float(mo_arr.mean()) - row["ORA_Hyb"]) < 1e-9
            assert abs(float(me_arr.mean()) - row["E2E_Hyb"]) < 1e-9
            pooled_mo[spec].append(mo_arr)
            pooled_me[spec].append(me_arr)
            pooled_po[spec].append(oon2 + offset)
            pooled_pe[spec].append(on2 + offset)

        print(f"  Completed all {len(all_specs)} operator variants on {ds_name}.", flush=True)

    # Macro-averages & Pooled Significance vs PRMA_Ours (N_on = 2,682)
    macro_avg: Dict[str, Dict[str, float]] = {}
    pooled_sig: Dict[str, Any] = {}
    pm_o = np.concatenate(pooled_mo["PRMA_Ours"])
    pm_e = np.concatenate(pooled_me["PRMA_Ours"])
    pp_o = np.concatenate(pooled_po["PRMA_Ours"])
    pp_e = np.concatenate(pooled_pe["PRMA_Ours"])

    for spec in all_specs:
        macro_avg[spec] = {
            k: round(float(np.mean([per_ds[d][spec][k] for d in dss])), 4)
            for k in ["E2E_NMI", "E2E_ARI", "E2E_Pur", "E2E_Hyb", "ORA_NMI", "ORA_ARI", "ORA_Pur", "ORA_Hyb"]
        }
        if spec != "PRMA_Ours":
            so = paired_significance(pm_o, np.concatenate(pooled_mo[spec]), pooled_gt, pp_o, np.concatenate(pooled_po[spec]))
            se = paired_significance(pm_e, np.concatenate(pooled_me[spec]), pooled_gt, pp_e, np.concatenate(pooled_pe[spec]))
            pooled_sig[spec] = {"ORA": so, "E2E": se}

    # Best-param picks per sweep group
    best_1a_ora = max(specs_1a, key=lambda s: macro_avg[s]["ORA_Hyb"])
    best_1a_e2e = max(specs_1a, key=lambda s: macro_avg[s]["E2E_Hyb"])
    best_1b_ora = max(specs_1b, key=lambda s: macro_avg[s]["ORA_Hyb"])
    best_1b_e2e = max(specs_1b, key=lambda s: macro_avg[s]["E2E_Hyb"])
    best_2_ora = max(specs_2, key=lambda s: macro_avg[s]["ORA_Hyb"])
    best_2_e2e = max(specs_2, key=lambda s: macro_avg[s]["E2E_Hyb"])

    out = {
        "datasets": per_ds,
        "macro_avg": macro_avg,
        "pooled_significance_vs_prma": pooled_sig,
        "best_per_sweep": {
            "1a_best_ora_hyb": best_1a_ora,
            "1a_best_e2e_hyb": best_1a_e2e,
            "1b_best_ora_hyb": best_1b_ora,
            "1b_best_e2e_hyb": best_1b_e2e,
            "2_best_ora_hyb": best_2_ora,
            "2_best_e2e_hyb": best_2_e2e,
        },
    }
    dst = RESULTS_DIR / "supp_operator_alternatives_3bench.json"
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print full crisp summary
    def _p(spec: str) -> None:
        m = macro_avg[spec]
        if spec == "PRMA_Ours":
            ps = "REF"
        else:
            so, se = pooled_sig[spec]["ORA"], pooled_sig[spec]["E2E"]
            ps = f"ORA {so['hyb_diff']*100:+5.2f}% (p={so['mcnemar_p']:.2e}) | E2E {se['hyb_diff']*100:+5.2f}% (p={se['mcnemar_p']:.2e})"
        print(
            f"  {spec:26s} | E2E(ARI={m['E2E_ARI']:.3f}, Hyb={m['E2E_Hyb']*100:5.2f}%) | "
            f"ORA(ARI={m['ORA_ARI']:.3f}, Hyb={m['ORA_Hyb']*100:5.2f}%) | {ps}",
            flush=True,
        )

    print("\n================ REFERENCE ================", flush=True)
    _p("PRMA_Ours")
    print(f"\n================ GROUP 1a: MATRIX INTERPOLATION (best ORA={best_1a_ora}, best E2E={best_1a_e2e}) ================", flush=True)
    for s in specs_1a:
        _p(s)
    print(f"\n================ GROUP 1b: FEATURE SKIP-CONNECTION (best ORA={best_1b_ora}, best E2E={best_1b_e2e}) ================", flush=True)
    for s in specs_1b:
        _p(s)
    print(f"\n================ GROUP 2: HARD-SVD SPLIT (best ORA={best_2_ora}, best E2E={best_2_e2e}) ================", flush=True)
    for s in specs_2:
        _p(s)
    print("\n================ GROUP 3: ORTHOGONAL PROCRUSTES ================", flush=True)
    for s in specs_3:
        _p(s)
    print("\n================ GROUP 4: INPUT/TARGET DECOUPLING + SYMMETRIC MAHALANOBIS ================", flush=True)
    for s in specs_4:
        _p(s)
    print("\n================ GROUP 5: ONLINE PARENT-CENTROID SUBTRACTION ================", flush=True)
    for s in specs_5:
        _p(s)

    print(f"\nDone in {time.time()-t0:.1f}s -> saved to {dst}", flush=True)


if __name__ == "__main__":
    main()
