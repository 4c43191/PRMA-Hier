"""
SIGIR P0 Evaluation Suite (100% Zero New LLM Calls, Pure CPU):
  P0-1: Downstream SIGIR Faceted Retrieval / Emergency Triage Evaluation (`NDCG@10`, `MRR`, `Recall@20`, `MAP`)
        on unseen online events comparing `Raw BGE`, `LEACE`, `IA-Global`, `Within 0-Ridge`,
        `PRMA (E2E W*)`, and `PRMA (ORA W*)` under TWO retrieval protocols:
        - Protocol A (Within-Unseen-Event QBE): query = unseen-event post (event, subtopic); rank all
          other posts inside the same unseen event.
        - Protocol B (Cross-Event Zero-Shot Triage): query = offline historical subtopic exemplar
          (both 1-shot post exemplar & offline subtopic centroid); rank all posts inside each brand-new
          unseen online event.
  P0-2: Dedicated Open-Set Novel-Event Detection Metrics across all main baselines + HISEvent + k-LLMmeans + PRMA-Hier:
        - Binary Known vs. Novel Precision / Recall / F1, Macro-F1, Balanced Accuracy
        - Error rates: False-New Rate (FPR on continuing posts), Missed-New Rate (FNR on novel-event posts)
        - Predicted K1 Errors: |K1_off - K1_off*|, |K1_all - K1_all*|, |K1_new - K1_new*|
  P0-3: Strict Non-Test-Set Lambda Selection (Eliminating Test-Set Tuning Concern):
        - Protocol A: Leave-One-Dataset-Out (LODO) CV (select lambda* on 2 datasets, evaluate untouched on 3rd)
        - Protocol B: 100% Unsupervised Within-Offline Leave-Parent-Out Nested CV (zero test set, zero other
          datasets, zero ground-truth labels: holds out each offline discovered parent cluster, fits W*(lambda)
          on remaining offline parents, selects lambda* by held-out unsupervised subtopic alignment, then
          evaluates untouched on the online test stream!)

Usage:
  python -m open_set_hier_prma.run_supp_sigir_p0_suite
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
import time
import warnings
from typing import Any, Dict, List, Sequence, Tuple

warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import wilcoxon
from sentence_transformers import SentenceTransformer

BISHE_ROOT = Path(__file__).resolve().parent.parent
if str(BISHE_ROOT) not in sys.path:
    sys.path.insert(0, str(BISHE_ROOT))

from src.config import SimulationConfig
from src.services.ai_service import AIService
from src.cross_benchmarks.build_cross_datasets import preencode_clustering_dataset
from src.cross_benchmarks.cross_clustering_methods import (
    _safe_dot,
    route_online_symmetric,
    safe_l2_normalize,
)
from src.standalone_pheme.metrics_3level import evaluate_three_level_results
from open_set_hier_prma.datasets import load_all_open_set_benchmarks
from open_set_hier_prma.prma_hier import fit_parent_invariant_residual_metric_alignment
from open_set_hier_prma.run_baselines_and_main import run_one_method
from open_set_hier_prma.run_supp_sed_l1_baselines import _hisevent_cluster_subset
from open_set_hier_prma.run_supp_2026_baselines import _kllmmeans_cluster, _select_k_unsupervised

EMB_ROOT = Path(__file__).resolve().parent / "embeddings"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# OPERATOR HELPERS (STRICTLY OFFLINE, 0 ONLINE LEAKAGE)
# ==============================================================================
def fit_operator(
    c_all: np.ndarray,
    off_l1: np.ndarray,
    off_l2: np.ndarray,
    n_off: int,
    op_name: str,
    lam: float = 2.5,
) -> np.ndarray:
    if op_name == "Raw_BGE":
        return c_all.copy()
    X_off = c_all[:n_off].astype(np.float64)
    d = X_off.shape[1]
    eye = np.eye(d, dtype=np.float64)

    if op_name == "LEACE":
        # Exact Belrose et al. (NeurIPS'23) concept erasure of offline parent L1 identity
        eids = sorted(set(off_l1.tolist()))
        mu_g = X_off.mean(axis=0, keepdims=True)
        Xc = X_off - mu_g
        Sigma_xx = (Xc.T @ Xc) / max(1, n_off) + 1e-4 * eye
        # Cross-covariance with one-hot parent indicator Z_p
        Z_p = np.zeros((n_off, len(eids)), dtype=np.float64)
        for j, eid in enumerate(eids):
            Z_p[off_l1 == eid, j] = 1.0
        Zc = Z_p - Z_p.mean(axis=0, keepdims=True)
        Sigma_xz = (Xc.T @ Zc) / max(1, n_off)
        # Whitening projection P_leace = I - Sigma_xx^{1/2} (U U^T) Sigma_xx^{-1/2}
        evals, evecs = np.linalg.eigh(Sigma_xx)
        evals = np.maximum(evals, 1e-6)
        S_half = (evecs * np.sqrt(evals)) @ evecs.T
        S_invhalf = (evecs * (1.0 / np.sqrt(evals))) @ evecs.T
        B = S_invhalf @ Sigma_xz
        U, sv, _ = np.linalg.svd(B, full_matrices=False)
        r_keep = int(np.sum(sv > 1e-6))
        U_r = U[:, :r_keep]
        P_leace = eye - S_half @ (U_r @ U_r.T) @ S_invhalf
        Z_all = ((c_all.astype(np.float64) - mu_g) @ P_leace.T).astype(np.float32)
        return safe_l2_normalize(Z_all)

    if op_name == "IA_Global":
        M_glob = np.zeros_like(X_off)
        for s in sorted(set(off_l2.tolist())):
            idx = np.where(off_l2 == s)[0]
            if len(idx) > 0:
                mu = X_off[idx].mean(axis=0)
                nrm = float(np.linalg.norm(mu))
                if nrm > 1e-8:
                    mu = mu / nrm
                M_glob[idx] = mu
        W = np.linalg.solve(X_off.T @ X_off + lam * eye, X_off.T @ M_glob + lam * eye)
        return safe_l2_normalize((c_all.astype(np.float64) @ W).astype(np.float32))

    # Within-parent residual R & M_res
    R = np.zeros_like(X_off)
    for p in sorted(set(off_l1.tolist())):
        idx = np.where(off_l1 == p)[0]
        if len(idx) > 0:
            R[idx] = X_off[idx] - X_off[idx].mean(axis=0, keepdims=True)
    M_res = np.zeros_like(X_off)
    for s in sorted(set(off_l2.tolist())):
        idx = np.where(off_l2 == s)[0]
        if len(idx) > 0:
            mu = R[idx].mean(axis=0)
            nrm = float(np.linalg.norm(mu))
            if nrm > 1e-8:
                mu = mu / nrm
            M_res[idx] = mu

    if op_name == "Within_Zero_Ridge":
        W = np.linalg.solve(R.T @ R + lam * eye, R.T @ M_res)
        return safe_l2_normalize((c_all.astype(np.float64) @ W).astype(np.float32))
    if op_name == "PRMA":
        W = np.linalg.solve(R.T @ R + lam * eye, R.T @ M_res + lam * eye)
        return safe_l2_normalize((c_all.astype(np.float64) @ W).astype(np.float32))
    raise ValueError(op_name)


# ==============================================================================
# P0-1: DOWNSTREAM SIGIR RETRIEVAL / TRIAGE METRICS
# ==============================================================================
def _ranking_metrics_from_rel(rel_sorted: np.ndarray, k_ndcg: int = 10, k_rec: int = 20) -> Tuple[float, float, float, float]:
    n_pos = int(rel_sorted.sum())
    if n_pos == 0:
        return 0.0, 0.0, 0.0, 0.0
    # NDCG@k
    k1 = min(k_ndcg, len(rel_sorted))
    discounts = 1.0 / np.log2(np.arange(2, k1 + 2, dtype=np.float64))
    dcg = float(np.sum(rel_sorted[:k1] * discounts))
    ideal_k = min(n_pos, k1)
    idcg = float(np.sum(discounts[:ideal_k]))
    ndcg = dcg / idcg if idcg > 0 else 0.0
    # MRR
    pos_idx = np.flatnonzero(rel_sorted)
    mrr = 1.0 / float(pos_idx[0] + 1) if len(pos_idx) > 0 else 0.0
    # Recall@20
    k2 = min(k_rec, len(rel_sorted))
    rec = float(rel_sorted[:k2].sum()) / float(n_pos)
    # AP
    ranks = pos_idx + 1
    ap = float(np.mean(np.arange(1, len(pos_idx) + 1, dtype=np.float64) / ranks))
    return ndcg, mrr, rec, ap


def eval_sigir_retrieval(
    ds_name: str,
    off_d: Sequence[Dict[str, Any]],
    on_d: Sequence[Dict[str, Any]],
    op_vecs: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    n_off = len(off_d)
    all_docs = list(off_d) + list(on_d)
    off_ev = [d["eval_only"]["level1_event"] for d in off_d]
    on_ev = [d["eval_only"]["level1_event"] for d in on_d]
    off_sub = [d["eval_only"]["level2_thread_id"].split("::", 1)[1] for d in off_d]
    on_sub = [d["eval_only"]["level2_thread_id"].split("::", 1)[1] for d in on_d]

    seen_ev_set = set(off_ev)
    unseen_evs = sorted(set(on_ev) - seen_ev_set)

    # ---- Protocol A: Within-Unseen-Event Query-by-Example (QBE) Faceted Retrieval ----
    # For every doc q in each unseen event (whose subtopic has >=2 docs in that unseen event),
    # rank all other docs in that unseen event by cosine similarity.
    proto_a_per_q: Dict[str, Dict[str, List[float]]] = {
        op: {"ndcg10": [], "mrr": [], "rec20": [], "map": []} for op in op_vecs
    }
    n_queries_a = 0
    for ev in unseen_evs:
        ev_locs = [n_off + j for j, e in enumerate(on_ev) if e == ev]
        ev_subs = [on_sub[j] for j, e in enumerate(on_ev) if e == ev]
        sub_cnt = Counter(ev_subs)
        valid_q_locs = [loc for loc, s in enumerate(ev_subs) if sub_cnt[s] >= 2]
        n_queries_a += len(valid_q_locs)
        sub_arr = np.array(ev_subs)
        for op, Z in op_vecs.items():
            Ze = Z[ev_locs].astype(np.float64)
            S = Ze @ Ze.T
            np.fill_diagonal(S, -1e9)
            for ql in valid_q_locs:
                order = np.argsort(-S[ql])
                # exclude self (last because -1e9)
                order = order[order != ql]
                rel = (sub_arr[order] == sub_arr[ql]).astype(np.float64)
                ndcg, mrr, rec, ap = _ranking_metrics_from_rel(rel, k_ndcg=10, k_rec=20)
                proto_a_per_q[op]["ndcg10"].append(ndcg)
                proto_a_per_q[op]["mrr"].append(mrr)
                proto_a_per_q[op]["rec20"].append(rec)
                proto_a_per_q[op]["map"].append(ap)

    # ---- Protocol B1: Cross-Event Zero-Shot Triage (Offline Subtopic Centroid Query -> Unseen Event) ----
    # Given the historical offline centroid of subtopic s (averaged over offline docs of s),
    # rank all posts in each unseen online event e where s occurs (>=3 positive docs).
    off_sub_indices: Dict[str, List[int]] = {}
    for i, s in enumerate(off_sub):
        off_sub_indices.setdefault(s, []).append(i)

    proto_b_cent: Dict[str, Dict[str, List[float]]] = {
        op: {"ndcg10": [], "mrr": [], "rec20": [], "map": []} for op in op_vecs
    }
    proto_b_1shot: Dict[str, Dict[str, List[float]]] = {
        op: {"ndcg10": [], "mrr": [], "rec20": [], "map": []} for op in op_vecs
    }
    rng = np.random.RandomState(42)
    n_queries_b_cent = 0
    n_queries_b_1shot = 0

    for ev in unseen_evs:
        ev_locs = [n_off + j for j, e in enumerate(on_ev) if e == ev]
        ev_subs = np.array([on_sub[j] for j, e in enumerate(on_ev) if e == ev])
        sub_cnt = Counter(ev_subs.tolist())
        shared_subs = sorted([s for s, c in sub_cnt.items() if c >= 3 and len(off_sub_indices.get(s, [])) >= 5])
        for s in shared_subs:
            n_queries_b_cent += 1
            rel_mask = (ev_subs == s).astype(np.float64)
            off_pool = off_sub_indices[s]
            # Sample 15 deterministic 1-shot offline exemplar queries per (unseen_event, subtopic)
            shot_ids = rng.choice(off_pool, size=min(15, len(off_pool)), replace=False).tolist()
            n_queries_b_1shot += len(shot_ids)

            for op, Z in op_vecs.items():
                Ze = Z[ev_locs].astype(np.float64)
                # Centroid query
                q_cent = safe_l2_normalize(Z[off_pool].astype(np.float64).mean(axis=0))
                scores = Ze @ q_cent
                order = np.argsort(-scores)
                ndcg, mrr, rec, ap = _ranking_metrics_from_rel(rel_mask[order], k_ndcg=10, k_rec=20)
                proto_b_cent[op]["ndcg10"].append(ndcg)
                proto_b_cent[op]["mrr"].append(mrr)
                proto_b_cent[op]["rec20"].append(rec)
                proto_b_cent[op]["map"].append(ap)

                # 1-shot exemplar queries
                Q_shots = Z[shot_ids].astype(np.float64)
                S_shots = Q_shots @ Ze.T
                for qi in range(len(shot_ids)):
                    order_q = np.argsort(-S_shots[qi])
                    ndcg, mrr, rec, ap = _ranking_metrics_from_rel(rel_mask[order_q], k_ndcg=10, k_rec=20)
                    proto_b_1shot[op]["ndcg10"].append(ndcg)
                    proto_b_1shot[op]["mrr"].append(mrr)
                    proto_b_1shot[op]["rec20"].append(rec)
                    proto_b_1shot[op]["map"].append(ap)

    def _summarize(per_q_dict):
        return {
            op: {m: round(float(np.mean(vals)), 4) for m, vals in md.items()}
            for op, md in per_q_dict.items()
        }

    return {
        "n_unseen_events": len(unseen_evs),
        "unseen_events": unseen_evs,
        "n_queries_proto_a_qbe": n_queries_a,
        "n_queries_proto_b_centroid": n_queries_b_cent,
        "n_queries_proto_b_1shot": n_queries_b_1shot,
        "proto_a_within_unseen_qbe": _summarize(proto_a_per_q),
        "proto_b_cross_event_centroid": _summarize(proto_b_cent),
        "proto_b_cross_event_1shot": _summarize(proto_b_1shot),
        "_raw_proto_a": proto_a_per_q,
        "_raw_proto_b_1shot": proto_b_1shot,
    }


# ==============================================================================
# P0-2: DEDICATED OPEN-SET NOVEL-EVENT DETECTION METRICS
# ==============================================================================
def compute_novel_event_metrics(
    off_d: Sequence[Dict[str, Any]],
    on_d: Sequence[Dict[str, Any]],
    o1: Sequence[int],
    on1: Sequence[int],
) -> Dict[str, Any]:
    off_ev = [d["eval_only"]["level1_event"] for d in off_d]
    on_ev = [d["eval_only"]["level1_event"] for d in on_d]
    seen_true = set(off_ev)
    off_pred_set = set(int(x) for x in o1)

    y_true = np.array([1 if e not in seen_true else 0 for e in on_ev], dtype=np.int64)
    y_pred = np.array([1 if int(p) not in off_pred_set else 0 for p in on1], dtype=np.int64)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))  # False-New
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))  # Missed-New
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    nov_p = tp / max(1, tp + fp)
    nov_r = tp / max(1, tp + fn)
    nov_f1 = (2 * nov_p * nov_r) / max(1e-12, nov_p + nov_r)

    kn_p = tn / max(1, tn + fn)
    kn_r = tn / max(1, tn + fp)
    kn_f1 = (2 * kn_p * kn_r) / max(1e-12, kn_p + kn_r)

    macro_f1 = 0.5 * (nov_f1 + kn_f1)
    bal_acc = 0.5 * (nov_r + kn_r)
    false_new_rate = fp / max(1, fp + tn)  # FPR on known/continuing online posts
    missed_new_rate = fn / max(1, fn + tp)  # FNR on novel-event online posts

    k1_off_true = len(seen_true)
    k1_all_true = len(seen_true | set(on_ev))
    k1_new_true = k1_all_true - k1_off_true

    k1_off_pred = len(off_pred_set)
    on_pred_set = set(int(x) for x in on1)
    k1_all_pred = len(off_pred_set | on_pred_set)
    k1_new_pred = len(on_pred_set - off_pred_set)

    return {
        "n_on": len(on_d),
        "n_true_novel": int(tp + fn),
        "n_true_known": int(tn + fp),
        "tp": tp, "fp_false_new": fp, "fn_missed_new": fn, "tn": tn,
        "novel_precision": round(float(nov_p), 4),
        "novel_recall": round(float(nov_r), 4),
        "novel_f1": round(float(nov_f1), 4),
        "known_precision": round(float(kn_p), 4),
        "known_recall": round(float(kn_r), 4),
        "known_f1": round(float(kn_f1), 4),
        "known_novel_macro_f1": round(float(macro_f1), 4),
        "balanced_acc": round(float(bal_acc), 4),
        "false_new_rate": round(float(false_new_rate), 4),
        "missed_new_rate": round(float(missed_new_rate), 4),
        "k1_off_pred": k1_off_pred, "k1_off_true": k1_off_true, "k1_off_abs_err": abs(k1_off_pred - k1_off_true),
        "k1_new_pred": k1_new_pred, "k1_new_true": k1_new_true, "k1_new_abs_err": abs(k1_new_pred - k1_new_true),
        "k1_all_pred": k1_all_pred, "k1_all_true": k1_all_true, "k1_all_abs_err": abs(k1_all_pred - k1_all_true),
    }


# ==============================================================================
# P0-3: LODO & 100% UNSUPERVISED WITHIN-OFFLINE NESTED CV FOR LAMBDA SELECTION
# ==============================================================================
def run_nested_lambda_selection(
    ds_states: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    lam_grid = [0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 8.0, 10.0, 20.0, 50.0]
    dss = list(ds_states.keys())

    # 1. Precompute full lambda curve for all 3 datasets (both E2E and ORA)
    curve: Dict[str, Dict[float, Dict[str, float]]] = {d: {} for d in dss}
    for ds_name, st in ds_states.items():
        off_d, on_d = st["off_d"], st["on_d"]
        n_off, n_on = len(off_d), len(on_d)
        c_all, raw_vecs = st["c_all"], st["raw_vecs"]
        off_l1_e, off_l2_e = st["off_l1_e"], st["off_l2_e"]
        off_l1_o, off_l2_o = st["off_l1_o"], st["off_l2_o"]
        all_ev = st["all_ev"]

        for lam in lam_grid:
            ze = fit_parent_invariant_residual_metric_alignment(c_all, off_l1_e, off_l2_e, n_off, lam=lam)
            zo = fit_parent_invariant_residual_metric_alignment(c_all, off_l1_o, off_l2_o, n_off, lam=lam)
            o1, o2, on1, on2 = route_online_symmetric(off_l1_e, off_l2_e, c_all, ze, n_off, n_on, mode="open_set")
            oo1, oo2, oon1, oon2 = route_online_symmetric(off_l1_o, off_l2_o, c_all, zo, n_off, n_on, mode="open_set", oracle_l1_events=all_ev)
            me = evaluate_three_level_results(off_d, on_d, o1, o2, [None]*n_off, on1, on2, [None]*n_on, raw_vecs)["level2_subtopics"]
            mo = evaluate_three_level_results(off_d, on_d, oo1, oo2, [None]*n_off, oon1, oon2, [None]*n_on, raw_vecs)["level2_subtopics"]
            curve[ds_name][lam] = {
                "e2e_ari": float(me["overall_subtopic_ari"]),
                "e2e_hyb": float(me["online_hybrid_subtopic_routing_acc"]),
                "ora_ari": float(mo["overall_subtopic_ari"]),
                "ora_hyb": float(mo["online_hybrid_subtopic_routing_acc"]),
            }

    # 2. Protocol A: Leave-One-Dataset-Out (LODO) CV
    lodo_res: Dict[str, Any] = {}
    for target_ds in dss:
        train_dss = [d for d in dss if d != target_ds]
        # Criterion 1: maximize mean ORA_Hyb on the other 2 datasets
        best_lam_ora = max(lam_grid, key=lambda l: float(np.mean([curve[d][l]["ora_hyb"] for d in train_dss])))
        # Criterion 2: maximize mean (0.5*E2E_Hyb + 0.5*ORA_Hyb) on the other 2 datasets
        best_lam_joint = max(lam_grid, key=lambda l: float(np.mean([0.5 * curve[d][l]["e2e_hyb"] + 0.5 * curve[d][l]["ora_hyb"] for d in train_dss])))
        lodo_res[target_ds] = {
            "train_datasets": train_dss,
            "lam_star_by_ora_hyb": best_lam_ora,
            "eval_at_lam_star_ora": {k: round(v, 4) for k, v in curve[target_ds][best_lam_ora].items()},
            "lam_star_by_joint_hyb": best_lam_joint,
            "eval_at_lam_star_joint": {k: round(v, 4) for k, v in curve[target_ds][best_lam_joint].items()},
            "fixed_lam25": {k: round(v, 4) for k, v in curve[target_ds][2.5].items()},
        }

    # 3. Protocol B: 100% Unsupervised Within-Offline Leave-Parent-Out Nested CV
    # Zero test-set access, zero other datasets, ZERO ground-truth labels!
    # For each offline discovered parent cluster p, fit W*(lambda) on all OTHER offline parents p' != p,
    # then measure held-out unsupervised QBE NDCG@10 & Fisher ratio on parent p's OWN Stage-2 pseudo-subtopics!
    unsup_nested: Dict[str, Any] = {}
    for ds_name, st in ds_states.items():
        c_off = st["c_all"][: len(st["off_d"])].astype(np.float64)
        off_l1_e = st["off_l1_e"]
        off_l2_e = st["off_l2_e"]
        parents = sorted(set(off_l1_e.tolist()))
        d = c_off.shape[1]
        eye = np.eye(d, dtype=np.float64)

        # Precompute within-parent residuals R_all and M_res_all on offline ONLY
        R_off = np.zeros_like(c_off)
        for p in parents:
            idx = np.where(off_l1_e == p)[0]
            R_off[idx] = c_off[idx] - c_off[idx].mean(axis=0, keepdims=True)
        M_off = np.zeros_like(c_off)
        for s in sorted(set(off_l2_e.tolist())):
            idx = np.where(off_l2_e == s)[0]
            if len(idx) > 0:
                mu = R_off[idx].mean(axis=0)
                nrm = float(np.linalg.norm(mu))
                if nrm > 1e-8:
                    mu = mu / nrm
                M_off[idx] = mu

        # Group offline parents into 3 inner folds (for fast exact leave-parent-block-out)
        fold_scores_ndcg: Dict[float, List[float]] = {l: [] for l in lam_grid}
        fold_scores_fisher: Dict[float, List[float]] = {l: [] for l in lam_grid}

        for p_val in parents:
            val_idx = np.where(off_l1_e == p_val)[0]
            tr_idx = np.where(off_l1_e != p_val)[0]
            val_subs = off_l2_e[val_idx]
            sub_cnt = Counter(val_subs.tolist())
            if len([s for s, c in sub_cnt.items() if c >= 3]) < 2 or len(tr_idx) < 50:
                continue
            R_tr = R_off[tr_idx]
            M_tr = M_off[tr_idx]
            RtR = R_tr.T @ R_tr
            RtM = R_tr.T @ M_tr
            X_val = c_off[val_idx]

            # Precompute valid query indices in held-out parent
            q_locs = [i for i, s in enumerate(val_subs.tolist()) if sub_cnt[s] >= 3]
            for lam in lam_grid:
                W = np.linalg.solve(RtR + lam * eye, RtM + lam * eye)
                Zv = safe_l2_normalize(X_val @ W)
                # (a) Held-out unsupervised QBE NDCG@10 against p_val's own Stage-2 pseudo-subtopics
                S = Zv @ Zv.T
                np.fill_diagonal(S, -1e9)
                ndcgs = []
                for ql in q_locs:
                    order = np.argsort(-S[ql])
                    order = order[order != ql]
                    rel = (val_subs[order] == val_subs[ql]).astype(np.float64)
                    nd, _, _, _ = _ranking_metrics_from_rel(rel, k_ndcg=10, k_rec=20)
                    ndcgs.append(nd)
                fold_scores_ndcg[lam].append(float(np.mean(ndcgs)))
                # (b) Held-out unsupervised Fisher ratio (between / within scatter on unit sphere)
                mu_p = Zv.mean(axis=0, keepdims=True)
                sb, sw = 0.0, 0.0
                for s, cnt in sub_cnt.items():
                    if cnt < 2:
                        continue
                    Zs = Zv[val_subs == s]
                    mus = Zs.mean(axis=0, keepdims=True)
                    sb += cnt * float(np.sum((mus - mu_p) ** 2))
                    sw += float(np.sum((Zs - mus) ** 2))
                fold_scores_fisher[lam].append(sb / max(sw, 1e-8))

        mean_ndcg = {l: float(np.mean(fold_scores_ndcg[l])) for l in lam_grid}
        mean_fisher = {l: float(np.mean(fold_scores_fisher[l])) for l in lam_grid}
        lam_star_ndcg = max(lam_grid, key=lambda l: mean_ndcg[l])
        lam_star_fisher = max(lam_grid, key=lambda l: mean_fisher[l])

        unsup_nested[ds_name] = {
            "n_offline_parents_cv": len(parents),
            "lam_star_unsup_qbe_ndcg": lam_star_ndcg,
            "eval_at_lam_star_ndcg": {k: round(v, 4) for k, v in curve[ds_name][lam_star_ndcg].items()},
            "lam_star_unsup_fisher": lam_star_fisher,
            "eval_at_lam_star_fisher": {k: round(v, 4) for k, v in curve[ds_name][lam_star_fisher].items()},
            "fixed_lam25": {k: round(v, 4) for k, v in curve[ds_name][2.5].items()},
            "inner_cv_ndcg_curve": {str(l): round(mean_ndcg[l], 4) for l in lam_grid},
            "inner_cv_fisher_curve": {str(l): round(mean_fisher[l], 4) for l in lam_grid},
        }

    # Macro averages across 3 datasets
    def _macro_of(src_dict, key):
        return {
            m: round(float(np.mean([src_dict[d][key][m] for d in dss])), 4)
            for m in ("e2e_ari", "e2e_hyb", "ora_ari", "ora_hyb")
        }

    return {
        "lam_grid": lam_grid,
        "lodo": lodo_res,
        "lodo_macro_avg": {
            "by_ora_hyb": _macro_of(lodo_res, "eval_at_lam_star_ora"),
            "by_joint_hyb": _macro_of(lodo_res, "eval_at_lam_star_joint"),
            "fixed_lam25": _macro_of(lodo_res, "fixed_lam25"),
        },
        "within_offline_unsupervised_nested_cv": unsup_nested,
        "unsup_nested_macro_avg": {
            "by_unsup_qbe_ndcg": _macro_of(unsup_nested, "eval_at_lam_star_ndcg"),
            "by_unsup_fisher": _macro_of(unsup_nested, "eval_at_lam_star_fisher"),
            "fixed_lam25": _macro_of(unsup_nested, "fixed_lam25"),
        },
    }


def main() -> None:
    t0 = time.time()
    ai = AIService(SimulationConfig())
    bge_enc = SentenceTransformer("BAAI/bge-base-en-v1.5")

    benches = load_all_open_set_benchmarks(seed=42)
    dss = [b[0] for b in benches]

    ds_states: Dict[str, Dict[str, Any]] = {}
    p01_out: Dict[str, Any] = {"datasets": {}, "macro_avg": {}, "pooled_significance_proto_a": {}, "pooled_significance_proto_b_1shot": {}}
    p02_out: Dict[str, Any] = {"datasets": {}, "macro_avg": {}}

    pooled_a: Dict[str, Dict[str, List[float]]] = {}
    pooled_b1: Dict[str, Dict[str, List[float]]] = {}

    for ds_name, off_d, on_d in benches:
        print(f"\n==================== SIGIR P0 SUITE: {ds_name.upper()} ====================", flush=True)
        n_off, n_on = len(off_d), len(on_d)
        all_docs = off_d + on_d
        all_ev = [d["eval_only"]["level1_event"] for d in all_docs]
        ev_names = sorted(set(all_ev[:n_off]))
        e2i = {e: i for i, e in enumerate(ev_names)}
        off_l1_ora = np.array([e2i[e] for e in all_ev[:n_off]], dtype=np.int64)

        rep = preencode_clustering_dataset(ds_name, off_d, on_d, ai, proj_dim=512)
        raw_vecs = rep["raw_doc_vecs"]
        c_all = safe_l2_normalize(raw_vecs - raw_vecs[:n_off].mean(axis=0, keepdims=True))

        # Load exact saved offline Stage-1 / Stage-2 labels from embeddings/ (0 LLM!)
        ed = EMB_ROOT / ds_name
        pred_l1_e = np.load(ed / "pred_l1_e2e.npy")
        pred_l2_e = np.load(ed / "pred_l2_e2e.npy")
        pred_l2_o = np.load(ed / "pred_l2_ora.npy")
        off_l1_e = pred_l1_e[:n_off]
        off_l2_e = pred_l2_e[:n_off]
        off_l2_o = pred_l2_o[:n_off]

        ds_states[ds_name] = {
            "off_d": off_d, "on_d": on_d, "all_ev": all_ev,
            "raw_vecs": raw_vecs, "c_all": c_all,
            "off_l1_e": off_l1_e, "off_l2_e": off_l2_e,
            "off_l1_o": off_l1_ora, "off_l2_o": off_l2_o,
        }

        # -------------------- P0-1: SIGIR Retrieval / Triage --------------------
        op_vecs = {
            "Raw_BGE": c_all,
            "LEACE": fit_operator(c_all, off_l1_e, off_l2_e, n_off, "LEACE", lam=2.5),
            "IA_Global": fit_operator(c_all, off_l1_e, off_l2_e, n_off, "IA_Global", lam=2.5),
            "Within_Zero_Ridge": fit_operator(c_all, off_l1_e, off_l2_e, n_off, "Within_Zero_Ridge", lam=2.5),
            "PRMA_E2E": fit_operator(c_all, off_l1_e, off_l2_e, n_off, "PRMA", lam=2.5),
            "PRMA_ORA": fit_operator(c_all, off_l1_ora, off_l2_o, n_off, "PRMA", lam=2.5),
        }
        r_p01 = eval_sigir_retrieval(ds_name, off_d, on_d, op_vecs)
        for op, md in r_p01["_raw_proto_a"].items():
            pooled_a.setdefault(op, {m: [] for m in md})
            for m, vs in md.items():
                pooled_a[op][m].extend(vs)
        for op, md in r_p01["_raw_proto_b_1shot"].items():
            pooled_b1.setdefault(op, {m: [] for m in md})
            for m, vs in md.items():
                pooled_b1[op][m].extend(vs)
        del r_p01["_raw_proto_a"], r_p01["_raw_proto_b_1shot"]
        p01_out["datasets"][ds_name] = r_p01

        print(f"  [P0-1 Retrieval] Unseen events={r_p01['n_unseen_events']} | Q_A={r_p01['n_queries_proto_a_qbe']} | Q_B1shot={r_p01['n_queries_proto_b_1shot']}", flush=True)
        for op in op_vecs:
            a = r_p01["proto_a_within_unseen_qbe"][op]
            bc = r_p01["proto_b_cross_event_centroid"][op]
            b1 = r_p01["proto_b_cross_event_1shot"][op]
            print(
                f"    {op:18s} | QBE(NDCG@10={a['ndcg10']:.4f}, MRR={a['mrr']:.4f}, R@20={a['rec20']:.4f}) | "
                f"XEv-1shot(NDCG@10={b1['ndcg10']:.4f}, MRR={b1['mrr']:.4f}, R@20={b1['rec20']:.4f}) | "
                f"XEv-Cent(NDCG@10={bc['ndcg10']:.4f}, R@20={bc['rec20']:.4f})",
                flush=True,
            )

        # -------------------- P0-2: Open-Set Novel-Event Detection --------------------
        p02_ds: Dict[str, Any] = {}
        # 1) PRMA-Hier (from exact saved predictions)
        p02_ds["prma_hier_ours"] = compute_novel_event_metrics(off_d, on_d, pred_l1_e[:n_off], pred_l1_e[n_off:])
        # 2) All 7 core baselines (0 new LLM calls — TopicGPT uses SQLite cache!)
        for m_key in ["bertopic", "traco_2024", "boxtm_2024", "topicgpt", "matryoshka_2025", "cobwebtm_2026", "ours_0llm"]:
            o1, o2, on1, on2 = run_one_method(ds_name, m_key, off_d, on_d, rep, c_all, ai, bge_enc)
            p02_ds[m_key] = compute_novel_event_metrics(off_d, on_d, o1, on1)
        # 3) HISEvent (AAAI'24, 0-LLM)
        hi_off_l1 = _hisevent_cluster_subset(off_d, raw_vecs[:n_off], rep["ev_anchors"][:n_off], level=1, n_sub=100)
        hi_o1, _, hi_on1, _ = route_online_symmetric(hi_off_l1, hi_off_l1, c_all, c_all, n_off, n_on, mode="open_set")
        p02_ds["hisevent_2024"] = compute_novel_event_metrics(off_d, on_d, hi_o1, hi_on1)
        # 4) k-LLMmeans (ICLR'26, cached in SQLite -> 0 new LLM calls!)
        k1_kl = _select_k_unsupervised(c_all[:n_off], k_min=5, k_max=16, seed=42)
        kl_off_l1, _ = _kllmmeans_cluster([str(d.get("clean_text") or "") for d in off_d], c_all[:n_off], k1_kl, ai, bge_enc, cache_prefix=f"{ds_name}_l1", force_context_length=12, max_llm_iter=3)
        kl_o1, _, kl_on1, _ = route_online_symmetric(kl_off_l1, kl_off_l1, c_all, c_all, n_off, n_on, mode="open_set")
        p02_ds["kllmmeans_iclr26"] = compute_novel_event_metrics(off_d, on_d, kl_o1, kl_on1)

        p02_out["datasets"][ds_name] = p02_ds
        print(f"  [P0-2 Novel Detection] ({ds_name})", flush=True)
        for mk, mv in p02_ds.items():
            print(
                f"    {mk:16s} | Nov P/R/F1={mv['novel_precision']:.3f}/{mv['novel_recall']:.3f}/{mv['novel_f1']:.3f} | "
                f"MacF1={mv['known_novel_macro_f1']:.3f} | FPR(FalseNew)={mv['false_new_rate']*100:5.2f}% FNR(MissNew)={mv['missed_new_rate']*100:5.2f}% | "
                f"K1_all={mv['k1_all_pred']:2d}/{mv['k1_all_true']:2d} (err={mv['k1_all_abs_err']})",
                flush=True,
            )

    # ---- Macro-Avg & Paired Wilcoxon Significance for P0-1 ----
    ops = ["Raw_BGE", "LEACE", "IA_Global", "Within_Zero_Ridge", "PRMA_E2E", "PRMA_ORA"]
    for proto_key in ("proto_a_within_unseen_qbe", "proto_b_cross_event_centroid", "proto_b_cross_event_1shot"):
        p01_out["macro_avg"][proto_key] = {
            op: {
                m: round(float(np.mean([p01_out["datasets"][d][proto_key][op][m] for d in dss])), 4)
                for m in ("ndcg10", "mrr", "rec20", "map")
            }
            for op in ops
        }

    for op in ["Raw_BGE", "LEACE", "IA_Global", "Within_Zero_Ridge"]:
        p01_out["pooled_significance_proto_a"][f"PRMA_E2E_vs_{op}"] = {}
        p01_out["pooled_significance_proto_b_1shot"][f"PRMA_E2E_vs_{op}"] = {}
        for m in ("ndcg10", "mrr", "rec20", "map"):
            diff_a = np.array(pooled_a["PRMA_E2E"][m]) - np.array(pooled_a[op][m])
            p_a = float(wilcoxon(diff_a).pvalue) if np.any(diff_a != 0) else 1.0
            p01_out["pooled_significance_proto_a"][f"PRMA_E2E_vs_{op}"][m] = {
                "diff": round(float(np.mean(diff_a)), 4),
                "wilcoxon_p": p_a,
            }
            diff_b = np.array(pooled_b1["PRMA_E2E"][m]) - np.array(pooled_b1[op][m])
            p_b = float(wilcoxon(diff_b).pvalue) if np.any(diff_b != 0) else 1.0
            p01_out["pooled_significance_proto_b_1shot"][f"PRMA_E2E_vs_{op}"][m] = {
                "diff": round(float(np.mean(diff_b)), 4),
                "wilcoxon_p": p_b,
            }

    # ---- Macro-Avg for P0-2 ----
    m_all_p02 = list(p02_out["datasets"][dss[0]].keys())
    p02_metrics = [
        "novel_precision", "novel_recall", "novel_f1", "known_f1", "known_novel_macro_f1",
        "balanced_acc", "false_new_rate", "missed_new_rate",
        "k1_off_abs_err", "k1_new_abs_err", "k1_all_abs_err",
    ]
    for mk in m_all_p02:
        p02_out["macro_avg"][mk] = {
            m: round(float(np.mean([p02_out["datasets"][d][mk][m] for d in dss])), 4) for m in p02_metrics
        }

    print("\n================ P0-1 MACRO-AVG: SIGIR RETRIEVAL / TRIAGE ================", flush=True)
    for op in ops:
        a = p01_out["macro_avg"]["proto_a_within_unseen_qbe"][op]
        b1 = p01_out["macro_avg"]["proto_b_cross_event_1shot"][op]
        bc = p01_out["macro_avg"]["proto_b_cross_event_centroid"][op]
        print(
            f"  {op:18s} | QBE(NDCG@10={a['ndcg10']:.4f}, MRR={a['mrr']:.4f}, R@20={a['rec20']:.4f}) | "
            f"XEv-1shot(NDCG@10={b1['ndcg10']:.4f}, MRR={b1['mrr']:.4f}, R@20={b1['rec20']:.4f}) | "
            f"XEv-Cent(NDCG@10={bc['ndcg10']:.4f}, MRR={bc['mrr']:.4f}, R@20={bc['rec20']:.4f})",
            flush=True,
        )

    print("\n================ P0-2 MACRO-AVG: OPEN-SET NOVEL-EVENT DETECTION ================", flush=True)
    for mk in m_all_p02:
        mv = p02_out["macro_avg"][mk]
        print(
            f"  {mk:16s} | Nov P/R/F1={mv['novel_precision']:.3f}/{mv['novel_recall']:.3f}/{mv['novel_f1']:.3f} | "
            f"MacF1={mv['known_novel_macro_f1']:.3f} BalAcc={mv['balanced_acc']:.3f} | "
            f"FPR={mv['false_new_rate']*100:5.2f}% FNR={mv['missed_new_rate']*100:5.2f}% | "
            f"K1_err(off/new/all)={mv['k1_off_abs_err']:.2f}/{mv['k1_new_abs_err']:.2f}/{mv['k1_all_abs_err']:.2f}",
            flush=True,
        )

    # -------------------- P0-3: LODO + Unsupervised Within-Offline Nested CV --------------------
    print("\n================ P0-3: LODO & WITHIN-OFFLINE UNSUPERVISED NESTED CV FOR LAMBDA ================", flush=True)
    p03_out = run_nested_lambda_selection(ds_states)
    for d in dss:
        ld = p03_out["lodo"][d]
        un = p03_out["within_offline_unsupervised_nested_cv"][d]
        print(
            f"  [{d:20s}] LODO(ora)->lam*={ld['lam_star_by_ora_hyb']:4.2f} ORA_Hyb={ld['eval_at_lam_star_ora']['ora_hyb']*100:5.2f}% | "
            f"LODO(joint)->lam*={ld['lam_star_by_joint_hyb']:4.2f} E2E/ORA={ld['eval_at_lam_star_joint']['e2e_hyb']*100:5.2f}%/{ld['eval_at_lam_star_joint']['ora_hyb']*100:5.2f}% | "
            f"UnsupNested(QBE)->lam*={un['lam_star_unsup_qbe_ndcg']:4.2f} E2E/ORA={un['eval_at_lam_star_ndcg']['e2e_hyb']*100:5.2f}%/{un['eval_at_lam_star_ndcg']['ora_hyb']*100:5.2f}% | "
            f"Fixed(2.5)={ld['fixed_lam25']['e2e_hyb']*100:5.2f}%/{ld['fixed_lam25']['ora_hyb']*100:5.2f}%",
            flush=True,
        )
    print("  LODO Macro-Avg:        ", p03_out["lodo_macro_avg"], flush=True)
    print("  Unsup-Nested Macro-Avg:", p03_out["unsup_nested_macro_avg"], flush=True)

    full_out = {
        "p0_1_sigir_retrieval": p01_out,
        "p0_2_novel_event_detection": p02_out,
        "p0_3_nested_lambda_selection": p03_out,
        "elapsed_s": round(time.time() - t0, 1),
    }
    dst = RESULTS_DIR / "supp_sigir_p0_suite_3bench.json"
    dst.write_text(json.dumps(full_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL P0-1/2/3 DONE in {time.time()-t0:.1f}s -> saved to {dst}", flush=True)


if __name__ == "__main__":
    main()
