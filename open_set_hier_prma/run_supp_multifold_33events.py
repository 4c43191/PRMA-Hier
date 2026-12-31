"""
Experiment 1: Stage-3 Multi-Fold Leave-Events-Out Validation (K=33 Independent Unseen Events)
+ Chronological Split Ratio Sweep (`50/50, 60/40, 70/30, 80/20`) — 0 New LLM Calls!

Protocol A (Core — Event-Level Cross-Validation, K = 12 + 9 + 12 = 33 independent unseen events):
  - CrisisLexT26: 4 folds x 3 held-out events = 12 unseen events
  - CrisisNLP:    3 folds x 3 held-out events =  9 unseen events
  - HumAID:       4 folds x 3 held-out events = 12 unseen events
  - Strictly centers vectors ONLY on each fold's training events, fits all 6 Stage-3 operators with
    fixed lam=2.5 (Raw BGE, LEACE, Global Zero-Ridge, IA-Global, Within Zero-Ridge, PRMA) ONLY on
    training events, and evaluates zero-shot on the 3 completely held-out unseen events:
      * Per-fold & across-fold `mean ± std`: `ORA_ARI`, `ORA_Hyb`, `Unseen_Fisher`, `Unseen_Centroid_Cos`
      * Per-event (all K=33 events) scores + explicit negative-case / failure-event breakdown
      * K=33 event-level Two-Sided Paired Permutation Test (10,000 sign-flips) & Wilcoxon Signed-Rank Test
      * K=33 2x2 Factorial Main Effects (Within-Parent Centering C, Identity Anchoring A) & C x A Interaction p-values
  - Runs BOTH:
      (1) `protocol_A_cached_llm_pseudo`: 100% REAL cached LLM L2 pseudo-labels (`off_l2_o`) strictly
          on each fold's training-events that lie in the original offline split (ZERO GT L2 labels used in training!)
      (2) `protocol_A_symmetric_train_probe`: controlled Stage-3 operator probe using all training-fold
          events symmetrically (strictly training-events only, zero held-out leakage).

Protocol B (Chronological Split Ratio Sweep: `50/50, 60/40, 70/30, 80/20`):
  - Re-splits all 3 chronologically sorted benchmarks at 50/50, 60/40, 70/30, 80/20 (strictly training-prefix
    centering, fixed lam=2.5), evaluating all 6 operators on `ORA_ARI`, `ORA_Hyb`, `Unseen_Fisher`,
    `Unseen_Centroid_Cos` (for both cached-LLM pseudo-label track on 50/60/70 + oracle-prefix probe on 50/60/70/80).

Usage:
  python -m open_set_hier_prma.run_supp_multifold_33events
"""
from __future__ import annotations

from collections import defaultdict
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
    fit_leace_parent_erasure,
    fit_standard_ridge,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OPERATORS = [
    "Raw_BGE",
    "LEACE",
    "Ridge_Global",
    "IA_Global",
    "Ridge_WithinParent",
    "PRMA_Ours",
]


def _apply_operator(
    op_name: str,
    c_all: np.ndarray,
    train_l1: np.ndarray,
    train_l2: np.ndarray,
    n_train: int,
    lam: float = 2.5,
) -> np.ndarray:
    if op_name == "Raw_BGE":
        return c_all
    if op_name == "LEACE":
        return fit_leace_parent_erasure(c_all, train_l1, n_train, eps=1e-4)
    if op_name == "Ridge_Global":
        return fit_standard_ridge(c_all, train_l1, train_l2, n_train, within_parent=False, lam=lam)
    if op_name == "IA_Global":
        return fit_global_identity_anchored(c_all, train_l2, n_train, lam=lam)
    if op_name == "Ridge_WithinParent":
        return fit_standard_ridge(c_all, train_l1, train_l2, n_train, within_parent=True, lam=lam)
    if op_name == "PRMA_Ours":
        return fit_parent_invariant_residual_metric_alignment(c_all, train_l1, train_l2, n_train, lam=lam)
    raise ValueError(op_name)


def _event_geometry_metrics(Z_ev: np.ndarray, sub_labels: Sequence[str]) -> Dict[str, float]:
    """
    Compute per-unseen-event subtopic geometry metrics in aligned space Z_ev:
      - `unseen_fisher`: tr(S_B) / tr(S_W) (between-subtopic scatter / within-subtopic scatter, higher is better)
      - `unseen_centroid_cos`: mean off-diagonal cosine similarity between L2-normalized subtopic centroids (lower is better)
      - `unseen_intra_cos`: mean cosine similarity of docs to their own subtopic centroid (higher is better)
    """
    X = safe_l2_normalize(Z_ev.astype(np.float64))
    by_s: Dict[str, List[int]] = defaultdict(list)
    for i, s in enumerate(sub_labels):
        by_s[s].append(i)
    if len(by_s) < 2:
        return {"unseen_fisher": 0.0, "unseen_centroid_cos": 1.0, "unseen_intra_cos": 1.0}
    mu = X.mean(axis=0)
    ss_b, ss_w = 0.0, 0.0
    cents = []
    intra_vals = []
    for idxs in by_s.values():
        Xs = X[idxs]
        ms = Xs.mean(axis=0)
        ss_b += len(idxs) * float(np.sum((ms - mu) ** 2))
        ss_w += float(np.sum((Xs - ms) ** 2))
        cn = safe_l2_normalize(ms)
        cents.append(cn)
        intra_vals.extend((Xs @ cn).tolist())
    C = np.vstack(cents)
    S = C @ C.T
    k = C.shape[0]
    triu = S[np.triu_indices(k, k=1)]
    return {
        "unseen_fisher": float(ss_b / max(ss_w, 1e-12)),
        "unseen_centroid_cos": float(triu.mean()) if triu.size else 1.0,
        "unseen_intra_cos": float(np.mean(intra_vals)) if intra_vals else 0.0,
    }


def _paired_event_tests(diffs: np.ndarray, n_perm: int = 10000, seed: int = 42) -> Dict[str, Any]:
    """Two-sided exact/Monte-Carlo sign-flip permutation test + two-sided Wilcoxon signed-rank test on K events."""
    arr = np.asarray(diffs, dtype=np.float64)
    k = len(arr)
    obs = float(arr.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, k))
    perm_means = (signs * arr[None, :]).mean(axis=1)
    p_perm = float((np.sum(np.abs(perm_means) >= abs(obs) - 1e-12) + 1) / (n_perm + 1))

    nz = arr[np.abs(arr) > 1e-12]
    if len(nz) >= 3:
        try:
            p_wilc = float(wilcoxon(nz, alternative="two-sided").pvalue)
        except Exception:
            p_wilc = 1.0
    else:
        p_wilc = 1.0

    return {
        "k_events": int(k),
        "mean_diff": round(obs, 5),
        "std_diff": round(float(arr.std(ddof=1)) if k > 1 else 0.0, 5),
        "n_pos": int(np.sum(arr > 1e-12)),
        "n_neg": int(np.sum(arr < -1e-12)),
        "n_tie": int(np.sum(np.abs(arr) <= 1e-12)),
        "perm_p": p_perm,
        "wilcoxon_p": p_wilc,
    }


def _eval_split(
    train_docs: List[Dict[str, Any]],
    test_docs: List[Dict[str, Any]],
    raw_train: np.ndarray,
    raw_test: np.ndarray,
    train_l1_int: np.ndarray,
    train_l2_int: np.ndarray,
    lam: float = 2.5,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, Dict[str, float]]]]:
    """
    Fit all 6 operators strictly on `train_docs` (offline-only mean centering + lam=2.5),
    route `test_docs` under Oracle-L1 (`block_size=180`), and return:
      - split_metrics[op] = {ORA_ARI, ORA_Hyb, Unseen_Fisher, Unseen_Centroid_Cos, Unseen_Intra_Cos}
      - per_event_metrics[ev_name][op] = {n_docs, ORA_Hyb, ORA_ARI, Unseen_Fisher, Unseen_Centroid_Cos}
    """
    from sklearn.metrics import adjusted_rand_score

    n_tr, n_te = len(train_docs), len(test_docs)
    raw_concat = np.vstack([raw_train, raw_test]).astype(np.float32)
    c_all = safe_l2_normalize(raw_concat - raw_concat[:n_tr].mean(axis=0, keepdims=True))
    all_ev = [d["eval_only"]["level1_event"] for d in train_docs] + [d["eval_only"]["level1_event"] for d in test_docs]
    train_ev_set = set(all_ev[:n_tr])
    test_evs = [d["eval_only"]["level1_event"] for d in test_docs]
    test_subs = [d["eval_only"]["level2_thread_id"] for d in test_docs]
    unseen_evs = sorted(set(test_evs) - train_ev_set)

    split_metrics: Dict[str, Dict[str, float]] = {}
    per_event_metrics: Dict[str, Dict[str, Dict[str, float]]] = {ev: {} for ev in unseen_evs}

    for op in OPERATORS:
        Z_all = _apply_operator(op, c_all, train_l1_int, train_l2_int, n_tr, lam=lam)
        oo1, oo2, oon1, oon2 = route_online_symmetric(
            train_l1_int, train_l2_int, c_all, Z_all, n_tr, n_te, mode="open_set", oracle_l1_events=all_ev
        )
        mo = evaluate_three_level_results(
            train_docs, test_docs, oo1, oo2, [None] * n_tr, oon1, oon2, [None] * n_te, raw_concat
        )["level2_subtopics"]
        _, l2_ok = online_strict_correctness(train_docs, test_docs, oo1, oo2, oon1, oon2)
        ok_arr = np.array(l2_ok, dtype=np.float64)

        Z_te = Z_all[n_tr:]
        fish_list, cos_list, intra_list = [], [], []
        for ev in unseen_evs:
            idxs = [j for j, e in enumerate(test_evs) if e == ev]
            g = _event_geometry_metrics(Z_te[idxs], [test_subs[j] for j in idxs])
            fish_list.append(g["unseen_fisher"])
            cos_list.append(g["unseen_centroid_cos"])
            intra_list.append(g["unseen_intra_cos"])
            ev_ari = float(adjusted_rand_score([test_subs[j] for j in idxs], oon2[idxs]))
            per_event_metrics[ev][op] = {
                "n_docs": int(len(idxs)),
                "ORA_Hyb": float(ok_arr[idxs].mean()),
                "ORA_ARI": ev_ari,
                "Unseen_Fisher": g["unseen_fisher"],
                "Unseen_Centroid_Cos": g["unseen_centroid_cos"],
                "Unseen_Intra_Cos": g["unseen_intra_cos"],
            }

        split_metrics[op] = {
            "ORA_NMI": float(mo["overall_subtopic_nmi"]),
            "ORA_ARI": float(mo["overall_subtopic_ari"]),
            "ORA_Pur": float(mo["overall_subtopic_purity"]),
            "ORA_Hyb": float(mo["online_hybrid_subtopic_routing_acc"]),
            "Unseen_Fisher": float(np.mean(fish_list)) if fish_list else 0.0,
            "Unseen_Centroid_Cos": float(np.mean(cos_list)) if cos_list else 1.0,
            "Unseen_Intra_Cos": float(np.mean(intra_list)) if intra_list else 0.0,
        }
    return split_metrics, per_event_metrics


def _summarize_protocol_a(
    fold_records: Dict[str, List[Dict[str, Any]]],
    event_records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    dss = ["crisislext26_en_open", "crisisnlp_en_open", "humaid_en_open"]
    metrics = ["ORA_ARI", "ORA_Hyb", "Unseen_Fisher", "Unseen_Centroid_Cos"]

    per_ds_summary: Dict[str, Any] = {}
    all_folds_flat: List[Dict[str, Any]] = []
    for ds in dss:
        flist = fold_records[ds]
        all_folds_flat.extend(flist)
        ds_sum: Dict[str, Any] = {}
        for op in OPERATORS:
            ds_sum[op] = {
                f"{m}_mean": round(float(np.mean([f["metrics"][op][m] for f in flist])), 4)
                for m in metrics
            }
            for m in metrics:
                ds_sum[op][f"{m}_std"] = round(float(np.std([f["metrics"][op][m] for f in flist], ddof=1)), 4)
        per_ds_summary[ds] = ds_sum

    # Overall mean ± std across all 11 folds
    overall_11folds: Dict[str, Any] = {}
    for op in OPERATORS:
        overall_11folds[op] = {}
        for m in metrics:
            vals = [f["metrics"][op][m] for f in all_folds_flat]
            overall_11folds[op][f"{m}_mean"] = round(float(np.mean(vals)), 4)
            overall_11folds[op][f"{m}_std"] = round(float(np.std(vals, ddof=1)), 4)

    # K=33 event-level statistics, paired tests, 2x2 factorial effects & negative cases
    event_level_summary: Dict[str, Any] = {"k_events": len(event_records), "mean_std": {}, "pairwise_vs_prma": {}, "factorial_2x2": {}, "negative_cases_prma_vs_raw": [], "negative_cases_prma_vs_within_ridge": []}
    for op in OPERATORS:
        event_level_summary["mean_std"][op] = {}
        for m in metrics:
            vals = np.array([er["scores"][op][m] for er in event_records], dtype=np.float64)
            event_level_summary["mean_std"][op][f"{m}_mean"] = round(float(vals.mean()), 4)
            event_level_summary["mean_std"][op][f"{m}_std"] = round(float(vals.std(ddof=1)), 4)

    for op in OPERATORS:
        if op == "PRMA_Ours":
            continue
        event_level_summary["pairwise_vs_prma"][op] = {}
        for m in metrics:
            v_ours = np.array([er["scores"]["PRMA_Ours"][m] for er in event_records], dtype=np.float64)
            v_base = np.array([er["scores"][op][m] for er in event_records], dtype=np.float64)
            # For Unseen_Centroid_Cos lower is better, so report diff = ours - base (negative = improvement)
            event_level_summary["pairwise_vs_prma"][op][m] = _paired_event_tests(v_ours - v_base)

    # 2x2 Factorial: Centering (C) x Identity Anchoring (A)
    # y00=Ridge_Global, y01=IA_Global, y10=Ridge_WithinParent, y11=PRMA_Ours
    for m in metrics:
        y00 = np.array([er["scores"]["Ridge_Global"][m] for er in event_records], dtype=np.float64)
        y01 = np.array([er["scores"]["IA_Global"][m] for er in event_records], dtype=np.float64)
        y10 = np.array([er["scores"]["Ridge_WithinParent"][m] for er in event_records], dtype=np.float64)
        y11 = np.array([er["scores"]["PRMA_Ours"][m] for er in event_records], dtype=np.float64)
        eff_c = 0.5 * ((y11 + y10) - (y01 + y00))
        eff_a = 0.5 * ((y11 + y01) - (y10 + y00))
        eff_int = (y11 - y10) - (y01 - y00)
        event_level_summary["factorial_2x2"][m] = {
            "main_centering_C": _paired_event_tests(eff_c),
            "main_identity_anchor_A": _paired_event_tests(eff_a),
            "interaction_C_x_A": _paired_event_tests(eff_int),
        }

    # Explicit negative-case / failure-event lists
    for er in event_records:
        d_raw_hyb = er["scores"]["PRMA_Ours"]["ORA_Hyb"] - er["scores"]["Raw_BGE"]["ORA_Hyb"]
        d_raw_ari = er["scores"]["PRMA_Ours"]["ORA_ARI"] - er["scores"]["Raw_BGE"]["ORA_ARI"]
        if d_raw_hyb < 0.0 or d_raw_ari < 0.0:
            event_level_summary["negative_cases_prma_vs_raw"].append({
                "dataset": er["dataset"], "fold": er["fold"], "event": er["event"],
                "n_docs": er["scores"]["PRMA_Ours"]["n_docs"],
                "Raw_ORA_Hyb": round(er["scores"]["Raw_BGE"]["ORA_Hyb"], 4),
                "PRMA_ORA_Hyb": round(er["scores"]["PRMA_Ours"]["ORA_Hyb"], 4),
                "diff_ORA_Hyb": round(d_raw_hyb, 4),
                "Raw_ORA_ARI": round(er["scores"]["Raw_BGE"]["ORA_ARI"], 4),
                "PRMA_ORA_ARI": round(er["scores"]["PRMA_Ours"]["ORA_ARI"], 4),
                "diff_ORA_ARI": round(d_raw_ari, 4),
                "diff_Fisher": round(er["scores"]["PRMA_Ours"]["Unseen_Fisher"] - er["scores"]["Raw_BGE"]["Unseen_Fisher"], 4),
            })
        d_wr_hyb = er["scores"]["PRMA_Ours"]["ORA_Hyb"] - er["scores"]["Ridge_WithinParent"]["ORA_Hyb"]
        if d_wr_hyb < 0.0:
            event_level_summary["negative_cases_prma_vs_within_ridge"].append({
                "dataset": er["dataset"], "fold": er["fold"], "event": er["event"],
                "n_docs": er["scores"]["PRMA_Ours"]["n_docs"],
                "WR_ORA_Hyb": round(er["scores"]["Ridge_WithinParent"]["ORA_Hyb"], 4),
                "PRMA_ORA_Hyb": round(er["scores"]["PRMA_Ours"]["ORA_Hyb"], 4),
                "diff_ORA_Hyb": round(d_wr_hyb, 4),
            })

    return {
        "folds": fold_records,
        "per_dataset_fold_mean_std": per_ds_summary,
        "overall_11folds_mean_std": overall_11folds,
        "per_event_33": event_records,
        "event_level_K33_stats": event_level_summary,
    }


def main() -> None:
    t0 = time.time()
    ai = AIService(SimulationConfig())
    bge_enc = SentenceTransformer("BAAI/bge-base-en-v1.5")

    dss = ["crisislext26_en_open", "crisisnlp_en_open", "humaid_en_open"]

    folds_llm: Dict[str, List[Dict[str, Any]]] = {d: [] for d in dss}
    events_llm: List[Dict[str, Any]] = []

    folds_probe: Dict[str, List[Dict[str, Any]]] = {d: [] for d in dss}
    events_probe: List[Dict[str, Any]] = []

    ratios = [0.5, 0.6, 0.7, 0.8]
    proto_b_probe: Dict[str, Dict[str, Any]] = {str(r): {} for r in ratios}
    proto_b_llm: Dict[str, Dict[str, Any]] = {str(r): {} for r in [0.5, 0.6, 0.7]}

    for ds_name, off_d, on_d in load_all_open_set_benchmarks(seed=42):
        print(f"\n==================== {ds_name.upper()} ====================", flush=True)
        n_off, n_on = len(off_d), len(on_d)
        all_docs = off_d + on_d
        rep = preencode_clustering_dataset(ds_name, off_d, on_d, ai, proj_dim=512)
        raw_vecs = rep["raw_doc_vecs"]
        c_off = safe_l2_normalize(raw_vecs - raw_vecs[:n_off].mean(axis=0, keepdims=True))[:n_off]
        off_texts = [str(d.get("clean_text") or "") for d in off_d]

        # Recover exact cached LLM L2 pseudo-labels `off_l2_o` (0 new LLM calls!)
        all_ev = [d["eval_only"]["level1_event"] for d in all_docs]
        off_ev_names = sorted(set(all_ev[:n_off]))
        e2i_off = {e: i for i, e in enumerate(off_ev_names)}
        off_l1_ora = np.array([e2i_off[e] for e in all_ev[:n_off]], dtype=np.int64)

        atoms, atom_lines = build_2dse_micro_atoms(c_off, off_texts, max_atoms=36)
        persp = infer_unsupervised_perspective(ds_name, atom_lines, ai)
        off_l2_llm, _ = run_semantic_aspect_l2(ds_name, "ora", off_l1_ora, off_d, c_off, raw_vecs, persp["level2_axis"], ai, bge_enc)

        # Build chronological event list (ordered by each event's median position in the chronological stream)
        ev_pos: Dict[str, List[int]] = defaultdict(list)
        for i, e in enumerate(all_ev):
            ev_pos[e].append(i)
        evs_chrono = sorted(ev_pos.keys(), key=lambda e: float(np.median(ev_pos[e])))
        # Put original online-unseen events in the final fold so every fold has 6-9 offline events with cached LLM labels!
        unseen_orig = [e for e in evs_chrono if e not in set(off_ev_names)]
        seen_orig = [e for e in evs_chrono if e in set(off_ev_names)]
        ordered_evs = seen_orig + unseen_orig
        assert len(ordered_evs) % 3 == 0, f"Expected multiple of 3 events, got {len(ordered_evs)}"
        n_folds = len(ordered_evs) // 3
        fold_event_groups = [ordered_evs[f * 3 : (f + 1) * 3] for f in range(n_folds)]

        print(f"  [Protocol A: {n_folds} folds x 3 held-out events = {len(ordered_evs)} unseen events]", flush=True)
        for fi, held_evs in enumerate(fold_event_groups, start=1):
            held_set = set(held_evs)
            te_idxs = [i for i, e in enumerate(all_ev) if e in held_set]
            tr_idxs_all = [i for i, e in enumerate(all_ev) if e not in held_set]
            # Strictly offline-split subset of training events (100% real cached LLM L2 pseudo-labels!)
            tr_idxs_llm = [i for i in range(n_off) if all_ev[i] not in held_set]

            te_docs = [all_docs[i] for i in te_idxs]
            raw_te = raw_vecs[te_idxs]

            # Track A1: 100% Real Cached LLM Pseudo-Labels (ZERO GT L2 labels in training!)
            tr_docs_llm = [all_docs[i] for i in tr_idxs_llm]
            raw_tr_llm = raw_vecs[tr_idxs_llm]
            ev_tr_llm = sorted(set(all_ev[i] for i in tr_idxs_llm))
            e2i_l = {e: k for k, e in enumerate(ev_tr_llm)}
            tr_l1_l = np.array([e2i_l[all_ev[i]] for i in tr_idxs_llm], dtype=np.int64)
            uniq_l2_l = sorted(set(int(off_l2_llm[i]) for i in tr_idxs_llm))
            s2i_l = {s: k for k, s in enumerate(uniq_l2_l)}
            tr_l2_l = np.array([s2i_l[int(off_l2_llm[i])] for i in tr_idxs_llm], dtype=np.int64)

            fm_l, pe_l = _eval_split(tr_docs_llm, te_docs, raw_tr_llm, raw_te, tr_l1_l, tr_l2_l, lam=2.5)
            folds_llm[ds_name].append({
                "fold": fi, "held_out_events": held_evs, "n_train": len(tr_docs_llm),
                "n_train_events": len(ev_tr_llm), "n_test": len(te_docs), "metrics": fm_l,
            })
            for ev in held_evs:
                events_llm.append({"dataset": ds_name, "fold": fi, "event": ev, "scores": pe_l[ev]})

            # Track A2: Symmetric Controlled Stage-3 Operator Probe (all remaining 9/6/9 events in training)
            tr_docs_p = [all_docs[i] for i in tr_idxs_all]
            raw_tr_p = raw_vecs[tr_idxs_all]
            ev_tr_p = sorted(set(all_ev[i] for i in tr_idxs_all))
            e2i_p = {e: k for k, e in enumerate(ev_tr_p)}
            tr_l1_p = np.array([e2i_p[all_ev[i]] for i in tr_idxs_all], dtype=np.int64)
            sub_tr_p = sorted(set(all_docs[i]["eval_only"]["level2_thread_id"] for i in tr_idxs_all))
            s2i_p = {s: k for k, s in enumerate(sub_tr_p)}
            tr_l2_p = np.array([s2i_p[all_docs[i]["eval_only"]["level2_thread_id"]] for i in tr_idxs_all], dtype=np.int64)

            fm_p, pe_p = _eval_split(tr_docs_p, te_docs, raw_tr_p, raw_te, tr_l1_p, tr_l2_p, lam=2.5)
            folds_probe[ds_name].append({
                "fold": fi, "held_out_events": held_evs, "n_train": len(tr_docs_p),
                "n_train_events": len(ev_tr_p), "n_test": len(te_docs), "metrics": fm_p,
            })
            for ev in held_evs:
                events_probe.append({"dataset": ds_name, "fold": fi, "event": ev, "scores": pe_p[ev]})

            print(
                f"    Fold {fi} ({len(tr_docs_llm)}tr_llm/{len(tr_docs_p)}tr_all -> {len(te_docs)}te) | "
                f"LLM-Pseudo ORA_Hyb: Raw={fm_l['Raw_BGE']['ORA_Hyb']*100:5.2f}% WR={fm_l['Ridge_WithinParent']['ORA_Hyb']*100:5.2f}% PRMA={fm_l['PRMA_Ours']['ORA_Hyb']*100:5.2f}% | "
                f"Fisher: Raw={fm_l['Raw_BGE']['Unseen_Fisher']:.3f} PRMA={fm_l['PRMA_Ours']['Unseen_Fisher']:.3f}",
                flush=True,
            )

        # ---- Protocol B: Chronological Split Ratio Sweep (50/50, 60/40, 70/30, 80/20) ----
        print("  [Protocol B: Chronological Split Ratio Sweep 50/50, 60/40, 70/30, 80/20]", flush=True)
        n_tot = len(all_docs)
        for ratio in ratios:
            n_tr = int(round(n_tot * ratio))
            tr_d, te_d = all_docs[:n_tr], all_docs[n_tr:]
            raw_tr, raw_te = raw_vecs[:n_tr], raw_vecs[n_tr:]
            ev_tr = sorted(set(d["eval_only"]["level1_event"] for d in tr_d))
            e2i_r = {e: k for k, e in enumerate(ev_tr)}
            tr_l1_r = np.array([e2i_r[d["eval_only"]["level1_event"]] for d in tr_d], dtype=np.int64)
            # Supervised prefix probe (all 4 ratios: 50, 60, 70, 80)
            sub_tr = sorted(set(d["eval_only"]["level2_thread_id"] for d in tr_d))
            s2i_r = {s: k for k, s in enumerate(sub_tr)}
            tr_l2_r = np.array([s2i_r[d["eval_only"]["level2_thread_id"]] for d in tr_d], dtype=np.int64)
            sm_p, _ = _eval_split(tr_d, te_d, raw_tr, raw_te, tr_l1_r, tr_l2_r, lam=2.5)
            proto_b_probe[str(ratio)][ds_name] = sm_p

            # Real cached LLM pseudo-labels (50%, 60%, 70% — all <= n_off!)
            if n_tr <= n_off:
                uniq_l = sorted(set(int(off_l2_llm[i]) for i in range(n_tr)))
                s2i_rl = {s: k for k, s in enumerate(uniq_l)}
                tr_l2_rl = np.array([s2i_rl[int(off_l2_llm[i])] for i in range(n_tr)], dtype=np.int64)
                sm_l, _ = _eval_split(tr_d, te_d, raw_tr, raw_te, tr_l1_r, tr_l2_rl, lam=2.5)
                proto_b_llm[str(ratio)][ds_name] = sm_l
                print(
                    f"    ratio={int(ratio*100)}/{int((1-ratio)*100)} (LLM-Pseudo) | "
                    f"Raw(Hyb={sm_l['Raw_BGE']['ORA_Hyb']*100:5.2f}%, ARI={sm_l['Raw_BGE']['ORA_ARI']:.3f}, Fish={sm_l['Raw_BGE']['Unseen_Fisher']:.3f}) -> "
                    f"PRMA(Hyb={sm_l['PRMA_Ours']['ORA_Hyb']*100:5.2f}%, ARI={sm_l['PRMA_Ours']['ORA_ARI']:.3f}, Fish={sm_l['PRMA_Ours']['Unseen_Fisher']:.3f})",
                    flush=True,
                )
            else:
                print(
                    f"    ratio={int(ratio*100)}/{int((1-ratio)*100)} (PrefixProbe)| "
                    f"Raw(Hyb={sm_p['Raw_BGE']['ORA_Hyb']*100:5.2f}%, ARI={sm_p['Raw_BGE']['ORA_ARI']:.3f}, Fish={sm_p['Raw_BGE']['Unseen_Fisher']:.3f}) -> "
                    f"PRMA(Hyb={sm_p['PRMA_Ours']['ORA_Hyb']*100:5.2f}%, ARI={sm_p['PRMA_Ours']['ORA_ARI']:.3f}, Fish={sm_p['PRMA_Ours']['Unseen_Fisher']:.3f})",
                    flush=True,
                )

    # Summarize Protocol A (both tracks) and Protocol B
    sum_a_llm = _summarize_protocol_a(folds_llm, events_llm)
    sum_a_probe = _summarize_protocol_a(folds_probe, events_probe)

    def _macro_proto_b(pb: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        out_m = {}
        for rk, ds_map in pb.items():
            out_m[rk] = {
                op: {
                    m: round(float(np.mean([ds_map[d][op][m] for d in dss])), 4)
                    for m in ("ORA_ARI", "ORA_Hyb", "Unseen_Fisher", "Unseen_Centroid_Cos")
                }
                for op in OPERATORS
            }
        return out_m

    out: Dict[str, Any] = {
        "protocol_A_cached_llm_pseudo": sum_a_llm,
        "protocol_A_symmetric_train_probe": sum_a_probe,
        "protocol_B_chrono_ratios_prefix_probe": {
            "per_dataset": proto_b_probe,
            "macro_avg": _macro_proto_b(proto_b_probe),
        },
        "protocol_B_chrono_ratios_cached_llm_50_60_70": {
            "per_dataset": proto_b_llm,
            "macro_avg": _macro_proto_b(proto_b_llm),
        },
    }

    dst = RESULTS_DIR / "supp_multifold_33events.json"
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print crisp final summaries for both Protocol A tracks & Protocol B
    for title, blk in [("PROTOCOL A1 (100% REAL CACHED LLM PSEUDO-LABELS, K=33)", sum_a_llm), ("PROTOCOL A2 (SYMMETRIC TRAIN-FOLD PROBE, K=33)", sum_a_probe)]:
        print(f"\n================ {title} ================", flush=True)
        for op in OPERATORS:
            ms = blk["overall_11folds_mean_std"][op]
            print(
                f"  {op:18s} | 11-Fold: ORA_ARI={ms['ORA_ARI_mean']:.3f}±{ms['ORA_ARI_std']:.3f} | "
                f"ORA_Hyb={ms['ORA_Hyb_mean']*100:5.2f}±{ms['ORA_Hyb_std']*100:4.2f}% | "
                f"Fisher={ms['Unseen_Fisher_mean']:.3f}±{ms['Unseen_Fisher_std']:.3f} | "
                f"CentCos={ms['Unseen_Centroid_Cos_mean']:.3f}±{ms['Unseen_Centroid_Cos_std']:.3f}",
                flush=True,
            )
        st = blk["event_level_K33_stats"]
        print("  [K=33 Event-Level Paired Tests (PRMA vs Operator)]", flush=True)
        for op in OPERATORS[:-1]:
            h = st["pairwise_vs_prma"][op]["ORA_Hyb"]
            f = st["pairwise_vs_prma"][op]["Unseen_Fisher"]
            c = st["pairwise_vs_prma"][op]["Unseen_Centroid_Cos"]
            print(
                f"    vs {op:18s} | ORA_Hyb: {h['mean_diff']*100:+6.2f}% ({h['n_pos']}+/{h['n_neg']}-, perm p={h['perm_p']:.2e}, wilc p={h['wilcoxon_p']:.2e}) | "
                f"Fisher: {f['mean_diff']:+.3f} (perm p={f['perm_p']:.2e}) | CentCos: {c['mean_diff']:+.3f} (perm p={c['perm_p']:.2e})",
                flush=True,
            )
        print("  [K=33 2x2 Factorial Effects (Centering C, Identity Anchor A, C x A Interaction)]", flush=True)
        for m in ("ORA_Hyb", "ORA_ARI", "Unseen_Fisher", "Unseen_Centroid_Cos"):
            fx = st["factorial_2x2"][m]
            print(
                f"    {m:19s} | C: {fx['main_centering_C']['mean_diff']:+.4f} (p={fx['main_centering_C']['perm_p']:.2e}) | "
                f"A: {fx['main_identity_anchor_A']['mean_diff']:+.4f} (p={fx['main_identity_anchor_A']['perm_p']:.2e}) | "
                f"CxA: {fx['interaction_C_x_A']['mean_diff']:+.4f} (perm p={fx['interaction_C_x_A']['perm_p']:.2e}, wilc p={fx['interaction_C_x_A']['wilcoxon_p']:.2e})",
                flush=True,
            )
        print(f"  Negative cases (PRMA < Raw on ORA_Hyb or ORA_ARI): {len(st['negative_cases_prma_vs_raw'])}/33", flush=True)

    print("\n================ PROTOCOL B: CHRONO SPLIT RATIO SWEEP (MACRO-AVG) ================", flush=True)
    for rk in ["0.5", "0.6", "0.7", "0.8"]:
        mp = out["protocol_B_chrono_ratios_prefix_probe"]["macro_avg"][rk]
        print(
            f"  [PrefixProbe {rk}] Raw({mp['Raw_BGE']['ORA_ARI']:.3f}/{mp['Raw_BGE']['ORA_Hyb']*100:5.2f}%/{mp['Raw_BGE']['Unseen_Fisher']:.3f}) | "
            f"WR({mp['Ridge_WithinParent']['ORA_ARI']:.3f}/{mp['Ridge_WithinParent']['ORA_Hyb']*100:5.2f}%/{mp['Ridge_WithinParent']['Unseen_Fisher']:.3f}) | "
            f"PRMA({mp['PRMA_Ours']['ORA_ARI']:.3f}/{mp['PRMA_Ours']['ORA_Hyb']*100:5.2f}%/{mp['PRMA_Ours']['Unseen_Fisher']:.3f})",
            flush=True,
        )
    print(f"\nDone in {time.time()-t0:.1f}s -> saved to {dst}", flush=True)


if __name__ == "__main__":
    main()
