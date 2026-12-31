"""
Track 1 Cross-Dataset Standalone Benchmark: Layer-1 Social Event Detection & Open-Set Streaming
on `Event2012` (English Twitter) and `Event2018` (French Twitter) 鈥?the flagship benchmarks of
`HISEvent (AAAI 2024)` and `HyperSED (AAAI 2025)`.

Evaluates all 10 methods (2022鈥?026) under:
  1. Official Open-Set Per-Block Protocol (`Blocks M_2, M_3, M_5, M_10` mean NMI, AMI, ARI, Purity)
  2. Multi-Block Offline(70%) -> Online(30%) Streaming Protocol (Offline NMI/AMI/ARI/Purity + Online Purity/NMI)
"""
from __future__ import annotations

from collections import Counter
import json
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

from ..config import SimulationConfig
from ..services.ai_service import AIService
from ..standalone_pheme.dataset_builder import resolve_causal_contexts, safe_l2_normalize
from ..standalone_pheme.metrics_3level import compute_cluster_purity
from .build_cross_datasets import (
    CROSS_RESULTS_DIR,
    build_event2012_2018_datasets,
    preencode_clustering_dataset,
)
from .cross_clustering_methods import (
    ClusterFn,
    make_fair_bertopic_fn,
    make_fair_clusterllm_fn,
    make_fair_density_llm_2025_fn,
    make_fair_hisevent_fn,
    make_fair_hypersed_fn,
    make_fair_icc_2025_fn,
    make_fair_tfidf_fn,
    make_fair_viswanathan_fn,
    run_fair_topicgpt_cross,
    run_ours_cross_l1_l2,
)


TRACK1_DIR = CROSS_RESULTS_DIR / "track1_l1_sed"
TRACK1_DIR.mkdir(parents=True, exist_ok=True)


def _eval_clustering(y_true: Sequence[str], y_pred: Sequence[int]) -> Dict[str, float]:
    yt = list(y_true)
    yp = [int(x) for x in y_pred]
    return {
        "k": int(len(set(yp))),
        "nmi": float(normalized_mutual_info_score(yt, yp)),
        "ami": float(adjusted_mutual_info_score(yt, yp)),
        "ari": float(adjusted_rand_score(yt, yp)),
        "purity": float(compute_cluster_purity(yt, yp)),
    }


def _eval_online_routing(
    off_true: Sequence[str],
    off_pred: np.ndarray,
    on_true: Sequence[str],
    on_pred: np.ndarray,
) -> Dict[str, float]:
    # Fairness (audit item 4): offline clusters are named from OFFLINE data only with a bidirectional majority rule;
    # online-only clusters earn credit only via a bidirectional majority with an event unseen offline.
    from ..standalone_pheme.metrics_3level import _bidirectional_majority_map

    eid_to_ev: Dict[int, str] = _bidirectional_majority_map(list(off_true), off_pred.tolist())
    off_eids = set(off_pred.tolist()) - {-1}
    off_events = set(off_true)
    new_idx = [i for i in range(len(on_true)) if on_true[i] not in off_events]
    new_map = _bidirectional_majority_map([on_true[i] for i in new_idx], [int(on_pred[i]) for i in new_idx])
    for c, t in new_map.items():
        if c not in off_eids:
            eid_to_ev[c] = t
    hits = sum(
        1 for t, p in zip(on_true, on_pred.tolist())
        if int(p) != -1 and eid_to_ev.get(int(p)) == t
    )
    return {
        "online_acc": float(hits / max(len(on_true), 1)),
        "online_nmi": float(normalized_mutual_info_score(list(on_true), [int(x) for x in on_pred.tolist()])),
        "online_ari": float(adjusted_rand_score(list(on_true), [int(x) for x in on_pred.tolist()])),
    }


def _run_l1_streaming_baseline(
    cluster_fn: ClusterFn,
    n_off: int,
    n_on: int,
    emb: np.ndarray,
    tau1: float = 0.42,
    block_size: int = 160,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fair Layer-1-only offline discovery + online open-set incremental block-linking on offline-centered vectors."""
    c_emb = safe_l2_normalize(emb - emb[:n_off].mean(axis=0, keepdims=True))
    off_idxs = list(range(n_off))
    on_idxs = list(range(n_off, n_off + n_on))
    off_l1 = np.full(n_off, -1, dtype=np.int64)
    next_eid = 0
    ev_cent: Dict[int, Tuple[np.ndarray, int]] = {}

    lab1 = np.asarray(cluster_fn(off_idxs, 1), dtype=np.int64)
    for c in sorted(set(lab1.tolist()) - {-1}):
        mem_loc = [i for i in range(n_off) if lab1[i] == c]
        eid = next_eid
        next_eid += 1
        off_l1[mem_loc] = eid
        ev_cent[eid] = (c_emb[mem_loc].sum(axis=0), len(mem_loc))

    on_l1 = np.full(n_on, -1, dtype=np.int64)
    for bs in range(0, n_on, block_size):
        blk_loc = list(range(bs, min(bs + block_size, n_on)))
        blk_glb = [on_idxs[i] for i in blk_loc]
        blab = np.zeros(len(blk_glb), dtype=np.int64) if len(blk_glb) < 3 else np.asarray(cluster_fn(blk_glb, 1), dtype=np.int64)
        for c in sorted(set(blab.tolist()) - {-1}):
            m_loc = [blk_loc[j] for j in range(len(blk_loc)) if blab[j] == c]
            m_glb = [on_idxs[i] for i in m_loc]
            cvec = safe_l2_normalize(c_emb[m_glb].mean(axis=0))
            best_e, best_s = None, -1.0
            for eid, (sv, _) in ev_cent.items():
                s = float(safe_l2_normalize(sv) @ cvec)
                if s > best_s:
                    best_e, best_s = eid, s
            if best_e is None or best_s < tau1:
                best_e = next_eid
                next_eid += 1
                ev_cent[best_e] = (np.zeros_like(cvec), 0)
            sv, cnt = ev_cent[best_e]
            ev_cent[best_e] = (sv + c_emb[m_glb].sum(axis=0), cnt + len(m_glb))
            on_l1[m_loc] = best_e

    return off_l1, on_l1


def _slice_block_rep(
    all_docs: Sequence[Dict[str, Any]],
    rep: Dict[str, Any],
    blk_idxs: List[int],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    b_docs = [all_docs[i] for i in blk_idxs]
    raw_sub = rep["raw_doc_vecs"][blk_idxs]
    off_res, _ = resolve_causal_contexts(b_docs, [], raw_sub)
    ctx_sub = raw_sub.copy()
    return b_docs, {
        "raw_doc_vecs": raw_sub,
        "ctx_doc_vecs": rep["ctx_doc_vecs"][blk_idxs],
        "lead_vecs": rep["lead_vecs"][blk_idxs],
        "ev_anchors": [rep["ev_anchors"][i] for i in blk_idxs],
        "foc_anchors": [rep["foc_anchors"][i] for i in blk_idxs],
        "ev_anc_vecs": rep["ev_anc_vecs"][blk_idxs],
        "foc_anc_vecs": rep["foc_anc_vecs"][blk_idxs],
        "off_resolved": off_res,
        "on_resolved": [],
        "all_resolved": off_res,
    }


def run_track1() -> None:
    cfg = SimulationConfig()
    ai = AIService(cfg)
    datasets = build_event2012_2018_datasets(seed=42)

    summary_all: Dict[str, Any] = {}
    csv_rows: List[Dict[str, Any]] = []

    for ds_name, (off_docs, on_docs) in datasets.items():
        print(f"\n================ TRACK 1 L1 BENCHMARK: {ds_name.upper()} ================", flush=True)
        rep = preencode_clustering_dataset(ds_name, off_docs, on_docs, ai, proj_dim=512)
        all_docs = list(off_docs) + list(on_docs)
        n_off, n_on = len(off_docs), len(on_docs)
        raw_vecs = rep["raw_doc_vecs"]

        off_true = [d["eval_only"]["level1_event"] for d in off_docs]
        on_true = [d["eval_only"]["level1_event"] for d in on_docs]

        # Group indices by temporal open-set block M_b
        blocks_map: Dict[int, List[int]] = {}
        for gi, d in enumerate(all_docs):
            b = int(d["eval_only"]["block_id"])
            blocks_map.setdefault(b, []).append(gi)
        sorted_blocks = sorted(blocks_map.keys())

        vis_fn, vis_vecs = make_fair_viswanathan_fn(all_docs, raw_vecs, n_off, ai, ds_name)
        icc_fn, icc_vecs = make_fair_icc_2025_fn(all_docs, raw_vecs, n_off, ai, ds_name)

        fn_specs: List[Tuple[str, str, str, ClusterFn, np.ndarray]] = [
            ("tfidf", "TF-IDF + Agglom", "Lexical", make_fair_tfidf_fn(all_docs, n_off), raw_vecs),
            ("bertopic", "BERTopic", "2022", make_fair_bertopic_fn(all_docs, raw_vecs), raw_vecs),
            ("clusterllm", "ClusterLLM", "EMNLP 2023", make_fair_clusterllm_fn(all_docs, raw_vecs, ai, ds_name), raw_vecs),
            ("hisevent", "HISEvent", "AAAI 2024", make_fair_hisevent_fn(all_docs, raw_vecs, rep["ev_anchors"]), raw_vecs),
            ("viswanathan_kp", "LLM-Keyphrase-Exp", "TACL 2024", vis_fn, vis_vecs),
            ("hypersed", "HyperSED", "AAAI 2025", make_fair_hypersed_fn(all_docs, raw_vecs, rep["ev_anchors"], ds_name), raw_vecs),
            ("density_llm_2025", "Density-Guided LLM", "EMNLP 2025", make_fair_density_llm_2025_fn(all_docs, raw_vecs, ai, ds_name), raw_vecs),
            ("icc_llm_2025", "In-Context Tag LLM", "ACL/EMNLP 2025", icc_fn, icc_vecs),
        ]

        ds_results: List[Dict[str, Any]] = []

        for key, disp, venue, c_fn, vecs_m in fn_specs:
            print(f"  [{ds_name}] Running {disp} ({venue})...", flush=True)
            # 1. Per-block Open-Set evaluation
            blk_metrics = []
            for b in sorted_blocks:
                b_idxs = blocks_map[b]
                b_true = [all_docs[i]["eval_only"]["level1_event"] for i in b_idxs]
                b_pred = c_fn(b_idxs, 1)
                blk_metrics.append(_eval_clustering(b_true, b_pred))

            # 2. Offline 70% + Online 30% Streaming evaluation (fair offline-centered incremental block router)
            off_l1, on_l1 = _run_l1_streaming_baseline(c_fn, n_off, n_on, vecs_m, tau1=0.42, block_size=160)
            off_m = _eval_clustering(off_true, off_l1)
            on_m = _eval_online_routing(off_true, off_l1, on_true, on_l1)

            row = {
                "dataset": ds_name,
                "key": key,
                "method": disp,
                "venue": venue,
                "block_avg_k": float(np.mean([m["k"] for m in blk_metrics])),
                "block_avg_nmi": float(np.mean([m["nmi"] for m in blk_metrics])),
                "block_avg_ami": float(np.mean([m["ami"] for m in blk_metrics])),
                "block_avg_ari": float(np.mean([m["ari"] for m in blk_metrics])),
                "block_avg_purity": float(np.mean([m["purity"] for m in blk_metrics])),
                "offline_k": off_m["k"],
                "offline_nmi": off_m["nmi"],
                "offline_ami": off_m["ami"],
                "offline_ari": off_m["ari"],
                "offline_purity": off_m["purity"],
                "online_acc": on_m["online_acc"],
                "online_nmi": on_m["online_nmi"],
                "online_ari": on_m["online_ari"],
            }
            ds_results.append(row)
            csv_rows.append(row)
            print(
                f"    -> BlockAvg NMI={row['block_avg_nmi']:.3f}, ARI={row['block_avg_ari']:.3f} | "
                f"Off NMI={row['offline_nmi']:.3f}, ARI={row['offline_ari']:.3f}, OnlineAcc={row['online_acc']*100:.1f}%",
                flush=True,
            )

        # TopicGPT (NAACL 2024)
        print(f"  [{ds_name}] Running TopicGPT (NAACL 2024)...", flush=True)
        tg_off_l1, _, tg_on_l1, _ = run_fair_topicgpt_cross(off_docs, on_docs, ai, ds_name)
        tg_all_l1 = np.concatenate([tg_off_l1, tg_on_l1])
        tg_blk_m = [
            _eval_clustering([all_docs[i]["eval_only"]["level1_event"] for i in blocks_map[b]], tg_all_l1[blocks_map[b]])
            for b in sorted_blocks
        ]
        tg_off_m = _eval_clustering(off_true, tg_off_l1)
        tg_on_m = _eval_online_routing(off_true, tg_off_l1, on_true, tg_on_l1)
        tg_row = {
            "dataset": ds_name,
            "key": "topicgpt",
            "method": "TopicGPT",
            "venue": "NAACL 2024",
            "block_avg_k": float(np.mean([m["k"] for m in tg_blk_m])),
            "block_avg_nmi": float(np.mean([m["nmi"] for m in tg_blk_m])),
            "block_avg_ami": float(np.mean([m["ami"] for m in tg_blk_m])),
            "block_avg_ari": float(np.mean([m["ari"] for m in tg_blk_m])),
            "block_avg_purity": float(np.mean([m["purity"] for m in tg_blk_m])),
            "offline_k": tg_off_m["k"],
            "offline_nmi": tg_off_m["nmi"],
            "offline_ami": tg_off_m["ami"],
            "offline_ari": tg_off_m["ari"],
            "offline_purity": tg_off_m["purity"],
            "online_acc": tg_on_m["online_acc"],
            "online_nmi": tg_on_m["online_nmi"],
            "online_ari": tg_on_m["online_ari"],
        }
        ds_results.append(tg_row)
        csv_rows.append(tg_row)

        # Ours (L1 Dual-Anchor + Online Observation-Pool Router)
        print(f"  [{ds_name}] Running Ours (L1 Dual-Anchor + Online Pool Router)...", flush=True)
        ours_blk_m = []
        for b in sorted_blocks:
            b_idxs = blocks_map[b]
            b_docs, b_rep = _slice_block_rep(all_docs, rep, b_idxs)
            b_pred_l1, _, _, _ = run_ours_cross_l1_l2(b_docs, [], b_rep)
            b_true = [d["eval_only"]["level1_event"] for d in b_docs]
            ours_blk_m.append(_eval_clustering(b_true, b_pred_l1))

        o_off_l1, _, o_on_l1, _ = run_ours_cross_l1_l2(off_docs, on_docs, rep)
        o_off_m = _eval_clustering(off_true, o_off_l1)
        o_on_m = _eval_online_routing(off_true, o_off_l1, on_true, o_on_l1)
        o_row = {
            "dataset": ds_name,
            "key": "ours_l1",
            "method": "Ours (L1 Dual-Anchor + Online Pool)",
            "venue": "Ours",
            "block_avg_k": float(np.mean([m["k"] for m in ours_blk_m])),
            "block_avg_nmi": float(np.mean([m["nmi"] for m in ours_blk_m])),
            "block_avg_ami": float(np.mean([m["ami"] for m in ours_blk_m])),
            "block_avg_ari": float(np.mean([m["ari"] for m in ours_blk_m])),
            "block_avg_purity": float(np.mean([m["purity"] for m in ours_blk_m])),
            "offline_k": o_off_m["k"],
            "offline_nmi": o_off_m["nmi"],
            "offline_ami": o_off_m["ami"],
            "offline_ari": o_off_m["ari"],
            "offline_purity": o_off_m["purity"],
            "online_acc": o_on_m["online_acc"],
            "online_nmi": o_on_m["online_nmi"],
            "online_ari": o_on_m["online_ari"],
        }
        ds_results.append(o_row)
        csv_rows.append(o_row)
        print(
            f"    -> [OURS] BlockAvg NMI={o_row['block_avg_nmi']:.3f}, ARI={o_row['block_avg_ari']:.3f} | "
            f"Off NMI={o_row['offline_nmi']:.3f}, ARI={o_row['offline_ari']:.3f}, OnlineAcc={o_row['online_acc']*100:.1f}%",
            flush=True,
        )

        summary_all[ds_name] = ds_results

    (TRACK1_DIR / "track1_l1_summary.json").write_text(json.dumps(summary_all, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(csv_rows).to_csv(TRACK1_DIR / "track1_l1_results.csv", index=False, encoding="utf-8-sig")
    print("\nTRACK 1 (Event2012 + Event2018) COMPLETED SUCCESSFULLY.", flush=True)


if __name__ == "__main__":
    run_track1()
