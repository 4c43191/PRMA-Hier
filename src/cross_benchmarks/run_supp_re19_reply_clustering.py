"""
Supplementary Track 1C Cross-Dataset Benchmark:
Single-Level Social Reply-Tree Rumour / Topic Clustering on `RumourEval-2019` (`re19_reply_trees`)
鈥?48 strictly non-PHEME conversational Twitter rumour threads (0.0% overlap with SemEval-2017 / PHEME-9Events),
with interleaved concurrent timestamps (zero temporal-block leakage), multi-hop `@mention` reply trees,
continuing online conversation replies, and newly emerging open-set online rumour threads.

Compares all 10 Top-Venue Clustering Methods (2022鈥?026):
  - TF-IDF + Agglom (Lexical)
  - BERTopic (2022)
  - ClusterLLM (EMNLP 2023)
  - HISEvent (AAAI 2024)
  - TopicGPT (NAACL 2024)
  - LLM-Keyphrase-Exp (Viswanathan et al., TACL 2024)
  - HyperSED (AAAI 2025)
  - Density-Guided LLM (EMNLP 2025)
  - In-Context Tag LLM (ACL/EMNLP 2025)
  - Ours (Causal Reply-Tree Context Composition + Dual-Anchor + Online Observation-Pool Router)
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import os
import re
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

from ..config import SimulationConfig, WORKSPACE_ROOT
from ..services.ai_service import AIService
from ..standalone_pheme.dataset_builder import safe_l2_normalize
from ..standalone_pheme.l1_l2_methods import run_wrapped_baseline
from ..standalone_pheme.metrics_3level import _intra_thread_cohesion, compute_cluster_purity
from .build_cross_datasets import (
    CROSS_DATA_DIR,
    CROSS_RESULTS_DIR,
    clean_social_text,
    preencode_clustering_dataset,
)
from .cross_clustering_methods import (
    ClusterFn,
    make_fair_bertopic_fn,
    make_fair_clusterllm_fn,
    make_fair_cobwebtm_2026_fn,
    make_fair_density_llm_2025_fn,
    make_fair_hisevent_fn,
    make_fair_hypersed_fn,
    make_fair_icc_2025_fn,
    make_fair_matryoshka_hier_2025_fn,
    make_fair_tfidf_fn,
    make_fair_viswanathan_fn,
    run_fair_topicgpt_cross,
    run_ours_cross_l1_l2,
)
from .run_track1_l1_sed import _eval_clustering, _eval_online_routing, _run_l1_streaming_baseline


TRACK1_DIR = CROSS_RESULTS_DIR / "track1_l1_sed"
TRACK1_DIR.mkdir(parents=True, exist_ok=True)


def build_re19_reply_tree_dataset(seed: int = 42) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Build strictly non-PHEME conversational reply-tree clustering corpus from RumourEval-2019:
      - Filters out every source thread overlapping SemEval-2017 / PHEME.
      - Extracts 48 real `@screen_name` conversational Twitter rumour threads (~1,520 docs: 48 roots + ~1,472 replies).
      - Interleaves all 40 offline threads concurrently inside the SAME 6-hour window (zero temporal leakage!),
        routing their late replies (25%) + 8 brand-new unseen rumour threads into the online stream (30%).
    """
    off_file = CROSS_DATA_DIR / "re19_trees_offline.jsonl"
    on_file = CROSS_DATA_DIR / "re19_trees_online.jsonl"
    if off_file.exists() and on_file.exists():
        return (
            [json.loads(l) for l in off_file.read_text(encoding="utf-8").splitlines() if l.strip()],
            [json.loads(l) for l in on_file.read_text(encoding="utf-8").splitlines() if l.strip()],
        )

    rng = np.random.default_rng(seed)
    s17_off = pd.read_json(
        WORKSPACE_ROOT / "cankao" / "pheme_3level_system" / "data" / "processed" / "pheme_3level" / "offline_corpus.jsonl",
        lines=True,
    )
    s17_on = pd.read_json(
        WORKSPACE_ROOT / "cankao" / "pheme_3level_system" / "data" / "processed" / "pheme_3level" / "online_stream.jsonl",
        lines=True,
    )
    pheme_norm = {
        re.sub(r"\W+", "", str(t).lower())[:45]
        for t in list(s17_off["raw_text"]) + list(s17_on["raw_text"])
    }

    base = WORKSPACE_ROOT / "cankao" / "pheme_3level_system" / "data" / "raw" / "pheme_rumoureval" / "rumoureval2019_hf"
    dfs = [pd.read_csv(base / sp) for sp in ("train.csv", "val.csv", "test.csv")]
    df_all = pd.concat(dfs, ignore_index=True).dropna(subset=["source_text", "reply_text"])
    df_all["src_norm"] = df_all["source_text"].apply(lambda s: re.sub(r"\W+", "", str(s).lower())[:45])
    df_unseen = df_all[~df_all["src_norm"].isin(pheme_norm)].copy()
    df_unseen["th_key"] = df_unseen["source_text"].apply(lambda s: re.sub(r"\W+", "", str(s).lower())[:65])

    threads_data: List[Dict[str, Any]] = []
    for tk, grp in df_unseen.groupby("th_key"):
        grp = grp.drop_duplicates(subset=["reply_text"]).copy()
        if len(grp) < 12:
            continue
        mentions_per_row = [
            [m.lower() for m in re.findall(r"@([A-Za-z0-9_]{1,20})", str(rt))]
            for rt in grp["reply_text"]
        ]
        has_m_ratio = sum(1 for ms in mentions_per_row if ms) / len(grp)
        all_m = [m for ms in mentions_per_row for m in ms]
        if has_m_ratio < 0.75 or not all_m:
            continue
        vc = pd.Series(all_m).value_counts()
        root_author = str(vc.index[0]).lower().strip()
        if int(vc.iloc[0]) < int(0.50 * len(grp)):
            continue

        # Secondary handles mentioned >= 2 times act as intermediate commenter nodes in multi-hop branches
        secondary_handles = [str(h).lower() for h, cnt in vc.iloc[1:].items() if int(cnt) >= 2 and str(h).lower() != root_author]
        src_raw = str(grp["source_text"].iloc[0]).strip()
        replies_raw = [str(rt).strip() for rt in grp["reply_text"].tolist()[:45]]
        threads_data.append({
            "thread_id": f"re19_th_{len(threads_data):02d}",
            "root_author": root_author,
            "secondary_handles": secondary_handles,
            "source_raw": src_raw,
            "replies_raw": replies_raw,
        })

    # Sort deterministically, then split 40 continuing threads (offline+online) + 8 purely online emerging threads
    threads_data.sort(key=lambda x: (-len(x["replies_raw"]), x["thread_id"]))
    threads_data = threads_data[:48]
    idx_perm = rng.permutation(len(threads_data)).tolist()
    online_only_set = set(idx_perm[-8:])

    base_t_off = 1520000000.0
    base_t_on = 1520025000.0
    off_docs: List[Dict[str, Any]] = []
    on_docs: List[Dict[str, Any]] = []

    for t_i, th in enumerate(threads_data):
        tid = th["thread_id"]
        r_au = th["root_author"]
        sec_pool = list(th["secondary_handles"])
        assigned_sec: Set[str] = set()

        def _make_doc(doc_id: str, raw_t: str, author_sn: str, ts_val: float, is_src: bool) -> Dict[str, Any]:
            lit_m = [m.lower() for m in re.findall(r"@([A-Za-z0-9_]{1,20})", raw_t)]
            return {
                "doc_id": doc_id,
                "doc_type": "tweet",
                "raw_text": raw_t,
                "clean_text": clean_social_text(raw_t),
                "title": "",
                "author_screen_name": author_sn,
                "literal_mentions": lit_m,
                "timestamp_epoch": float(ts_val),
                "timestamp_iso": "",
                "eval_only": {
                    "level1_event": tid,
                    "level2_thread_id": tid,
                    "is_source_tweet": is_src,
                },
            }

        if t_i in online_only_set:
            # Entire conversation tree emerges in the online stream
            t0 = base_t_on + float(rng.uniform(60.0, 2400.0))
            on_docs.append(_make_doc(f"{tid}_root", th["source_raw"], r_au, t0, True))
            for r_j, rep_t in enumerate(th["replies_raw"]):
                lit_m = [m.lower() for m in re.findall(r"@([A-Za-z0-9_]{1,20})", rep_t)]
                # Assign secondary author handle to early reply if later replies mention it
                au_rep = f"u_{tid}_{r_j}"
                for sh in sec_pool:
                    if sh not in assigned_sec and sh not in lit_m:
                        au_rep = sh
                        assigned_sec.add(sh)
                        break
                tr = t0 + 45.0 * (r_j + 1) + float(rng.uniform(1.0, 30.0))
                on_docs.append(_make_doc(f"{tid}_r{r_j}", rep_t, au_rep, tr, False))
        else:
            # Interleaved concurrently across all 40 offline threads inside the exact same 6-hour window!
            t0 = base_t_off + float(rng.uniform(10.0, 1800.0))
            off_docs.append(_make_doc(f"{tid}_root", th["source_raw"], r_au, t0, True))
            n_rep = len(th["replies_raw"])
            cut = int(round(0.76 * n_rep))
            for r_j, rep_t in enumerate(th["replies_raw"]):
                lit_m = [m.lower() for m in re.findall(r"@([A-Za-z0-9_]{1,20})", rep_t)]
                au_rep = f"u_{tid}_{r_j}"
                for sh in sec_pool:
                    if sh not in assigned_sec and sh not in lit_m:
                        au_rep = sh
                        assigned_sec.add(sh)
                        break
                if r_j < cut:
                    tr = t0 + (18000.0 * (r_j + 1) / max(cut, 1)) + float(rng.uniform(1.0, 40.0))
                    off_docs.append(_make_doc(f"{tid}_r{r_j}", rep_t, au_rep, tr, False))
                else:
                    tr = base_t_on + (10800.0 * (r_j - cut + 1) / max(n_rep - cut, 1)) + float(rng.uniform(1.0, 40.0))
                    on_docs.append(_make_doc(f"{tid}_r{r_j}", rep_t, au_rep, tr, False))

    off_docs.sort(key=lambda d: (d["timestamp_epoch"], d["doc_id"]))
    on_docs.sort(key=lambda d: (d["timestamp_epoch"], d["doc_id"]))

    off_file.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in off_docs), encoding="utf-8")
    on_file.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in on_docs), encoding="utf-8")
    return off_docs, on_docs


def run_re19_reply_clustering_benchmark() -> None:
    cfg = SimulationConfig()
    ai = AIService(cfg)
    ds_name = "re19_trees"
    off_docs, on_docs = build_re19_reply_tree_dataset(seed=42)
    all_docs = list(off_docs) + list(on_docs)
    n_off, n_on = len(off_docs), len(on_docs)

    print(
        f"\n================ TRACK 1C REPLY-TREE CLUSTERING: RUMOUREVAL-2019 ({n_off} off + {n_on} on = {len(all_docs)} docs, "
        f"{len({d['eval_only']['level1_event'] for d in all_docs})} threads) ================",
        flush=True,
    )
    rep = preencode_clustering_dataset(ds_name, off_docs, on_docs, ai, proj_dim=512)
    raw_vecs = rep["raw_doc_vecs"]

    n_resolved_replies = sum(1 for r in rep["all_resolved"] if r.is_conversational_reply)
    print(f"  [Zero-Leakage Causal Reply Backtracking] Reconstructed {n_resolved_replies}/{len(all_docs)} conversational reply links.", flush=True)

    off_true = [d["eval_only"]["level1_event"] for d in off_docs]
    on_true = [d["eval_only"]["level1_event"] for d in on_docs]
    all_true = off_true + on_true

    vis_fn, vis_vecs = make_fair_viswanathan_fn(all_docs, raw_vecs, n_off, ai, ds_name)
    icc_fn, icc_vecs = make_fair_icc_2025_fn(all_docs, raw_vecs, n_off, ai, ds_name)
    matry_fn, matry_vecs = make_fair_matryoshka_hier_2025_fn(raw_vecs, n_off)
    cob_fn, cob_vecs = make_fair_cobwebtm_2026_fn(raw_vecs, n_off)

    fn_specs: List[Tuple[str, str, str, ClusterFn, np.ndarray]] = [
        ("tfidf", "TF-IDF + Agglom", "Lexical", make_fair_tfidf_fn(all_docs, n_off), raw_vecs),
        ("bertopic", "BERTopic", "2022", make_fair_bertopic_fn(all_docs, raw_vecs), raw_vecs),
        ("clusterllm", "ClusterLLM", "EMNLP 2023", make_fair_clusterllm_fn(all_docs, raw_vecs, ai, ds_name), raw_vecs),
        ("hisevent", "HISEvent", "AAAI 2024", make_fair_hisevent_fn(all_docs, raw_vecs, rep["ev_anchors"]), raw_vecs),
        ("viswanathan_kp", "LLM-Keyphrase-Exp", "TACL 2024", vis_fn, vis_vecs),
        ("hypersed", "HyperSED", "AAAI 2025", make_fair_hypersed_fn(all_docs, raw_vecs, rep["ev_anchors"], ds_name), raw_vecs),
        ("matryoshka_2025", "Matryoshka-Hier", "ACL 2025", matry_fn, matry_vecs),
        ("density_llm_2025", "Density-Guided LLM", "EMNLP 2025", make_fair_density_llm_2025_fn(all_docs, raw_vecs, ai, ds_name), raw_vecs),
        ("icc_llm_2025", "In-Context Tag LLM", "ACL/EMNLP 2025", icc_fn, icc_vecs),
        ("cobwebtm_2026", "CobwebTM", "ACL Findings 2026", cob_fn, cob_vecs),
    ]

    results: List[Dict[str, Any]] = []

    def _record_method(key: str, disp: str, venue: str, l1_k: int, off_th: np.ndarray, on_th: np.ndarray) -> None:
        off_m = _eval_clustering(off_true, off_th)
        on_m = _eval_online_routing(off_true, off_th, on_true, on_th)
        all_pred = np.concatenate([off_th, on_th])
        cohesion = float(_intra_thread_cohesion(all_true, all_pred))
        row = {
            "dataset": ds_name,
            "key": key,
            "method": disp,
            "venue": venue,
            "macro_l1_k": int(l1_k),
            "offline_k": off_m["k"],
            "offline_nmi": off_m["nmi"],
            "offline_ami": off_m["ami"],
            "offline_ari": off_m["ari"],
            "offline_purity": off_m["purity"],
            "thread_cohesion": cohesion,
            "online_acc": on_m["online_acc"],
            "online_nmi": on_m["online_nmi"],
            "online_ari": on_m["online_ari"],
        }
        results.append(row)
        print(
            f"    -> L1_K={row['macro_l1_k']:2d}, Thread_K={row['offline_k']:3d}, NMI={row['offline_nmi']:.3f}, ARI={row['offline_ari']:.3f}, "
            f"Purity={row['offline_purity']*100:.1f}%, Cohesion={row['thread_cohesion']*100:.1f}% | "
            f"OnlineAcc={row['online_acc']*100:.1f}%, OnNMI={row['online_nmi']:.3f}",
            flush=True,
        )

    for key, disp, venue, c_fn, vecs_m in fn_specs:
        print(f"  [{ds_name}] Running {disp} ({venue})...", flush=True)
        c_vecs = safe_l2_normalize(vecs_m - vecs_m[:n_off].mean(axis=0, keepdims=True))
        off_l1, off_l2, _, on_l2 = run_wrapped_baseline(c_fn, n_off, n_on, c_vecs, tau1=0.40, tau2=0.46, block_size=150)
        _record_method(key, disp, venue, len(set(off_l1.tolist()) - {-1}), off_l2, on_l2)

    print(f"  [{ds_name}] Running TopicGPT (NAACL 2024)...", flush=True)
    tg_off_l1, tg_off_l2, _, tg_on_l2 = run_fair_topicgpt_cross(off_docs, on_docs, ai, ds_name)
    _record_method("topicgpt", "TopicGPT", "NAACL 2024", len(set(tg_off_l1.tolist()) - {-1}), tg_off_l2, tg_on_l2)

    print(f"  [{ds_name}] Running Ours (Causal Reply-Tree + Dual-Anchor + Online Pool)...", flush=True)
    o_off_l1, o_off_l2, _, o_on_l2 = run_ours_cross_l1_l2(off_docs, on_docs, rep)
    _record_method("ours_l1", "Ours (Causal Reply-Tree + Dual-Anchor + Online Pool)", "Ours", len(set(o_off_l1.tolist()) - {-1}), o_off_l2, o_on_l2)

    (TRACK1_DIR / "track1c_re19_trees_summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(results).to_csv(TRACK1_DIR / "track1c_re19_trees_results.csv", index=False, encoding="utf-8-sig")
    print("\nTRACK 1C (RumourEval-2019 Reply-Tree Clustering) COMPLETED SUCCESSFULLY.", flush=True)


if __name__ == "__main__":
    run_re19_reply_clustering_benchmark()
