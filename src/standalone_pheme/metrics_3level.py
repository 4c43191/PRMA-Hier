"""
Standalone Per-Layer (L1, L2, Oracle-L1 L2, L3 SDQC) & Joint 3-Level Evaluation Metrics
on the PHEME / SemEval-2017 Task 8 RumourEval Benchmark (4,519 tweets + 76 audited news = 4,595 docs).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    accuracy_score,
    adjusted_mutual_info_score,
    adjusted_rand_score,
    completeness_score,
    f1_score,
    homogeneity_score,
    normalized_mutual_info_score,
    v_measure_score,
)


def compute_cluster_purity(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    by_c: Dict[Any, List[Any]] = defaultdict(list)
    for t, p in zip(y_true, y_pred):
        by_c[p].append(t)
    if not by_c:
        return 0.0
    hits = sum(Counter(ts).most_common(1)[0][1] for ts in by_c.values())
    return float(hits / max(len(y_true), 1))


def compute_hungarian_accuracy(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    if not y_true:
        return 0.0
    t_vals = sorted(set(y_true))
    p_vals = sorted(set(y_pred))
    t_idx = {v: i for i, v in enumerate(t_vals)}
    p_idx = {v: i for i, v in enumerate(p_vals)}
    mat = np.zeros((len(p_vals), len(t_vals)), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        mat[p_idx[p], t_idx[t]] += 1
    r_ind, c_ind = linear_sum_assignment(-mat)
    return float(mat[r_ind, c_ind].sum() / max(len(y_true), 1))


def _intra_thread_cohesion(true_threads: Sequence[str], pred_subtopics: Sequence[int]) -> float:
    by_th: Dict[str, List[int]] = defaultdict(list)
    for th, ps in zip(true_threads, pred_subtopics):
        by_th[th].append(int(ps))
    kept = 0
    total = 0
    for preds in by_th.values():
        valid = [p for p in preds if p != -1]
        total += len(preds)
        if valid:
            kept += Counter(valid).most_common(1)[0][1]
    return float(kept / max(total, 1))


def _cross_genre_news_subtopic_alignment(
    docs: Sequence[Dict[str, Any]],
    pred_l1: Sequence[int],
    pred_l2: Sequence[int],
    raw_doc_vecs: np.ndarray,
    eid_to_true_ev: Dict[int, str],
) -> Dict[str, Any]:
    thread_tweet_l2: Dict[str, Counter] = defaultdict(Counter)
    thread_src_vec: Dict[str, np.ndarray] = {}
    thread_ev: Dict[str, str] = {}

    for i, (d, p2) in enumerate(zip(docs, pred_l2)):
        if d.get("doc_type") == "tweet":
            tid = d["eval_only"]["level2_thread_id"]
            thread_ev[tid] = d["eval_only"]["level1_event"]
            if int(p2) != -1:
                thread_tweet_l2[tid][int(p2)] += 1
            if d["eval_only"].get("is_source_tweet"):
                thread_src_vec[tid] = raw_doc_vecs[i]

    sid_has_same_event_tweets: Dict[Tuple[int, str], int] = Counter()
    for d, p2 in zip(docs, pred_l2):
        if d.get("doc_type") == "tweet" and int(p2) != -1:
            sid_has_same_event_tweets[(int(p2), d["eval_only"]["level1_event"])] += 1

    news_total = 0
    news_l1_hit = 0
    news_l2_exact_dom_hit = 0
    news_l2_syn_hit = 0
    news_l2_mixed_fusion = 0

    for d, p1, p2 in zip(docs, pred_l1, pred_l2):
        if d.get("doc_type") != "news":
            continue
        news_total += 1
        true_ev = d["eval_only"]["level1_event"]
        tid = d["eval_only"]["level2_thread_id"]
        sid = int(p2)
        if eid_to_true_ev.get(int(p1)) == true_ev:
            news_l1_hit += 1
        if sid != -1 and sid_has_same_event_tweets[(sid, true_ev)] > 0:
            news_l2_mixed_fusion += 1

        tw_cnt = thread_tweet_l2.get(tid)
        if tw_cnt and sid != -1:
            dom_sid = tw_cnt.most_common(1)[0][0]
            if sid == dom_sid:
                news_l2_exact_dom_hit += 1
                news_l2_syn_hit += 1
                continue

        if sid != -1 and tid in thread_src_vec:
            v_gt = thread_src_vec[tid]
            for oth_tid, oth_cnt in thread_tweet_l2.items():
                if thread_ev.get(oth_tid) == true_ev and oth_tid in thread_src_vec and oth_cnt:
                    if oth_cnt.most_common(1)[0][0] == sid:
                        if float(v_gt @ thread_src_vec[oth_tid]) >= 0.72:
                            news_l2_syn_hit += 1
                            break

    return {
        "n_news": news_total,
        "news_l1_event_acc": float(news_l1_hit / max(news_total, 1)),
        "news_l2_exact_dominant_subtopic_acc": float(news_l2_exact_dom_hit / max(news_total, 1)),
        "news_l2_synonymous_story_acc": float(news_l2_syn_hit / max(news_total, 1)),
        "news_l2_mixed_tweet_fusion_rate": float(news_l2_mixed_fusion / max(news_total, 1)),
    }


def evaluate_sdqc(
    docs: Sequence[Dict[str, Any]],
    pred_sdqc: Sequence[Optional[str]],
) -> Dict[str, Any]:
    classes = ["support", "deny", "query", "comment"]
    y_true: List[str] = []
    y_pred: List[str] = []
    for d, p in zip(docs, pred_sdqc):
        gt = d["eval_only"].get("level3_sdqc")
        if gt in classes:
            y_true.append(gt)
            y_pred.append(p if p in classes else "comment")
    if not y_true:
        return {"n_tweets": 0, "accuracy": 0.0, "macro_f1": 0.0, "weighted_f1": 0.0, "per_class_f1": {}}
    per_cls = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    return {
        "n_tweets": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=classes, average="weighted", zero_division=0)),
        "per_class_f1": {c: float(v) for c, v in zip(classes, per_cls)},
    }


def _bidirectional_majority_map(true_lbls: Sequence[Any], pred_lbls: Sequence[int]) -> Dict[int, Any]:
    """
    Strict one-to-one cluster naming (audit item 4): a predicted cluster `c` is mapped to true class `t` ONLY IF
    `t` is the majority true class inside `c` AND `c` is the dominant predicted cluster of `t`.
    Clusters failing either direction are unmapped (their members count as errors). Merging many true classes into
    one cluster therefore earns credit for at most one class.
    """
    by_c: Dict[int, Counter] = defaultdict(Counter)
    by_t: Dict[Any, Counter] = defaultdict(Counter)
    for t, c in zip(true_lbls, pred_lbls):
        if int(c) == -1:
            continue
        by_c[int(c)][t] += 1
        by_t[t][int(c)] += 1
    t_dom = {t: cnt.most_common(1)[0][0] for t, cnt in by_t.items() if cnt}
    out: Dict[int, Any] = {}
    for c, cnt in by_c.items():
        t_maj = cnt.most_common(1)[0][0]
        if t_dom.get(t_maj) == c:
            out[c] = t_maj
    return out


def b_cubed_f1(true_lbls: Sequence[Any], pred_lbls: Sequence[Any]) -> Dict[str, float]:
    """B-cubed precision / recall / F1 (penalizes both merging and splitting)."""
    n = len(true_lbls)
    if n == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    pair = Counter(zip(true_lbls, pred_lbls))
    t_cnt = Counter(true_lbls)
    p_cnt = Counter(pred_lbls)
    prec = sum(v * v / p_cnt[p] for (t, p), v in pair.items()) / n
    rec = sum(v * v / t_cnt[t] for (t, p), v in pair.items()) / n
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1)}


def online_strict_correctness(
    offline_docs: Sequence[Dict[str, Any]],
    online_docs: Sequence[Dict[str, Any]],
    offline_l1: np.ndarray,
    offline_l2: np.ndarray,
    online_l1: np.ndarray,
    online_l2: np.ndarray,
) -> Tuple[List[bool], List[bool]]:
    """Per-online-doc L1 / L2 correctness under the strict frozen-offline + bidirectional rule (audit item 4)."""
    off_ev = [d["eval_only"]["level1_event"] for d in offline_docs]
    on_ev = [d["eval_only"]["level1_event"] for d in online_docs]
    off_th = [d["eval_only"]["level2_thread_id"] for d in offline_docs]
    on_th = [d["eval_only"]["level2_thread_id"] for d in online_docs]
    n_on = len(online_docs)

    eid_map = _bidirectional_majority_map(off_ev, offline_l1.tolist())
    off_eids = set(offline_l1.tolist()) - {-1}
    off_evs = set(off_ev)
    nidx = [i for i in range(n_on) if on_ev[i] not in off_evs]
    new_e = {c: t for c, t in _bidirectional_majority_map([on_ev[i] for i in nidx], [int(online_l1[i]) for i in nidx]).items() if c not in off_eids}

    sid_map = _bidirectional_majority_map(off_th, offline_l2.tolist())
    off_sids = set(offline_l2.tolist()) - {-1}
    off_ths = set(off_th)
    tidx = [i for i in range(n_on) if on_th[i] not in off_ths]
    new_s = {c: t for c, t in _bidirectional_majority_map([on_th[i] for i in tidx], [int(online_l2[i]) for i in tidx]).items() if c not in off_sids}

    l1_ok: List[bool] = []
    l2_ok: List[bool] = []
    for i in range(n_on):
        p1, p2 = int(online_l1[i]), int(online_l2[i])
        ok1 = p1 != -1 and ((eid_map.get(p1) == on_ev[i]) if p1 in off_eids else (new_e.get(p1) == on_ev[i]))
        ok2 = p2 != -1 and ((sid_map.get(p2) == on_th[i]) if on_th[i] in off_ths else (new_s.get(p2) == on_th[i]))
        l1_ok.append(bool(ok1))
        l2_ok.append(bool(ok2))
    return l1_ok, l2_ok


def evaluate_three_level_results(
    offline_docs: Sequence[Dict[str, Any]],
    online_docs: Sequence[Dict[str, Any]],
    offline_l1: np.ndarray,
    offline_l2: np.ndarray,
    offline_l3: Sequence[Optional[str]],
    online_l1: np.ndarray,
    online_l2: np.ndarray,
    online_l3: Sequence[Optional[str]],
    raw_doc_vecs: np.ndarray,
) -> Dict[str, Any]:
    """
    Fairness-remediated evaluator (audit item 4).

    Online (held-out) routing / joint metrics:
      - Known events / threads: cluster -> class mapping is FROZEN from OFFLINE predictions only and must be
        bidirectional (no online ground truth is used to name an offline cluster).
      - Newly emerging events / threads: an online-only predicted cluster earns credit only if it is in a
        bidirectional majority relation with one unseen true class among the online-new docs, so hatching one
        catch-all "new" cluster is no longer counted as correct for every new thread.
      - Joint L1 x L2 x L3 accuracy is computed on HELD-OUT online tweets only.
    Full-data clustering scores (NMI / ARI / AMI / B-cubed) are reported separately as offline + overall clustering
    quality. The legacy one-directional "thread-majority" joint score is kept only as `legacy_*` for transparency.
    """
    n_off = len(offline_docs)
    n_on = len(online_docs)
    off_true_ev = [d["eval_only"]["level1_event"] for d in offline_docs]
    on_true_ev = [d["eval_only"]["level1_event"] for d in online_docs]
    off_valid_m = offline_l1 != -1
    off_ev_valid_true = [off_true_ev[i] for i in range(n_off) if off_valid_m[i]]
    off_ev_valid_pred = offline_l1[off_valid_m]

    # ---- L1 naming frozen on offline data (bidirectional) ----
    eid_to_true_ev: Dict[int, str] = _bidirectional_majority_map(off_true_ev, offline_l1.tolist())
    offline_eids: Set[int] = set(offline_l1.tolist()) - {-1}
    offline_events: Set[str] = set(off_true_ev)

    # ---- Online-only (newly hatched) L1 clusters: bidirectional among online docs of unseen events ----
    new_ev_idx = [i for i in range(n_on) if on_true_ev[i] not in offline_events]
    new_ev_map = _bidirectional_majority_map(
        [on_true_ev[i] for i in new_ev_idx], [int(online_l1[i]) for i in new_ev_idx]
    )
    new_eid_to_true_ev = {c: t for c, t in new_ev_map.items() if c not in offline_eids}

    def _l1_ok_online(i: int) -> bool:
        p = int(online_l1[i])
        if p == -1:
            return False
        if p in offline_eids:
            return eid_to_true_ev.get(p) == on_true_ev[i]
        return new_eid_to_true_ev.get(p) == on_true_ev[i]

    l1_offline = {
        "n_docs": n_off,
        "n_discovered_events": len(offline_eids),
        "n_true_events": len(offline_events),
        "covered_true_events": len(set(eid_to_true_ev.values())),
        "event_purity": float(compute_cluster_purity(off_ev_valid_true, off_ev_valid_pred)) if len(off_ev_valid_pred) else 0.0,
        "ari": float(adjusted_rand_score(off_ev_valid_true, off_ev_valid_pred)) if len(off_ev_valid_pred) else 0.0,
        "nmi": float(normalized_mutual_info_score(off_ev_valid_true, off_ev_valid_pred)) if len(off_ev_valid_pred) else 0.0,
        "ami": float(adjusted_mutual_info_score(off_ev_valid_true, off_ev_valid_pred)) if len(off_ev_valid_pred) else 0.0,
        "hungarian_acc": float(compute_hungarian_accuracy(off_ev_valid_true, off_ev_valid_pred)) if len(off_ev_valid_pred) else 0.0,
        "b_cubed": b_cubed_f1(off_ev_valid_true, off_ev_valid_pred.tolist()) if len(off_ev_valid_pred) else {"f1": 0.0},
    }

    on_l1_correct = sum(1 for i in range(n_on) if _l1_ok_online(i))
    on_valid_m = online_l1 != -1
    on_ev_valid_true = [on_true_ev[i] for i in range(n_on) if on_valid_m[i]]
    on_ev_valid_pred = online_l1[on_valid_m]
    l1_online = {
        "n_docs": n_on,
        "n_new_event_docs": len(new_ev_idx),
        "online_event_routing_acc": float(on_l1_correct / max(n_on, 1)),
        "event_purity": float(compute_cluster_purity(on_ev_valid_true, on_ev_valid_pred)) if len(on_ev_valid_pred) else 0.0,
        "ari": float(adjusted_rand_score(on_ev_valid_true, on_ev_valid_pred)) if len(on_ev_valid_pred) else 0.0,
        "nmi": float(normalized_mutual_info_score(on_ev_valid_true, on_ev_valid_pred)) if len(on_ev_valid_pred) else 0.0,
    }

    off_threads = [d["eval_only"]["level2_thread_id"] for d in offline_docs]
    on_threads = [d["eval_only"]["level2_thread_id"] for d in online_docs]
    all_docs = list(offline_docs) + list(online_docs)
    all_l1 = np.concatenate([offline_l1, online_l1])
    all_l2 = np.concatenate([offline_l2, online_l2])
    all_threads = off_threads + on_threads

    off_l2_m = offline_l2 != -1
    off_th_v = [off_threads[i] for i in range(n_off) if off_l2_m[i]]
    off_p2_v = offline_l2[off_l2_m]

    offline_thread_set: Set[str] = set(off_threads)
    offline_sid_set: Set[int] = set(offline_l2.tolist()) - {-1}
    sid_to_thread_off = _bidirectional_majority_map(off_threads, offline_l2.tolist())

    cont_idxs = [i for i, th in enumerate(on_threads) if th in offline_thread_set]
    new_sub_idxs = [i for i, th in enumerate(on_threads) if th not in offline_thread_set]
    new_sub_map = _bidirectional_majority_map(
        [on_threads[i] for i in new_sub_idxs], [int(online_l2[i]) for i in new_sub_idxs]
    )
    new_sid_to_thread = {c: t for c, t in new_sub_map.items() if c not in offline_sid_set}

    def _l2_ok_online(i: int) -> bool:
        p = int(online_l2[i])
        if p == -1:
            return False
        if on_threads[i] in offline_thread_set:
            return sid_to_thread_off.get(p) == on_threads[i]
        return new_sid_to_thread.get(p) == on_threads[i]

    cont_exact_hits = sum(1 for i in cont_idxs if _l2_ok_online(i))
    new_sub_hatched_hits = sum(1 for i in new_sub_idxs if _l2_ok_online(i))
    new_sub_true = [on_threads[i] for i in new_sub_idxs]
    new_sub_pred = [int(online_l2[i]) for i in new_sub_idxs]

    all_news_align = _cross_genre_news_subtopic_alignment(all_docs, all_l1, all_l2, raw_doc_vecs, eid_to_true_ev)
    all_l2_m = all_l2 != -1
    all_th_v = [all_threads[i] for i in range(len(all_docs)) if all_l2_m[i]]
    all_p2_v = all_l2[all_l2_m]

    l2_metrics = {
        "n_offline_discovered_subtopics": len(offline_sid_set),
        "n_total_discovered_subtopics": len(set(all_l2.tolist()) - {-1}),
        "offline_intra_thread_cohesion": _intra_thread_cohesion(off_threads, offline_l2),
        "overall_intra_thread_cohesion": _intra_thread_cohesion(all_threads, all_l2),
        "overall_b_cubed": b_cubed_f1(all_th_v, all_p2_v.tolist()) if len(all_p2_v) else {"f1": 0.0},
        "offline_subtopic_nmi": float(normalized_mutual_info_score(off_th_v, off_p2_v)) if len(off_p2_v) else 0.0,
        "offline_subtopic_v_measure": float(v_measure_score(off_th_v, off_p2_v)) if len(off_p2_v) else 0.0,
        "offline_subtopic_homogeneity": float(homogeneity_score(off_th_v, off_p2_v)) if len(off_p2_v) else 0.0,
        "offline_subtopic_completeness": float(completeness_score(off_th_v, off_p2_v)) if len(off_p2_v) else 0.0,
        "overall_subtopic_nmi": float(normalized_mutual_info_score(all_th_v, all_p2_v)) if len(all_p2_v) else 0.0,
        "overall_subtopic_ami": float(adjusted_mutual_info_score(all_th_v, all_p2_v)) if len(all_p2_v) else 0.0,
        "overall_subtopic_ari": float(adjusted_rand_score(all_th_v, all_p2_v)) if len(all_p2_v) else 0.0,
        "overall_subtopic_purity": float(compute_cluster_purity(all_th_v, all_p2_v)) if len(all_p2_v) else 0.0,
        "online_continuing_subtopic_exact_acc": float(cont_exact_hits / max(len(cont_idxs), 1)),
        "online_newly_emerging_subtopic_hatch_rate": float(new_sub_hatched_hits / max(len(new_sub_idxs), 1)),
        "online_new_subtopic_ari": float(adjusted_rand_score(new_sub_true, new_sub_pred)) if len(new_sub_idxs) > 1 else 0.0,
        "online_new_subtopic_b_cubed": b_cubed_f1(new_sub_true, new_sub_pred) if new_sub_idxs else {"f1": 0.0},
        "online_hybrid_subtopic_routing_acc": float((cont_exact_hits + new_sub_hatched_hits) / max(n_on, 1)),
        "n_online_continuing": len(cont_idxs),
        "n_online_new_thread": len(new_sub_idxs),
        "cross_genre_news_alignment_all76": all_news_align,
    }

    l3_off = evaluate_sdqc(offline_docs, offline_l3)
    l3_on = evaluate_sdqc(online_docs, online_l3)
    all_l3 = list(offline_l3) + list(online_l3)
    l3_all = evaluate_sdqc(all_docs, all_l3)

    # ---- Strict joint accuracy on HELD-OUT online tweets only ----
    joint_hits = 0
    joint_total = 0
    for i, d in enumerate(online_docs):
        gt_sdqc = d["eval_only"].get("level3_sdqc")
        if not gt_sdqc:
            continue
        joint_total += 1
        if _l1_ok_online(i) and _l2_ok_online(i) and online_l3[i] == gt_sdqc:
            joint_hits += 1

    # ---- Full-data diagnostic with bidirectional majority (not a held-out score) ----
    sid_to_thread_all = _bidirectional_majority_map(all_threads, all_l2.tolist())
    eid_to_ev_all = _bidirectional_majority_map([d["eval_only"]["level1_event"] for d in all_docs], all_l1.tolist())
    diag_hits = 0
    diag_total = 0
    legacy_hits = 0
    th_dom_all: Dict[str, int] = {}
    by_all_th: Dict[str, Counter] = defaultdict(Counter)
    for th, p2 in zip(all_threads, all_l2.tolist()):
        if p2 != -1:
            by_all_th[th][int(p2)] += 1
    for th, cnt in by_all_th.items():
        th_dom_all[th] = cnt.most_common(1)[0][0]
    legacy_eid = {}
    for eid in sorted(offline_eids):
        sub_t = [off_true_ev[k] for k in range(n_off) if int(offline_l1[k]) == eid]
        if sub_t:
            legacy_eid[eid] = Counter(sub_t).most_common(1)[0][0]
    for i, d in enumerate(all_docs):
        gt_sdqc = d["eval_only"].get("level3_sdqc")
        if not gt_sdqc:
            continue
        diag_total += 1
        ok3 = all_l3[i] == gt_sdqc
        if ok3 and eid_to_ev_all.get(int(all_l1[i])) == d["eval_only"]["level1_event"] and sid_to_thread_all.get(int(all_l2[i])) == all_threads[i]:
            diag_hits += 1
        if ok3 and legacy_eid.get(int(all_l1[i])) == d["eval_only"]["level1_event"] and int(all_l2[i]) == th_dom_all.get(all_threads[i], -999):
            legacy_hits += 1

    return {
        "level1_offline": l1_offline,
        "level1_online": l1_online,
        "level2_subtopics": l2_metrics,
        "level3_sdqc_offline": l3_off,
        "level3_sdqc_online": l3_on,
        "level3_sdqc_overall": l3_all,
        "joint_3level_tweet_accuracy": float(joint_hits / max(joint_total, 1)),
        "joint_3level_heldout_n": joint_total,
        "joint_3level_all_bidirectional_diagnostic": float(diag_hits / max(diag_total, 1)),
        "legacy_joint_3level_thread_majority": float(legacy_hits / max(diag_total, 1)),
    }
