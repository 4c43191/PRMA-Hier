"""
Supplement Experiment: 2026 Text / Hierarchical Clustering New Baselines — Full 13-Metric Comparison
Across all 3 open-set benchmarks (CrisisLexT26, CrisisNLP, HumAID), using identical frozen
BAAI/bge-base-en-v1.5 embeddings, identical LLM (AIService), strictly offline induction,
identical shared open-set router (`route_online_symmetric`, block_size=180), and identical evaluator:

  1. `k-LLMmeans` (ICLR 2026, Diaz-Rodriguez et al., "Summaries as Centroids for Interpretable and
     Scalable Text Clustering", official code: jairoadiazr/k-LLMmeans):
     - Iterative KMeans with dynamic LLM summary-centroid updates (k-means++ representative sampling,
       official summarization prompt, summary re-embedding via frozen BGE, silhouette-selected K, 0 GT K).
     - Applied recursively to L1 and within-parent L2 (both E2E and Oracle-L1), then shared open-set router.

  2. `BoT` / `LeBoT` (ACL 2026 Long, Lin, Hasibi & Verberne, "LLMs Enable Bag-of-Texts Representations
     for Short-Text Clustering", official code: tom192180/BoT_vector):
     - Faithful official Bag-of-Texts iterative neighborhood selection prompt (`PromptTemplate.topic_datasets`)
       + sparse BoT mean-pooling & L2-normalization (`initial` + 2 `iterative` rounds) on an offline
       stratified medoid subset (`n_sub=220`, `M=55` basis texts, `budget_num=10`) to match TopicGPT/PRMA
       API call budget, followed by the paper's Knowledge Distillation MLP mapping frozen BGE -> distilled
       BoT vectors for all offline + online docs (0 online LLM calls).
     - Unsupervised agglomerative L1 + within-parent L2 (E2E & Oracle-L1) + shared open-set router.

Usage:
  python -m open_set_hier_prma.run_supp_2026_baselines
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import warnings
from typing import Any, Dict, List, Sequence, Tuple

warnings.filterwarnings("ignore")
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans, kmeans_plusplus
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.neural_network import MLPRegressor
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
    select_unsupervised_agglom_labels,
)
from src.standalone_pheme.metrics_3level import evaluate_three_level_results
from open_set_hier_prma.datasets import load_all_open_set_benchmarks

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 1. k-LLMmeans (ICLR 2026, official jairoadiazr/k-LLMmeans algorithm)
# ==============================================================================
def _select_k_unsupervised(X: np.ndarray, k_min: int, k_max: int, seed: int = 42) -> int:
    n = X.shape[0]
    hi = min(k_max, max(k_min, n // 6))
    if hi <= k_min:
        return max(1, min(n, k_min))
    best_k, best_s = k_min, -2.0
    for k in range(k_min, hi + 1):
        km = KMeans(n_clusters=k, init="k-means++", n_init=5, random_state=seed)
        lbl = km.fit_predict(X)
        if len(set(lbl.tolist())) < 2:
            continue
        s = float(silhouette_score(X, lbl, metric="cosine"))
        if s > best_s:
            best_s, best_k = s, k
    return best_k


def _kllmmeans_cluster(
    texts: Sequence[str],
    features: np.ndarray,
    num_clusters: int,
    ai: AIService,
    bge_enc: SentenceTransformer,
    cache_prefix: str,
    force_context_length: int = 12,
    max_llm_iter: int = 3,
    max_iter: int = 100,
    tol: float = 1e-4,
    random_state: int = 42,
) -> Tuple[np.ndarray, int]:
    """Faithful port of `kLLMmeans()` from `jairoadiazr/k-LLMmeans/kLLMmeans.py`."""
    n = len(texts)
    if n <= num_clusters or num_clusters <= 1:
        return np.zeros(n, dtype=np.int64), 0

    X = features.astype(np.float64)
    tmp_kmeans_iterations = max(5, int(max_iter / (max_llm_iter + 1)))
    km = KMeans(n_clusters=num_clusters, init="k-means++", max_iter=tmp_kmeans_iterations, n_init=5, random_state=random_state)
    assignments = km.fit_predict(X)
    centroids = safe_l2_normalize(km.cluster_centers_)
    n_llm_calls = 0

    def _summarize_one(c_idx: int, c_texts: List[str], it: int) -> Tuple[int, str, bool]:
        if not c_texts:
            return c_idx, "", False
        joined = "\n".join(t[:260] for t in c_texts)
        ck = hashlib.md5(f"kllmmeans_iclr26_v1||{cache_prefix}||it{it}||c{c_idx}||{joined}".encode("utf-8")).hexdigest()[:16]
        hit = ai.llm_cache.get("kllmmeans_iclr26_sum_v1", ck)
        if isinstance(hit, str) and hit.strip():
            return c_idx, hit.strip(), False
        # Exact official prompt from kLLMmeans.py line 183
        prompt = "Write a single sentence that represents the following cluster concisely:\n\n" + joined
        resp = ai.chat_completion(
            prompt=prompt,
            system_prompt="You are a helpful assistant summarizing text clusters.",
            model=ai.fast_model,
            temperature=0.0,
            max_tokens=600,
            cache_task="kllmmeans_iclr26_sum_v1",
            cache_key=ck,
        )
        out_s = (resp or c_texts[0]).strip()[:320]
        return c_idx, out_s, True

    for it in range(1, max_llm_iter + 1):
        clustered_texts: List[List[str]] = [[] for _ in range(num_clusters)]
        for c_id in range(num_clusters):
            idx_list = np.where(assignments == c_id)[0].tolist()
            if not idx_list:
                continue
            if force_context_length > 0 and len(idx_list) > force_context_length:
                sub_emb = X[idx_list]
                _, sel = kmeans_plusplus(sub_emb, n_clusters=force_context_length, random_state=random_state + it)
                clustered_texts[c_id] = [str(texts[idx_list[s]]) for s in sel]
            else:
                clustered_texts[c_id] = [str(texts[i]) for i in idx_list]

        summaries = [""] * num_clusters
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_summarize_one, c_id, clustered_texts[c_id], it) for c_id in range(num_clusters)]
            for fut in futs:
                c_id, s_txt, called = fut.result()
                summaries[c_id] = s_txt or "general topic"
                if called:
                    n_llm_calls += 1

        sum_emb = safe_l2_normalize(
            bge_enc.encode(summaries, batch_size=32, normalize_embeddings=True, show_progress_bar=False).astype(np.float64)
        )
        # Center summary embeddings with the same offline cluster space
        shift = float(np.linalg.norm(centroids - sum_emb, axis=1).sum())
        centroids = sum_emb
        if shift < tol:
            break
        km = KMeans(n_clusters=num_clusters, init=centroids, n_init=1, max_iter=tmp_kmeans_iterations, random_state=random_state)
        assignments = km.fit_predict(X)

    return assignments.astype(np.int64), n_llm_calls


def run_kllmmeans_2level(
    ds_name: str,
    off_d: Sequence[Dict[str, Any]],
    on_d: Sequence[Dict[str, Any]],
    c_all: np.ndarray,
    raw_vecs: np.ndarray,
    ai: AIService,
    bge_enc: SentenceTransformer,
) -> Tuple[Dict[str, Any], int]:
    n_off, n_on = len(off_d), len(on_d)
    all_docs = list(off_d) + list(on_d)
    all_ev = [d["eval_only"]["level1_event"] for d in all_docs]
    ev_names = sorted(set(all_ev[:n_off]))
    e2i = {e: i for i, e in enumerate(ev_names)}
    off_l1_ora = np.array([e2i[e] for e in all_ev[:n_off]], dtype=np.int64)

    off_texts = [str(d.get("clean_text") or "") for d in off_d]
    c_off = c_all[:n_off]
    tot_calls = 0

    # Stage 1: L1 via k-LLMmeans (unsupervised K in [5, 16])
    k1 = _select_k_unsupervised(c_off, k_min=5, k_max=16, seed=42)
    off_l1, c1 = _kllmmeans_cluster(
        off_texts, c_off, k1, ai, bge_enc, cache_prefix=f"{ds_name}_l1", force_context_length=12, max_llm_iter=3
    )
    tot_calls += c1

    # Stage 2: Within-parent L2 via k-LLMmeans (for both E2E and Oracle-L1)
    def _run_l2_parents(p_l1: np.ndarray, tag: str) -> Tuple[np.ndarray, int]:
        off_l2 = np.zeros(n_off, dtype=np.int64)
        next_sid = 0
        calls_l2 = 0
        for eid in sorted(set(p_l1.tolist())):
            ms = [i for i in range(n_off) if int(p_l1[i]) == eid]
            if len(ms) < 10:
                for gi in ms:
                    off_l2[gi] = next_sid
                next_sid += 1
                continue
            sub_x = safe_l2_normalize(c_off[ms] - c_off[ms].mean(axis=0, keepdims=True))
            k2 = _select_k_unsupervised(sub_x, k_min=2, k_max=min(8, max(2, len(ms) // 18)), seed=42 + eid)
            sub_lbl, cc = _kllmmeans_cluster(
                [off_texts[i] for i in ms],
                sub_x,
                k2,
                ai,
                bge_enc,
                cache_prefix=f"{ds_name}_{tag}_p{eid}",
                force_context_length=10,
                max_llm_iter=2,
                random_state=42 + eid,
            )
            calls_l2 += cc
            uniq = sorted(set(sub_lbl.tolist()))
            remap = {u: next_sid + k for k, u in enumerate(uniq)}
            for loc, gi in enumerate(ms):
                off_l2[gi] = remap[int(sub_lbl[loc])]
            next_sid += len(uniq)
        return off_l2, calls_l2

    off_l2_e, ce = _run_l2_parents(off_l1, "e2e")
    off_l2_o, co = _run_l2_parents(off_l1_ora, "ora")
    tot_calls += ce + co

    o1, o2, on1, on2 = route_online_symmetric(off_l1, off_l2_e, c_all, c_all, n_off, n_on, mode="open_set")
    oo1, oo2, oon1, oon2 = route_online_symmetric(off_l1_ora, off_l2_o, c_all, c_all, n_off, n_on, mode="open_set", oracle_l1_events=all_ev)
    me = evaluate_three_level_results(off_d, on_d, o1, o2, [None]*n_off, on1, on2, [None]*n_on, raw_vecs)
    mo = evaluate_three_level_results(off_d, on_d, oo1, oo2, [None]*n_off, oon1, oon2, [None]*n_on, raw_vecs)["level2_subtopics"]
    return _pack_13_metrics(me, mo), tot_calls


# ==============================================================================
# 2. BoT / LeBoT (ACL 2026 Long, official tom192180/BoT_vector + KD Distillation)
# ==============================================================================
def _bot_prompt_topic(target: str, demo_examples: List[str]) -> str:
    """Exact official `PromptTemplate.topic_datasets` prompt from `tom192180/BoT_vector/prompt_template.py`."""
    demo_str = "\n".join(f"{i+1}. {ex.strip()[:220]}" for i, ex in enumerate(demo_examples))
    target_str = target.strip()[:240]
    return (
        "Task Instructions:\n\n"
        "Compare each Candidate Text to the Target Text. Select only Candidates with the same topic as the Target Text.\n\n"
        "Answer Format:\n"
        "1. Only provide the final selection of Candidate Texts by listing their numbers.\n"
        "2. If Candidates 3, 4, and 9 match, write: The Candidate Text number(s): 3, 4, 9\n"
        "3. If no Candidates match, write: The Candidate Text number(s): none\n"
        "Note: Stick to the answer format and avoid providing extra explanations.\n\n"
        "Task:\n"
        f"Target Text: {target_str}\n"
        f"Candidate Texts:\n{demo_str}\n"
    )


def _build_bot_distilled_vectors(
    ds_name: str,
    off_d: Sequence[Dict[str, Any]],
    c_all: np.ndarray,
    ai: AIService,
    n_sub: int = 200,
    m_basis: int = 50,
    budget_num: int = 10,
    n_iter: int = 2,
    seed: int = 42,
) -> Tuple[np.ndarray, int]:
    """
    Faithful Scalable LeBoT (Lin et al., ACL 2026 Long):
      1. Stratified medoid subset selection (`n_sub` offline docs) + `initial_grouping()` (`m_basis` medoids).
      2. Official BoT LLM selection (`mode='initial'` + `n_iter` iterative updates of sparse BoT vectors
         via mean-pooling & L2-normalization, concatenated with dense BGE vectors).
      3. Knowledge Distillation MLP (strictly fitted on offline `n_sub`) mapping frozen BGE -> distilled
         BoT vector space for all offline + online docs (0 online LLM calls).
    """
    n_off = len(off_d)
    c_off = c_all[:n_off]
    off_texts = [str(d.get("clean_text") or "") for d in off_d]

    # Step 1: Stratified offline subset via Ward medoids (covers every micro-cluster of offline corpus)
    n_s = min(n_sub, n_off)
    agg_sub = AgglomerativeClustering(n_clusters=n_s, linkage="ward").fit_predict(c_off)
    sub_idxs: List[int] = []
    for cid in sorted(set(agg_sub.tolist())):
        mem = np.where(agg_sub == cid)[0]
        if len(mem) == 1:
            sub_idxs.append(int(mem[0]))
        else:
            dmat = pairwise_distances(c_off[mem], metric="cosine")
            sub_idxs.append(int(mem[int(np.argmin(dmat.sum(axis=1)))]))

    sub_texts = [off_texts[i] for i in sub_idxs]
    sub_dense = c_off[sub_idxs].astype(np.float64)

    # Step 2: Official `initial_grouping()` into `m_basis` Ward medoids -> one-hot sparse basis vectors
    m_b = min(m_basis, n_s)
    agg_b = AgglomerativeClustering(n_clusters=m_b, linkage="ward").fit_predict(sub_dense)
    basis_loc: List[int] = []
    for cid in sorted(set(agg_b.tolist())):
        mem = np.where(agg_b == cid)[0]
        dmat = pairwise_distances(sub_dense[mem], metric="cosine")
        basis_loc.append(int(mem[int(np.argmin(dmat.sum(axis=1)))]))

    sparse_vecs: List[Any] = [None] * n_s
    for bi, loc in enumerate(basis_loc):
        v = np.zeros(m_b, dtype=np.float64)
        v[bi] = 1.0
        sparse_vecs[loc] = v

    api_calls = 0

    def _query_bot(loc_i: int, cand_locs: List[int], tag: str) -> Tuple[int, List[int], bool]:
        target = sub_texts[loc_i]
        demos = [sub_texts[j] for j in cand_locs]
        prompt = _bot_prompt_topic(target, demos)
        ck = hashlib.md5(f"bot_acl26_v1||{ds_name}||{tag}||{prompt}".encode("utf-8")).hexdigest()[:16]
        hit = ai.llm_cache.get("bot_acl26_select_v1", ck)
        called = False
        if isinstance(hit, str) and hit.strip():
            pred = hit.lower()
        else:
            resp = ai.chat_completion(
                prompt=prompt,
                system_prompt="You are a chatbot that always answers with accurate responses.",
                model=ai.fast_model,
                temperature=0.0,
                max_tokens=600,
                cache_task="bot_acl26_select_v1",
                cache_key=ck,
            )
            pred = (resp or "none").lower()
            called = True
        if "none" in pred:
            return loc_i, [], called
        picked = []
        for num in re.findall(r"\d+", pred):
            idx0 = int(num) - 1
            if 0 <= idx0 < len(cand_locs):
                picked.append(cand_locs[idx0])
        return loc_i, sorted(set(picked)), called

    # Step 3a: `mode = 'initial'` — build sparse BoT vectors for non-basis docs against `basis_loc`
    basis_emb = sub_dense[basis_loc]
    d_init = pairwise_distances(sub_dense, basis_emb, metric="cosine")
    todo_init = [i for i in range(n_s) if sparse_vecs[i] is None]
    jobs_init = [
        (i, [basis_loc[b] for b in np.argsort(d_init[i])[: min(budget_num, m_b)].tolist()])
        for i in todo_init
    ]
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = [pool.submit(_query_bot, i, cands, "init") for i, cands in jobs_init]
        for fut in futs:
            loc_i, pos_locs, called = fut.result()
            if called:
                api_calls += 1
            if pos_locs:
                v = np.mean([sparse_vecs[p] for p in pos_locs], axis=0)
                nrm = float(np.linalg.norm(v))
                sparse_vecs[loc_i] = v / nrm if nrm > 1e-12 else v

    # Official `_extend_dimension()` for unmatched docs
    none_locs = [i for i in range(n_s) if sparse_vecs[i] is None]
    cur_dim = m_b
    if none_locs:
        new_dim = m_b + len(none_locs)
        for i in range(n_s):
            if sparse_vecs[i] is not None:
                sparse_vecs[i] = np.concatenate([sparse_vecs[i], np.zeros(len(none_locs), dtype=np.float64)])
        for k, loc_i in enumerate(none_locs):
            v = np.zeros(new_dim, dtype=np.float64)
            v[m_b + k] = 1.0
            sparse_vecs[loc_i] = v
        cur_dim = new_dim

    # Step 3b: `mode = 'iterative'` (`n_iter` refinement rounds, exact `_update_vec` mean-pooling + convergence)
    converged = np.zeros(n_s, dtype=np.int64)
    for it in range(1, n_iter + 1):
        S_arr = np.vstack(sparse_vecs)
        comb = np.concatenate([S_arr, sub_dense], axis=1)
        d_iter = pairwise_distances(comb, comb, metric="cosine")
        np.fill_diagonal(d_iter, np.inf)
        active = [i for i in range(n_s) if converged[i] == 0]
        if not active:
            break
        jobs_it = [(i, np.argsort(d_iter[i])[: min(budget_num, n_s - 1)].tolist()) for i in active]
        old_sparse = [v.copy() for v in sparse_vecs]
        with ThreadPoolExecutor(max_workers=10) as pool:
            futs = [pool.submit(_query_bot, i, cands, f"iter{it}") for i, cands in jobs_it]
            for fut in futs:
                loc_i, pos_locs, called = fut.result()
                if called:
                    api_calls += 1
                if pos_locs:
                    v_new = old_sparse[loc_i].copy()
                    for p in pos_locs:
                        v_new += old_sparse[p]
                    v_new /= float(1 + len(pos_locs))
                    nrm = float(np.linalg.norm(v_new))
                    if nrm > 1e-12:
                        v_new /= nrm
                    if float(np.dot(old_sparse[loc_i], v_new)) > 0.99:
                        converged[loc_i] = 1
                    else:
                        sparse_vecs[loc_i] = v_new
                else:
                    converged[loc_i] = 1

    # Step 4: Knowledge Distillation MLP (strictly on offline `n_sub`!) -> full offline + online BoT space
    S_final = safe_l2_normalize(np.vstack(sparse_vecs))
    comb_target = safe_l2_normalize(np.concatenate([S_final, sub_dense], axis=1))
    svd_dim = min(128, comb_target.shape[0] - 1, comb_target.shape[1] - 1)
    svd = TruncatedSVD(n_components=svd_dim, random_state=seed)
    Y_sub = safe_l2_normalize(svd.fit_transform(comb_target))

    mlp = MLPRegressor(
        hidden_layer_sizes=(256, 256),
        activation="relu",
        alpha=1e-2,
        max_iter=300,
        random_state=seed,
    )
    mlp.fit(sub_dense, Y_sub)
    pred_all = mlp.predict(c_all.astype(np.float64))
    # Offline-only centering so offline & online docs share the exact same isotropic MLP output geometry
    bot_all = safe_l2_normalize(pred_all - pred_all[:n_off].mean(axis=0, keepdims=True))
    return bot_all.astype(np.float32), api_calls


def run_bot_2level(
    ds_name: str,
    off_d: Sequence[Dict[str, Any]],
    on_d: Sequence[Dict[str, Any]],
    c_all: np.ndarray,
    raw_vecs: np.ndarray,
    ai: AIService,
) -> Tuple[Dict[str, Any], int]:
    n_off, n_on = len(off_d), len(on_d)
    all_docs = list(off_d) + list(on_d)
    all_ev = [d["eval_only"]["level1_event"] for d in all_docs]
    ev_names = sorted(set(all_ev[:n_off]))
    e2i = {e: i for i, e in enumerate(ev_names)}
    off_l1_ora = np.array([e2i[e] for e in all_ev[:n_off]], dtype=np.int64)

    bot_all, api_calls = _build_bot_distilled_vectors(
        ds_name, off_d, c_all, ai, n_sub=200, m_basis=50, budget_num=10, n_iter=2, seed=42
    )
    bot_off = bot_all[:n_off]

    # L1 unsupervised clustering on distilled BoT space
    D1 = np.clip(1.0 - _safe_dot(bot_off, bot_off.T), 0.0, 2.0)
    off_l1, _ = select_unsupervised_agglom_labels(D1, level=1)

    def _run_l2_parents(p_l1: np.ndarray) -> np.ndarray:
        off_l2 = np.zeros(n_off, dtype=np.int64)
        next_sid = 0
        for eid in sorted(set(p_l1.tolist())):
            ms = [i for i in range(n_off) if int(p_l1[i]) == eid]
            if len(ms) < 8:
                for gi in ms:
                    off_l2[gi] = next_sid
                next_sid += 1
                continue
            sub_x = safe_l2_normalize(bot_off[ms] - bot_off[ms].mean(axis=0, keepdims=True))
            D2 = np.clip(1.0 - _safe_dot(sub_x, sub_x.T), 0.0, 2.0)
            sub_lbl, _ = select_unsupervised_agglom_labels(D2, level=2)
            uniq = sorted(set(sub_lbl.tolist()))
            remap = {u: next_sid + k for k, u in enumerate(uniq)}
            for loc, gi in enumerate(ms):
                off_l2[gi] = remap[int(sub_lbl[loc])]
            next_sid += len(uniq)
        return off_l2

    off_l2_e = _run_l2_parents(off_l1)
    off_l2_o = _run_l2_parents(off_l1_ora)

    o1, o2, on1, on2 = route_online_symmetric(off_l1, off_l2_e, bot_all, bot_all, n_off, n_on, mode="open_set")
    oo1, oo2, oon1, oon2 = route_online_symmetric(off_l1_ora, off_l2_o, bot_all, bot_all, n_off, n_on, mode="open_set", oracle_l1_events=all_ev)
    me = evaluate_three_level_results(off_d, on_d, o1, o2, [None]*n_off, on1, on2, [None]*n_on, raw_vecs)
    mo = evaluate_three_level_results(off_d, on_d, oo1, oo2, [None]*n_off, oon1, oon2, [None]*n_on, raw_vecs)["level2_subtopics"]
    return _pack_13_metrics(me, mo), api_calls


def _pack_13_metrics(me: Dict[str, Any], mo: Dict[str, Any]) -> Dict[str, Any]:
    return {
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


def main() -> None:
    t0 = time.time()
    ai = AIService(SimulationConfig())
    bge_enc = SentenceTransformer("BAAI/bge-base-en-v1.5")

    main_res = json.loads((RESULTS_DIR / "main_comparison_3bench.json").read_text(encoding="utf-8"))
    out: Dict[str, Any] = {"datasets": {}, "macro_avg": {}}
    dss = ["crisislext26_en_open", "crisisnlp_en_open", "humaid_en_open"]
    mkeys = ["l1_nmi","l1_ari","l1_purity","l1_hung","l1_on","e2e_nmi","e2e_ari","e2e_purity","e2e_hyb","ora_nmi","ora_ari","ora_purity","ora_hyb"]

    for ds_name, off_d, on_d in load_all_open_set_benchmarks(seed=42):
        print(f"\n==================== 2026 BASELINES: {ds_name.upper()} ====================", flush=True)
        n_off = len(off_d)
        rep = preencode_clustering_dataset(ds_name, off_d, on_d, ai, proj_dim=512)
        raw_vecs = rep["raw_doc_vecs"]
        c_all = safe_l2_normalize(raw_vecs - raw_vecs[:n_off].mean(axis=0, keepdims=True))

        ds_out: Dict[str, Any] = {}

        # 1. k-LLMmeans (ICLR 2026)
        ts = time.time()
        r_kl, calls_kl = run_kllmmeans_2level(ds_name, off_d, on_d, c_all, raw_vecs, ai, bge_enc)
        r_kl["elapsed_s"] = round(time.time() - ts, 1)
        r_kl["llm_calls_new"] = calls_kl
        ds_out["kllmmeans_iclr26"] = r_kl
        print(
            f"  k-LLMmeans (ICLR'26) | L1(NMI={r_kl['l1_nmi']:.3f}, Hung={r_kl['l1_hung']*100:5.2f}%, On={r_kl['l1_on']*100:5.2f}%) | "
            f"E2E(ARI={r_kl['e2e_ari']:.3f}, Hyb={r_kl['e2e_hyb']*100:5.2f}%) | ORA(ARI={r_kl['ora_ari']:.3f}, Hyb={r_kl['ora_hyb']*100:5.2f}%) ({r_kl['elapsed_s']}s)",
            flush=True,
        )

        # 2. BoT / LeBoT (ACL 2026 Long)
        ts = time.time()
        r_bt, calls_bt = run_bot_2level(ds_name, off_d, on_d, c_all, raw_vecs, ai)
        r_bt["elapsed_s"] = round(time.time() - ts, 1)
        r_bt["llm_calls_new"] = calls_bt
        ds_out["bot_acl26"] = r_bt
        print(
            f"  BoT/LeBoT  (ACL'26)  | L1(NMI={r_bt['l1_nmi']:.3f}, Hung={r_bt['l1_hung']*100:5.2f}%, On={r_bt['l1_on']*100:5.2f}%) | "
            f"E2E(ARI={r_bt['e2e_ari']:.3f}, Hyb={r_bt['e2e_hyb']*100:5.2f}%) | ORA(ARI={r_bt['ora_ari']:.3f}, Hyb={r_bt['ora_hyb']*100:5.2f}%) ({r_bt['elapsed_s']}s)",
            flush=True,
        )

        # Reference: PRMA-Hier (Ours)
        pm = main_res[ds_name]["methods"]["prma_hier_ours"]
        ds_out["prma_hier_ours"] = {k: pm[k] for k in ["l1_k", "e2e_k", "ora_k"] + mkeys}
        print(
            f"  PRMA-Hier  (Ours)    | L1(NMI={pm['l1_nmi']:.3f}, Hung={pm['l1_hung']*100:5.2f}%, On={pm['l1_on']*100:5.2f}%) | "
            f"E2E(ARI={pm['e2e_ari']:.3f}, Hyb={pm['e2e_hyb']*100:5.2f}%) | ORA(ARI={pm['ora_ari']:.3f}, Hyb={pm['ora_hyb']*100:5.2f}%)",
            flush=True,
        )
        out["datasets"][ds_name] = ds_out

    print("\n================ 3-DATASET MACRO-AVG: 2026 BASELINES vs PRMA-HIER ================", flush=True)
    for m in ["kllmmeans_iclr26", "bot_acl26", "prma_hier_ours"]:
        avg = {k: float(np.mean([out["datasets"][d][m][k] for d in dss])) for k in mkeys}
        out["macro_avg"][m] = avg
        print(
            f"  {m:18s} | L1({avg['l1_nmi']:.3f}/{avg['l1_ari']:.3f}/{avg['l1_purity']*100:5.2f}%/{avg['l1_hung']*100:5.2f}%/{avg['l1_on']*100:5.2f}%) | "
            f"E2E({avg['e2e_nmi']:.3f}/{avg['e2e_ari']:.3f}/{avg['e2e_purity']*100:5.2f}%/{avg['e2e_hyb']*100:5.2f}%) | "
            f"ORA({avg['ora_nmi']:.3f}/{avg['ora_ari']:.3f}/{avg['ora_purity']*100:5.2f}%/{avg['ora_hyb']*100:5.2f}%)",
            flush=True,
        )

    dst = RESULTS_DIR / "supp_2026_baselines_3bench.json"
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone in {time.time()-t0:.1f}s -> saved to {dst}", flush=True)


if __name__ == "__main__":
    main()
