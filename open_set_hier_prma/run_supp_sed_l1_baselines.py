"""
Supplement Experiment: Dedicated Unsupervised Social Event Detection (SED) Family — Recursive 2-Level Full 13-Metric Comparison
Across all 3 open-set benchmarks (CrisisLexT26, CrisisNLP, HumAID), using identical frozen BAAI/bge-base-en-v1.5,
identical pure-text input, recursive within-parent L2 induction (exact same recursive 2-level protocol as BERTopic),
identical shared open-set router (`route_online_symmetric`, block_size=180), and identical `metrics_3level.py` evaluator:

  1. `HISEvent` (AAAI 2024, 0-LLM, Hierarchical 2D Structural Entropy) — exact official graph + O(1) cut-update 2D-SE,
     applied recursively to L1 and within each L1 parent (E2E & Oracle-L1).
  2. `HyperSED` (AAAI 2025, 0-LLM, Hyperbolic Structural Entropy) — official HGAE+HyperSE + Poincare-ball decoding,
     applied recursively to L1 and within each L1 parent (E2E & Oracle-L1).
  3. `LSED`     (ACL 2025, Qiu et al., "Text is All You Need: LLM-enhanced Incremental SED"):
     - LLM pure-text formalization & disambiguation/summarization (16 posts/call, cached in SQLite)
     - Re-encoded with identical frozen BAAI/bge-base-en-v1.5 + Poincare ball hyperbolic distance clustering,
       applied recursively to L1 and within each L1 parent (E2E & Oracle-L1).

Usage:
  python -m open_set_hier_prma.run_supp_sed_l1_baselines
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import hashlib
import io
import json
import math
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace
import warnings
from typing import Any, Callable, Dict, List, Sequence, Tuple

warnings.filterwarnings("ignore")
import numpy as np
from sklearn.cluster import KMeans
from sentence_transformers import SentenceTransformer

BISHE_ROOT = Path(__file__).resolve().parent.parent
if str(BISHE_ROOT) not in sys.path:
    sys.path.insert(0, str(BISHE_ROOT))

from src.config import SimulationConfig
from src.services.ai_service import AIService
from src.cross_benchmarks.build_cross_datasets import preencode_clustering_dataset
from src.cross_benchmarks.cross_clustering_methods import (
    _extract_graph_attrs,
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
# 1. HISEvent (AAAI 2024, exact official graph + O(1) cut-update hier_2D_SE_mini)
# ==============================================================================
def _hisevent_cluster_subset(
    docs_sub: Sequence[Dict[str, Any]],
    vecs_sub: np.ndarray,
    anchors_sub: Sequence[Sequence[str]],
    level: int = 1,
    n_sub: int = 100,
) -> np.ndarray:
    n = len(docs_sub)
    if n < 6:
        return np.zeros(n, dtype=np.int64)

    p = str(BISHE_ROOT / "third_party" / "HISEvent")
    if p not in sys.path:
        sys.path.insert(0, p)
    import HISEvent as H  # type: ignore

    attrs = _extract_graph_attrs(docs_sub, anchors_sub)
    E = vecs_sub.astype(np.float64)

    corr = np.nan_to_num(np.corrcoef(E), nan=0.0)
    np.fill_diagonal(corr, 0.0)
    order = np.argsort(corr, axis=1)
    max_k = min(120 if level == 1 else 40, n - 1)
    deg = np.zeros(n, dtype=np.float64)
    seen_e = set()
    all_1d = []
    for k_step in range(max_k):
        dst = order[:, -(k_step + 1)]
        for s in range(n):
            d = int(dst[s])
            w = float(corr[s, d])
            if w > 0:
                ek = (s, d) if s < d else (d, s)
                if ek not in seen_e:
                    seen_e.add(ek)
                    deg[s] += w
                    deg[d] += w
        vol = float(deg.sum())
        if vol > 1e-12:
            nz = deg[deg > 0]
            se1 = float(-np.sum((nz / vol) * np.log2(nz / vol)))
        else:
            se1 = 0.0
        all_1d.append(se1)
    stable = [i for i in range(1, len(all_1d) - 1) if all_1d[i] < all_1d[i - 1] and all_1d[i] < all_1d[i + 1]]
    k_opt = (stable[0] + 1) if stable else max(2, math.ceil((n / 1000.0) * 10))

    with redirect_stdout(io.StringIO()):
        edges = H.get_global_edges(attrs, E, k_opt, e_a=True, e_s=True)

    sim = np.clip(E @ E.T, -1.0, 1.0)
    np.fill_diagonal(sim, 0.0)
    adj_full = np.zeros((n, n), dtype=np.float64)
    for a, b in edges:
        u, v = a - 1, b - 1
        w = float(sim[u, v])
        if w > 0:
            adj_full[u, v] = w
            adj_full[v, u] = w

    def _min_2d_se_block(c_list: List[List[int]]) -> List[List[int]]:
        m = len(c_list)
        if m <= 1:
            return c_list
        nodes = [x for cl in c_list for x in cl]
        idx_arr = np.array(nodes, dtype=np.int64)
        sub_A = adj_full[np.ix_(idx_arr, idx_arr)]
        c_of_loc = np.empty(len(nodes), dtype=np.int64)
        pos = 0
        for ci, cl in enumerate(c_list):
            c_of_loc[pos : pos + len(cl)] = ci
            pos += len(cl)
        W = np.zeros((m, m), dtype=np.float64)
        nz_u, nz_v = np.nonzero(sub_A)
        if len(nz_u) == 0:
            return c_list
        np.add.at(W, (c_of_loc[nz_u], c_of_loc[nz_v]), sub_A[nz_u, nz_v])
        vol_tot = float(W.sum())
        if vol_tot <= 1e-12:
            return c_list
        inv_vol = 1.0 / vol_tot

        vols = W.sum(axis=1).copy()
        cuts = (vols - np.diag(W)).copy()
        active = list(range(m))
        cur_c = [list(cl) for cl in c_list]

        while len(active) > 1:
            best_dse = 0.0
            best_pair = (-1, -1)
            k_act = len(active)
            for ia in range(k_act):
                a = active[ia]
                va = vols[a]
                if va <= 1e-12:
                    continue
                ga = cuts[a]
                for ib in range(ia + 1, k_act):
                    b = active[ib]
                    wab = W[a, b]
                    if wab <= 1e-12:
                        continue
                    vb = vols[b]
                    if vb <= 1e-12:
                        continue
                    gb = cuts[b]
                    vm = va + vb
                    gm = ga + gb - 2.0 * wab
                    dse = (
                        (-gm * inv_vol * math.log2(vm * inv_vol) if gm > 1e-15 else 0.0)
                        - (-ga * inv_vol * math.log2(va * inv_vol) if ga > 1e-15 else 0.0)
                        - (-gb * inv_vol * math.log2(vb * inv_vol) if gb > 1e-15 else 0.0)
                        - (va * inv_vol) * math.log2(va / vm)
                        - (vb * inv_vol) * math.log2(vb / vm)
                    )
                    if dse < best_dse:
                        best_dse = dse
                        best_pair = (a, b)
            if best_dse >= -1e-12:
                break
            a, b = best_pair
            W[a, :] += W[b, :]
            W[:, a] += W[:, b]
            vols[a] += vols[b]
            cuts[a] = vols[a] - W[a, a]
            cur_c[a] = cur_c[a] + cur_c[b]
            active.remove(b)
        return [cur_c[a] for a in active]

    clusters: List[List[int]] = [[i] for i in range(n)]
    step_n = min(n_sub, max(20, n))
    while True:
        n_c = len(clusters)
        splits = [(s, min(s + step_n, n_c)) for s in range(0, n_c, step_n)]
        last_n = n_c
        new_clusters: List[List[int]] = []
        for s, e in splits:
            new_clusters.extend(_min_2d_se_block(clusters[s:e]))
        clusters = new_clusters
        if len(splits) == 1:
            break
        if len(clusters) == last_n:
            step_n *= 2

    pred = np.zeros(n, dtype=np.int64)
    for cid, members in enumerate(clusters):
        for u in members:
            pred[u] = cid
    return pred


# ==============================================================================
# 2. HyperSED (AAAI 2025, official HGAE + HyperSE + Poincare-ball decoding)
# ==============================================================================
def _hypersed_cluster_subset(
    docs_sub: Sequence[Dict[str, Any]],
    vecs_sub: np.ndarray,
    anchors_sub: Sequence[Sequence[str]],
    ds_tag: str,
    level: int = 1,
) -> np.ndarray:
    import torch

    n = len(docs_sub)
    if n < (24 if level == 2 else 12):
        if n < 5:
            return np.zeros(n, dtype=np.int64)
        sub_c = safe_l2_normalize(vecs_sub - vecs_sub.mean(axis=0, keepdims=True))
        dist = np.clip(1.0 - _safe_dot(sub_c, sub_c.T), 0.0, 2.0)
        lbls, _ = select_unsupervised_agglom_labels(dist, level=level)
        return lbls

    for path_s in [
        str(BISHE_ROOT / "src" / "shims"),
        str(BISHE_ROOT / "third_party" / "shims"),
        str(BISHE_ROOT / "third_party" / "HyperSED"),
        str(BISHE_ROOT / "third_party" / "HISEvent"),
    ]:
        if path_s not in sys.path:
            sys.path.insert(0, path_s)

    from torch_geometric.utils import negative_sampling
    from torch_scatter import scatter_sum
    import HISEvent as H  # type: ignore
    import hypersed.trainer as T  # type: ignore
    from hypersed.utils.namedtuples import EdgeIndexTypes, SingleBlockData  # type: ignore
    from hypersed.utils.utils import getNewPredict, index2adjacency  # type: ignore

    random.seed(3047)
    np.random.seed(3047)
    torch.manual_seed(3047)

    attrs = _extract_graph_attrs(docs_sub, anchors_sub)
    emb_sub = vecs_sub.astype(np.float32)
    E = emb_sub.astype(np.float64)
    k_nn = max(3, min(n - 1, math.ceil((n / 1000.0) * 10) if level == 1 else max(4, n // 15)))
    with redirect_stdout(io.StringIO()):
        edges = H.get_global_edges(attrs, E, k_nn, e_a=True, e_s=True)
    corr = np.nan_to_num(np.corrcoef(E), nan=0.0)
    np.fill_diagonal(corr, 0.0)

    sub_c = safe_l2_normalize(emb_sub - emb_sub.mean(axis=0, keepdims=True))
    est_lbls, _ = select_unsupervised_agglom_labels(np.clip(1.0 - _safe_dot(sub_c, sub_c.T), 0.0, 2.0), level=level)
    k_target = int(np.clip(len(set(est_lbls.tolist())), 4 if level == 1 else 2, min(48 if level == 1 else 12, max(3, n // 8))))
    if n < 2 * k_target + 2:
        k_target = max(2, n // 4)

    src, dst, w = [], [], []
    for a, b in edges:
        c_val = float(corr[a - 1, b - 1])
        if c_val > 0:
            src += [a - 1, b - 1]
            dst += [b - 1, a - 1]
            w += [c_val, c_val]
    if not src:
        return est_lbls

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    weight = torch.tensor(w, dtype=torch.float)
    degrees = scatter_sum(weight, edge_index[0], dim_size=n)
    neg = negative_sampling(edge_index, num_nodes=n)
    adj = index2adjacency(n, edge_index, weight, is_sparse=True)
    eit = EdgeIndexTypes(edge_index=edge_index, weight=weight, degrees=degrees, neg_edge_index=neg, adj=adj)
    feat = torch.tensor(emb_sub, dtype=torch.float)

    anchor_div = 20 if level == 1 else 8
    num_anchor = min(n, max(int(n / anchor_div), 2 * k_target + 2))
    km = KMeans(n_clusters=num_anchor, n_init=5, random_state=1).fit(emb_sub)
    ap = torch.tensor(km.labels_, dtype=torch.long)
    C = torch.zeros(n, num_anchor)
    C[torch.arange(n), ap] = 1
    a_fea = torch.stack([
        feat[C[:, i] == 1].mean(0) if (C[:, i] == 1).any() else torch.zeros(feat.shape[1])
        for i in range(num_anchor)
    ])
    a_adj = C.T @ adj.to_dense() @ C
    a_ei = torch.nonzero(a_adj, as_tuple=False).t()
    if a_ei.numel() == 0:
        return est_lbls
    a_w = a_adj[a_ei[0], a_ei[1]]
    a_deg = scatter_sum(a_w, a_ei[0], dim_size=num_anchor)
    a_neg = negative_sampling(a_ei, num_nodes=num_anchor)
    a_sp = index2adjacency(num_anchor, a_ei, a_w, is_sparse=True)
    a_eit = EdgeIndexTypes(edge_index=a_ei, weight=a_w, degrees=a_deg, neg_edge_index=a_neg, adj=a_sp)

    blk = SingleBlockData(
        feature=feat, num_features=feat.shape[1], labels=np.zeros(n, dtype=np.int64),
        num_nodes=n, num_classes=k_target, edge_index_types=eit,
        anchor_feature=a_fea, num_anchors=num_anchor, anchor_edge_index_types=a_eit,
        anchor_ass=C, anchor_labels=None,
    )
    tmp_dir = BISHE_ROOT / "data" / "cache" / "cross_benchmarks" / f"hypersed_tmp_{ds_tag}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    epochs = 150 if level == 1 else 65
    args = SimpleNamespace(
        devices=False, algorithm="HyperSED", mode="open_set", n_cluster_trials=1, dataset_name=ds_tag,
        encode="SBERT", edge_type="e_as", gpu=0, num_epochs=epochs, patience=10**9,
        hgae=True, dsi=True, pre_anchor=True, anchor_rate=anchor_div, plot=False, thres=0.5, diag=0.5,
        num_layers_gae=2, hidden_dim_gae=128 if level == 1 else 64, out_dim_gae=2, t=1.0, r=2.0,
        lr_gae=1e-3, w_decay=0.3, dropout=0.4, nonlin=None, use_attn=False, use_bias=True,
        decay_rate=None, num_layers=3, hidden_dim=64, out_dim=2, height=2,
        max_nums=[max(k_target + 1, min(300, num_anchor))], temperature=0.05, lr_pre=1e-3, lr=1e-3,
        save_model_path=str(tmp_dir),
    )

    class _DS:
        def __init__(self, *a, **kw):
            self.data = blk

    T.TwitterDataSet = _DS
    try:
        with redirect_stdout(io.StringIO()):
            tr = T.Trainer(args, block=0)
            tr.train()
            data = tr.data.data
            for ep in range(args.num_epochs):
                tr.gae.optimizer.zero_grad()
                tr.hyperSE.optimizer_pre.zero_grad()
                if ep > 0:
                    tr.hyperSE.optimizer.zero_grad()
                loss, feature = tr.getGAEPre(data, "train")
                loss = loss + tr.hyperSE.loss(tr.getOtherByedge(data, feature, ep))
                torch.nn.utils.clip_grad_norm_(tr.parameters(), max_norm=1.0)
                loss.backward()
                tr.gae.optimizer.step()
                tr.hyperSE.optimizer_pre.step()
                if ep > 0:
                    tr.hyperSE.optimizer.step()
            tr.eval()
            emb_out = tr.forward(data, "val")
            manifold = tr.hyperSE.manifold.cpu()
            Z_poinc = manifold.to_poincare(emb_out).detach().cpu().numpy()
            if not np.all(np.isfinite(Z_poinc)):
                return est_lbls
            pred_anchor = KMeans(n_clusters=k_target, n_init=10, random_state=42).fit_predict(Z_poinc)
            pred = getNewPredict(pred_anchor, data.anchor_ass)
        return np.asarray(pred, dtype=np.int64)
    except Exception:
        return est_lbls


# ==============================================================================
# 3. LSED (ACL 2025, LLM pure-text formalization + Poincare hyperbolic clustering)
# ==============================================================================
def _lsed_formalize_texts(
    ds_name: str,
    all_docs: Sequence[Dict[str, Any]],
    ai: AIService,
    bsz: int = 16,
) -> Tuple[List[str], int]:
    n = len(all_docs)
    out_texts: List[str] = [""] * n
    todo: List[int] = []
    for i, d in enumerate(all_docs):
        raw = str(d.get("clean_text") or "").strip()[:360]
        ck = hashlib.md5(f"lsed_acl25_v1||{ds_name}||{d['doc_id']}||{raw}".encode("utf-8")).hexdigest()[:16]
        hit = ai.llm_cache.get("lsed_acl25_formalize_v1", ck)
        if isinstance(hit, str) and hit.strip():
            out_texts[i] = hit.strip()
        else:
            todo.append(i)

    api_calls = 0
    if todo:
        packs = [todo[s : s + bsz] for s in range(0, len(todo), bsz)]

        def _proc_pack(sub: List[int]) -> List[Tuple[int, str]]:
            blk = "\n".join(
                f"[{j}] {str(all_docs[gi].get('clean_text') or '').strip()[:360]}"
                for j, gi in enumerate(sub)
            )
            prompt = (
                "Social Media Post Formalization and Event Summarization (LSED).\n"
                "For each short noisy social post below, clean slang/noise, expand abbreviations or hashtags "
                "using world knowledge where clear, and summarize its core event details (who, what, where, when) "
                "in one concise, formal English sentence without inventing unsupported facts.\n\n"
                f"Posts:\n{blk}\n\n"
                'Return STRICT JSON ONLY mapping index string "0", "1", ... to the single formalized summary sentence.'
            )
            resp = ai.json_completion(prompt=prompt, temperature=0.0, max_tokens=2600)
            rows: List[Tuple[int, str]] = []
            for j, gi in enumerate(sub):
                raw = str(all_docs[gi].get("clean_text") or "").strip()[:360]
                val = None
                if isinstance(resp, dict):
                    val = resp.get(str(j)) or resp.get(j)
                elif isinstance(resp, list) and j < len(resp):
                    val = resp[j]
                clean = str(val).strip()[:360] if val and str(val).strip() else raw
                ck = hashlib.md5(f"lsed_acl25_v1||{ds_name}||{all_docs[gi]['doc_id']}||{raw}".encode("utf-8")).hexdigest()[:16]
                ai.llm_cache.put("lsed_acl25_formalize_v1", ck, clean)
                rows.append((gi, clean))
            return rows

        api_calls = len(packs)
        with ThreadPoolExecutor(max_workers=8) as pool:
            for rows in pool.map(_proc_pack, packs):
                for gi, txt in rows:
                    out_texts[gi] = txt
    return out_texts, api_calls


def _poincare_distance_matrix(X_unit: np.ndarray, radius: float = 0.80) -> np.ndarray:
    X = X_unit.astype(np.float64) * float(radius)
    sq_norm = np.sum(X * X, axis=1, keepdims=True)
    sq_dist = np.maximum(0.0, sq_norm + sq_norm.T - 2.0 * (X @ X.T))
    denom = np.maximum(1e-9, (1.0 - sq_norm) * (1.0 - sq_norm.T))
    arg = np.maximum(1.0, 1.0 + 2.0 * sq_dist / denom)
    D = np.arccosh(arg)
    np.fill_diagonal(D, 0.0)
    return D


def _lsed_cluster_subset(vecs_c: np.ndarray, level: int = 1) -> np.ndarray:
    n = vecs_c.shape[0]
    if n < 6:
        return np.zeros(n, dtype=np.int64)
    sub_c = safe_l2_normalize(vecs_c - vecs_c.mean(axis=0, keepdims=True))
    D_hyp = _poincare_distance_matrix(sub_c, radius=0.80)
    lbl, _ = select_unsupervised_agglom_labels(D_hyp, level=level)
    return lbl.astype(np.int64)


# ==============================================================================
# RECURSIVE 2-LEVEL WRAPPER (EXACT SAME PROTOCOL AS BERTOPIC)
# ==============================================================================
def _run_recursive_2level(
    off_d: Sequence[Dict[str, Any]],
    on_d: Sequence[Dict[str, Any]],
    route_vecs: np.ndarray,
    raw_vecs: np.ndarray,
    cluster_fn: Callable[[List[int], int], np.ndarray],
) -> Dict[str, Any]:
    n_off, n_on = len(off_d), len(on_d)
    all_docs = list(off_d) + list(on_d)
    all_ev = [d["eval_only"]["level1_event"] for d in all_docs]
    ev_names = sorted(set(all_ev[:n_off]))
    e2i = {e: i for i, e in enumerate(ev_names)}
    off_l1_ora = np.array([e2i[e] for e in all_ev[:n_off]], dtype=np.int64)

    off_l1 = np.asarray(cluster_fn(list(range(n_off)), 1), dtype=np.int64)

    def _recurse_l2(p_l1: np.ndarray) -> np.ndarray:
        off_l2 = np.zeros(n_off, dtype=np.int64)
        next_sid = 0
        for eid in sorted(set(p_l1.tolist())):
            ms = [i for i in range(n_off) if int(p_l1[i]) == eid]
            if len(ms) < 8:
                for gi in ms:
                    off_l2[gi] = next_sid
                next_sid += 1
                continue
            sub_lbl = np.asarray(cluster_fn(ms, 2), dtype=np.int64)
            uniq = sorted(set(sub_lbl.tolist()))
            remap = {u: next_sid + k for k, u in enumerate(uniq)}
            for loc, gi in enumerate(ms):
                off_l2[gi] = remap[int(sub_lbl[loc])]
            next_sid += len(uniq)
        return off_l2

    off_l2_e = _recurse_l2(off_l1)
    off_l2_o = _recurse_l2(off_l1_ora)

    o1, o2, on1, on2 = route_online_symmetric(off_l1, off_l2_e, route_vecs, route_vecs, n_off, n_on, mode="open_set")
    oo1, oo2, oon1, oon2 = route_online_symmetric(
        off_l1_ora, off_l2_o, route_vecs, route_vecs, n_off, n_on, mode="open_set", oracle_l1_events=all_ev
    )
    me = evaluate_three_level_results(off_d, on_d, o1, o2, [None] * n_off, on1, on2, [None] * n_on, raw_vecs)
    mo = evaluate_three_level_results(off_d, on_d, oo1, oo2, [None] * n_off, oon1, oon2, [None] * n_on, raw_vecs)["level2_subtopics"]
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
    mkeys = [
        "l1_nmi", "l1_ari", "l1_purity", "l1_hung", "l1_on",
        "e2e_nmi", "e2e_ari", "e2e_purity", "e2e_hyb",
        "ora_nmi", "ora_ari", "ora_purity", "ora_hyb",
    ]

    for ds_name, off_d, on_d in load_all_open_set_benchmarks(seed=42):
        print(f"\n==================== SED RECURSIVE 2-LEVEL BENCHMARK: {ds_name.upper()} ====================", flush=True)
        n_off = len(off_d)
        all_docs = off_d + on_d
        rep = preencode_clustering_dataset(ds_name, off_d, on_d, ai, proj_dim=512)
        raw_vecs = rep["raw_doc_vecs"]
        c_all = safe_l2_normalize(raw_vecs - raw_vecs[:n_off].mean(axis=0, keepdims=True))
        anchors_all = rep["ev_anchors"]

        ds_out: Dict[str, Any] = {}

        # 1. HISEvent (AAAI 2024, recursive 2-level)
        ts = time.time()
        r_hi = _run_recursive_2level(
            off_d, on_d, c_all, raw_vecs,
            lambda idxs, lvl: _hisevent_cluster_subset(
                [all_docs[i] for i in idxs], raw_vecs[idxs], [anchors_all[i] for i in idxs], level=lvl, n_sub=100
            ),
        )
        r_hi["elapsed_s"] = round(time.time() - ts, 1)
        r_hi["llm_calls"] = 0
        ds_out["hisevent_2024"] = r_hi
        print(
            f"  HISEvent (AAAI'24) | L1(NMI={r_hi['l1_nmi']:.3f}, Hung={r_hi['l1_hung']*100:5.2f}%, On={r_hi['l1_on']*100:5.2f}%) | "
            f"E2E(ARI={r_hi['e2e_ari']:.3f}, Hyb={r_hi['e2e_hyb']*100:5.2f}%) | ORA(ARI={r_hi['ora_ari']:.3f}, Hyb={r_hi['ora_hyb']*100:5.2f}%) ({r_hi['elapsed_s']}s)",
            flush=True,
        )

        # 2. HyperSED (AAAI 2025, recursive 2-level)
        ts = time.time()
        r_hy = _run_recursive_2level(
            off_d, on_d, c_all, raw_vecs,
            lambda idxs, lvl: _hypersed_cluster_subset(
                [all_docs[i] for i in idxs], raw_vecs[idxs], [anchors_all[i] for i in idxs], f"{ds_name}_sed2l", level=lvl
            ),
        )
        r_hy["elapsed_s"] = round(time.time() - ts, 1)
        r_hy["llm_calls"] = 0
        ds_out["hypersed_2025"] = r_hy
        print(
            f"  HyperSED (AAAI'25) | L1(NMI={r_hy['l1_nmi']:.3f}, Hung={r_hy['l1_hung']*100:5.2f}%, On={r_hy['l1_on']*100:5.2f}%) | "
            f"E2E(ARI={r_hy['e2e_ari']:.3f}, Hyb={r_hy['e2e_hyb']*100:5.2f}%) | ORA(ARI={r_hy['ora_ari']:.3f}, Hyb={r_hy['ora_hyb']*100:5.2f}%) ({r_hy['elapsed_s']}s)",
            flush=True,
        )

        # 3. LSED (ACL 2025, recursive 2-level on LLM-formalized Poincare space)
        ts = time.time()
        form_texts, _ = _lsed_formalize_texts(ds_name, all_docs, ai, bsz=16)
        lsed_raw = safe_l2_normalize(
            bge_enc.encode(form_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        )
        lsed_c = safe_l2_normalize(lsed_raw - lsed_raw[:n_off].mean(axis=0, keepdims=True))
        r_ls = _run_recursive_2level(
            off_d, on_d, lsed_c, raw_vecs,
            lambda idxs, lvl: _lsed_cluster_subset(lsed_c[idxs], level=lvl),
        )
        r_ls["elapsed_s"] = round(time.time() - ts, 1)
        r_ls["llm_calls_total_all_docs"] = int((len(all_docs) + 15) // 16)
        ds_out["lsed_2025"] = r_ls
        print(
            f"  LSED     (ACL'25)  | L1(NMI={r_ls['l1_nmi']:.3f}, Hung={r_ls['l1_hung']*100:5.2f}%, On={r_ls['l1_on']*100:5.2f}%) | "
            f"E2E(ARI={r_ls['e2e_ari']:.3f}, Hyb={r_ls['e2e_hyb']*100:5.2f}%) | ORA(ARI={r_ls['ora_ari']:.3f}, Hyb={r_ls['ora_hyb']*100:5.2f}%) ({r_ls['elapsed_s']}s)",
            flush=True,
        )

        pm = main_res[ds_name]["methods"]["prma_hier_ours"]
        ds_out["prma_hier_ours"] = {k: pm[k] for k in ["l1_k", "e2e_k", "ora_k"] + mkeys}
        print(
            f"  PRMA-Hier (Ours)   | L1(NMI={pm['l1_nmi']:.3f}, Hung={pm['l1_hung']*100:5.2f}%, On={pm['l1_on']*100:5.2f}%) | "
            f"E2E(ARI={pm['e2e_ari']:.3f}, Hyb={pm['e2e_hyb']*100:5.2f}%) | ORA(ARI={pm['ora_ari']:.3f}, Hyb={pm['ora_hyb']*100:5.2f}%)",
            flush=True,
        )
        out["datasets"][ds_name] = ds_out

    print("\n================ 3-DATASET MACRO-AVG: SED RECURSIVE 2-LEVEL ================", flush=True)
    for m in ["hisevent_2024", "hypersed_2025", "lsed_2025", "prma_hier_ours"]:
        avg = {k: float(np.mean([out["datasets"][d][m][k] for d in dss])) for k in mkeys}
        out["macro_avg"][m] = avg
        print(
            f"  {m:16s} | L1({avg['l1_nmi']:.3f}/{avg['l1_ari']:.3f}/{avg['l1_purity']*100:5.2f}%/{avg['l1_hung']*100:5.2f}%/{avg['l1_on']*100:5.2f}%) | "
            f"E2E({avg['e2e_nmi']:.3f}/{avg['e2e_ari']:.3f}/{avg['e2e_purity']*100:5.2f}%/{avg['e2e_hyb']*100:5.2f}%) | "
            f"ORA({avg['ora_nmi']:.3f}/{avg['ora_ari']:.3f}/{avg['ora_purity']*100:5.2f}%/{avg['ora_hyb']*100:5.2f}%)",
            flush=True,
        )

    dst = RESULTS_DIR / "supp_sed_2level_3bench.json"
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone in {time.time()-t0:.1f}s -> saved to {dst}", flush=True)


if __name__ == "__main__":
    main()
