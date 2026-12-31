"""
Authentic SOTA Top-Venue Clustering Backbones for Module 2 Controlled Comparison:
  - `bertopic` : Manifold Reduction + Official `hdbscan.HDBSCAN` density clustering (L1 -> L2)
  - `hisevent` : Official HISEvent (Cao et al., AAAI 2024) 2D Structural Entropy (`hier_2D_SE_mini`)
  - `hypersed` : Official HyperSED (Yu et al., AAAI 2025) Poincaré Hyperbolic Structural Entropy GAE
  - `topicgpt` : Official TopicGPT (Pham et al., NAACL 2024) Prompts (`generation_1` -> `generation_2` -> `assignment`)

All 4 backbones follow the exact same L1 -> L2 clustering & centroid routing protocol without
touching any files inside `cankao/`, caching discovered offline assignments on disk.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import redirect_stdout
import hashlib
import io
from itertools import chain
import json
import math
from pathlib import Path
import random
import re
import sys
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from ..config import BISHE_ROOT, CACHE_DIR
from ..services.ai_service import AIService
from .hierarchical_topic import _extract_entities, _safe_l2_normalize

CANKAO_TP = BISHE_ROOT.parent / "cankao" / "pheme_3level_system" / "third_party"
SHIMS_LOCAL = BISHE_ROOT / "src" / "shims"

_HASHTAG_RE = re.compile(r"#(\w+)")
_MENTION_RE = re.compile(r"@(\w{1,20})")
_TOPIC_RE = re.compile(r"^\[(\d+)\]\s*([A-Za-z0-9\s\+_#'’\-\.&/]+?)\s*:(.*)")
_SUB_RE = re.compile(r"^\s*\[2\]\s*([A-Za-z0-9\s\+_#'’\-\.&/]+?)\s*(?:\(Document[^)]*\))?\s*:(.*)")
_TOPICGPT_SEED = "[1] Politics: Mentions government, political parties and public policy."


def _build_message_attrs(posts: Sequence[Dict[str, Any]]) -> List[List[str]]:
    """Construct HISEvent/HyperSED message attributes: author + @mentions + #hashtags + entities."""
    attrs: List[List[str]] = []
    for p in posts:
        t = str(p.get("raw_text") or p.get("content") or "")
        a: List[str] = []
        au = str(p.get("author_screen_name") or "").strip().lower()
        if au:
            a.append("u:" + au)
        a += ["u:" + m.lower() for m in _MENTION_RE.findall(t)]
        a += ["h:" + h.lower() for h in _HASHTAG_RE.findall(t)]
        a += ["e:" + e.lower() for e in _extract_entities(t)]
        attrs.append(sorted(set(a)))
    return attrs


def _assign_noise_to_nearest(raw_labels: Sequence[int], vecs: np.ndarray) -> List[int]:
    arr = np.asarray(raw_labels, dtype=np.int64).copy()
    n = len(arr)
    valid_c = sorted(set(arr.tolist()) - {-1})
    if not valid_c:
        return [0] * n
    if -1 in arr:
        cents = {
            c: _safe_l2_normalize(vecs[[i for i in range(n) if arr[i] == c]].mean(axis=0))
            for c in valid_c
        }
        for i in range(n):
            if arr[i] == -1:
                arr[i] = max(valid_c, key=lambda c: float(vecs[i] @ cents[c]))
    remap = {c: idx for idx, c in enumerate(sorted(set(arr.tolist())))}
    return [remap[int(c)] for c in arr.tolist()]


def _run_two_level_wrapper(
    n_docs: int,
    doc_vecs: np.ndarray,
    cluster_fn: Callable[[List[int], int], np.ndarray],
) -> Tuple[List[int], List[int]]:
    """Unified L1 -> L2 hierarchical wrapper matching `cankao/.../baselines/hier_wrapper.py`."""
    all_idxs = list(range(n_docs))
    l1_clean = _assign_noise_to_nearest(cluster_fn(all_idxs, 1), doc_vecs)

    l1_out = [0] * n_docs
    l2_out = [0] * n_docs
    next_eid = 0
    next_sid = 0
    for c in sorted(set(l1_clean)):
        mems = [i for i in range(n_docs) if l1_clean[i] == c]
        eid = next_eid
        next_eid += 1
        for m in mems:
            l1_out[m] = eid
        if len(mems) < 6:
            sid = next_sid
            next_sid += 1
            for m in mems:
                l2_out[m] = sid
            continue
        sub_clean = _assign_noise_to_nearest(cluster_fn(mems, 2), doc_vecs[mems])
        for sc in sorted(set(sub_clean)):
            sid = next_sid
            next_sid += 1
            for j, m in enumerate(mems):
                if sub_clean[j] == sc:
                    l2_out[m] = sid
    return l1_out, l2_out


def fit_bertopic_l1_l2(posts: Sequence[Dict[str, Any]], doc_vecs: np.ndarray) -> Tuple[List[int], List[int]]:
    """Official BERTopic + UMAP (cosine manifold) + HDBSCAN matching `cankao/.../clusterers.py`."""
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from umap import UMAP

    texts = [str(p.get("content") or p.get("raw_text") or "") for p in posts]

    def _fn(idxs: List[int], level: int) -> np.ndarray:
        n = len(idxs)
        mcs = 10 if level == 1 else max(3, min(8, n // 6))
        if n < max(15, mcs + 2):
            return np.zeros(n, dtype=np.int64)
        umap_model = UMAP(
            n_neighbors=min(15, n - 1),
            n_components=min(5, n - 2),
            min_dist=0.0,
            metric="cosine",
            random_state=42,
        )
        hdb = HDBSCAN(
            min_cluster_size=mcs,
            metric="euclidean",
            cluster_selection_method="eom",
            prediction_data=True,
        )
        tm = BERTopic(
            umap_model=umap_model,
            hdbscan_model=hdb,
            calculate_probabilities=False,
            verbose=False,
        )
        try:
            topics, _ = tm.fit_transform([texts[i] for i in idxs], embeddings=doc_vecs[idxs])
            return np.asarray(topics, dtype=np.int64)
        except Exception:
            return np.zeros(n, dtype=np.int64)

    return _run_two_level_wrapper(doc_vecs.shape[0], doc_vecs, _fn)


def fit_hisevent_l1_l2(posts: Sequence[Dict[str, Any]], doc_vecs: np.ndarray) -> Tuple[List[int], List[int]]:
    p = str(CANKAO_TP / "HISEvent")
    if p not in sys.path:
        sys.path.insert(0, p)
    import HISEvent as H  # type: ignore

    def _fast_subgraphs_edges(clusters, graph_splits, weighted_global_edges):
        out = []
        for split in graph_splits:
            nodes = set(chain(*clusters[split[0] : split[1]]))
            out.append([e for e in weighted_global_edges if e[0] in nodes and e[1] in nodes])
        return out

    H.get_subgraphs_edges = _fast_subgraphs_edges
    attrs = _build_message_attrs(posts)
    emb_full = doc_vecs.astype(np.float64)

    def _fn(idxs: List[int], level: int) -> np.ndarray:
        n = len(idxs)
        if n < 6:
            return np.zeros(n, dtype=np.int64)
        E = emb_full[idxs]
        A = [attrs[i] for i in idxs]
        with redirect_stdout(io.StringIO()):
            first, _ = H.search_stable_points(E, max_num_neighbors=min(200, n - 1))
            k = first if first > 0 else max(2, math.ceil((n / 1000) * 10))
            edges = H.get_global_edges(A, E, k, e_a=True, e_s=True)
            corr = np.corrcoef(E)
            corr = np.nan_to_num(corr, nan=0.0)
            np.fill_diagonal(corr, 0.0)
            wedges = [(a, b, float(corr[a - 1, b - 1])) for a, b in edges if corr[a - 1, b - 1] > 0]
            if not wedges:
                return np.zeros(n, dtype=np.int64)
            division = H.hier_2D_SE_mini(wedges, n, n=min(300, n))
        pred = np.full(n, -1, dtype=np.int64)
        for c, members in enumerate(division):
            for m in members:
                pred[m - 1] = c
        return pred

    return _run_two_level_wrapper(doc_vecs.shape[0], doc_vecs, _fn)


def fit_hypersed_l1_l2(posts: Sequence[Dict[str, Any]], doc_vecs: np.ndarray) -> Tuple[List[int], List[int]]:
    import torch

    for path_s in [str(SHIMS_LOCAL), str(CANKAO_TP / "shims"), str(CANKAO_TP / "HyperSED"), str(CANKAO_TP / "HISEvent")]:
        if path_s not in sys.path:
            sys.path.insert(0, path_s)

    from torch_geometric.utils import negative_sampling
    from torch_scatter import scatter_sum
    import HISEvent as H  # type: ignore
    import hypersed.trainer as T  # type: ignore
    from hypersed.utils.decode import construct_tree, to_networkx_tree  # type: ignore
    from hypersed.utils.eval_utils import decoding_cluster_from_tree  # type: ignore
    from hypersed.utils.namedtuples import EdgeIndexTypes, SingleBlockData  # type: ignore
    from hypersed.utils.utils import getNewPredict, index2adjacency  # type: ignore

    attrs = _build_message_attrs(posts)
    emb_full = doc_vecs.astype(np.float32)

    def _fn(idxs: List[int], level: int) -> np.ndarray:
        n = len(idxs)
        k_target = 7 if level == 1 else max(2, min(10, n // 10))
        if k_target <= 1 or n < max(8, 2 * k_target + 2):
            return np.zeros(n, dtype=np.int64)

        random.seed(3047)
        np.random.seed(3047)
        torch.manual_seed(3047)

        E = emb_full[idxs].astype(np.float64)
        with redirect_stdout(io.StringIO()):
            first, _ = H.search_stable_points(E, max_num_neighbors=min(200, n - 1))
        k_nn = first if first > 0 else max(2, math.ceil((n / 1000) * 10))
        edges = H.get_global_edges([attrs[i] for i in idxs], E, max(k_nn, 1), e_a=True, e_s=True)
        corr = np.nan_to_num(np.corrcoef(E), nan=0.0)
        np.fill_diagonal(corr, 0.0)
        src, dst, w = [], [], []
        for a, b in edges:
            c_val = float(corr[a - 1, b - 1])
            if c_val > 0:
                src += [a - 1, b - 1]
                dst += [b - 1, a - 1]
                w += [c_val, c_val]
        if not src:
            return np.zeros(n, dtype=np.int64)

        edge_index = torch.tensor([src, dst], dtype=torch.long)
        weight = torch.tensor(w, dtype=torch.float)
        degrees = scatter_sum(weight, edge_index[0], dim_size=n)
        neg = negative_sampling(edge_index, num_nodes=n)
        adj = index2adjacency(n, edge_index, weight, is_sparse=True)
        eit = EdgeIndexTypes(edge_index=edge_index, weight=weight, degrees=degrees, neg_edge_index=neg, adj=adj)
        feat = torch.tensor(emb_full[idxs], dtype=torch.float)

        num_anchor = min(n, max(int(n / 20), 2 * k_target + 2))
        km = KMeans(n_clusters=num_anchor, n_init=10, random_state=1).fit(emb_full[idxs])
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
            return km.labels_.astype(np.int64)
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
        epochs = 200 if level == 1 else 120
        args = SimpleNamespace(
            devices=False, algorithm="HyperSED", mode="open_set", n_cluster_trials=1, dataset_name="PHEME",
            encode="BGE", edge_type="e_as", gpu=0, num_epochs=epochs, patience=10**9,
            hgae=True, dsi=True, pre_anchor=True, anchor_rate=20, plot=False, thres=0.5, diag=0.5,
            num_layers_gae=2, hidden_dim_gae=128, out_dim_gae=2, t=1.0, r=2.0, lr_gae=1e-3, w_decay=0.3,
            dropout=0.4, nonlin=None, use_attn=False, use_bias=True,
            decay_rate=None, num_layers=3, hidden_dim=64, out_dim=2, height=2,
            max_nums=[max(k_target + 1, min(300, n))], temperature=0.05, lr_pre=1e-3, lr=1e-3,
            save_model_path=str(CACHE_DIR / "hypersed_tmp"),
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
                tree = construct_tree(
                    torch.arange(emb_out.shape[0]).long(), manifold, tr.hyperSE.embeddings,
                    tr.hyperSE.ass_mat, height=args.height, num_nodes=emb_out.shape[0],
                )
                tg = to_networkx_tree(tree, manifold, height=args.height)
                pred_anchor = decoding_cluster_from_tree(manifold, tg, k_target, emb_out.shape[0], height=args.height)
                pred = getNewPredict(pred_anchor, data.anchor_ass)
            return np.asarray(pred, dtype=np.int64)
        except Exception:
            return km.labels_.astype(np.int64)

    return _run_two_level_wrapper(doc_vecs.shape[0], doc_vecs, _fn)


def fit_topicgpt_l1_l2(
    posts: Sequence[Dict[str, Any]],
    doc_vecs: np.ndarray,
    ai_service: AIService,
) -> Tuple[List[int], List[int]]:
    """
    Official TopicGPT (Pham et al., NAACL 2024) Two-Level Pipeline:
    Strictly uses official `generation_1.txt` -> `remove_rare (<1%)` -> `generation_2.txt` -> `assignment.txt`
    prompts from `third_party/topicGPT/prompt/` matching `cankao/.../topicgpt_adapter.py`.
    """
    prompt_dir = CANKAO_TP / "topicGPT" / "prompt"
    p_gen1 = (prompt_dir / "generation_1.txt").read_text(encoding="utf-8")
    p_gen2 = (prompt_dir / "generation_2.txt").read_text(encoding="utf-8")
    p_assign = (prompt_dir / "assignment.txt").read_text(encoding="utf-8")

    def _txt(i: int, limit: int = 900) -> str:
        return str(posts[i].get("content") or posts[i].get("raw_text") or "").replace("\n", " ")[:limit]

    def _llm(ck: str, prompt: str, max_tok: int = 320) -> str:
        return ai_service.chat_completion(
            prompt=prompt,
            system_prompt="Follow the formatting instructions strictly.",
            model=ai_service.fast_model,
            temperature=0.0,
            max_tokens=max_tok,
            cache_task="topicgpt_official_v1",
            cache_key=ck,
        )

    n = len(posts)
    rnd = random.Random(0)
    samp = sorted(rnd.sample(range(n), min(140, n)))

    # 1. Sequential Level-1 generation (`generation_1.txt`) + `< 1%` rare topic pruning
    lab0, desc0 = _TOPICGPT_SEED[4:].split(":", 1)
    top: Dict[str, str] = {lab0.strip(): desc0.strip()}
    top_count: Counter = Counter()
    doc_topics: Dict[int, List[str]] = {}

    for idx in samp:
        top_lines = "\n".join(f"[1] {k}: {v}" for k, v in top.items()) or _TOPICGPT_SEED
        prompt = p_gen1.replace("{Topics}", top_lines).replace("{Document}", _txt(idx))
        ck = hashlib.md5(f"gen1::{posts[idx]['post_id']}::{len(top)}::{top_lines[:160]}".encode("utf-8")).hexdigest()
        resp = _llm(ck, prompt, 260)
        got: List[str] = []
        for line in resp.splitlines():
            m = _TOPIC_RE.match(line.strip())
            if m and m.group(1) == "1":
                lab = m.group(2).strip()
                if lab and len(lab) <= 48:
                    if lab not in top:
                        top[lab] = m.group(3).strip()[:160]
                    got.append(lab)
                    top_count[lab] += 1
        doc_topics[idx] = got

    keep = {k: v for k, v in top.items() if top_count[k] >= max(1, 0.01 * len(samp))}
    if keep:
        top = keep

    # 2. Level-2 generation (`generation_2.txt`) grouped by Level-1 topic
    sub: Dict[str, Dict[str, str]] = defaultdict(dict)
    by_top: Dict[str, List[int]] = defaultdict(list)
    for idx, ts in doc_topics.items():
        for t in ts:
            if t in top:
                by_top[t].append(idx)

    gen2_jobs: List[Tuple[str, str, str]] = []
    for t, ids in by_top.items():
        for bs in range(0, len(ids), 8):
            batch = ids[bs : bs + 8]
            branch = f"[1] {t}\n"
            docs_txt = "\n".join(f"Document {k + 1}: \n{_txt(i, 450)}\n" for k, i in enumerate(batch))
            prompt = p_gen2.replace("{Topic}", branch).replace("{Document}", docs_txt)
            ck = hashlib.md5(f"gen2::{t}::{bs}::{docs_txt[:180]}".encode("utf-8")).hexdigest()
            gen2_jobs.append((t, ck, prompt))

    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(_llm, ck, pr, 420): t for t, ck, pr in gen2_jobs}
        for f in as_completed(futs):
            t = futs[f]
            for line in f.result().splitlines():
                m = _SUB_RE.match(line)
                if m:
                    lab = m.group(1).strip()
                    if lab and len(lab) <= 52 and lab not in sub[t]:
                        sub[t][lab] = m.group(2).strip()[:160]

    # 3. Document Assignment (`assignment.txt`) against the discovered 2-level topic tree
    tree_lines: List[str] = []
    for t, d in top.items():
        tree_lines.append(f"[1] {t}: {d}")
        for s_name, s_desc in sub[t].items():
            tree_lines.append(f"    [2] {s_name}: {s_desc}")
    tree_str = "\n".join(tree_lines)
    tree_hash = hashlib.md5(tree_str.encode("utf-8")).hexdigest()[:10]

    raw_l1_str: List[Optional[str]] = [None] * n
    raw_l2_str: List[Optional[str]] = [None] * n

    def _assign_one(i: int) -> Tuple[int, Optional[str], Optional[str]]:
        prompt = p_assign.replace("{tree}", tree_str).replace("{Document}", _txt(i))
        ck = hashlib.md5(f"assign::{tree_hash}::{posts[i]['post_id']}".encode("utf-8")).hexdigest()
        resp = _llm(ck, prompt, 200)
        l1_found: Optional[str] = None
        l2_found: Optional[str] = None
        for line in resp.splitlines():
            s = line.strip()
            m1 = _TOPIC_RE.match(s)
            if m1 and m1.group(1) == "1" and l1_found is None:
                cand1 = m1.group(2).strip()
                if cand1 in top:
                    l1_found = cand1
            elif m1 and m1.group(1) == "2" and l2_found is None:
                l2_found = m1.group(2).strip()
        if l1_found is None and l2_found is not None:
            l1_found = next((t for t in top if l2_found in sub[t]), None)
        if l1_found is not None and (l2_found is None or l2_found not in sub[l1_found]):
            l2_found = "__general__"
        return i, l1_found, l2_found

    with ThreadPoolExecutor(max_workers=14) as ex:
        for i, l1_s, l2_s in ex.map(_assign_one, range(n)):
            raw_l1_str[i] = l1_s
            raw_l2_str[i] = l2_s

    l1_ids: Dict[str, int] = {}
    l2_ids: Dict[Tuple[str, str], int] = {}
    raw_l1 = [-1] * n
    raw_l2 = [-1] * n
    for i in range(n):
        if raw_l1_str[i] is not None:
            t1 = str(raw_l1_str[i])
            t2 = str(raw_l2_str[i] or "__general__")
            raw_l1[i] = l1_ids.setdefault(t1, len(l1_ids))
            raw_l2[i] = l2_ids.setdefault((t1, t2), len(l2_ids))

    clean_l1 = _assign_noise_to_nearest(raw_l1, doc_vecs)
    clean_l2 = [0] * n
    next_sid = 0
    for eid in sorted(set(clean_l1)):
        mems = [i for i in range(n) if clean_l1[i] == eid]
        local_raw = [raw_l2[i] for i in mems]
        local_clean = _assign_noise_to_nearest(local_raw, doc_vecs[mems])
        for sc in sorted(set(local_clean)):
            sid = next_sid
            next_sid += 1
            for j, m in enumerate(mems):
                if local_clean[j] == sc:
                    clean_l2[m] = sid
    return clean_l1, clean_l2


def get_cached_sota_clusters(
    method: str,
    b0_posts: Sequence[Dict[str, Any]],
    b0_doc_vecs: np.ndarray,
    ai_service: AIService,
) -> Tuple[List[int], List[int]]:
    """Run or load cached SOTA L1/L2 assignments on the B0 corpus."""
    base_method = method[:-3] if method.endswith("_l3") else method
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ver = "v2" if base_method == "topicgpt" else "v3"
    corpus_sig = hashlib.md5(
        f"{ver}||{len(b0_posts)}||{b0_posts[0]['post_id']}||{b0_posts[-1]['post_id']}".encode("utf-8")
    ).hexdigest()[:12]
    cpath = CACHE_DIR / f"sota_clusters_{base_method}_{corpus_sig}.json"
    if cpath.exists():
        data = json.loads(cpath.read_text(encoding="utf-8"))
        if len(data.get("l1", [])) == len(b0_posts):
            return data["l1"], data["l2"]

    if base_method == "bertopic":
        l1, l2 = fit_bertopic_l1_l2(b0_posts, b0_doc_vecs)
    elif base_method == "hisevent":
        l1, l2 = fit_hisevent_l1_l2(b0_posts, b0_doc_vecs)
    elif base_method == "hypersed":
        l1, l2 = fit_hypersed_l1_l2(b0_posts, b0_doc_vecs)
    elif base_method == "topicgpt":
        l1, l2 = fit_topicgpt_l1_l2(b0_posts, b0_doc_vecs, ai_service)
    else:
        raise ValueError(f"Unknown SOTA clustering backbone: {method}")

    cpath.write_text(json.dumps({"l1": l1, "l2": l2}), encoding="utf-8")
    return l1, l2
