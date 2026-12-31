"""
Graph-Structural Primitives for PRMA-Hier:
  - Sparse CSLS mutual-kNN graph construction
  - Exact heap-based greedy 2D Structural Entropy minimization (Li & Pan, IEEE TIT 2016)
  - Maximal Marginal Relevance (MMR) medoid selection
  - Global and within-parent 2D-SE micro-cluster compression
"""
from __future__ import annotations

import heapq
import math
from pathlib import Path
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer

BISHE_ROOT = Path(__file__).resolve().parent.parent
if str(BISHE_ROOT) not in sys.path:
    sys.path.insert(0, str(BISHE_ROOT))

from src.cross_benchmarks.cross_clustering_methods import _safe_dot, safe_l2_normalize


def build_csls_knn_graph(
    X: np.ndarray,
    k: int = 10,
    power: float = 2.0,
    mutual_boost: float = 1.5,
) -> List[Dict[int, float]]:
    n = X.shape[0]
    if n <= 1:
        return [dict() for _ in range(n)]
    S = np.clip(_safe_dot(X, X.T), -1.0, 1.0)
    np.fill_diagonal(S, -2.0)
    k_c = min(max(k, 10), n - 1)
    r_k = np.partition(S, -k_c, axis=1)[:, -k_c:].mean(axis=1)
    S_csls = 2.0 * S - r_k[:, None] - r_k[None, :]
    np.fill_diagonal(S_csls, -1e9)
    k_use = min(k, n - 1)
    idx = np.argpartition(S_csls, -k_use, axis=1)[:, -k_use:]
    adj: List[Dict[int, float]] = [dict() for _ in range(n)]
    dir_sets = [set(idx[i].tolist()) for i in range(n)]
    for i in range(n):
        for j in dir_sets[i]:
            s_raw = float(S[i, j])
            if s_raw <= 0.0:
                continue
            w = (s_raw ** power) * (mutual_boost if i in dir_sets[j] else 1.0)
            if j > i or i not in dir_sets[j]:
                adj[i][j] = max(adj[i].get(j, 0.0), w)
                adj[j][i] = adj[i][j]
    return adj


def fast_2d_se_minimize(adj: List[Dict[int, float]], n: int, resolution: float = 1.0) -> np.ndarray:
    """Exact heap-based greedy 2D Structural Entropy minimization in O(E log V) time."""
    if n <= 1:
        return np.zeros(n, dtype=np.int64)
    vol = [float(sum(adj[i].values())) for i in range(n)]
    cut = list(vol)
    V_tot = float(sum(vol))
    if V_tot <= 1e-12:
        return np.zeros(n, dtype=np.int64)
    log2_V = math.log2(V_tot)

    members: Dict[int, List[int]] = {i: [i] for i in range(n)}
    nbrs: Dict[int, Dict[int, float]] = {i: dict(adj[i]) for i in range(n)}
    active = set(range(n))
    ver = [0] * n

    def _delta(u: int, v: int, w_uv: float) -> float:
        Vu, Vv = vol[u], vol[v]
        if Vu <= 0.0 or Vv <= 0.0 or w_uv <= 0.0:
            return 1e9
        gu, gv = cut[u], cut[v]
        Vuv = Vu + Vv
        guv = max(0.0, gu + gv - 2.0 * w_uv)
        leaf_cost = Vuv * math.log2(Vuv) - Vu * math.log2(Vu) - Vv * math.log2(Vv)
        cut_gain = -guv * math.log2(Vuv) + gu * math.log2(Vu) + gv * math.log2(Vv) - 2.0 * w_uv * log2_V
        return resolution * leaf_cost + cut_gain

    heap: List[Tuple[float, int, int, int, int]] = []
    for u in range(n):
        for v, w in nbrs[u].items():
            if u < v and w > 0.0:
                dh = _delta(u, v, w)
                if dh < 0.0:
                    heapq.heappush(heap, (dh, u, v, 0, 0))

    while heap:
        dh, u, v, vu, vv = heapq.heappop(heap)
        if u not in active or v not in active or ver[u] != vu or ver[v] != vv:
            continue
        if dh >= 0.0:
            break
        if len(nbrs[u]) < len(nbrs[v]):
            u, v = v, u
        w_uv = nbrs[u].pop(v, 0.0)
        nbrs[v].pop(u, None)
        vol[u] += vol[v]
        cut[u] = max(0.0, cut[u] + cut[v] - 2.0 * w_uv)
        members[u].extend(members.pop(v))
        active.remove(v)
        ver[u] += 1
        for x, wx in nbrs.pop(v).items():
            if x == u or x not in active:
                continue
            nbrs[x].pop(v, None)
            nw = nbrs[u].get(x, 0.0) + wx
            nbrs[u][x] = nw
            nbrs[x][u] = nw
        for x, wx in nbrs[u].items():
            if x in active and wx > 0.0:
                ndh = _delta(u, x, wx)
                if ndh < 0.0:
                    a, b = (u, x) if u < x else (x, u)
                    heapq.heappush(heap, (ndh, a, b, ver[a], ver[b]))

    lbl = np.zeros(n, dtype=np.int64)
    for cid, (_, ms) in enumerate(sorted(members.items(), key=lambda kv: -len(kv[1]))):
        for i in ms:
            lbl[i] = cid
    return lbl


def select_mmr_medoids(idxs: List[int], vecs: np.ndarray, k: int = 2) -> List[int]:
    if len(idxs) <= k:
        return list(idxs)
    cent = safe_l2_normalize(vecs[idxs].mean(axis=0))
    sims_c = _safe_dot(vecs[idxs], cent)
    chosen_loc = [int(np.argmax(sims_c))]
    for _ in range(k - 1):
        chosen_vecs = vecs[[idxs[i] for i in chosen_loc]]
        max_red = _safe_dot(vecs[idxs], chosen_vecs.T).max(axis=1)
        mmr = 0.65 * sims_c - 0.35 * max_red
        for cl in chosen_loc:
            mmr[cl] = -1e9
        chosen_loc.append(int(np.argmax(mmr)))
    return [idxs[i] for i in chosen_loc]


def build_2dse_micro_atoms(
    c_raw_off: np.ndarray,
    off_texts: Sequence[str],
    max_atoms: int = 36,
) -> Tuple[List[List[int]], List[str]]:
    """Compress offline corpus into M <= max_atoms unimodal micro-clusters with concise text summaries."""
    n_off = c_raw_off.shape[0]
    k_nn = min(10, max(4, n_off // 30))
    adj = build_csls_knn_graph(c_raw_off, k=k_nn, power=2.0)
    lbl = fast_2d_se_minimize(adj, n_off, resolution=1.0)
    atoms = [np.where(lbl == c)[0].tolist() for c in sorted(set(lbl.tolist())) if np.any(lbl == c)]

    if len(atoms) > max_atoms:
        cents = np.vstack([safe_l2_normalize(c_raw_off[g].mean(axis=0)) for g in atoms])
        w_lbl = AgglomerativeClustering(n_clusters=max_atoms, linkage="ward").fit_predict(cents)
        merged: List[List[int]] = []
        for c in range(max_atoms):
            idxs = [i for loc, g in enumerate(atoms) if int(w_lbl[loc]) == c for i in g]
            if idxs:
                merged.append(sorted(idxs))
        atoms = merged

    atoms.sort(key=lambda g: (-len(g), g[0]))
    blobs = [" ".join(off_texts[i] for i in g) for g in atoms]
    tv = TfidfVectorizer(
        stop_words="english",
        max_features=5000,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
        sublinear_tf=True,
    )
    try:
        Xc = tv.fit_transform(blobs)
        vocab = np.array(tv.get_feature_names_out())
    except Exception:
        Xc, vocab = None, None

    lines: List[str] = []
    for m, g in enumerate(atoms):
        kw_str = ""
        if Xc is not None and vocab is not None and len(vocab) > 0:
            row = Xc[m].toarray().ravel()
            top_i = np.argsort(-row)[:8]
            kw_str = ", ".join(str(vocab[idx]) for idx in top_i if row[idx] > 0)
        meds = select_mmr_medoids(g, c_raw_off, k=2)
        ex_str = " | ".join((off_texts[i] or "")[:135].replace("\n", " ") for i in meds)
        r_coh = float(np.linalg.norm(c_raw_off[g].mean(axis=0)))
        lines.append(f"[A{m}] (n={len(g)}, coh={r_coh:.2f}) Keywords: {kw_str} || Samples: {ex_str}")
    return atoms, lines


def build_within_parent_micro_atoms(
    sub_x: np.ndarray,
    sub_texts: Sequence[str],
    max_atoms: int = 18,
) -> Tuple[List[List[int]], List[str]]:
    """Compress one parent cluster into unimodal micro-clusters for stratified sampling."""
    m_c = len(sub_texts)
    if m_c <= 4:
        return [list(range(m_c))], [f"[S0] (n={m_c}) Samples: " + " | ".join((t or "")[:120] for t in sub_texts[:2])]

    k_sub = min(10, max(3, int(round(np.log2(m_c)))))
    sub_c = safe_l2_normalize(sub_x - sub_x.mean(axis=0, keepdims=True))
    adj = build_csls_knn_graph(sub_c, k=k_sub, power=2.0)
    lbl = fast_2d_se_minimize(adj, m_c, resolution=1.0)
    atoms = [np.where(lbl == c)[0].tolist() for c in sorted(set(lbl.tolist())) if np.any(lbl == c)]

    cap = min(max_atoms, max(4, m_c // 3))
    if len(atoms) > cap:
        sums = [sub_c[g].sum(axis=0) for g in atoms]
        cnts = [len(g) for g in atoms]
        while len(atoms) > cap:
            best_d, best_p = 1e18, (0, 1)
            for ia in range(len(atoms)):
                ma = sums[ia] / cnts[ia]
                for ib in range(ia + 1, len(atoms)):
                    mb = sums[ib] / cnts[ib]
                    d = (cnts[ia] * cnts[ib]) / (cnts[ia] + cnts[ib]) * float(np.sum((ma - mb) ** 2))
                    if d < best_d:
                        best_d, best_p = d, (ia, ib)
            ia, ib = best_p
            atoms[ia] = sorted(atoms[ia] + atoms[ib])
            sums[ia] = sums[ia] + sums[ib]
            cnts[ia] = cnts[ia] + cnts[ib]
            del atoms[ib], sums[ib], cnts[ib]

    atoms.sort(key=lambda g: (-len(g), g[0]))
    blobs = [" ".join(sub_texts[i] for i in g) for g in atoms]
    tv = TfidfVectorizer(
        stop_words="english",
        max_features=3000,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
        sublinear_tf=True,
    )
    try:
        Xc = tv.fit_transform(blobs)
        vocab = np.array(tv.get_feature_names_out())
    except Exception:
        Xc, vocab = None, None

    lines: List[str] = []
    for m, g in enumerate(atoms):
        kw_str = ""
        if Xc is not None and vocab is not None and len(vocab) > 0:
            row = Xc[m].toarray().ravel()
            top_i = np.argsort(-row)[:7]
            kw_str = ", ".join(str(vocab[idx]) for idx in top_i if row[idx] > 0)
        meds = select_mmr_medoids(g, sub_c, k=2)
        ex_str = " | ".join((sub_texts[i] or "")[:135].replace("\n", " ") for i in meds)
        lines.append(f"[S{m}] (n={len(g)}) Keywords: {kw_str} || Samples: {ex_str}")
    return atoms, lines
