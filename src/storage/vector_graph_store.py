"""
Hybrid Vector + Graph Storage Engine (SQLite + NumPy Contiguous Normalized Matrix).
Replaces Elasticsearch in Part 1 with zero server setup, O(1) bidirectional belief-graph
traversal, vectorized 4096-dim cosine search, and persistent content-hash disk caching.
"""
from __future__ import annotations

import atexit
import copy
import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def text_md5(text: str) -> str:
    norm = " ".join((text or "").strip().split())
    return hashlib.md5(norm.encode("utf-8")).hexdigest()


class PersistentEmbeddingCache:
    """Thread-safe persistent 4096-dim L2-normalized NumPy vector cache (base .npz + fast delta shard)."""

    def __init__(self, cache_dir: Path, dim: int = 4096) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self.npz_path = self.cache_dir / f"embeddings_{dim}.npz"
        self.idx_path = self.cache_dir / f"embeddings_{dim}_index.json"
        self.delta_npz_path = self.cache_dir / f"embeddings_{dim}_delta.npz"
        self.delta_idx_path = self.cache_dir / f"embeddings_{dim}_delta_index.json"
        self._lock = threading.Lock()
        self._base_mat: np.ndarray = np.zeros((0, self.dim), dtype=np.float32)
        self._base_key_to_row: Dict[str, int] = {}
        self._delta_key_to_row: Dict[str, int] = {}
        self._delta_vectors: List[np.ndarray] = []
        self._dirty_count = 0
        self._load()
        atexit.register(self.save)

    def _load(self) -> None:
        if self.npz_path.exists() and self.idx_path.exists():
            try:
                keys = json.loads(self.idx_path.read_text(encoding="utf-8"))
                mat = np.load(self.npz_path)["vectors"].astype(np.float32)
                if mat.ndim == 2 and mat.shape[0] >= len(keys) and mat.shape[1] == self.dim:
                    self._base_mat = mat[: len(keys)]
                    self._base_key_to_row = {k: i for i, k in enumerate(keys) if k is not None}
            except Exception:
                self._base_mat = np.zeros((0, self.dim), dtype=np.float32)
                self._base_key_to_row = {}
        if self.delta_npz_path.exists() and self.delta_idx_path.exists():
            try:
                d_keys = json.loads(self.delta_idx_path.read_text(encoding="utf-8"))
                d_mat = np.load(self.delta_npz_path)["vectors"].astype(np.float32)
                if d_mat.ndim == 2 and d_mat.shape[0] >= len(d_keys) and d_mat.shape[1] == self.dim:
                    for i, k in enumerate(d_keys):
                        if k is not None and k not in self._base_key_to_row and k not in self._delta_key_to_row:
                            self._delta_key_to_row[k] = len(self._delta_vectors)
                            self._delta_vectors.append(d_mat[i])
            except Exception:
                pass

    def save(self) -> None:
        with self._lock:
            self._save_unlocked()

    def _save_unlocked(self) -> None:
        if not self._delta_vectors or self._dirty_count == 0:
            return
        mat = np.vstack(self._delta_vectors).astype(np.float32)
        keys = [None] * len(self._delta_key_to_row)
        for k, idx in self._delta_key_to_row.items():
            keys[idx] = k
        tmp_npz = self.delta_npz_path.with_suffix(".tmp.npz")
        tmp_idx = self.delta_idx_path.with_suffix(".tmp.json")
        np.savez(tmp_npz, vectors=mat)
        if tmp_npz.exists():
            tmp_npz.replace(self.delta_npz_path)
        tmp_idx.write_text(json.dumps(keys, ensure_ascii=False), encoding="utf-8")
        tmp_idx.replace(self.delta_idx_path)
        self._dirty_count = 0

    @staticmethod
    def normalize(vec: np.ndarray) -> np.ndarray:
        v = np.asarray(vec, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(v))
        if norm > 1e-12:
            v = v / norm
        return v

    def get(self, text: str) -> Optional[np.ndarray]:
        k = text_md5(text)
        with self._lock:
            b_row = self._base_key_to_row.get(k)
            if b_row is not None:
                return self._base_mat[b_row].copy()
            d_row = self._delta_key_to_row.get(k)
            return self._delta_vectors[d_row].copy() if d_row is not None else None

    def put_batch(self, texts: List[str], vectors: List[List[float]]) -> List[np.ndarray]:
        out: List[np.ndarray] = []
        with self._lock:
            for t, raw_v in zip(texts, vectors):
                v = self.normalize(np.asarray(raw_v, dtype=np.float32))
                k = text_md5(t)
                b_row = self._base_key_to_row.get(k)
                if b_row is not None:
                    out.append(self._base_mat[b_row].copy())
                    continue
                if k not in self._delta_key_to_row:
                    self._delta_key_to_row[k] = len(self._delta_vectors)
                    self._delta_vectors.append(v)
                    self._dirty_count += 1
                out.append(self._delta_vectors[self._delta_key_to_row[k]].copy())
            if self._dirty_count >= 2048:
                self._save_unlocked()
        return out


class PersistentLLMCache:
    """SQLite key-value cache for deterministic (temperature=0) cognitive extraction prompts."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.cache_dir / "llm_cache.sqlite"
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), timeout=60.0, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS kv_cache (cache_key TEXT PRIMARY KEY, task TEXT, response TEXT)"
        )
        self._conn.commit()

    def get(self, task: str, key_payload: str) -> Optional[Any]:
        ck = hashlib.sha256(f"{task}||{key_payload}".encode("utf-8")).hexdigest()
        with self._lock:
            cur = self._conn.execute("SELECT response FROM kv_cache WHERE cache_key = ?", (ck,))
            row = cur.fetchone()
        if row is None:
            return None
        try:
            return json.loads(row[0])
        except Exception:
            return row[0]

    def put(self, task: str, key_payload: str, value: Any) -> None:
        ck = hashlib.sha256(f"{task}||{key_payload}".encode("utf-8")).hexdigest()
        serialized = json.dumps(value, ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO kv_cache (cache_key, task, response) VALUES (?, ?, ?)",
                (ck, task, serialized),
            )
            self._conn.commit()


class HybridVectorGraphStore:
    """
    Replaces Elasticsearch's 6 indices (`agents`, `beliefs`, `memories`,
    `historical_memories`, `posts`, `comments`) with an in-memory relational +
    bidirectional property-graph store and vectorized NumPy cosine retrieval.
    Supports dumping full simulation snapshots to SQLite / JSON for auditability.
    """

    def __init__(self) -> None:
        self.agents: Dict[str, Dict[str, Any]] = {}
        self.beliefs: Dict[str, Dict[str, Any]] = {}
        self.agent_belief_ids: Dict[str, List[str]] = {}
        # Bidirectional edge indices: node_id -> list of edge dicts
        self.out_edges: Dict[str, List[Dict[str, Any]]] = {}
        self.in_edges: Dict[str, List[Dict[str, Any]]] = {}

        self.memories: Dict[str, Dict[str, Any]] = {}
        self.agent_stm_ids: Dict[str, List[str]] = {}
        self.historical_memories: Dict[str, Dict[str, Any]] = {}
        self.agent_hist_ids: Dict[str, List[str]] = {}

        self.posts: Dict[str, Dict[str, Any]] = {}
        self.post_order: List[str] = []
        self.comments: Dict[str, Dict[str, Any]] = {}
        self.post_comment_ids: Dict[str, List[str]] = {}

    # ---------------- Agents ----------------
    def upsert_agent(self, user_id: str, doc: Dict[str, Any]) -> None:
        rec = copy.deepcopy(doc)
        rec["user_id"] = user_id
        self.agents[user_id] = rec
        self.agent_belief_ids.setdefault(user_id, [])
        self.agent_stm_ids.setdefault(user_id, [])
        self.agent_hist_ids.setdefault(user_id, [])

    def get_agent(self, user_id: str) -> Optional[Dict[str, Any]]:
        return self.agents.get(user_id)

    def update_agent_traits(self, user_id: str, cognitive_traits: Dict[str, float]) -> None:
        if user_id in self.agents:
            self.agents[user_id]["cognitive_traits"].update(cognitive_traits)

    def add_follow(self, follower_id: str, followed_id: str) -> None:
        if follower_id == followed_id:
            return
        a = self.agents.get(follower_id)
        b = self.agents.get(followed_id)
        if not a or not b:
            return
        if followed_id not in a["following"]:
            a["following"].append(followed_id)
        if follower_id not in b["followers"]:
            b["followers"].append(follower_id)

    # ---------------- Dynamic Belief Graph ----------------
    def upsert_belief(self, node_id: str, doc: Dict[str, Any]) -> None:
        rec = dict(doc)
        rec["node_id"] = node_id
        if "embedding" in rec and rec["embedding"] is not None:
            rec["embedding"] = np.asarray(rec["embedding"], dtype=np.float32)
        rec.setdefault("relation_edges", [])
        self.beliefs[node_id] = rec
        uid = rec["owner_user_id"]
        self.agent_belief_ids.setdefault(uid, [])
        if node_id not in self.agent_belief_ids[uid]:
            self.agent_belief_ids[uid].append(node_id)
        self.out_edges.setdefault(node_id, [])
        self.in_edges.setdefault(node_id, [])

    def add_belief_edge(
        self,
        source_id: str,
        target_id: str,
        relation_category: str,
        relation_type: str,
        weight: float,
        confidence: float,
    ) -> None:
        if source_id not in self.beliefs or target_id not in self.beliefs or source_id == target_id:
            return
        # Deduplicate existing directed edge
        for e in self.out_edges[source_id]:
            if e["target_node_id"] == target_id:
                e.update(
                    relation_category=relation_category,
                    relation_type=relation_type,
                    weight=float(weight),
                    confidence=float(confidence),
                )
                return
        edge = {
            "source_node_id": source_id,
            "target_node_id": target_id,
            "relation_category": relation_category,
            "relation_type": relation_type,
            "weight": float(weight),
            "confidence": float(confidence),
        }
        self.out_edges[source_id].append(edge)
        self.in_edges[target_id].append(edge)
        self.beliefs[source_id]["relation_edges"] = self.out_edges[source_id]

    def get_agent_beliefs(self, user_id: str) -> List[Dict[str, Any]]:
        return [self.beliefs[bid] for bid in self.agent_belief_ids.get(user_id, []) if bid in self.beliefs]

    def search_agent_beliefs_by_vector(
        self, user_id: str, query_vec: np.ndarray, top_k: int = 5
    ) -> List[Tuple[Dict[str, Any], float]]:
        beliefs = self.get_agent_beliefs(user_id)
        if not beliefs:
            return []
        q = PersistentEmbeddingCache.normalize(query_vec)
        mat = np.vstack([b["embedding"] for b in beliefs])
        sims = mat @ q
        order = np.argsort(-sims)[:top_k]
        return [(beliefs[int(idx)], float(sims[int(idx)])) for idx in order]

    # ---------------- Episodic Memory (STM + Historical) ----------------
    def add_memory(self, memory_id: str, doc: Dict[str, Any]) -> Dict[str, Any]:
        rec = dict(doc)
        rec["memory_id"] = memory_id
        if "embedding" in rec and rec["embedding"] is not None:
            rec["embedding"] = np.asarray(rec["embedding"], dtype=np.float32)
        uid = rec["user_id"]
        self.memories[memory_id] = rec
        self.agent_stm_ids.setdefault(uid, []).append(memory_id)
        return rec

    def get_stm_queue(self, user_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        mids = self.agent_stm_ids.get(user_id, [])[-limit:]
        return [self.memories[m] for m in reversed(mids) if m in self.memories]

    def move_memory_to_history(self, memory_id: str) -> bool:
        rec = self.memories.pop(memory_id, None)
        if rec is None:
            return False
        uid = rec["user_id"]
        if uid in self.agent_stm_ids and memory_id in self.agent_stm_ids[uid]:
            self.agent_stm_ids[uid].remove(memory_id)
        rec["is_historical"] = True
        self.historical_memories[memory_id] = rec
        self.agent_hist_ids.setdefault(uid, []).append(memory_id)
        return True

    def get_recent_memories(self, user_id: str, limit: int = 5) -> List[Dict[str, Any]]:
        active = [self.memories[m] for m in reversed(self.agent_stm_ids.get(user_id, [])) if m in self.memories]
        hist = [
            self.historical_memories[m]
            for m in reversed(self.agent_hist_ids.get(user_id, []))
            if m in self.historical_memories
        ]
        combined = active + hist
        return combined[:limit]

    def memory_alignment(self, user_id: str, msg_vec: np.ndarray, top_k: int = 5) -> float:
        """TCSS Section III.D: average cosine similarity between message m and top-k retrieved memories."""
        mems = self.get_recent_memories(user_id, limit=max(20, top_k * 3))
        vecs = [m["embedding"] for m in mems if m.get("embedding") is not None]
        if not vecs:
            return 0.0
        q = PersistentEmbeddingCache.normalize(msg_vec)
        mat = np.vstack(vecs)
        sims = np.sort(mat @ q)[::-1][:top_k]
        return float(np.mean(sims))

    # ---------------- Posts & Comments ----------------
    def add_post(self, post_id: str, doc: Dict[str, Any]) -> Dict[str, Any]:
        rec = dict(doc)
        rec["post_id"] = post_id
        rec.setdefault("comments", [])
        rec.setdefault("followers", [])
        rec.setdefault("views_count", 0)
        rec.setdefault("comments_count", 0)
        self.posts[post_id] = rec
        self.post_order.append(post_id)
        self.post_comment_ids.setdefault(post_id, [])
        return rec

    def add_comment(self, comment_id: str, doc: Dict[str, Any]) -> Dict[str, Any]:
        rec = dict(doc)
        rec["comment_id"] = comment_id
        self.comments[comment_id] = rec
        pid = rec.get("post_id", "")
        if pid in self.posts:
            self.posts[pid]["comments"].append(comment_id)
            self.posts[pid]["comments_count"] += 1
            uid = rec.get("author_id")
            if uid and uid not in self.posts[pid]["followers"]:
                self.posts[pid]["followers"].append(uid)
            self.post_comment_ids.setdefault(pid, []).append(comment_id)
        return rec

    def export_sqlite_snapshot(self, sqlite_path: Path) -> None:
        """Persist relational + belief-graph state to a standalone SQLite database file."""
        sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        if sqlite_path.exists():
            sqlite_path.unlink()
        conn = sqlite3.connect(str(sqlite_path))
        cur = conn.cursor()
        cur.execute(
            "CREATE TABLE agents (user_id TEXT PRIMARY KEY, community_id INT, ocean_json TEXT, traits_json TEXT, followers_cnt INT)"
        )
        cur.execute(
            "CREATE TABLE beliefs (node_id TEXT PRIMARY KEY, owner_user_id TEXT, summary TEXT, veracity REAL, confidence REAL, polarity INT)"
        )
        cur.execute(
            "CREATE TABLE belief_edges (source_id TEXT, target_id TEXT, category TEXT, rel_type TEXT, weight REAL, confidence REAL)"
        )
        cur.execute(
            "CREATE TABLE discourse (msg_id TEXT PRIMARY KEY, msg_type TEXT, step INT, author_id TEXT, content TEXT, stance INT, primitive TEXT, trace_signal REAL)"
        )
        for uid, a in self.agents.items():
            cur.execute(
                "INSERT INTO agents VALUES (?, ?, ?, ?, ?)",
                (
                    uid,
                    int(a.get("community_id", 0)),
                    json.dumps(a.get("ocean_personality", {})),
                    json.dumps(a.get("cognitive_traits", {})),
                    len(a.get("followers", [])),
                ),
            )
        for bid, b in self.beliefs.items():
            cur.execute(
                "INSERT INTO beliefs VALUES (?, ?, ?, ?, ?, ?)",
                (
                    bid,
                    b["owner_user_id"],
                    b["belief_summary"],
                    float(b["veracity_score"]),
                    float(b["confidence"]),
                    int(b.get("rumor_polarity", 0)),
                ),
            )
        for edges in self.out_edges.values():
            for e in edges:
                cur.execute(
                    "INSERT INTO belief_edges VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        e["source_node_id"],
                        e["target_node_id"],
                        e["relation_category"],
                        e["relation_type"],
                        e["weight"],
                        e["confidence"],
                    ),
                )
        for pid in self.post_order:
            p = self.posts[pid]
            cur.execute(
                "INSERT INTO discourse VALUES (?, 'post', ?, ?, ?, ?, ?, ?)",
                (
                    pid,
                    int(p.get("step", 0)),
                    p.get("author_id", ""),
                    p.get("content", ""),
                    int(p.get("stance", 0)),
                    p.get("primitive", ""),
                    float(p.get("trace_signal", 0.0)),
                ),
            )
        for cid, c in self.comments.items():
            cur.execute(
                "INSERT INTO discourse VALUES (?, 'comment', ?, ?, ?, ?, ?, ?)",
                (
                    cid,
                    int(c.get("step", 0)),
                    c.get("author_id", ""),
                    c.get("content", ""),
                    int(c.get("stance", 0)),
                    c.get("primitive", ""),
                    float(c.get("trace_signal", 0.0)),
                ),
            )
        conn.commit()
        conn.close()
