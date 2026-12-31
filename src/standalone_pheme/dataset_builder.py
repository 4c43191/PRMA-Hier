"""
Zero-leakage PHEME / SemEval-2017 Task 8 RumourEval 3-Level Standalone Dataset Builder
& Causal `@screen_name` Context Resolver (4,519 SDQC tweets + 76 audited subtopic news = 4,595 docs).

Strictly reads raw PHEME RumourEval data without modifying anything outside `bishe/`.
Per-event chronological 70% offline (`3,216` docs) / 30% online (`1,379` docs) split.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import BISHE_ROOT, DATASETS_ROOT, WORKSPACE_ROOT


STANDALONE_DATA_DIR = BISHE_ROOT / "data" / "processed" / "pheme_standalone_3level"
STANDALONE_CACHE_DIR = BISHE_ROOT / "data" / "cache" / "pheme_standalone_3level"

_URL_RE = re.compile(r"https?://\S+")
_MENTION_RE = re.compile(r"@([A-Za-z0-9_]{1,20})")
_LEAD_REPLY_RE = re.compile(r"^[\s.\"'“”‘’~>-]*@([A-Za-z0-9_]{1,20})")
_QUOTE_REPLY_RE = re.compile(r"[\"'“”]\s*@([A-Za-z0-9_]{1,20})\s*[:：]?\s*([^\"'“”]{8,})")
_RT_REPLY_RE = re.compile(r"\b(?:RT|MT|via)\s+@([A-Za-z0-9_]{1,20})\s*[:：]?\s*(.{8,})", re.IGNORECASE)


def extract_literal_mentions(text: str) -> List[str]:
    return [m.lower() for m in _MENTION_RE.findall(text or "")]


def clean_surface_text(text: str) -> str:
    txt = _URL_RE.sub(" ", text or "")
    return re.sub(r"\s+", " ", txt).strip()


def strip_mentions_and_urls(text: str) -> str:
    txt = _URL_RE.sub(" ", text or "")
    txt = _MENTION_RE.sub(" ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def safe_l2_normalize(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        n = float(np.linalg.norm(arr))
        return (arr / n) if n > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.where(norms > 1e-12, arr / np.maximum(norms, 1e-12), 0.0).astype(np.float32)


def build_or_load_standalone_pheme_dataset(
    force_rebuild: bool = False,
    split_mode: str = "global_tweets_only",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[int]]:
    """
    Build or load the PHEME 3-level standalone dataset (`offline_docs`, `online_docs`, `sample1000_ids`).
    Model-visible fields contain ZERO ground-truth labels, ZERO `structure.json`, and ZERO `in_reply_to_status_id`.

    Fairness (audit item 5):
      - `global_tweets_only` (MAIN): the 76 audited news articles are REMOVED because their real publication time
        is unknown (the legacy builder stamped each article with the earliest tweet time of its true thread, which
        both leaks the thread label into the timestamp and makes the news visible too early). All tweets of all
        events are sorted on one global clock by `(timestamp, doc_id)` only (no source-tweet / label tie-break) and the
        earliest 70% form the offline store, the rest the online stream.
      - `legacy_per_event_with_news`: the original per-true-event 70/30 split with pseudo-timestamped news, kept
        only for transparency / sensitivity comparison.
    """
    STANDALONE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    STANDALONE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if split_mode == "legacy_per_event_with_news":
        off_path = STANDALONE_DATA_DIR / "offline_corpus.jsonl"
        on_path = STANDALONE_DATA_DIR / "online_stream.jsonl"
        s1000_path = STANDALONE_DATA_DIR / "l3_sample1000_ids.json"
    else:
        off_path = STANDALONE_DATA_DIR / f"offline_corpus_{split_mode}.jsonl"
        on_path = STANDALONE_DATA_DIR / f"online_stream_{split_mode}.jsonl"
        s1000_path = STANDALONE_DATA_DIR / f"l3_sample1000_ids_{split_mode}.json"

    if not force_rebuild and off_path.exists() and on_path.exists() and s1000_path.exists():
        off_docs = [json.loads(line) for line in off_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        on_docs = [json.loads(line) for line in on_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        s1000 = json.loads(s1000_path.read_text(encoding="utf-8"))
        return off_docs, on_docs, s1000

    sp = DATASETS_ROOT / "PHEME_RumourEval" / "semeval2017_task8" / "semeval2017-task8-dataset"
    if not (sp / "rumoureval-data").exists():
        sp = WORKSPACE_ROOT / "cankao" / "pheme_3level_system" / "data" / "raw" / "pheme_rumoureval" / "semeval_pheme" / "semeval2017-task8-dataset"
    ds17 = sp / "rumoureval-data"

    st_tr = json.loads((sp / "traindev" / "rumoureval-subtaskA-train.json").read_text(encoding="utf-8"))
    st_dv = json.loads((sp / "traindev" / "rumoureval-subtaskA-dev.json").read_text(encoding="utf-8"))
    stance_map: Dict[str, str] = {**st_tr, **st_dv}

    ver_tr = json.loads((sp / "traindev" / "rumoureval-subtaskB-train.json").read_text(encoding="utf-8"))
    ver_dv = json.loads((sp / "traindev" / "rumoureval-subtaskB-dev.json").read_text(encoding="utf-8"))
    veracity_map: Dict[str, str] = {**ver_tr, **ver_dv}

    news76_src = WORKSPACE_ROOT / "cankao" / "pheme_3level_system" / "data" / "raw" / "pheme_rumoureval" / "pheme_audited_exact_subtopic_news_8events.json"
    news76 = json.loads(news76_src.read_text(encoding="utf-8"))
    assert len(news76) == 76, f"Expected 76 audited news articles, got {len(news76)}"

    per_event_records: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    thread_earliest_ts: Dict[str, float] = {}
    thread_earliest_iso: Dict[str, str] = {}

    for ev_dir in sorted(ds17.iterdir()):
        if not ev_dir.is_dir():
            continue
        ev = ev_dir.name
        for th_dir in sorted(ev_dir.iterdir()):
            if not th_dir.is_dir():
                continue
            tid = th_dir.name
            for jf in sorted(th_dir.rglob("*.json")):
                if jf.name == "structure.json":
                    continue
                pid = jf.stem
                if pid not in stance_map:
                    continue
                obj = json.loads(jf.read_text(encoding="utf-8", errors="ignore"))
                dt = parsedate_to_datetime(obj["created_at"])
                ts = dt.timestamp()
                iso = dt.isoformat()
                if tid not in thread_earliest_ts or ts < thread_earliest_ts[tid]:
                    thread_earliest_ts[tid] = ts
                    thread_earliest_iso[tid] = iso

                raw_txt = (obj.get("text") or "").strip()
                user_sn = ((obj.get("user") or {}).get("screen_name") or "").lower()
                per_event_records[ev].append(
                    {
                        "doc_id": f"tweet_{pid}",
                        "doc_type": "tweet",
                        "raw_text": raw_txt,
                        "clean_text": clean_surface_text(raw_txt),
                        "title": "",
                        "author_screen_name": user_sn,
                        "literal_mentions": extract_literal_mentions(raw_txt),
                        "timestamp_epoch": ts,
                        "timestamp_iso": iso,
                        "eval_only": {
                            "level1_event": ev,
                            "level2_thread_id": tid,
                            "level3_sdqc": stance_map[pid],
                            "is_source_tweet": (pid == tid),
                            "thread_veracity": veracity_map.get(tid, "unknown"),
                        },
                    }
                )

    for art in news76:
        ev = art["event"]
        tid = art["thread_id"]
        ts = thread_earliest_ts[tid]
        iso = thread_earliest_iso[tid]
        full_text = f"{art['title']}\n\n{art['body']}".strip()
        per_event_records[ev].append(
            {
                "doc_id": f"news_{art['audit_id']:03d}_{tid}",
                "doc_type": "news",
                "raw_text": full_text,
                "clean_text": full_text,
                "title": art["title"],
                "author_screen_name": "news_outlet",
                "literal_mentions": [],
                "timestamp_epoch": ts,
                "timestamp_iso": iso,
                "eval_only": {
                    "level1_event": ev,
                    "level2_thread_id": tid,
                    "level3_sdqc": None,
                    "is_source_tweet": False,
                    "thread_veracity": veracity_map.get(tid, "unknown"),
                    "audit_id": art["audit_id"],
                },
            }
        )

    offline_docs: List[Dict[str, Any]] = []
    online_docs: List[Dict[str, Any]] = []
    event_split_stats: Dict[str, Any] = {}

    if split_mode == "global_tweets_only":
        all_tweets = [d for docs in per_event_records.values() for d in docs if d["doc_type"] == "tweet"]
        all_tweets.sort(key=lambda d: (d["timestamp_epoch"], d["doc_id"]))
        n_cut = int(round(len(all_tweets) * 0.70))
        offline_docs = all_tweets[:n_cut]
        online_docs = all_tweets[n_cut:]
        off_th_all = {d["eval_only"]["level2_thread_id"] for d in offline_docs}
        for ev in sorted(per_event_records.keys()):
            off_part = [d for d in offline_docs if d["eval_only"]["level1_event"] == ev]
            on_part = [d for d in online_docs if d["eval_only"]["level1_event"] == ev]
            on_th = {d["eval_only"]["level2_thread_id"] for d in on_part}
            event_split_stats[ev] = {
                "offline": len(off_part),
                "online": len(on_part),
                "online_threads": len(on_th),
                "online_newly_emerging_threads": len(on_th - off_th_all),
            }
        assert max(d["timestamp_epoch"] for d in offline_docs) <= min(d["timestamp_epoch"] for d in online_docs), "global time split violated"

    for ev, docs in (sorted(per_event_records.items()) if split_mode != "global_tweets_only" else []):
        docs.sort(
            key=lambda d: (
                d["timestamp_epoch"],
                0 if d["eval_only"]["is_source_tweet"] else (1 if d["doc_type"] == "news" else 2),
                d["doc_id"],
            )
        )
        n_total = len(docs)
        n_off = int(round(n_total * 0.70))
        off_part = docs[:n_off]
        on_part = docs[n_off:]
        off_threads = {d["eval_only"]["level2_thread_id"] for d in off_part}
        on_threads = {d["eval_only"]["level2_thread_id"] for d in on_part}

        offline_docs.extend(off_part)
        online_docs.extend(on_part)
        event_split_stats[ev] = {
            "total": n_total,
            "offline": len(off_part),
            "online": len(on_part),
            "offline_news": sum(1 for d in off_part if d["doc_type"] == "news"),
            "online_news": sum(1 for d in on_part if d["doc_type"] == "news"),
            "offline_threads": len(off_threads),
            "online_threads": len(on_threads),
            "online_newly_emerging_threads": len(on_threads - off_threads),
        }

    offline_docs.sort(key=lambda d: (d["timestamp_epoch"], d["doc_id"]))
    online_docs.sort(key=lambda d: (d["timestamp_epoch"], d["doc_id"]))

    off_path.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in offline_docs) + "\n", encoding="utf-8")
    on_path.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in online_docs) + "\n", encoding="utf-8")

    # Deterministic 1,000-tweet stratified offline/online subset (`seed=0`, matching standard sample1000 protocol)
    all_docs = offline_docs + online_docs
    n_off_all = len(offline_docs)
    off_tweet_ids = [i for i in range(n_off_all) if all_docs[i]["doc_type"] == "tweet"]
    on_tweet_ids = [i for i in range(n_off_all, len(all_docs)) if all_docs[i]["doc_type"] == "tweet"]
    rnd = random.Random(0)
    k_off = round(1000 * len(off_tweet_ids) / (len(off_tweet_ids) + len(on_tweet_ids)))
    sample1000_ids = sorted(rnd.sample(off_tweet_ids, k_off) + rnd.sample(on_tweet_ids, 1000 - k_off))
    s1000_path.write_text(json.dumps(sample1000_ids), encoding="utf-8")

    summary = {
        "split_mode": split_mode,
        "total_docs": len(all_docs),
        "offline_docs": len(offline_docs),
        "online_docs": len(online_docs),
        "stance_tweets": len(off_tweet_ids) + len(on_tweet_ids),
        "audited_news": sum(1 for d in all_docs if d["doc_type"] == "news"),
        "sample1000_offline_tweets": sum(1 for i in sample1000_ids if i < n_off_all),
        "sample1000_online_tweets": sum(1 for i in sample1000_ids if i >= n_off_all),
        "per_event": event_split_stats,
    }
    (STANDALONE_DATA_DIR / f"dataset_summary_{split_mode}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return offline_docs, online_docs, sample1000_ids


@dataclass
class CausalResolvedItem:
    doc_idx: int
    is_conversational_reply: bool
    is_low_info_noise: bool
    parent_idx: Optional[int]
    root_anchor_idx: int
    parent_utterance: str
    root_utterance: str
    contextualized_text: str


def resolve_causal_contexts(
    offline_docs: Sequence[Dict[str, Any]],
    online_docs: Sequence[Dict[str, Any]],
    raw_doc_vecs: np.ndarray,
    lookback_hours: float = 168.0,
) -> Tuple[List[CausalResolvedItem], List[CausalResolvedItem]]:
    r"""
    Zero-leakage causal `@screen_name` conversational reply backtracking ($t_j \le t_i$).
    Never reads `structure.json`, `in_reply_to_status_id`, or `eval_only`.
    """
    all_docs = list(offline_docs) + list(online_docs)
    n_off = len(offline_docs)
    n_all = len(all_docs)
    mu = raw_doc_vecs[:n_off].mean(axis=0, keepdims=True)
    centered = safe_l2_normalize(raw_doc_vecs - mu)

    author_history: Dict[str, List[Tuple[float, int]]] = defaultdict(list)
    root_of: Dict[int, int] = {}
    resolved: List[CausalResolvedItem] = []

    for i, d in enumerate(all_docs):
        if d.get("doc_type") == "news":
            root_of[i] = i
            title = (d.get("title") or "").strip()
            body = (d.get("clean_text") or "").strip()
            resolved.append(
                CausalResolvedItem(
                    doc_idx=i,
                    is_conversational_reply=False,
                    is_low_info_noise=False,
                    parent_idx=None,
                    root_anchor_idx=i,
                    parent_utterance="",
                    root_utterance=f"{title}. {body[:240]}".strip(),
                    contextualized_text=body[:1200],
                )
            )
            continue

        raw = str(d.get("raw_text") or d.get("clean_text") or "")
        stripped = strip_mentions_and_urls(raw)
        wc = len(stripped.split())
        ts = float(d.get("timestamp_epoch") or 0.0)
        my_author = str(d.get("author_screen_name") or "").lower().strip()

        targets: List[str] = []
        is_explicit = False
        for rx in (_LEAD_REPLY_RE, _QUOTE_REPLY_RE, _RT_REPLY_RE):
            m = rx.search(raw)
            if m:
                u = m.group(1).lower()
                if u != my_author:
                    targets.append(u)
                    is_explicit = True
        for u in d.get("literal_mentions") or []:
            ul = str(u).lower()
            if ul != my_author and ul not in targets:
                if is_explicit or ul in author_history:
                    targets.append(ul)

        best_parent: Optional[int] = None
        best_score = -1e9
        for rank_u, u in enumerate(targets):
            hist = author_history.get(u, [])
            for p_ts, p_idx in reversed(hist[-32:]):
                dt_h = (ts - p_ts) / 3600.0
                if dt_h < -0.02 or dt_h > lookback_hours:
                    continue
                is_root_cand = (root_of.get(p_idx, p_idx) == p_idx)
                sim = float(centered[i] @ centered[p_idx])
                recency = 0.20 / (1.0 + max(0.0, dt_h) * 0.5)
                root_b = 0.24 if is_root_cand else 0.0
                rank_p = -0.10 * rank_u
                sc = sim + recency + root_b + rank_p
                if sc > best_score:
                    best_score = sc
                    best_parent = p_idx

        if best_parent is not None and (is_explicit or wc <= 7 or best_score >= 0.48):
            r_idx = root_of.get(best_parent, best_parent)
            root_of[i] = r_idx
            is_rep = True
        else:
            best_parent = None
            r_idx = i
            root_of[i] = i
            is_rep = False

        if my_author:
            author_history[my_author].append((ts, i))

        p_utt = str(all_docs[best_parent].get("clean_text") or "") if best_parent is not None else ""
        r_utt = str(all_docs[r_idx].get("clean_text") or "")
        if is_rep and r_idx != i:
            if best_parent is not None and best_parent != r_idx:
                ctx_txt = f"{r_utt} [SEP] {p_utt[:160]} [SEP] {d.get('clean_text', '')}"
            else:
                ctx_txt = f"{r_utt} [SEP] {d.get('clean_text', '')}"
        else:
            ctx_txt = str(d.get("clean_text") or raw)

        is_noise = (wc == 0 and not is_rep and len(raw.strip()) < 5)
        resolved.append(
            CausalResolvedItem(
                doc_idx=i,
                is_conversational_reply=is_rep,
                is_low_info_noise=is_noise,
                parent_idx=best_parent,
                root_anchor_idx=r_idx,
                parent_utterance=p_utt,
                root_utterance=r_utt,
                contextualized_text=ctx_txt[:700],
            )
        )

    return resolved[:n_off], resolved[n_off:]
