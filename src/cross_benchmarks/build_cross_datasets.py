"""
Zero-Leakage Dataset Builders & Multilingual Dual-Anchor Representation Pre-Encoder
for Cross-Dataset Standalone Benchmarks across ALL THREE Tracks:

Track 1 (L1 Social Event Detection & Streaming Incremental Blocks):
  - `event2012`: English Twitter Open-Set Multi-Block Social Event Stream (HISEvent AAAI'24 / HyperSED AAAI'25)
  - `event2018`: French Twitter Open-Set Multi-Block Social Event Stream (HISEvent AAAI'24 / HyperSED AAAI'25)

Track 2 (L1+L2 Two-Level Hierarchical & Cross-Genre Discovery):
  - `us_bills`     : Official TopicGPT (NAACL'24) 2-Level US Congressional Bills (`21 L1 Topics -> 103 L2 Subtopics`)
  - `ng20_2level`  : Official 20Newsgroups 2-Level Hierarchical Corpus (`6 L1 Super-Domains -> 20 L2 Fine Subtopics`, 1,200 docs)
  - `pheme9_unseen`: Strictly Unseen PHEME-9Events Conversations (0% overlap with SemEval-2017; `9 L1 Events -> 49 L2 Subtopics`)
  - `re19_2level`  : RumourEval-2019 2-Level Conversational Reply-Tree Corpus (0% SemEval-2017 overlap; `16 L1 Macro-Events -> 41 L2 Rumour Claims`, 1,520 docs)
  - `cned_xgenre`  : Cross-Genre CNED (`Twitter + OnlineNews` across `15` shared world events)

Track 3 (L3 Zero-Shot Stance Detection):
  - `rumoureval2019`: SemEval-2019 Task 7 Unseen Cross-Platform (`Reddit + New Twitter`) Conversational `SDQC` (4-class)
  - `semeval2016`   : SemEval-2016 Task 6 Official Gold Test Set (`HC, FM, LA, AT, CC, DT` -> `FAVOR / AGAINST / NONE`, 3-class)
"""
from __future__ import annotations

from collections import Counter, defaultdict
from email.utils import parsedate_to_datetime
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

from ..config import SimulationConfig, WORKSPACE_ROOT
from ..services.ai_service import AIService
from ..standalone_pheme.dataset_builder import (
    CausalResolvedItem,
    resolve_causal_contexts,
    safe_l2_normalize,
    strip_mentions_and_urls,
)


CROSS_DATA_DIR = WORKSPACE_ROOT / "bishe" / "data" / "processed" / "cross_benchmarks"
CROSS_CACHE_DIR = WORKSPACE_ROOT / "bishe" / "data" / "cache" / "cross_benchmarks"
CROSS_RESULTS_DIR = WORKSPACE_ROOT / "bishe" / "results_cross_dataset_benchmarks"

for _d in (CROSS_DATA_DIR, CROSS_CACHE_DIR, CROSS_RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


_STOP_ENTITIES = {
    "the", "this", "that", "these", "those", "there", "their", "they", "them",
    "what", "when", "where", "which", "while", "who", "whom", "whose", "why",
    "how", "from", "with", "without", "into", "onto", "upon", "about", "above",
    "after", "again", "against", "all", "also", "amends", "act", "bill", "title",
    "section", "united", "states", "federal", "national", "public", "program",
    "programs", "department", "secretary", "congress", "house", "senate", "law",
    "breaking", "news", "update", "report", "reports", "video", "photo", "photos",
    "today", "tonight", "yesterday", "tomorrow", "people", "just", "like", "more",
    "dans", "pour", "avec", "plus", "tout", "tous", "cette", "sont", "mais", "comme",
    "fait", "etre", "avoir", "nous", "vous", "leur", "meme", "sans", "sous", "entre",
    "http", "https", "rt", "via", "amp",
}


_SHORT_URL_RE = re.compile(
    r"\b(?:www\.\S+|(?:[a-z0-9-]+\.)+(?:com|org|net|gov|edu|io|co|tv|me|ly|mp|gl|uk|ca|au|de|fr|news|info|be|it)/\S*)",
    re.I,
)


def clean_social_text(raw: str) -> str:
    txt = str(raw or "").replace("\r", " ").replace("\n", " ")
    txt = re.sub(r"https?://\S+", " ", txt)
    txt = _SHORT_URL_RE.sub(" ", txt)
    txt = re.sub(r"\bRT\s+@[A-Za-z0-9_]+:\s*", " ", txt, flags=re.IGNORECASE)
    txt = re.sub(r"@[A-Za-z0-9_]+", " ", txt)
    txt = re.sub(r"#([\wÀ-ÿ]+)", r"\1", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def extract_multilingual_dual_anchors(
    raw_text: str,
    clean_text: str,
    is_long_doc: bool = False,
) -> Tuple[List[str], List[str]]:
    """
    Multilingual (English + French + Legislative/News) unsupervised extractor for:
      1. Event anchors: hashtags, proper-noun phrases (Unicode uppercase), numbers/years+nouns, acronyms.
      2. Focus anchors: fine-grained predicate/noun bigrams & specific sub-claim modifiers.
    """
    scan = (clean_text[:420] if is_long_doc else clean_text[:280]) or ""

    ev_cands: List[str] = []
    # Pure-text equal-input: never read raw_text hashtags/mentions; parse clean_text only.

    # Multi-word & single capitalized proper nouns (supports French accents À-ÖØ-Þ / à-ÿ)
    for m in re.finditer(
        r"\b([A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÿ0-9\-']{2,}(?:\s+[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÿ0-9\-']{2,}){0,2})\b",
        scan,
    ):
        phrase = m.group(1).strip()
        pl = phrase.lower()
        toks = [t for t in re.split(r"\s+", pl) if t and t not in _STOP_ENTITIES]
        if not toks:
            continue
        norm_p = " ".join(toks[:3])
        if len(norm_p) >= 3 and norm_p not in _STOP_ENTITIES:
            ev_cands.append(norm_p)
            if len(toks) >= 2:
                for t in toks:
                    if len(t) >= 4 and t not in _STOP_ENTITIES:
                        ev_cands.append(t)

    # Deduplicate preserving order
    ev_seen: Set[str] = set()
    ev_out: List[str] = []
    for c in ev_cands:
        if c not in ev_seen:
            ev_seen.add(c)
            ev_out.append(c)

    # Focus anchors: informative content tokens & bigrams not purely repeating top generic terms
    words = [
        w.lower()
        for w in re.findall(r"[A-Za-zÀ-ÿ0-9\-]{3,}", strip_mentions_and_urls(scan))
        if w.lower() not in _STOP_ENTITIES and not w.isdigit()
    ]
    foc_cands: List[str] = []
    for idx in range(len(words) - 1):
        bg = f"{words[idx]} {words[idx + 1]}"
        if words[idx] != words[idx + 1]:
            foc_cands.append(bg)
    for w in words:
        if len(w) >= 5:
            foc_cands.append(w)

    foc_seen: Set[str] = set()
    foc_out: List[str] = []
    for f in foc_cands:
        if f not in foc_seen:
            foc_seen.add(f)
            foc_out.append(f)
        if len(foc_out) >= 12:
            break

    return ev_out[:10], foc_out[:10]


# ==================== 1. TRACK 1: Event2012 & Event2018 ====================

def build_event2012_2018_datasets(seed: int = 42) -> Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]:
    """
    Build standard multi-block open-set social event benchmarks from Event2012 (English)
    and Event2018 (French) (`datasets/Event2012/open_set` & `datasets/Event2018/open_set`, read-only!).
    Uses blocks M_2, M_3, M_5, M_10 (4 temporal blocks) with events having >= 15 tweets for well-defined
    ground-truth evaluation, capped cleanly at ~1,600 tweets per dataset (~400 tweets/block),
    chronologically split 70% offline (blocks M_2, M_3, M_5-early) / 30% online (M_5-late, M_10),
    while also preserving `block_id` in `eval_only` for official HISEvent/HyperSED per-block open-set evaluation!
    """
    rng = np.random.default_rng(seed)
    out: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = {}

    specs = [
        ("event2012", WORKSPACE_ROOT / "datasets" / "Event2012" / "open_set", [2, 3, 5, 10], "en"),
        ("event2018", WORKSPACE_ROOT / "datasets" / "Event2018" / "open_set", [2, 3, 5, 10], "fr"),
    ]

    for ds_name, base_dir, blocks, lang in specs:
        off_file = CROSS_DATA_DIR / f"{ds_name}_offline.jsonl"
        on_file = CROSS_DATA_DIR / f"{ds_name}_online.jsonl"
        if off_file.exists() and on_file.exists():
            off_docs = [json.loads(line) for line in off_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            on_docs = [json.loads(line) for line in on_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            out[ds_name] = (off_docs, on_docs)
            continue

        sampled_rows: List[Dict[str, Any]] = []
        for b in blocks:
            arr = np.load(base_dir / str(b) / f"{b}.npy", allow_pickle=True)
            if ds_name == "event2012":
                # cols: [0:orig_idx, 1:event_id, 2:tweet_id, 3:text, 4:user_id, 5:created_at, ..., 10:hashtags, 11:user_mentions, ..., 13:entities]
                df = pd.DataFrame({
                    "event_id": [f"ev12_{int(x)}" for x in arr[:, 1]],
                    "tweet_id": [str(x) for x in arr[:, 2]],
                    "raw_text": [str(x or "") for x in arr[:, 3]],
                    "author": [f"u_{x}" for x in arr[:, 4]],
                    "created_at": [pd.Timestamp(x) for x in arr[:, 5]],
                    "mentions": [list(x) if isinstance(x, (list, tuple, np.ndarray)) else [] for x in arr[:, 11]],
                })
            else:
                # Event2018 cols: [0:orig_idx, 1:tweet_id, 2:user_name, 3:text, 4:time, 5:event_id, 6:user_mentions, 7:hashtags, ..., 10:created_at]
                df = pd.DataFrame({
                    "event_id": [f"ev18_{int(x)}" for x in arr[:, 5]],
                    "tweet_id": [str(x) for x in arr[:, 1]],
                    "raw_text": [str(x or "") for x in arr[:, 3]],
                    "author": [str(x or "") for x in arr[:, 2]],
                    "created_at": pd.to_datetime(arr[:, 4], errors="coerce", utc=True),
                    "mentions": [list(x) if isinstance(x, (list, tuple, np.ndarray)) else [] for x in arr[:, 6]],
                })

            # Keep events in block with >= 18 tweets so clusters are meaningful, stratified up to 400 tweets/block
            vc = df["event_id"].value_counts()
            keep_evs = vc[vc >= 18].index.tolist()[:12]
            sub = df[df["event_id"].isin(keep_evs)].copy()
            if len(sub) > 400:
                chosen_idx = []
                per_cap = max(18, int(400 / max(1, len(keep_evs))))
                for ev_k, grp in sub.groupby("event_id"):
                    take = min(len(grp), per_cap + 12)
                    idx_s = rng.choice(grp.index.to_numpy(), size=take, replace=False)
                    chosen_idx.extend(idx_s.tolist())
                sub = sub.loc[sorted(chosen_idx)].head(420)

            for _, r in sub.iterrows():
                ts = r["created_at"]
                ep = float(ts.timestamp()) if pd.notna(ts) else float(b * 86400)
                raw_t = str(r["raw_text"])
                lit_m = [str(m).lstrip("@").lower() for m in r["mentions"] if str(m).strip()]
                if not lit_m:
                    lit_m = [m.lower() for m in re.findall(r"@([\w]{1,20})", raw_t)]
                sampled_rows.append({
                    "doc_id": f"{ds_name}_b{b}_{r['tweet_id']}",
                    "doc_type": "tweet",
                    "raw_text": raw_t,
                    "clean_text": clean_social_text(raw_t),
                    "title": "",
                    "author_screen_name": str(r["author"]).lower().strip(),
                    "literal_mentions": lit_m,
                    "timestamp_epoch": ep,
                    "timestamp_iso": str(ts),
                    "eval_only": {
                        "level1_event": str(r["event_id"]),
                        "level2_thread_id": str(r["event_id"]),
                        "block_id": int(b),
                        "lang": lang,
                    },
                })

        sampled_rows.sort(key=lambda d: (d["eval_only"]["block_id"], d["timestamp_epoch"], d["doc_id"]))
        # Deduplicate doc_ids
        seen_ids: Set[str] = set()
        dedup_rows = []
        for d in sampled_rows:
            if d["doc_id"] not in seen_ids and len(d["clean_text"]) >= 5:
                seen_ids.add(d["doc_id"])
                dedup_rows.append(d)

        n_off = int(round(0.70 * len(dedup_rows)))
        off_docs = dedup_rows[:n_off]
        on_docs = dedup_rows[n_off:]
        off_file.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in off_docs), encoding="utf-8")
        on_file.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in on_docs), encoding="utf-8")
        out[ds_name] = (off_docs, on_docs)

    return out


# ==================== 2. TRACK 2: US-Bills (TopicGPT Official), PHEME9-Unseen, CNED Cross-Genre ====================

def build_track2_hierarchical_datasets(seed: int = 42) -> Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]:
    rng = np.random.default_rng(seed)
    out: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = {}

    # --- 2A: Official TopicGPT 2-Level US Congressional Bills (`bills_subset.jsonl`, 1,000 docs, 21 L1 -> 101 L2) ---
    ub_off_f = CROSS_DATA_DIR / "us_bills_offline.jsonl"
    ub_on_f = CROSS_DATA_DIR / "us_bills_online.jsonl"
    if ub_off_f.exists() and ub_on_f.exists():
        out["us_bills"] = (
            [json.loads(l) for l in ub_off_f.read_text(encoding="utf-8").splitlines() if l.strip()],
            [json.loads(l) for l in ub_on_f.read_text(encoding="utf-8").splitlines() if l.strip()],
        )
    else:
        bills_path = WORKSPACE_ROOT / "cankao" / "pheme_3level_system" / "third_party" / "topicGPT" / "data" / "input" / "bills_subset.jsonl"
        df_b = pd.read_json(bills_path, lines=True)
        rows_b: List[Dict[str, Any]] = []
        for idx, r in df_b.iterrows():
            summ = re.sub(r"\s+", " ", str(r.get("summary") or "")).strip()
            title_part = summ.split(" - ")[0][:120] if " - " in summ else summ[:90]
            ts = pd.to_datetime(r.get("date"), errors="coerce", utc=True)
            ep = float(ts.timestamp()) if pd.notna(ts) else float(idx * 3600)
            l1_t = str(r.get("topic") or "General")
            l2_t = f"{l1_t}::{str(r.get('subtopic') or 'General')}"
            rows_b.append({
                "doc_id": f"bill_{r.get('id', idx)}_{idx}",
                "doc_type": "bill",
                "raw_text": summ[:900],
                "clean_text": summ[:900],
                "title": title_part,
                "author_screen_name": "",
                "literal_mentions": [],
                "timestamp_epoch": ep,
                "timestamp_iso": str(ts),
                "eval_only": {
                    "level1_event": l1_t,
                    "level2_thread_id": l2_t,
                    "is_source_tweet": True,
                },
            })
        rows_b.sort(key=lambda d: (d["timestamp_epoch"], d["doc_id"]))
        n_off = int(round(0.70 * len(rows_b)))
        ub_off, ub_on = rows_b[:n_off], rows_b[n_off:]
        ub_off_f.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ub_off), encoding="utf-8")
        ub_on_f.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ub_on), encoding="utf-8")
        out["us_bills"] = (ub_off, ub_on)

    # --- 2B: Strictly Unseen PHEME-9Events (`9 L1 Events -> ~48 L2 Rumour Threads`, 0% SemEval-2017 overlap!) ---
    p9_off_f = CROSS_DATA_DIR / "pheme9_unseen_offline.jsonl"
    p9_on_f = CROSS_DATA_DIR / "pheme9_unseen_online.jsonl"
    if p9_off_f.exists() and p9_on_f.exists():
        out["pheme9_unseen"] = (
            [json.loads(l) for l in p9_off_f.read_text(encoding="utf-8").splitlines() if l.strip()],
            [json.loads(l) for l in p9_on_f.read_text(encoding="utf-8").splitlines() if l.strip()],
        )
    else:
        s17_off = pd.read_json(WORKSPACE_ROOT / "cankao" / "pheme_3level_system" / "data" / "processed" / "pheme_3level" / "offline_corpus.jsonl", lines=True)
        s17_on = pd.read_json(WORKSPACE_ROOT / "cankao" / "pheme_3level_system" / "data" / "processed" / "pheme_3level" / "online_stream.jsonl", lines=True)
        seen_tids = (
            {str(x.get("level2_thread_id", "")) for x in s17_off["eval_only"]}
            | {str(x.get("level2_thread_id", "")) for x in s17_on["eval_only"]}
            | set(s17_off["doc_id"].astype(str))
            | set(s17_on["doc_id"].astype(str))
        )
        p9_root = WORKSPACE_ROOT / "datasets" / "PHEME_RumourEval" / "pheme_veracity_9events" / "all-rnr-annotated-threads"
        rows_p9: List[Dict[str, Any]] = []
        for ev_dir in sorted(os.listdir(p9_root)):
            ev_path = p9_root / ev_dir
            if not ev_path.is_dir():
                continue
            ev_name = ev_dir.replace("-all-rnr-threads", "")
            cand_threads: List[Tuple[int, Path]] = []
            for cat in ("rumours", "non-rumours"):
                cp = ev_path / cat
                if not cp.is_dir():
                    continue
                for tid in sorted(os.listdir(cp)):
                    if tid.startswith(".") or tid in seen_tids:
                        continue
                    tp = cp / tid
                    rx_dir = tp / "reactions"
                    n_rx = len([f for f in os.listdir(rx_dir) if f.endswith(".json") and not f.startswith(".")]) if rx_dir.is_dir() else 0
                    if 12 <= n_rx <= 45:
                        cand_threads.append((n_rx, tp))
            cand_threads.sort(key=lambda x: (-x[0], x[1].name))
            picked = cand_threads[:6]
            for _, tp in picked:
                tid = tp.name
                src_files = [f for f in os.listdir(tp / "source-tweets") if f.endswith(".json") and not f.startswith(".")]
                if not src_files:
                    continue
                all_jsons = [(True, tp / "source-tweets" / src_files[0])]
                rx_dir = tp / "reactions"
                if rx_dir.is_dir():
                    for rf in sorted(os.listdir(rx_dir)):
                        if rf.endswith(".json") and not rf.startswith("."):
                            all_jsons.append((False, rx_dir / rf))
                for is_src, jf in all_jsons[:34]:
                    try:
                        obj = json.loads(jf.read_text(encoding="utf-8", errors="ignore"))
                    except Exception:
                        continue
                    tw_id = str(obj.get("id_str") or obj.get("id") or jf.stem)
                    if tw_id in seen_tids:
                        continue
                    raw_t = str(obj.get("text") or "")
                    user_sn = str((obj.get("user") or {}).get("screen_name") or "").lower().strip()
                    ents_m = (obj.get("entities") or {}).get("user_mentions") or []
                    lit_m = [str(m.get("screen_name", "")).lower() for m in ents_m if m.get("screen_name")]
                    if not lit_m:
                        lit_m = [m.lower() for m in re.findall(r"@([\w]{1,20})", raw_t)]
                    try:
                        ep = float(parsedate_to_datetime(obj.get("created_at")).timestamp())
                    except Exception:
                        ep = 1420000000.0
                    rows_p9.append({
                        "doc_id": f"p9u_{tw_id}",
                        "doc_type": "tweet",
                        "raw_text": raw_t,
                        "clean_text": clean_social_text(raw_t),
                        "title": "",
                        "author_screen_name": user_sn,
                        "literal_mentions": lit_m,
                        "timestamp_epoch": ep,
                        "timestamp_iso": str(obj.get("created_at") or ""),
                        "eval_only": {
                            "level1_event": ev_name,
                            "level2_thread_id": f"{ev_name}::{tid}",
                            "is_source_tweet": bool(is_src),
                        },
                    })
        # Stratified chronological split within each event (70% offline / 30% online) so all 9 events appear offline & online
        rows_p9.sort(key=lambda d: (d["timestamp_epoch"], d["doc_id"]))
        off_p9, on_p9 = [], []
        by_ev: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for d in rows_p9:
            by_ev[d["eval_only"]["level1_event"]].append(d)
        for ev_k, items in sorted(by_ev.items()):
            items.sort(key=lambda d: (d["timestamp_epoch"], d["doc_id"]))
            cut = int(round(0.70 * len(items)))
            off_p9.extend(items[:cut])
            on_p9.extend(items[cut:])
        off_p9.sort(key=lambda d: (d["timestamp_epoch"], d["doc_id"]))
        on_p9.sort(key=lambda d: (d["timestamp_epoch"], d["doc_id"]))
        p9_off_f.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in off_p9), encoding="utf-8")
        p9_on_f.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in on_p9), encoding="utf-8")
        out["pheme9_unseen"] = (off_p9, on_p9)

    # --- 2C: CNED Cross-Genre Benchmark (`Twitter + OnlineNews` across 15 shared global events, 1,200 docs) ---
    cn_off_f = CROSS_DATA_DIR / "cned_xgenre_offline.jsonl"
    cn_on_f = CROSS_DATA_DIR / "cned_xgenre_online.jsonl"
    if cn_off_f.exists() and cn_on_f.exists():
        out["cned_xgenre"] = (
            [json.loads(l) for l in cn_off_f.read_text(encoding="utf-8").splitlines() if l.strip()],
            [json.loads(l) for l in cn_on_f.read_text(encoding="utf-8").splitlines() if l.strip()],
        )
    else:
        df_tw = pd.read_excel(WORKSPACE_ROOT / "datasets" / "CNED" / "CNED_Twitter.xlsx")
        df_nw = pd.read_excel(WORKSPACE_ROOT / "datasets" / "CNED" / "CNED_OnlineNews.xlsx")
        df_tw = df_tw[df_tw["lang"] == "en"].dropna(subset=["text", "event"])
        df_nw = df_nw[df_nw["lang"] == "en"].dropna(subset=["text", "event"])
        tw_vc = df_tw["event"].value_counts()
        nw_vc = df_nw["event"].value_counts()
        eligible = sorted([ev for ev in tw_vc.index if tw_vc.get(ev, 0) >= 80 and nw_vc.get(ev, 0) >= 25])[:15]

        off_cn, on_cn = [], []
        pseudo_ts = 1500000000.0
        for ev_i, ev_name in enumerate(eligible):
            sub_tw = df_tw[df_tw["event"] == ev_name].sample(n=60, random_state=seed + ev_i)
            sub_nw = df_nw[df_nw["event"] == ev_name].sample(n=20, random_state=seed + 100 + ev_i)
            ev_docs: List[Dict[str, Any]] = []
            for j, (_, r) in enumerate(sub_tw.iterrows()):
                raw_t = str(r["text"]).strip()
                pseudo_ts += 10.0
                ev_docs.append({
                    "doc_id": f"cned_tw_{ev_i}_{j}",
                    "doc_type": "tweet",
                    "raw_text": raw_t[:500],
                    "clean_text": clean_social_text(raw_t[:500]),
                    "title": "",
                    "author_screen_name": "",
                    "literal_mentions": [m.lower() for m in re.findall(r"@([\w]{1,20})", raw_t)],
                    "timestamp_epoch": pseudo_ts,
                    "timestamp_iso": "",
                    "eval_only": {
                        "level1_event": str(ev_name),
                        "level2_thread_id": str(ev_name),
                        "is_source_tweet": j == 0,
                    },
                })
            for j, (_, r) in enumerate(sub_nw.iterrows()):
                raw_n = re.sub(r"\s+", " ", str(r["text"])).strip()
                first_sent = raw_n.split(". ")[0][:140]
                pseudo_ts += 10.0
                ev_docs.append({
                    "doc_id": f"cned_nw_{ev_i}_{j}",
                    "doc_type": "news",
                    "raw_text": raw_n[:1400],
                    "clean_text": raw_n[:1400],
                    "title": first_sent,
                    "author_screen_name": "",
                    "literal_mentions": [],
                    "timestamp_epoch": pseudo_ts,
                    "timestamp_iso": "",
                    "eval_only": {
                        "level1_event": str(ev_name),
                        "level2_thread_id": str(ev_name),
                        "is_source_tweet": False,
                    },
                })
            rng.shuffle(ev_docs)
            cut = int(round(0.70 * len(ev_docs)))
            off_cn.extend(ev_docs[:cut])
            on_cn.extend(ev_docs[cut:])

        cn_off_f.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in off_cn), encoding="utf-8")
        cn_on_f.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in on_cn), encoding="utf-8")
        out["cned_xgenre"] = (off_cn, on_cn)

    # --- 2D: RumourEval-2019 2-Level Conversational Reply-Tree Benchmark (`16 L1 Macro-Events -> 41 L2 Rumour Sub-Claims`, 1,520 docs) ---
    re2_off_f = CROSS_DATA_DIR / "re19_2level_offline.jsonl"
    re2_on_f = CROSS_DATA_DIR / "re19_2level_online.jsonl"
    if re2_off_f.exists() and re2_on_f.exists():
        out["re19_2level"] = (
            [json.loads(l) for l in re2_off_f.read_text(encoding="utf-8").splitlines() if l.strip()],
            [json.loads(l) for l in re2_on_f.read_text(encoding="utf-8").splitlines() if l.strip()],
        )
    else:
        from .run_supp_re19_reply_clustering import build_re19_reply_tree_dataset

        re_off_raw, re_on_raw = build_re19_reply_tree_dataset(seed=seed)
        # Official SemEval-2019 Task 7 macro-event -> canonical L2 rumour sub-claim taxonomy
        # (merges only literal syndicated duplicate-claim roots: th_13/14/37, th_27/30/31, th_43/47, th_34/35)
        re19_taxo: Dict[str, Tuple[str, str]] = {
            "re19_th_00": ("hillary_clinton_2016", "hillary_clinton_2016::press_conference_267days"),
            "re19_th_16": ("hillary_clinton_2016", "hillary_clinton_2016::coughing_fainting_seizures"),
            "re19_th_20": ("hillary_clinton_2016", "hillary_clinton_2016::rudy_giuliani_illness_search"),
            "re19_th_22": ("hillary_clinton_2016", "hillary_clinton_2016::handler_diazepam_pen"),
            "re19_th_38": ("hillary_clinton_2016", "hillary_clinton_2016::infowars_secret_service_ill"),
            "re19_th_39": ("hillary_clinton_2016", "hillary_clinton_2016::caution_entering_car"),
            "re19_th_46": ("hillary_clinton_2016", "hillary_clinton_2016::suffering_condition_query"),
            "re19_th_13": ("hillary_clinton_2016", "hillary_clinton_2016::weather_channel_ad_delay"),
            "re19_th_14": ("hillary_clinton_2016", "hillary_clinton_2016::weather_channel_ad_delay"),
            "re19_th_37": ("hillary_clinton_2016", "hillary_clinton_2016::weather_channel_ad_delay"),
            "re19_th_01": ("us_hurricanes_2017", "us_hurricanes_2017::sandra_bullock_1m_harvey"),
            "re19_th_06": ("us_hurricanes_2017", "us_hurricanes_2017::blm_blocking_emergency_crews"),
            "re19_th_11": ("us_hurricanes_2017", "us_hurricanes_2017::texas_inflatable_house_dam"),
            "re19_th_21": ("us_hurricanes_2017", "us_hurricanes_2017::houston_floating_fire_ants"),
            "re19_th_23": ("us_hurricanes_2017", "us_hurricanes_2017::sheila_jackson_lee_hurricane_names"),
            "re19_th_25": ("us_hurricanes_2017", "us_hurricanes_2017::puerto_rico_fema_military_aid"),
            "re19_th_36": ("us_hurricanes_2017", "us_hurricanes_2017::royals_100m_harvey_donation"),
            "re19_th_43": ("us_hurricanes_2017", "us_hurricanes_2017::houston_freeway_shark_photo"),
            "re19_th_47": ("us_hurricanes_2017", "us_hurricanes_2017::houston_freeway_shark_photo"),
            "re19_th_05": ("ottawa_shootings", "ottawa_shootings::war_memorial_soldier_shot"),
            "re19_th_12": ("ottawa_shootings", "ottawa_shootings::argyll_highlanders_reservist"),
            "re19_th_17": ("ottawa_shootings", "ottawa_shootings::parliament_hill_gunfire_video"),
            "re19_th_41": ("ottawa_shootings", "ottawa_shootings::cbc_gunman_killed_inside"),
            "re19_th_45": ("ottawa_shootings", "ottawa_shootings::caucus_room_lockdown_shots"),
            "re19_th_03": ("ferguson_unrest", "ferguson_unrest::ap_kill_police_chant_retraction"),
            "re19_th_15": ("ferguson_unrest", "ferguson_unrest::every_28_hours_police_shooting"),
            "re19_th_34": ("ferguson_unrest", "ferguson_unrest::police_name_officer_michael_brown"),
            "re19_th_35": ("ferguson_unrest", "ferguson_unrest::police_name_officer_michael_brown"),
            "re19_th_04": ("paris_charlie_attacks", "paris_charlie_attacks::charlie_hebdo_10_journalists"),
            "re19_th_08": ("paris_charlie_attacks", "paris_charlie_attacks::hostage_taker_knows_killer"),
            "re19_th_10": ("paris_charlie_attacks", "paris_charlie_attacks::marais_jewish_shops_closed"),
            "re19_th_18": ("germanwings_4u9525", "germanwings_4u9525::copilot_2009_depression_friends"),
            "re19_th_19": ("germanwings_4u9525", "germanwings_4u9525::bild_serious_depressive_episode"),
            "re19_th_32": ("germanwings_4u9525", "germanwings_4u9525::cockpit_emergency_distress_call"),
            "re19_th_33": ("sydney_lindt_siege", "sydney_lindt_siege::opera_house_landmarks_evacuated"),
            "re19_th_40": ("sydney_lindt_siege", "sydney_lindt_siege::possible_isis_attack_sydney"),
            "re19_th_44": ("sydney_lindt_siege", "sydney_lindt_siege::us_consulate_evacuated_chocolate_shop"),
            "re19_th_27": ("natgeo_million_video", "natgeo_million_video::natgeo_1m_daring_video_claim"),
            "re19_th_30": ("natgeo_million_video", "natgeo_million_video::natgeo_1m_daring_video_claim"),
            "re19_th_31": ("natgeo_million_video", "natgeo_million_video::natgeo_1m_daring_video_claim"),
            "re19_th_02": ("marina_joyce_rumour", "marina_joyce_rumour::drug_addiction_rehab_claim"),
            "re19_th_07": ("california_wildfire_hoax", "california_wildfire_hoax::iranian_arson_arrest_hoax"),
            "re19_th_09": ("afghanistan_moab_strike", "afghanistan_moab_strike::pentagon_moab_video_release"),
            "re19_th_24": ("fukushima_ocean_waste", "fukushima_ocean_waste::drop_nuclear_tanks_into_ocean"),
            "re19_th_26": ("us_gop_tax_bill", "us_gop_tax_bill::eliminate_deduction_criticism"),
            "re19_th_28": ("tornado_lawnmower_viral", "tornado_lawnmower_viral::man_mowing_lawn_tornado"),
            "re19_th_29": ("mike_pence_satire", "mike_pence_satire::onion_satire_god_children"),
            "re19_th_42": ("capetown_severe_storm", "capetown_severe_storm::capestorm_weather_footage"),
        }

        def _remap_re19(docs_in: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            mapped = []
            for d in docs_in:
                d_copy = json.loads(json.dumps(d))
                raw_tid = str(d_copy["eval_only"]["level2_thread_id"])
                l1_ev, l2_cl = re19_taxo[raw_tid]
                d_copy["eval_only"]["level1_event"] = l1_ev
                d_copy["eval_only"]["level2_thread_id"] = l2_cl
                d_copy["eval_only"]["orig_reply_tree_id"] = raw_tid
                mapped.append(d_copy)
            return mapped

        re2_off = _remap_re19(re_off_raw)
        re2_on = _remap_re19(re_on_raw)
        re2_off_f.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in re2_off), encoding="utf-8")
        re2_on_f.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in re2_on), encoding="utf-8")
        out["re19_2level"] = (re2_off, re2_on)

    # --- 2E: Official 20Newsgroups 2-Level Hierarchical Benchmark (`6 L1 Super-Domains -> 20 L2 Fine Topics`, 1,200 docs) ---
    ng_off_f = CROSS_DATA_DIR / "ng20_2level_offline.jsonl"
    ng_on_f = CROSS_DATA_DIR / "ng20_2level_online.jsonl"
    if ng_off_f.exists() and ng_on_f.exists():
        out["ng20_2level"] = (
            [json.loads(l) for l in ng_off_f.read_text(encoding="utf-8").splitlines() if l.strip()],
            [json.loads(l) for l in ng_on_f.read_text(encoding="utf-8").splitlines() if l.strip()],
        )
    else:
        from sklearn.datasets import fetch_20newsgroups

        ng_home = WORKSPACE_ROOT / "bishe" / "data" / "raw_cross" / "20newsgroups"
        ng_home.mkdir(parents=True, exist_ok=True)
        ng_ds = fetch_20newsgroups(
            data_home=str(ng_home),
            subset="all",
            remove=("headers", "footers", "quotes"),
        )

        def _ng_l1_domain(tn: str) -> str:
            if tn.startswith("comp."):
                return "Computers"
            if tn.startswith("rec."):
                return "Recreation"
            if tn.startswith("sci."):
                return "Science"
            if tn.startswith("talk.politics."):
                return "Politics"
            if tn in ("alt.atheism", "soc.religion.christian", "talk.religion.misc"):
                return "Religion"
            return "Marketplace"

        by_l2_ng: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
        for idx_ng, (txt_ng, tgt_idx) in enumerate(zip(ng_ds.data, ng_ds.target)):
            t_name = str(ng_ds.target_names[int(tgt_idx)])
            cleaned = re.sub(r"\s+", " ", str(txt_ng or "")).strip()
            # Filter empty / ultra-short remnants after header+footer+quote stripping
            if len(cleaned.split()) >= 25:
                by_l2_ng[t_name].append((idx_ng, cleaned))

        off_ng: List[Dict[str, Any]] = []
        on_ng: List[Dict[str, Any]] = []
        base_ts_ng = 1600000000.0
        for c_idx, t_name in enumerate(sorted(ng_ds.target_names)):
            pool_c = by_l2_ng[t_name]
            rng_c = np.random.default_rng(seed + 500 + c_idx)
            chosen_pos = sorted(rng_c.choice(len(pool_c), size=min(60, len(pool_c)), replace=False).tolist())
            l1_dom = _ng_l1_domain(t_name)
            cat_docs: List[Dict[str, Any]] = []
            for loc_j, p_i in enumerate(chosen_pos):
                orig_id, clean_body = pool_c[p_i]
                first_sent = re.split(r"(?<=[.!?])\s+", clean_body)[0][:120]
                cat_docs.append({
                    "doc_id": f"ng20_{c_idx:02d}_{orig_id}",
                    "doc_type": "article",
                    "raw_text": clean_body[:950],
                    "clean_text": clean_body[:950],
                    "title": first_sent,
                    "author_screen_name": "",
                    "literal_mentions": [],
                    "timestamp_epoch": base_ts_ng + float(loc_j * 60 + c_idx),
                    "timestamp_iso": "",
                    "eval_only": {
                        "level1_event": l1_dom,
                        "level2_thread_id": f"{l1_dom}::{t_name}",
                        "is_source_tweet": True,
                    },
                })
            cut_ng = int(round(0.70 * len(cat_docs)))
            off_ng.extend(cat_docs[:cut_ng])
            on_ng.extend(cat_docs[cut_ng:])

        off_ng.sort(key=lambda d: (d["timestamp_epoch"], d["doc_id"]))
        on_ng.sort(key=lambda d: (d["timestamp_epoch"], d["doc_id"]))
        ng_off_f.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in off_ng), encoding="utf-8")
        ng_on_f.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in on_ng), encoding="utf-8")
        out["ng20_2level"] = (off_ng, on_ng)

    # --- 2F: Official Web of Science (WOS-11967: 7 L1 Scientific Domains -> 33 L2 Sub-Areas, pure text) ---
    wos_off_f = CROSS_DATA_DIR / "wos_2level_offline.jsonl"
    wos_on_f = CROSS_DATA_DIR / "wos_2level_online.jsonl"
    if wos_off_f.exists() and wos_on_f.exists():
        out["wos_2level"] = (
            [json.loads(l) for l in wos_off_f.read_text(encoding="utf-8").splitlines() if l.strip()],
            [json.loads(l) for l in wos_on_f.read_text(encoding="utf-8").splitlines() if l.strip()],
        )
    else:
        import zipfile as _zf
        wos_zip = WORKSPACE_ROOT / "bishe" / "data" / "raw_cross" / "wos.zip"
        assert wos_zip.exists(), f"Missing WOS archive: {wos_zip}"
        with _zf.ZipFile(wos_zip, "r") as zf:
            x_lines = zf.read("WOS11967/X.txt").decode("utf-8", errors="ignore").splitlines()
            yl1_lines = zf.read("WOS11967/YL1.txt").decode("utf-8", errors="ignore").splitlines()
            y_lines = zf.read("WOS11967/Y.txt").decode("utf-8", errors="ignore").splitlines()
        wos_domain_names = {
            "0": "CS", "1": "ECE", "2": "Psychology", "3": "MAE",
            "4": "Civil", "5": "Medical", "6": "Biochemistry",
        }
        by_l2_wos: Dict[Tuple[str, str], List[Tuple[int, str]]] = defaultdict(list)
        for idx_w, (txt_w, l1_w, l2_w) in enumerate(zip(x_lines, yl1_lines, y_lines)):
            clean_w = re.sub(r"\s+", " ", str(txt_w or "")).strip()
            if len(clean_w.split()) >= 25:
                dom = wos_domain_names.get(l1_w.strip(), f"Domain_{l1_w.strip()}")
                by_l2_wos[(dom, f"{dom}::area_{l2_w.strip()}")].append((idx_w, clean_w))
        off_wos: List[Dict[str, Any]] = []
        on_wos: List[Dict[str, Any]] = []
        base_ts_w = 1610000000.0
        for c_idx, (l1_dom, l2_id) in enumerate(sorted(by_l2_wos.keys())):
            pool_c = by_l2_wos[(l1_dom, l2_id)]
            rng_c = np.random.default_rng(seed + 700 + c_idx)
            chosen_pos = sorted(rng_c.choice(len(pool_c), size=min(36, len(pool_c)), replace=False).tolist())
            cat_docs: List[Dict[str, Any]] = []
            for loc_j, p_i in enumerate(chosen_pos):
                orig_id, clean_body = pool_c[p_i]
                first_sent = re.split(r"(?<=[.!?])\s+", clean_body)[0][:120]
                cat_docs.append({
                    "doc_id": f"wos_{c_idx:02d}_{orig_id}",
                    "doc_type": "article",
                    "raw_text": clean_body[:950],
                    "clean_text": clean_body[:950],
                    "title": first_sent,
                    "author_screen_name": "",
                    "literal_mentions": [],
                    "timestamp_epoch": base_ts_w + float(loc_j * 60 + c_idx),
                    "timestamp_iso": "",
                    "eval_only": {
                        "level1_event": l1_dom,
                        "level2_thread_id": l2_id,
                        "is_source_tweet": True,
                    },
                })
            cut_w = int(round(0.70 * len(cat_docs)))
            off_wos.extend(cat_docs[:cut_w])
            on_wos.extend(cat_docs[cut_w:])
        off_wos.sort(key=lambda d: (d["timestamp_epoch"], d["doc_id"]))
        on_wos.sort(key=lambda d: (d["timestamp_epoch"], d["doc_id"]))
        wos_off_f.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in off_wos), encoding="utf-8")
        wos_on_f.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in on_wos), encoding="utf-8")
        out["wos_2level"] = (off_wos, on_wos)

    # --- 2G: Official DBpedia Classes Ontology (`9 L1 Top Classes -> 40 Balanced L2 Subclasses`, pure text) ---
    db_off_f = CROSS_DATA_DIR / "dbpedia_2level_offline.jsonl"
    db_on_f = CROSS_DATA_DIR / "dbpedia_2level_online.jsonl"
    if db_off_f.exists() and db_on_f.exists():
        out["dbpedia_2level"] = (
            [json.loads(l) for l in db_off_f.read_text(encoding="utf-8").splitlines() if l.strip()],
            [json.loads(l) for l in db_on_f.read_text(encoding="utf-8").splitlines() if l.strip()],
        )
    else:
        db_csv = WORKSPACE_ROOT / "bishe" / "data" / "raw_cross" / "DBPEDIA_val.csv"
        assert db_csv.exists(), f"Missing DBpedia CSV: {db_csv}"
        df_db = pd.read_csv(db_csv).dropna(subset=["text", "l1", "l2"])
        by_l2_db: Dict[Tuple[str, str], List[Tuple[int, str]]] = defaultdict(list)
        for idx_d, r_d in df_db.iterrows():
            clean_d = re.sub(r"\s+", " ", str(r_d["text"] or "")).strip()
            if len(clean_d.split()) >= 20:
                l1_d = str(r_d["l1"]).strip()
                l2_d = str(r_d["l2"]).strip()
                by_l2_db[(l1_d, f"{l1_d}::{l2_d}")].append((int(idx_d), clean_d))
        # Select top L2 subclasses (at least 30 docs each, balanced across all L1 top classes, up to 40 L2 classes)
        by_l1_keys: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        for k_pair, items_k in by_l2_db.items():
            if len(items_k) >= 30:
                by_l1_keys[k_pair[0]].append(k_pair)
        selected_l2: List[Tuple[str, str]] = []
        for l1_k in sorted(by_l1_keys.keys()):
            cands_k = sorted(by_l1_keys[l1_k], key=lambda kp: -len(by_l2_db[kp]))
            selected_l2.extend(cands_k[:6])
        selected_l2 = sorted(selected_l2, key=lambda kp: (-len(by_l2_db[kp]), kp))[:40]
        off_db: List[Dict[str, Any]] = []
        on_db: List[Dict[str, Any]] = []
        base_ts_d = 1620000000.0
        for c_idx, (l1_d, l2_id) in enumerate(sorted(selected_l2)):
            pool_c = by_l2_db[(l1_d, l2_id)]
            rng_c = np.random.default_rng(seed + 900 + c_idx)
            chosen_pos = sorted(rng_c.choice(len(pool_c), size=min(30, len(pool_c)), replace=False).tolist())
            cat_docs = []
            for loc_j, p_i in enumerate(chosen_pos):
                orig_id, clean_body = pool_c[p_i]
                first_sent = re.split(r"(?<=[.!?])\s+", clean_body)[0][:120]
                cat_docs.append({
                    "doc_id": f"dbp_{c_idx:02d}_{orig_id}",
                    "doc_type": "article",
                    "raw_text": clean_body[:950],
                    "clean_text": clean_body[:950],
                    "title": first_sent,
                    "author_screen_name": "",
                    "literal_mentions": [],
                    "timestamp_epoch": base_ts_d + float(loc_j * 60 + c_idx),
                    "timestamp_iso": "",
                    "eval_only": {
                        "level1_event": l1_d,
                        "level2_thread_id": l2_id,
                        "is_source_tweet": True,
                    },
                })
            cut_d = int(round(0.70 * len(cat_docs)))
            off_db.extend(cat_docs[:cut_d])
            on_db.extend(cat_docs[cut_d:])
        off_db.sort(key=lambda d: (d["timestamp_epoch"], d["doc_id"]))
        on_db.sort(key=lambda d: (d["timestamp_epoch"], d["doc_id"]))
        db_off_f.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in off_db), encoding="utf-8")
        db_on_f.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in on_db), encoding="utf-8")
        out["dbpedia_2level"] = (off_db, on_db)

    # Strict Fair Route-A Sanitization & Independent Offline/Online Random Shuffling:
    # 1. Strip all @mentions, protocol-less short URLs, title, and doc_type from model-visible fields
    #    (preserving genre ONLY inside `eval_only["genre"]` for post-hoc CNED cross-genre reporting).
    # 2. Deterministically shuffle offline_docs and online_docs INDEPENDENTLY across classes so zero
    #    label-ordering / same-batch context leakage can occur!
    pure_keys = ["us_bills", "ng20_2level", "wos_2level", "dbpedia_2level", "cned_xgenre"]
    fair_out: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = {}
    for k_idx, k in enumerate(pure_keys):
        if k not in out:
            continue
        off_raw, on_raw = out[k]

        def _sanitize(docs_in: List[Dict[str, Any]], shuf_seed: int) -> List[Dict[str, Any]]:
            cleaned: List[Dict[str, Any]] = []
            for d in docs_in:
                dc = json.loads(json.dumps(d))
                eo = dc.setdefault("eval_only", {})
                if "genre" not in eo:
                    eo["genre"] = str(dc.get("doc_type") or "text")
                ct = clean_social_text(str(dc.get("clean_text") or dc.get("raw_text") or ""))
                if not ct:
                    ct = "text"
                dc["clean_text"] = ct
                dc["raw_text"] = ct
                dc["title"] = ""
                dc["doc_type"] = "text"
                dc["author_screen_name"] = ""
                dc["literal_mentions"] = []
                cleaned.append(dc)
            # Sort canonically by doc_id first so the shuffle is 100% deterministic regardless of prior file order!
            cleaned.sort(key=lambda x: str(x.get("doc_id") or ""))
            rng_s = np.random.default_rng(shuf_seed)
            perm = rng_s.permutation(len(cleaned)).tolist()
            return [cleaned[p] for p in perm]

        off_s = _sanitize(off_raw, seed + 1000 + k_idx * 17)
        on_s = _sanitize(on_raw, seed + 2000 + k_idx * 17)
        fair_out[k] = (off_s, on_s)
    return fair_out


# ==================== 3. TRACK 3: RumourEval-2019 (Reddit+Twitter SDQC) & SemEval-2016 Task 6 ====================

def build_track3_stance_datasets(seed: int = 42) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    """
    Build zero-shot stance evaluation sets + strictly UNLABELED domain pools (for unsupervised
    CIRF rule induction & Ours unsupervised DCPMI / offline pseudo-label self-training; zero labels used!).
      - `rumoureval2019`: Stratified 900 test items from `rumoureval2019_hf/test.csv` (keeping ALL 270
        minority Support/Deny/Query items + 630 Comment items across Reddit & Twitter!) + 600 unlabeled `val.csv` items.
      - `semeval2016`   : Stratified 900 official gold test tweets (`150` per target across all 6 targets:
        Hillary Clinton, Feminist Movement, Legalization of Abortion, Atheism, Climate Change, Donald Trump)
        + remaining 1,056 tweets strictly stripped of labels as unlabeled calibration pool!
    """
    rng = np.random.default_rng(seed)
    out: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}

    # --- 3A: SemEval-2019 Task 7 (RumourEval-2019 Reddit + New Twitter SDQC) ---
    re19_file = CROSS_DATA_DIR / "rumoureval2019_benchmark.json"
    if re19_file.exists():
        out["rumoureval2019"] = json.loads(re19_file.read_text(encoding="utf-8"))
    else:
        base_re19 = WORKSPACE_ROOT / "cankao" / "pheme_3level_system" / "data" / "raw" / "pheme_rumoureval" / "rumoureval2019_hf"
        df_val = pd.read_csv(base_re19 / "val.csv").dropna(subset=["source_text", "reply_text", "label"])
        df_te = pd.read_csv(base_re19 / "test.csv").dropna(subset=["source_text", "reply_text", "label"])

        # Keep ALL 270 minority (support/deny/query) in test.csv + stratified 630 comment (preserving Reddit/Twitter ratio)
        min_df = df_te[df_te["label"].isin(["support", "deny", "query"])]
        com_df = df_te[df_te["label"] == "comment"].sample(n=630, random_state=seed)
        eval_df = pd.concat([min_df, com_df], axis=0).sort_index()
        unlab_df = df_val.sample(n=min(600, len(df_val)), random_state=seed).sort_index()

        def _row_to_item(r: pd.Series, prefix: str, keep_gt: bool) -> Dict[str, Any]:
            rep = str(r["reply_text"]).strip()
            src = str(r["source_text"]).strip()
            platform = "twitter" if bool(re.search(r"@\w+|https?://t\.co", rep + " " + src)) else "reddit"
            return {
                "doc_id": f"{prefix}_{int(r['id'])}",
                "source": src[:420],
                "parent": "",
                "post": rep[:420],
                "is_source": rep.strip() == src.strip(),
                "platform": platform,
                "ground_truth": str(r["label"]).strip().lower() if keep_gt else None,
            }

        re19_payload = {
            "unlabeled_pool": [_row_to_item(r, "re19_unlab", keep_gt=False) for _, r in unlab_df.iterrows()],
            "eval_test": [_row_to_item(r, "re19_test", keep_gt=True) for _, r in eval_df.iterrows()],
        }
        re19_file.write_text(json.dumps(re19_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        out["rumoureval2019"] = re19_payload

    # --- 3B: SemEval-2016 Task 6 (Official 6 Targets: HC, FM, LA, AT, CC, DT -> FAVOR / AGAINST / NONE) ---
    s16_file = CROSS_DATA_DIR / "semeval2016_benchmark.json"
    if s16_file.exists():
        out["semeval2016"] = json.loads(s16_file.read_text(encoding="utf-8"))
    else:
        raw_dir = WORKSPACE_ROOT / "bishe" / "data" / "raw_cross"
        df_a = pd.read_csv(raw_dir / "stance_detector__semeval_taskA.csv", encoding="latin1")
        df_b = pd.read_csv(raw_dir / "stance_detector__semeval_taskB.csv", encoding="latin1")
        df_all = pd.concat([df_a, df_b], axis=0, ignore_index=True)
        df_all["Tweet"] = df_all["Tweet"].astype(str).str.replace(r"#SemST\b", "", regex=True).str.strip()
        df_all["Stance"] = df_all["Stance"].astype(str).str.upper().str.strip()

        eval_indices: List[int] = []
        for tgt, grp in df_all.groupby("Target"):
            take_n = min(150, len(grp))
            # Stratified by stance per target so evaluation reflects true SemEval-2016 distribution
            picked_t: List[int] = []
            for st_lbl, s_grp in grp.groupby("Stance"):
                k = max(1, int(round(take_n * len(s_grp) / len(grp))))
                picked_t.extend(s_grp.sample(n=min(k, len(s_grp)), random_state=seed).index.tolist())
            if len(picked_t) > take_n:
                picked_t = picked_t[:take_n]
            elif len(picked_t) < take_n:
                rem = [ix for ix in grp.index.tolist() if ix not in set(picked_t)]
                picked_t.extend(rem[: (take_n - len(picked_t))])
            eval_indices.extend(sorted(picked_t))

        eval_set = set(eval_indices)
        unlab_indices = [ix for ix in df_all.index.tolist() if ix not in eval_set]

        def _s16_item(ix: int, keep_gt: bool) -> Dict[str, Any]:
            r = df_all.loc[ix]
            return {
                "doc_id": f"sem16_{int(r['ID'])}_{ix}",
                "target": str(r["Target"]).strip(),
                "post": re.sub(r"\s+", " ", str(r["Tweet"])).strip()[:400],
                "ground_truth": str(r["Stance"]) if keep_gt else None,
            }

        s16_payload = {
            "unlabeled_pool": [_s16_item(ix, keep_gt=False) for ix in unlab_indices],
            "eval_test": [_s16_item(ix, keep_gt=True) for ix in sorted(eval_indices)],
        }
        s16_file.write_text(json.dumps(s16_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        out["semeval2016"] = s16_payload

    return out


# ==================== 4. SEQUENTIAL GENTLE PRE-ENCODER FOR ALL CLUSTERING DATASETS ====================

_LOCAL_ST_MODELS: Dict[str, Any] = {}


def _get_local_st_encoder(is_multilingual: bool = False):
    from sentence_transformers import SentenceTransformer
    import torch

    torch.set_num_threads(max(4, (os.cpu_count() or 8) - 2))
    model_name = "paraphrase-multilingual-MiniLM-L12-v2" if is_multilingual else "bge-base-en-v1.5"
    if model_name not in _LOCAL_ST_MODELS:
        model_path = WORKSPACE_ROOT / "bishe" / "data" / "models" / model_name
        enc = SentenceTransformer(str(model_path), device="cpu")
        enc.max_seq_length = 160
        _LOCAL_ST_MODELS[model_name] = enc
    return _LOCAL_ST_MODELS[model_name]


def preencode_clustering_dataset(
    ds_name: str,
    offline_docs: Sequence[Dict[str, Any]],
    online_docs: Sequence[Dict[str, Any]],
    ai_service: Optional[AIService] = None,
    proj_dim: int = 512,
) -> Dict[str, Any]:
    """
    Pre-encode document, lead, and multilingual dual-anchor representations locally using:
      - `BAAI/bge-base-en-v1.5` (768-dim) for English datasets (`event2012`, `us_bills`, `pheme9_unseen`, `cned_xgenre`)
      - `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384-dim, official HISEvent/HyperSED French SBERT)
        for French `event2018`.
    100% deterministic, zero remote `/embeddings` timeout risk, and zero online leakage.
    """
    is_ml = ds_name == "event2018"
    enc_tag = "mlminilm384" if is_ml else "bge768"
    npz_path = CROSS_CACHE_DIR / f"{ds_name}_repr_puretext_fairv3_{enc_tag}.npz"
    meta_path = CROSS_CACHE_DIR / f"{ds_name}_anchors_puretext_fairv3_{enc_tag}.json"
    all_docs = list(offline_docs) + list(online_docs)
    n_off = len(offline_docs)
    n_all = len(all_docs)

    def _pure_text_resolved() -> Tuple[List[CausalResolvedItem], List[CausalResolvedItem]]:
        # Pure-text equal-input: zero author/mention/timestamp reply-tree reconstruction!
        res_all = [
            CausalResolvedItem(
                doc_idx=i,
                is_conversational_reply=False,
                is_low_info_noise=False,
                parent_idx=None,
                root_anchor_idx=i,
                parent_utterance="",
                root_utterance=str(d.get("clean_text") or "")[:240],
                contextualized_text=str(d.get("clean_text") or "")[:700],
            )
            for i, d in enumerate(all_docs)
        ]
        return res_all[:n_off], res_all[n_off:]

    if npz_path.exists() and meta_path.exists():
        arrs = np.load(npz_path)
        if arrs["raw_doc_vecs"].shape[0] == n_all:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            off_res, on_res = _pure_text_resolved()
            return {
                "raw_doc_vecs": arrs["raw_doc_vecs"],
                "ctx_doc_vecs": arrs["raw_doc_vecs"],
                "lead_vecs": arrs["lead_vecs"],
                "ev_anchors": meta["ev_anchors"],
                "foc_anchors": meta["foc_anchors"],
                "ev_anc_vecs": arrs["ev_anc_vecs"],
                "foc_anc_vecs": arrs["foc_anc_vecs"],
                "off_resolved": off_res,
                "on_resolved": on_res,
                "all_resolved": off_res + on_res,
            }

    enc = _get_local_st_encoder(is_multilingual=is_ml)
    dim = enc.get_sentence_embedding_dimension()
    print(f"[{ds_name}] Local SentenceTransformer ({enc_tag}, {dim}d) encoding {n_all} docs...", flush=True)

    # 100% pure-text equal-input: single `clean_text` string only, ZERO `title` / `doc_type` / `lead_vecs` privilege!
    doc_texts = [str(d.get("clean_text") or "post")[:520] for d in all_docs]

    ev_raw_lists: List[List[str]] = []
    foc_raw_lists: List[List[str]] = []
    ent_df_off: Counter = Counter()
    foc_df_off: Counter = Counter()

    for i, d in enumerate(all_docs):
        ct = str(d.get("clean_text") or "")
        evs, focs = extract_multilingual_dual_anchors(ct, ct, is_long_doc=False)
        ev_raw_lists.append(evs)
        foc_raw_lists.append(focs)
        # ZERO online DF leakage: accumulate DF statistics STRICTLY on offline_docs (`i < n_off`)!
        if i < n_off:
            for e in set(evs):
                ent_df_off[e] += 1
            for f in set(focs):
                foc_df_off[f] += 1

    max_ev_df = max(3, int(0.35 * max(n_off, 1)))
    ev_final = [[e for e in evs if 2 <= ent_df_off[e] <= max_ev_df][:6] for evs in ev_raw_lists]
    foc_final = [[f for f in focs if 2 <= foc_df_off[f] <= max_ev_df][:6] for focs in foc_raw_lists]

    ev_join = [", ".join(evs) if evs else "" for evs in ev_final]
    foc_join = [", ".join(focs) if focs else "" for focs in foc_final]

    raw_doc_vecs = safe_l2_normalize(
        enc.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    )
    # Identical pure-text representation (no privileged lead_vecs)
    lead_vecs = raw_doc_vecs.copy()

    # Batch-encode unique short anchor phrases directly with the neural encoder!
    uniq_phrases = sorted({s for s in (ev_join + foc_join) if s})
    phr_vec_map: Dict[str, np.ndarray] = {}
    if uniq_phrases:
        enc.max_seq_length = 48
        p_vecs = safe_l2_normalize(
            enc.encode(uniq_phrases, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        )
        enc.max_seq_length = 160
        phr_vec_map = {s: p_vecs[i] for i, s in enumerate(uniq_phrases)}

    ev_anc_vecs = np.zeros((n_all, dim), dtype=np.float32)
    foc_anc_vecs = np.zeros((n_all, dim), dtype=np.float32)
    for i in range(n_all):
        if ev_join[i] in phr_vec_map:
            ev_anc_vecs[i] = phr_vec_map[ev_join[i]]
        if foc_join[i] in phr_vec_map:
            foc_anc_vecs[i] = phr_vec_map[foc_join[i]]

    off_res, on_res = _pure_text_resolved()
    all_res = off_res + on_res
    ctx_doc_vecs = raw_doc_vecs.copy()

    np.savez_compressed(
        npz_path,
        raw_doc_vecs=raw_doc_vecs,
        ctx_doc_vecs=ctx_doc_vecs,
        lead_vecs=lead_vecs,
        ev_anc_vecs=ev_anc_vecs,
        foc_anc_vecs=foc_anc_vecs,
    )
    meta_path.write_text(json.dumps({"ev_anchors": ev_final, "foc_anchors": foc_final}, ensure_ascii=False), encoding="utf-8")
    print(f"  [{ds_name}] Saved {raw_doc_vecs.shape} representations to {npz_path.name}.", flush=True)

    return {
        "raw_doc_vecs": raw_doc_vecs,
        "ctx_doc_vecs": ctx_doc_vecs,
        "lead_vecs": lead_vecs,
        "ev_anchors": ev_final,
        "foc_anchors": foc_final,
        "ev_anc_vecs": ev_anc_vecs,
        "foc_anc_vecs": foc_anc_vecs,
        "off_resolved": off_res,
        "on_resolved": on_res,
        "all_resolved": all_res,
    }


def main_prepare_all() -> None:
    cfg = SimulationConfig()
    ai = AIService(cfg)

    t1 = build_event2012_2018_datasets(seed=42)
    t2 = build_track2_hierarchical_datasets(seed=42)
    t3 = build_track3_stance_datasets(seed=42)

    for name, (off_d, on_d) in {**t1, **t2}.items():
        n_l1 = len({d["eval_only"]["level1_event"] for d in off_d + on_d})
        n_l2 = len({d["eval_only"]["level2_thread_id"] for d in off_d + on_d})
        print(f"Dataset [{name}]: total={len(off_d)+len(on_d)} (off={len(off_d)}, on={len(on_d)}), True L1={n_l1}, True L2={n_l2}", flush=True)
        preencode_clustering_dataset(name, off_d, on_d, ai, proj_dim=512)

    for name, payload in t3.items():
        print(
            f"Stance Dataset [{name}]: eval_test={len(payload['eval_test'])}, unlabeled_pool={len(payload['unlabeled_pool'])}",
            flush=True,
        )
    print("ALL CROSS-DATASET CORPORA & EMBEDDINGS READY.", flush=True)


if __name__ == "__main__":
    main_prepare_all()
