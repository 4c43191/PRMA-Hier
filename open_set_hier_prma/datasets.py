"""
Pure-Text Chronological Open-Set Two-Level Stream Benchmark Loaders
(100% Zero Event Overlap and Zero Tweet-ID Overlap Across All Three Corpora):
  1. `CrisisLexT26_en_open` (2012-2013): 12 crises, N=3,120 (off=2,184 / on=936), K1=9/12, K2=53/70
  2. `CrisisNLP_en_open`    (2013-2015):  9 events, N=2,700 (off=1,890 / on=810), K1=7/9,  K2=55/71
  3. `HumAID_en_open`       (2016-2019): 12 events, N=3,120 (off=2,184 / on=936), K1=9/12, K2=79/107

Every post is sanitized via `clean_social_text(strip_mentions_and_urls(raw))` (stripping @mentions,
URLs, hashtags, titles, and social/reply graphs) and globally sorted by Twitter Snowflake tweet_id
before the 70% offline / 30% online open-set split.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Tuple

BISHE_ROOT = Path(__file__).resolve().parent.parent
if str(BISHE_ROOT) not in sys.path:
    sys.path.insert(0, str(BISHE_ROOT))

from src.cross_benchmarks.build_cross_datasets import clean_social_text
from src.standalone_pheme.dataset_builder import strip_mentions_and_urls

EXT_DATA_ROOT = BISHE_ROOT / "data" / "external_benchmarks"


def clean_pure_text(raw: str) -> str:
    txt = clean_social_text(strip_mentions_and_urls(str(raw or "")))
    return txt if txt else "post"


def build_crisislext26_open(
    max_per_event: int = 260,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """12 high-English global crises (2012-2013), globally sorted by Twitter Snowflake tweet_id (70/30 open-set)."""
    events = [
        "2012_Colorado_wildfires",
        "2012_Typhoon_Pablo",
        "2013_Queensland_floods",
        "2013_Boston_bombings",
        "2013_West_Texas_explosion",
        "2013_Alberta_floods",
        "2013_Singapore_haze",
        "2013_Colorado_floods",
        "2013_Australia_bushfire",
        "2013_LA_airport_shootings",
        "2013_Typhoon_Yolanda",
        "2013_Glasgow_helicopter_crash",
    ]
    cl_root = EXT_DATA_ROOT / "CrisisLex" / "CrisisLex-master" / "data" / "CrisisLexT26"
    rng = random.Random(seed)
    all_docs: List[Dict[str, Any]] = []
    for ev in events:
        p = cl_root / ev / f"{ev}-tweets_labeled.csv"
        rows = []
        with open(p, encoding="utf-8", errors="ignore") as f:
            for row in csv.DictReader(f):
                inf = (row.get(" Informativeness") or row.get("Informativeness") or "").strip()
                it = (row.get(" Information Type") or row.get("Information Type") or "").strip()
                tid = (row.get("Tweet ID") or "").strip()
                txt = (row.get(" Tweet Text") or row.get("Tweet Text") or "").strip()
                if inf in ("Related and informative", "Related - but not informative") and it not in (
                    "",
                    "Not labeled",
                    "Not applicable",
                ):
                    if tid.isdigit() and len(txt) >= 5:
                        rows.append((int(tid), tid, txt, it))
        rng.shuffle(rows)
        rows = rows[:max_per_event]
        for ts_id, tid, txt, it in rows:
            ct = clean_pure_text(txt)
            all_docs.append(
                {
                    "doc_id": f"cl_{ev}_{tid}",
                    "timestamp": ts_id,
                    "clean_text": ct,
                    "raw_text": ct,
                    "title": "",
                    "doc_type": "tweet",
                    "eval_only": {
                        "level1_event": ev,
                        "level2_thread_id": f"{ev}::{it}",
                    },
                }
            )
    all_docs.sort(key=lambda d: (int(d["timestamp"]), d["doc_id"]))
    n_off = int(round(0.70 * len(all_docs)))
    return all_docs[:n_off], all_docs[n_off:]


def build_crisisnlp_open(
    max_per_event: int = 300,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """9 distinct English disasters from CrisisNLP-CF (2013-2015), globally sorted by Snowflake tweet_id (70/30 open-set)."""
    events = [
        "2013_pakistan_earthquake",
        "2014_chile_earthquake",
        "2014_india_floods",
        "2014_california_earthquake",
        "2014_pakistan_floods",
        "2014_mexico_hurricane-odile",
        "2014_philippines_typhoon",
        "2015_vanuatu_cyclone",
        "2015_nepal_earthquake",
    ]
    cb_dir = EXT_DATA_ROOT / "CrisisBench_english" / "humanitarian"
    by_ev: Dict[str, List[Tuple[int, str, str, str]]] = {e: [] for e in events}
    seen_tid = set()
    for sp in ("train.json", "dev.json", "test.json"):
        for r in json.loads((cb_dir / sp).read_text(encoding="utf-8")):
            if r.get("source") != "crisisnlp-cf":
                continue
            ev = r.get("event")
            if ev not in by_ev:
                continue
            tid = str(r.get("id") or "").strip()
            txt = str(r.get("text") or "").strip()
            lbl = str(r.get("class_label") or "").strip()
            if tid in seen_tid or not tid.isdigit() or not lbl or len(txt) < 5:
                continue
            seen_tid.add(tid)
            by_ev[ev].append((int(tid), tid, txt, lbl))

    rng = random.Random(seed)
    all_docs: List[Dict[str, Any]] = []
    for ev in events:
        rows = list(by_ev[ev])
        rng.shuffle(rows)
        rows = rows[:max_per_event]
        for ts_id, tid, txt, lbl in rows:
            ct = clean_pure_text(txt)
            all_docs.append(
                {
                    "doc_id": f"cn_{ev}_{tid}",
                    "timestamp": ts_id,
                    "clean_text": ct,
                    "raw_text": ct,
                    "title": "",
                    "doc_type": "tweet",
                    "eval_only": {
                        "level1_event": ev,
                        "level2_thread_id": f"{ev}::{lbl}",
                    },
                }
            )
    all_docs.sort(key=lambda d: (int(d["timestamp"]), d["doc_id"]))
    n_off = int(round(0.70 * len(all_docs)))
    return all_docs[:n_off], all_docs[n_off:]


def build_humaid_open(
    max_per_event: int = 260,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """12 distinct English disasters from QCRI/HumAID (2016-2019), globally sorted by Snowflake tweet_id (70/30 open-set)."""
    events = [
        "canada_wildfires_2016",
        "hurricane_matthew_2016",
        "kaikoura_earthquake_2016",
        "hurricane_harvey_2017",
        "hurricane_irma_2017",
        "hurricane_maria_2017",
        "kerala_floods_2018",
        "hurricane_florence_2018",
        "california_wildfires_2018",
        "cyclone_idai_2019",
        "hurricane_dorian_2019",
        "pakistan_earthquake_2019",
    ]
    h_root = EXT_DATA_ROOT / "HumAID_events"
    rng = random.Random(seed)
    all_docs: List[Dict[str, Any]] = []
    for ev in events:
        p = h_root / ev / "test.json"
        data = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
        rows = []
        for row in data:
            tid = str(row.get("tweet_id") or "").strip()
            txt = str(row.get("tweet_text") or "").strip()
            lbl = str(row.get("class_label") or "").strip()
            if tid.isdigit() and lbl and len(txt) >= 5:
                rows.append((int(tid), tid, txt, lbl))
        rng.shuffle(rows)
        rows = rows[:max_per_event]
        for ts_id, tid, txt, lbl in rows:
            ct = clean_pure_text(txt)
            all_docs.append(
                {
                    "doc_id": f"hm_{ev}_{tid}",
                    "timestamp": ts_id,
                    "clean_text": ct,
                    "raw_text": ct,
                    "title": "",
                    "doc_type": "tweet",
                    "eval_only": {
                        "level1_event": ev,
                        "level2_thread_id": f"{ev}::{lbl}",
                    },
                }
            )
    all_docs.sort(key=lambda d: (int(d["timestamp"]), d["doc_id"]))
    n_off = int(round(0.70 * len(all_docs)))
    return all_docs[:n_off], all_docs[n_off:]


def load_all_open_set_benchmarks(
    seed: int = 42,
) -> List[Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]]:
    return [
        ("crisislext26_en_open", *build_crisislext26_open(max_per_event=260, seed=seed)),
        ("crisisnlp_en_open", *build_crisisnlp_open(max_per_event=300, seed=seed)),
        ("humaid_en_open", *build_humaid_open(max_per_event=260, seed=seed)),
    ]
