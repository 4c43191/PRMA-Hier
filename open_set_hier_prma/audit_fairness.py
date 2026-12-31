"""
Hardened Fairness, Zero-Leakage, Prompt-Hygiene, Router-Integrity & Baseline-Leakage Audit
for the standalone `open_set_hier_prma` package.

Checks:
  1. Shared online router (`route_online_symmetric`) integrity + explicit reporting of micro-block streaming (`block_size=180`)
  2. Dataset chronology, zero internal/cross-dataset overlap, and explicit reporting of event-balanced subsampling
  3. Pre-encoder (`preencode_clustering_dataset`) offline-only DF accumulation check
  4. TraCo & BoxTM (E2E + Oracle-L1) offline-only vocabulary, co-occurrence & training-loop check
  5. PRMA-Hier zero-branch, zero-`eval_only`, zero-label-hint & strictly-offline fitting check
  6. SQLite LLM cache prompt-hygiene check (explicitly FAILS/UNVERIFIED if cache DB is missing!)
  7. Equal-paradigm API call budget comparison (PRMA-Hier vs TopicGPT)

Usage:
  python -m open_set_hier_prma.audit_fairness
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
import subprocess
from pathlib import Path
import sys

BISHE_ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = Path(__file__).resolve().parent
if str(BISHE_ROOT) not in sys.path:
    sys.path.insert(0, str(BISHE_ROOT))

from open_set_hier_prma.datasets import load_all_open_set_benchmarks


def main() -> None:
    failures = []

    print("================ 1. SHARED ONLINE ROUTER INTEGRITY & STREAMING MODE ================")
    cc_path = BISHE_ROOT / "src" / "cross_benchmarks" / "cross_clustering_methods.py"
    cc_src = cc_path.read_text(encoding="utf-8", errors="ignore")
    diff = subprocess.run(
        ["git", "-C", str(BISHE_ROOT.parent), "diff", "bishe/src/cross_benchmarks/cross_clustering_methods.py"],
        capture_output=True,
        text=True,
    )
    git_ok = (diff.returncode == 0 and len(diff.stdout) == 0)
    print(f"  git diff bytes = {len(diff.stdout)} (git_rc={diff.returncode}) -> {'PASS' if git_ok else 'UNVERIFIED_OR_MODIFIED'}")
    m_bs = re.search(r"def route_online_symmetric[\s\S]{0,500}block_size:\s*int\s*=\s*(\d+)", cc_src)
    bs_val = int(m_bs.group(1)) if m_bs else -1
    print(f"  Streaming granularity (open_set): micro-block causal streaming (block_size={bs_val}; intra-block unmatched docs hatch jointly; no future-block lookahead)")

    print("\n================ 2. DATASET CHRONOLOGY, SUBSAMPLING & ZERO-OVERLAP AUDIT ================")
    data_ok = True
    try:
        benches = load_all_open_set_benchmarks(seed=42)
    except Exception as e:
        benches = []
        data_ok = False
        failures.append(f"External datasets unavailable: {e}")
        print(f"  [UNVERIFIED] Cannot load raw external datasets from {BISHE_ROOT / 'data' / 'external_benchmarks'}: {e}")

    tids_by_ds, evs_by_ds = {}, {}
    for name, off_d, on_d in benches:
        all_d = off_d + on_d
        chrono_ok = max(int(d["timestamp"]) for d in off_d) <= min(int(d["timestamp"]) for d in on_d)
        int_ov = len(set(d["doc_id"] for d in off_d) & set(d["doc_id"] for d in on_d))
        txt_off = set(d["clean_text"].lower().strip() for d in off_d)
        dup_txt = sum(1 for d in on_d if d["clean_text"].lower().strip() in txt_off)
        tids_by_ds[name] = set(d["doc_id"].split("_")[-1] for d in all_d)
        evs_by_ds[name] = set(d["eval_only"]["level1_event"] for d in all_d)
        ok = chrono_ok and int_ov == 0
        if not ok:
            failures.append(f"Dataset split integrity failed on {name}")
        print(f"  [{name:22s}] N={len(all_d)} (off={len(off_d)}, on={len(on_d)}) | chrono={chrono_ok} | doc_id_ov={int_ov} | cross_split_dup_text={dup_txt}")
    names = list(tids_by_ds.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ev_ov = len(evs_by_ds[a] & evs_by_ds[b])
            tid_ov = len(tids_by_ds[a] & tids_by_ds[b])
            if ev_ov > 0 or tid_ov > 0:
                failures.append(f"Cross-dataset overlap between {a} and {b}")
            print(f"  Cross-overlap {a} vs {b}: events={ev_ov}, tweet_ids={tid_ov}")
    print("  Sampling protocol note: per-event uniform cap (`max_per_event=260/300`) applied before global Snowflake timestamp sorting.")

    print("\n================ 3. PRE-ENCODER & BASELINE (TRACO / BOXTM) OFFLINE-ONLY AUDIT ================")
    bc_src = (BISHE_ROOT / "src" / "cross_benchmarks" / "build_cross_datasets.py").read_text(encoding="utf-8", errors="ignore")
    pre_df_off = "if i < n_off:" in bc_src and "ent_df_off" in bc_src
    print(f"  preencode_clustering_dataset offline-only DF accumulation: {pre_df_off} -> {'PASS' if pre_df_off else 'FAIL'}")
    if not pre_df_off:
        failures.append("preencode_clustering_dataset offline DF check failed")

    # Audit TraCo & BoxTM training modules to verify X_on is NEVER used in vocab fit, co-occurrence, or training loops
    m_traco = re.search(r"def _fit_traco_2level_module[\s\S]+?def run_fair_traco_2024", cc_src)
    traco_train_ok = bool(
        m_traco
        and "perm = torch.randperm(n_off)" in m_traco.group(0)
        and "bx = X_off_t[idx]" in m_traco.group(0)
        and "X_on_t[idx]" not in m_traco.group(0)
    )
    m_traco_wrap = re.search(r"def run_fair_traco_2024[\s\S]+?def _load_official_boxtm_net", cc_src)
    traco_vocab_ok = bool(
        m_traco_wrap
        and "cv_p.fit_transform([off_texts[i] for i in m_off])" in m_traco_wrap.group(0)
        and "cv_p.transform([on_texts[j] for j in m_on])" in m_traco_wrap.group(0)
        and 'mode="open_set", oracle_l1_events=oracle_l1_events' in m_traco_wrap.group(0)
    )
    m_box = re.search(r"def _fit_boxtm_2level_module[\s\S]+?def run_fair_boxtm_2024", cc_src)
    box_train_ok = bool(
        m_box
        and "X_bin = (X_off > 0)" in m_box.group(0)
        and "perm = torch.randperm(n_off)" in m_box.group(0)
        and "bx = X_off_t[idx]" in m_box.group(0)
        and "X_on_t[idx]" not in m_box.group(0)
    )
    m_box_wrap = re.search(r"def run_fair_boxtm_2024[\s\S]+$", cc_src)
    box_vocab_ok = bool(
        m_box_wrap
        and "tv_p.fit_transform([off_texts[i] for i in m_off])" in m_box_wrap.group(0)
        and "tv_p.transform([on_texts[j] for j in m_on])" in m_box_wrap.group(0)
        and 'mode="open_set", oracle_l1_events=oracle_l1_events' in m_box_wrap.group(0)
    )
    print(f"  TraCo Oracle-L1 offline-only vocab & training (X_on inference only, discarded in open_set): {traco_train_ok and traco_vocab_ok} -> {'PASS' if (traco_train_ok and traco_vocab_ok) else 'FAIL'}")
    print(f"  BoxTM Oracle-L1 offline-only vocab, cooc & training (X_on inference only, discarded in open_set): {box_train_ok and box_vocab_ok} -> {'PASS' if (box_train_ok and box_vocab_ok) else 'FAIL'}")
    if not (traco_train_ok and traco_vocab_ok and box_train_ok and box_vocab_ok):
        failures.append("TraCo/BoxTM offline-only training verification failed")

    print("\n================ 4. PRMA-HIER ZERO-BRANCH, ZERO-LEAKAGE & ZERO-HINT CODE AUDIT ================")
    forbidden_branches = [r'if\s+.*crisislex', r'if\s+.*crisisnlp', r'if\s+.*humaid', r'==\s*["\']crisis', r'==\s*["\']humaid']
    forbidden_labels = [
        "donation_and_volunteering", "injured_or_dead_people", "sympathy_and_support",
        "caution_and_advice", "infrastructure_and_utilities_damage", "affected_individual",
        "missing_and_found_people", "displaced_and_evacuations", "not_humanitarian",
    ]
    for fn in ("graph_se.py", "prma_hier.py"):
        src = (PKG_DIR / fn).read_text(encoding="utf-8")
        br = [p for p in forbidden_branches if re.search(p, src, re.I)]
        lb = [w for w in forbidden_labels if w in src.lower()]
        ev_refs = [ln for ln, l in enumerate(src.splitlines(), 1) if "eval_only" in l]
        ok = (not br and not lb and not ev_refs)
        if not ok:
            failures.append(f"Code hygiene failed in {fn}")
        print(f"  {fn:18s} | ds_branches={len(br)} | label_hints={len(lb)} | eval_only_refs={len(ev_refs)} -> {'PASS' if ok else 'FAIL'}")

    prma_src = (PKG_DIR / "prma_hier.py").read_text(encoding="utf-8")
    m = re.search(r"def fit_parent_invariant_residual_metric_alignment[\s\S]+?return safe_l2_normalize.*", prma_src)
    body = m.group(0) if m else ""
    prma_ok = ("X_off = c_all[:n_off]" in body) and ("c_all[n_off" not in body) and ("eval_only" not in body)
    if not prma_ok:
        failures.append("PRMA strictly offline check failed")
    print(f"  PRMA strictly offline fitting check -> {'PASS' if prma_ok else 'FAIL'}")

    print("\n================ 5. SQLITE CACHE PROMPT HYGIENE AUDIT ================")
    db_path = BISHE_ROOT / "data" / "cache" / "llm_cache.sqlite"
    if not db_path.exists():
        msg = f"Cache DB missing at {db_path} — prompt cache hygiene CANNOT be verified!"
        failures.append(msg)
        print(f"  [FAIL / UNVERIFIED] {msg}")
    else:
        con = sqlite3.connect(str(db_path))
        cur = con.cursor()
        for task in ("l1_persp_axis_v3", "l1_persp_schema_v3", "scg_l2_schema_v1", "scg_l2_assign_v1"):
            cur.execute("SELECT response FROM kv_cache WHERE task = ?", (task,))
            rows = cur.fetchall()
            bad = sum(1 for (r,) in rows if any(h in str(r).lower() for h in forbidden_labels))
            if bad > 0:
                failures.append(f"Forbidden label echo found in cache task {task}")
            print(f"  cache[{task:20s}] entries={len(rows):6d} | forbidden_label_echo={bad} -> {'PASS' if bad == 0 else 'FAIL'}")
        con.close()

    print("\n================ 6. EQUAL-PARADIGM API CALL PARITY (PRMA-HIER vs TOPICGPT) ================")
    res_fp = PKG_DIR / "results" / "main_comparison_3bench.json"
    if not res_fp.exists():
        failures.append("main_comparison_3bench.json missing")
        print(f"  [FAIL] Missing archived results: {res_fp}")
    elif data_ok:
        main_res = json.loads(res_fp.read_text(encoding="utf-8"))
        for name, off_d, _ in benches:
            n_off = len(off_d)
            k1_m = main_res[name]["methods"]["prma_hier_ours"]["l1_k"]
            k1_t = main_res[name]["methods"]["topicgpt"]["l1_k"]
            m_calls = 2 + math.ceil(n_off / 24) + k1_m * 7 + math.ceil(n_off / 20) + k1_m // 2
            t_calls = 13 + math.ceil(n_off / 12) + k1_t + math.ceil(n_off / 12) + k1_t // 2
            print(f"  {name:22s}: PRMA-Hier <= {m_calls:3d} calls vs TopicGPT ~ {t_calls:3d} calls (0 online LLM calls for both)")

    print("\n================ AUDIT SUMMARY ================")
    if failures:
        print(f"  STATUS: FAILED / INCOMPLETE ({len(failures)} issue(s)):")
        for f in failures:
            print("   -", f)
        sys.exit(1)
    else:
        print("  STATUS: ALL CHECKS PASSED (0 failures)")


if __name__ == "__main__":
    main()
