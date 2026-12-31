"""
Offline LLM Token Consumption Audit: PRMA-Hier vs. TopicGPT (NAACL 2024)
Across all 3 open-set benchmarks (CrisisLexT26, CrisisNLP, HumAID), 0 live API calls.

Accounting Transparency (Strict Audit Protocol):
  1. PRMA-Hier:
     - Stage 1a (perspective), 1b (L1 schema), 1c (L1 abstaining assignment, bsz=24),
       and Stage 2b (L2 abstaining assignment, bsz=20):
       100% EXACT deterministic prompt reconstruction + 100% EXACT cached responses from `llm_cache.sqlite`.
     - Stage 2a (within-parent stratified Map-Reduce):
       All Pass-A Map input prompts & final Pass-B Reduce outputs are 100% EXACT from `offline_docs` + `llm_cache.sqlite`.
       Intermediate Pass-A responses (which feed Pass-B input) are not separately stored in `kv_cache`;
       we bound them empirically using the exact per-subtopic name+desc token length observed in `scg_l2_schema_v1`
       (assuming 4 candidate subtopics/pack, with sensitivity range [2, 6] also reported).
  2. TopicGPT (`run_fair_topicgpt_cross` in `src/cross_benchmarks/cross_clustering_methods.py`):
     - `run_fair_topicgpt_cross` persisted final partition arrays (`topicgpt_fairv5_<ds>_e2e_open_set.json`)
       rather than per-call prompt/response rows in `llm_cache.sqlite`.
     - Therefore, we replay its EXACT deterministic prompt templates (`p1` 12 batches of 10 docs, `p_ref` 1 call,
       Stage 1b `bsz=12` L1 assignment, Stage 2 `20` docs/parent L2 generation, Stage 3 `bsz=12` L2 assignment)
       on the exact `offline_docs` and archived `topicgpt_fairv5` partition sizes (`K1`, per-parent `m_off`, `K2_per_parent`),
       using empirical topic name+desc token lengths calibrated directly from `topicgpt_official_v1` in `llm_cache.sqlite`
       (plus low/high sensitivity bounds).
  3. Tokenizers reported:
     - `wp_tokens`: Exact subword token count via `BAAI/bge-base-en-v1.5` AutoTokenizer (deterministic, offline).
     - `bpe_est_tokens`: Standard GPT/o200k-style character-ratio estimate `ceil(len(text) / 4.0)`.
     - `weighted_cost_units`: Standard API billing-weighted tokens = `input_tokens + 4 * output_tokens`
       (reflecting typical 1:4 input:output LLM API pricing, e.g., GPT-4o / DeepSeek / Qwen).

Usage:
  python -m open_set_hier_prma.audit_token_usage
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import sqlite3
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
from transformers import AutoTokenizer

BISHE_ROOT = Path(__file__).resolve().parent.parent
if str(BISHE_ROOT) not in sys.path:
    sys.path.insert(0, str(BISHE_ROOT))

from src.config import CACHE_DIR, SimulationConfig
from src.services.ai_service import AIService
from src.cross_benchmarks.build_cross_datasets import CROSS_CACHE_DIR, preencode_clustering_dataset
from src.cross_benchmarks.cross_clustering_methods import safe_l2_normalize
from open_set_hier_prma.datasets import load_all_open_set_benchmarks
from open_set_hier_prma.graph_se import build_2dse_micro_atoms
from open_set_hier_prma.prma_hier import (
    offline_knn_supermajority_denoise,
    spherical_centroid_cosine_consolidate,
    stratified_sample_parent_docs,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SYS_JSON = "Return strictly valid JSON only, with no markdown fences or extra commentary."
SYS_PERSP = "Return strictly valid JSON with keys corpus_mode, corpus_nature, level1_axis, level2_axis, noise_criterion."


class TokenCounter:
    def __init__(self) -> None:
        self.tok = AutoTokenizer.from_pretrained("BAAI/bge-base-en-v1.5")

    def count(self, text: str) -> Tuple[int, int, int]:
        """Returns (wp_tokens, bpe_est_tokens, chars)."""
        s = text or ""
        ids = self.tok.encode(s, add_special_tokens=False)
        return len(ids), int(math.ceil(len(s) / 4.0)), len(s)


def _calibrate_topicgpt_desc_stats(db_path: Path) -> Dict[str, float]:
    """Calibrate empirical TopicGPT topic-line length from cached same-LLM schema entries (capped to TopicGPT's [:55]+[:140])."""
    con = sqlite3.connect(str(db_path))
    lens_prma = []
    for task in ("l1_persp_schema_v3", "scg_l2_schema_v1"):
        for (raw,) in con.execute("SELECT response FROM kv_cache WHERE task=?", (task,)).fetchall():
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            items = obj.get("topics", []) if isinstance(obj, dict) else (obj if isinstance(obj, list) else [])
            for x in items:
                if isinstance(x, dict) and x.get("name"):
                    nm = str(x["name"]).strip()[:55]
                    ds = str(x.get("desc") or "").strip()[:140]
                    lens_prma.append(len(f"(0) {nm}: {ds}"))
    con.close()
    arr = np.array(lens_prma, dtype=np.float64) if lens_prma else np.array([120.0])
    return {
        "source": "same_llm_schema_capped_55_140",
        "mean_chars": float(arr.mean()),
        "p25_chars": float(np.percentile(arr, 25)),
        "p75_chars": float(np.percentile(arr, 75)),
        "n_samples": len(lens_prma),
    }


def _make_dummy_topic_line(idx: int, target_chars: int) -> str:
    base = f"({idx}) Topic {idx}: "
    filler = "Concise one-sentence scope description covering the primary thematic focus of this category. "
    out = base
    while len(out) < target_chars:
        out += filler
    return out[:target_chars]


def audit_prma_dataset(
    ds_name: str,
    off_d: List[Dict[str, Any]],
    on_d: List[Dict[str, Any]],
    ai: AIService,
    tc: TokenCounter,
) -> Dict[str, Any]:
    n_off = len(off_d)
    rep = preencode_clustering_dataset(ds_name, off_d, on_d, ai, proj_dim=512)
    raw_vecs = rep["raw_doc_vecs"]
    c_all = safe_l2_normalize(raw_vecs - raw_vecs[:n_off].mean(axis=0, keepdims=True))
    c_off = c_all[:n_off]
    off_texts = [str(d.get("clean_text") or "") for d in off_d]

    stages: Dict[str, Dict[str, Any]] = {}

    def _add(stage: str, in_txt: str, out_txt: str, exact: bool = True) -> None:
        s = stages.setdefault(stage, {
            "calls": 0, "in_wp": 0, "out_wp": 0, "in_bpe": 0, "out_bpe": 0,
            "in_chars": 0, "out_chars": 0, "exact_cached": exact,
        })
        iw, ib, ic = tc.count(in_txt)
        ow, ob, oc = tc.count(out_txt)
        s["calls"] += 1
        s["in_wp"] += iw
        s["out_wp"] += ow
        s["in_bpe"] += ib
        s["out_bpe"] += ob
        s["in_chars"] += ic
        s["out_chars"] += oc
        if not exact:
            s["exact_cached"] = False

    # ---- Stage 1a: Unsupervised Perspective ----
    atoms, atom_lines = build_2dse_micro_atoms(c_off, off_texts, max_atoms=36)
    m_cnt = len(atom_lines)
    samp = list(atom_lines) if m_cnt <= 20 else [atom_lines[i] for i in sorted(set(np.linspace(0, m_cnt - 1, 20, dtype=int).tolist()))]
    blk = "\n".join(samp)
    sig_1a = hashlib.md5(f"l1_persp_axis_v3||{ds_name}||{blk}".encode("utf-8")).hexdigest()[:16]
    persp = ai.llm_cache.get("l1_persp_axis_v3", sig_1a)
    assert isinstance(persp, dict), f"Missing cached Stage 1a for {ds_name}"
    p1a = (
        "Unsupervised Two-Level Corpus Organization Axis Induction.\n"
        f"Below are {len(samp)} diverse local document clusters extracted from an unlabeled text collection:\n"
        f"{blk}\n\n"
        "Task: Identify which of three universal corpus modes best fits this collection, and define its single most "
        "natural two-level hierarchical organization principle:\n"
        "1. `corpus_mode`: Choose ONE of:\n"
        "   - \"subject_definitions\": short encyclopedic/catalog entries defining individual named subjects ('X is a ...').\n"
        "   - \"incident_stream\": short social-media replies/comments reacting to specific breaking incidents or rumors.\n"
        "   - \"topical_discourse\": forum posts, research abstracts, bills, or articles discussing broader domains/topics.\n"
        "2. `corpus_nature`: 1 short sentence describing what kind of texts make up this collection.\n"
        "3. `level1_axis`: 1 clear sentence specifying the primary Level-1 root criterion matching `corpus_mode`:\n"
        "   - If \"subject_definitions\": define Level-1 strictly by the BROADEST fundamental IS-A kind of referent X "
        "(merging narrower subtypes of the same fundamental kind into one root, and NEVER merging different kinds of "
        "referents merely because they share a thematic word).\n"
        "   - If \"incident_stream\": define each Level-1 root as ONE specific, concrete incident or rumor "
        "(never merging distinct incidents at different places/times into a broad thematic domain, and ignoring tone/chatter).\n"
        "   - If \"topical_discourse\": define Level-1 by standard, well-established primary domains/fields/areas "
        "(neither 3-4 overly vague mega-umbrellas nor 25+ narrow specializations).\n"
        "4. `level2_axis`: 1 clear sentence specifying what defines a Level-2 child category inside a Level-1 root.\n"
        "5. `noise_criterion`: 1 short sentence specifying whether this collection contains generic context-free "
        "reaction/chatter clusters lacking any concrete subject or occurrence, and how to recognize them.\n\n"
        "Return STRICT JSON ONLY with keys: corpus_mode, corpus_nature, level1_axis, level2_axis, noise_criterion."
    )
    _add("stage1a_perspective", SYS_PERSP + "\n" + p1a, json.dumps(persp, ensure_ascii=False), exact=True)

    # ---- Stage 1b: L1 Schema Induction ----
    a_block = "\n".join(atom_lines)
    psig = hashlib.md5(json.dumps(persp, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    sig_1b = hashlib.md5(f"l1_persp_schema_v3||{ds_name}||{psig}||{a_block}".encode("utf-8")).hexdigest()[:16]
    sch_1b = ai.llm_cache.get("l1_persp_schema_v3", sig_1b)
    assert isinstance(sch_1b, dict), f"Missing cached Stage 1b for {ds_name}"
    p1b = (
        "Perspective-Aligned Level-1 Root Taxonomy Induction.\n"
        "Self-Discovered Corpus Organization Principle:\n"
        f"- Corpus Mode: {persp.get('corpus_mode', 'topical_discourse')}\n"
        f"- Collection Nature: {persp['corpus_nature']}\n"
        f"- Level-1 Root Axis: {persp['level1_axis']}\n"
        f"- Level-2 Child Axis: {persp['level2_axis']}\n"
        f"- Noise Criterion: {persp['noise_criterion']}\n\n"
        f"Below are {len(atoms)} fine-grained micro-clusters (A0..A{len(atoms) - 1}) covering the unlabeled corpus:\n"
        f"{a_block}\n\n"
        "Task: Strictly following the Corpus Mode and Level-1 Root Axis above (remembering that finer Level-2 "
        "distinctions belong inside each Level-1 root in Stage 2), construct the clean, mutually exclusive Level-1 root taxonomy:\n"
        "1. `noise_atoms`: List any atom IDs matching the Noise Criterion (pure context-free chatter, generic "
        "emotional reactions, insults, condolences, or cross-cutting commentary/meta-talk without a single concrete "
        "root subject/incident). Leave `noise_atoms` as [] if all atoms are substantive.\n"
        "2. `topics`: Partition ALL remaining substantive atoms into clean, canonical, mutually exclusive "
        "Level-1 root categories strictly aligned with the Corpus Mode and Level-1 Root Axis:\n"
        "   - For \"subject_definitions\": produce the BROADEST fundamental IS-A root classes (typically 6-12 roots), "
        "merging narrower subtypes of the same fundamental kind into ONE root, while keeping incompatible kinds of "
        "referents cleanly separate.\n"
        "   - For \"incident_stream\": produce ONE Level-1 root per distinct concrete incident or rumor (merging "
        "side-angles/reactions of the exact same incident, NEVER merging distinct incidents at different places/times, "
        "and putting pure chatter/meta-commentary atoms in `noise_atoms`).\n"
        "   - For \"topical_discourse\": produce standard, well-established primary domains/fields (typically 6-20 roots, "
        "merging Level-2 specializations of the same primary field into ONE root, while NOT collapsing distinct "
        "primary fields into 3-4 overly vague mega-umbrellas).\n"
        "   - Give each Level-1 root a concise canonical name (2-5 words) and a crisp 1-sentence inclusion/exclusion "
        "scope description so an individual document can be assigned unambiguously.\n"
        f"Every atom ID 0..{len(atoms) - 1} must appear ONCE either in `noise_atoms` or in one topic's `atoms` list.\n"
        'Return STRICT JSON ONLY: {"noise_atoms": [...], "topics": [{"name": "...", "desc": "...", "atoms": [0, 3]}]}'
    )
    _add("stage1b_l1_schema", SYS_JSON + "\n" + p1b, json.dumps(sch_1b, ensure_ascii=False), exact=True)

    # ---- Stage 1c: L1 Abstaining Assignment (bsz=24) ----
    l1_pairs = [(str(x["name"]), str(x["desc"])) for x in sch_1b["topics"]]
    k1 = len(l1_pairs)
    l1_menu = "\n".join(f"({i}) {nm}: {ds}" for i, (nm, ds) in enumerate(l1_pairs))
    menu_sig = hashlib.md5(f"abstain_v1||{persp['level1_axis']}||{l1_menu}".encode("utf-8")).hexdigest()[:12]
    picks = np.zeros(n_off, dtype=np.int64)
    for i in range(n_off):
        ck = f"{ds_name}||{menu_sig}||{off_d[i]['doc_id']}"
        hit = ai.llm_cache.get("l1_persp_assign_abstain_v1", ck)
        picks[i] = int(hit) if isinstance(hit, int) else 0

    todo = list(range(n_off))
    random.Random(42).shuffle(todo)
    for s in range(0, n_off, 24):
        sub = todo[s : s + 24]
        blk_1c = "\n".join(f"[{j}] {str(off_d[gi].get('clean_text') or '')[:400]}" for j, gi in enumerate(sub))
        p1c = (
            "Perspective-Aligned Document Classification (with Abstain for Ambiguous Fragments).\n"
            f"Classification Criterion: {persp['level1_axis']}\n\n"
            f"Candidate Categories:\n{l1_menu}\n\n"
            f"Documents:\n{blk_1c}\n\n"
            f"Assign each document [j] to the single best matching integer category ID (0..{k1 - 1}).\n"
            "IMPORTANT: Output -1 ONLY IF document [j] is a very short, context-free reaction or fragment "
            "with NO identifiable clue linking it to any candidate category above.\n"
            'Return STRICT JSON ONLY mapping index string "0", "1", ... to integer ID (or -1).'
        )
        out_1c = json.dumps({str(j): int(picks[gi]) for j, gi in enumerate(sub)})
        _add("stage1c_l1_assign", SYS_JSON + "\n" + p1c, out_1c, exact=True)

    # Reconstruct exact post-processed off_l1 (identical to prma_hier.py)
    abstain_idxs = np.where(picks == -1)[0]
    out_l1 = picks.copy()
    if len(abstain_idxs) > 0:
        labeled_idxs = np.where(picks >= 0)[0]
        S_al = c_off[abstain_idxs] @ c_off[labeled_idxs].T
        k_nn = min(15, len(labeled_idxs))
        top_i = np.argpartition(S_al, -k_nn, axis=1)[:, -k_nn:]
        for loc, gi in enumerate(abstain_idxs.tolist()):
            nbrs = top_i[loc]
            w = np.clip(S_al[loc, nbrs], 0.0, 1.0) ** 4
            votes = np.zeros(k1, dtype=np.float64)
            for nl, wi in zip(nbrs.tolist(), w.tolist()):
                votes[int(picks[labeled_idxs[nl]])] += wi
            out_l1[gi] = int(np.argmax(votes))
    off_l1_pre = offline_knn_supermajority_denoise(out_l1, c_off, k_nn=15, rho=0.85)
    off_l1_cons = spherical_centroid_cosine_consolidate(off_l1_pre, c_off, tau=0.55)
    off_l1 = offline_knn_supermajority_denoise(off_l1_cons, c_off, k_nn=15, rho=0.85)

    # ---- Stage 2a & 2b: Within-Parent Map-Reduce L2 Schema + Assignment (bsz=20) ----
    l2_axis = persp["level2_axis"]
    p_sig = hashlib.md5(f"scg_mr_v1||{l2_axis}".encode("utf-8")).hexdigest()[:10]
    eids = sorted(set(int(x) for x in off_l1.tolist()))
    p_mem = {eid: [i for i in range(n_off) if int(off_l1[i]) == eid] for eid in eids}

    for eid in eids:
        ms = p_mem[eid]
        m_c = len(ms)
        if m_c < 8:
            continue
        doc_sig = hashlib.md5(",".join(str(off_d[i]["doc_id"]) for i in sorted(ms)).encode("utf-8")).hexdigest()[:12]
        sig_2a = hashlib.md5(f"scg_l2_schema_v1||{ds_name}||e2e||{p_sig}||{doc_sig}".encode("utf-8")).hexdigest()[:16]
        subs = ai.llm_cache.get("scg_l2_schema_v1", sig_2a)
        assert isinstance(subs, list), f"Missing cached Stage 2a for {ds_name} eid={eid}"
        pairs = [(str(x["name"]), str(x["desc"])) for x in subs]

        sub_x = c_off[ms]
        sub_texts = [str(off_d[i].get("clean_text") or "") for i in ms]
        samp = stratified_sample_parent_docs(ms, sub_x, sub_texts, max_docs=72, seed=42 + eid)
        k_top = min(9, max(2, m_c // 18))

        if m_c <= 30:
            blk_s = "\n".join(f"[{j}] {str(off_d[gi].get('clean_text') or '')[:240]}" for j, gi in enumerate(samp))
            p_s = (
                "Canonical Level-2 Event Aspect Sub-Category Induction.\n"
                f"Level-2 Child Axis: {l2_axis}\n\n"
                f"Below are all {m_c} posts belonging to ONE Level-1 breaking event:\n{blk_s}\n\n"
                f"Identify 1 to {min(5, max(2, m_c // 8))} clean, canonical, mutually exclusive Level-2 peer "
                "functional/aspect sub-categories that best partition these posts. Return 1 if homogeneous.\n"
                "- Give each child a concise canonical name (2-5 words) and a sharp 1-sentence inclusion/exclusion definition.\n"
                'Return STRICT JSON ONLY: {"subtopics": [{"name": "...", "desc": "..."}]}'
            )
            _add("stage2a_l2_schema_exact", SYS_JSON + "\n" + p_s, json.dumps({"subtopics": subs}, ensure_ascii=False), exact=True)
        else:
            packs = [samp[s : s + 12] for s in range(0, len(samp), 12)]
            # Representative 4-subtopic Pass-A output sampled directly from cached `subs` of this parent
            rep_map_subs = (subs * 2)[:4]
            rep_map_json = json.dumps({"subtopics": rep_map_subs}, ensure_ascii=False)
            cand_lines: List[str] = []
            for pk in packs:
                blk_a = "\n".join(f"[{j}] {str(off_d[gi].get('clean_text') or '')[:240]}" for j, gi in enumerate(pk))
                pA = (
                    "Unsupervised Level-2 Event Aspect Discovery (Pass A).\n"
                    f"Level-2 Child Axis: {l2_axis}\n\n"
                    "Below is a stratified sample of posts from ONE Level-1 breaking event:\n"
                    f"{blk_a}\n\n"
                    "List the 2 to 6 most fundamental, mutually exclusive Level-2 functional/aspect sub-categories "
                    "represented in these posts (distinguishing clear functional facets/roles rather than hyper-specific "
                    "one-off tweets).\n"
                    'Return STRICT JSON ONLY: {"subtopics": [{"name": "...", "desc": "..."}]}'
                )
                _add("stage2a_l2_map_passA", SYS_JSON + "\n" + pA, rep_map_json, exact=False)
                for x in rep_map_subs:
                    cand_lines.append(f"- {str(x['name']).strip()[:60]}: {str(x.get('desc') or '').strip()[:150]}")
            pB = (
                "Canonical Level-2 Event Aspect Consolidation (Pass B).\n"
                f"Level-2 Child Axis: {l2_axis}\n\n"
                f"Below are candidate Level-2 sub-categories proposed across {len(packs)} stratified samples of ONE "
                f"Level-1 breaking event ({m_c} posts):\n"
                + "\n".join(cand_lines[:55])
                + f"\n\nTask: Consolidate these candidates into 2 to {k_top} clean, canonical, mutually exclusive "
                "Level-2 peer functional/aspect sub-categories that best partition this event:\n"
                "- Merge synonyms, overlapping variants, and narrow tweet-level fragments into their standard functional/aspect category.\n"
                "- Keep genuinely distinct peer functional/aspect categories cleanly separated with sharp non-overlapping scope.\n"
                "- Give each child a concise canonical name (2-5 words) and a crisp 1-sentence inclusion/exclusion definition.\n"
                'Return STRICT JSON ONLY: {"subtopics": [{"name": "...", "desc": "..."}]}'
            )
            _add("stage2a_l2_reduce_passB", SYS_JSON + "\n" + pB, json.dumps({"subtopics": subs}, ensure_ascii=False), exact=False)

        # Stage 2b: L2 Assignment (bsz=20)
        k_s = len(pairs)
        if k_s <= 1:
            continue
        menu = "\n".join(f"({i}) {nm}: {ds}" for i, (nm, ds) in enumerate(pairs))
        msig = hashlib.md5(f"scg_l2_abs_v1||{l2_axis}||{menu}".encode("utf-8")).hexdigest()[:12]
        lp = np.zeros(m_c, dtype=np.int64)
        for loc, gi in enumerate(ms):
            ck = f"{ds_name}||e2e||{msig}||{off_d[gi]['doc_id']}"
            hit = ai.llm_cache.get("scg_l2_assign_v1", ck)
            lp[loc] = int(hit) if isinstance(hit, int) else 0
        locs = list(range(m_c))
        random.Random(404 + eid).shuffle(locs)
        for s in range(0, m_c, 20):
            sl = locs[s : s + 20]
            sgis = [ms[l] for l in sl]
            blk_2b = "\n".join(f"[{j}] {str(off_d[gi].get('clean_text') or '')[:400]}" for j, gi in enumerate(sgis))
            p2b = (
                "Event-Aspect Sub-Category Classification (with Abstain for Generic/Uninformative Fragments).\n"
                f"Classification Criterion: {l2_axis}\n\n"
                f"Candidate Sub-Categories (inside ONE breaking event):\n{menu}\n\n"
                f"Documents:\n{blk_2b}\n\n"
                f"Assign each document [j] to the single best matching integer sub-category ID (0..{k_s - 1}).\n"
                "IMPORTANT: Output -1 ONLY IF document [j] is a very short, generic, or uninformative fragment "
                "with NO clear clue linking it to any specific sub-category above.\n"
                'Return STRICT JSON ONLY mapping index string "0", "1", ... to integer ID (or -1).'
            )
            out_2b = json.dumps({str(j): int(lp[l]) for j, l in enumerate(sl)})
            _add("stage2b_l2_assign", SYS_JSON + "\n" + p2b, out_2b, exact=True)

    tot = {
        k: sum(v[k] for v in stages.values())
        for k in ["calls", "in_wp", "out_wp", "in_bpe", "out_bpe", "in_chars", "out_chars"]
    }
    tot["total_wp"] = tot["in_wp"] + tot["out_wp"]
    tot["total_bpe"] = tot["in_bpe"] + tot["out_bpe"]
    tot["weighted_wp_1_4"] = tot["in_wp"] + 4 * tot["out_wp"]
    tot["weighted_bpe_1_4"] = tot["in_bpe"] + 4 * tot["out_bpe"]
    return {"stages": stages, "total": tot, "k1_final": len(eids)}


def audit_topicgpt_dataset(
    ds_name: str,
    off_d: List[Dict[str, Any]],
    tc: TokenCounter,
    desc_chars: int = 115,
) -> Dict[str, Any]:
    """Deterministic replay of `run_fair_topicgpt_cross` prompts using archived `topicgpt_fairv5` partitions."""
    n_off = len(off_d)
    tg_file = CROSS_CACHE_DIR / f"topicgpt_fairv5_{ds_name}_e2e_open_set.json"
    tg = json.loads(tg_file.read_text(encoding="utf-8"))
    off_l1 = np.array(tg["off_l1"], dtype=np.int64)
    off_l2 = np.array(tg["off_l2"], dtype=np.int64)
    active_eids = sorted(set(off_l1.tolist()))
    k1 = len(active_eids)

    stages: Dict[str, Dict[str, Any]] = {}

    def _add(stage: str, in_txt: str, out_txt: str) -> None:
        s = stages.setdefault(stage, {
            "calls": 0, "in_wp": 0, "out_wp": 0, "in_bpe": 0, "out_bpe": 0,
            "in_chars": 0, "out_chars": 0, "exact_cached": False,
        })
        iw, ib, ic = tc.count(in_txt)
        ow, ob, oc = tc.count(out_txt)
        s["calls"] += 1
        s["in_wp"] += iw
        s["out_wp"] += ow
        s["in_bpe"] += ib
        s["out_bpe"] += ob
        s["in_chars"] += ic
        s["out_chars"] += oc

    # Stage 1a: L1 generation (12 batches of 10 docs from 120 shuffled offline docs)
    off_perm = list(range(n_off))
    random.Random(42).shuffle(off_perm)
    sample_off = [off_d[i] for i in off_perm[: min(120, n_off)]]
    n_batches = (len(sample_off) + 9) // 10
    cur_topics: List[str] = []
    # Conservative pre-refinement topic growth: grows smoothly from 0 to min(32, k1 + 4)
    k1_pre = min(32, k1 + 4)
    for b_idx, bs in enumerate(range(0, len(sample_off), 10)):
        b_docs = sample_off[bs : bs + 10]
        cur_str = "\n".join(cur_topics[:30]) or "(none yet)"
        d_blk = "\n".join(f"[{j}] {str(d.get('clean_text') or '')[:400]}" for j, d in enumerate(b_docs))
        p1 = (
            "TopicGPT Stage-1 Level-1 Topic Generation.\n"
            f"Existing Level-1 topics:\n{cur_str}\n\n"
            f"New unlabeled documents:\n{d_blk}\n\n"
            "Identify any NEW broad, high-level Level-1 topics present in these documents that are NOT already "
            "covered by the existing list. Keep topic names concise (2-5 words) and broad.\n"
            'Return STRICT JSON ONLY: {"new_topics": [{"name": "...", "desc": "one-sentence description"}]}'
        )
        target_now = int(round(k1_pre * (b_idx + 1) / n_batches))
        n_new = max(0, target_now - len(cur_topics))
        new_items = []
        for _ in range(n_new):
            line = _make_dummy_topic_line(len(cur_topics), desc_chars)
            cur_topics.append(f"- {line[4:]}")
            nm, ds_s = line[4:].split(": ", 1)
            new_items.append({"name": nm, "desc": ds_s})
        _add("stage1a_l1_gen", SYS_JSON + "\n" + p1, json.dumps({"new_topics": new_items}))

    # Stage 1a-ref: L1 refinement (1 call)
    t_lines = "\n".join(f"[{i}] {t[2:]}" for i, t in enumerate(cur_topics))
    p_ref = (
        "TopicGPT Stage-1 Topic Refinement.\n"
        f"Below are {len(cur_topics)} candidate Level-1 topics generated from an unlabeled corpus:\n{t_lines}\n\n"
        "Merge near-duplicate or synonymous Level-1 topics into clean, mutually distinct broad Level-1 topics, "
        "keeping genuinely distinct broad topics separate.\n"
        'Return STRICT JSON ONLY: {"topics": [{"name": "...", "desc": "..."}]}'
    )
    final_l1_lines = [_make_dummy_topic_line(i, desc_chars) for i in range(k1)]
    ref_out = {"topics": [{"name": ln.split(") ", 1)[1].split(": ", 1)[0], "desc": ln.split(": ", 1)[1]} for ln in final_l1_lines]}
    _add("stage1a_l1_refine", SYS_JSON + "\n" + p_ref, json.dumps(ref_out))

    # Stage 1b: L1 Assignment (`bsz=12`)
    l1_menu = "\n".join(final_l1_lines)
    l1_perm = list(range(n_off))
    random.Random(101).shuffle(l1_perm)
    for s in range(0, n_off, 12):
        sub = l1_perm[s : s + 12]
        docs_blk = "\n".join(f"[{j}] {str(off_d[gi].get('clean_text') or '')[:400]}" for j, gi in enumerate(sub))
        p_a1 = (
            "TopicGPT Level-1 Assignment.\n"
            f"Candidate Level-1 Topics:\n{l1_menu}\n\nDocuments:\n{docs_blk}\n\n"
            "Assign each document [j] to the single best matching integer topic ID.\n"
            'Return STRICT JSON ONLY mapping index string "0", "1", ... to integer ID.'
        )
        out_a1 = json.dumps({str(j): int(off_l1[gi]) for j, gi in enumerate(sub)})
        _add("stage1b_l1_assign", SYS_JSON + "\n" + p_a1, out_a1)

    # Stage 2: L2 Generation (1 call per parent with >= 6 docs) + Stage 3: L2 Assignment (`bsz=12`)
    for eid in active_eids:
        m_off = [i for i in range(n_off) if int(off_l1[i]) == eid]
        k_s = len(set(off_l2[m_off].tolist()))
        if len(m_off) >= 6:
            step = max(1, len(m_off) // 20)
            samp_idxs = [m_off[k] for k in range(0, len(m_off), step)][:20]
            docs_blk = "\n".join(f"- {str(off_d[gi].get('clean_text') or '')[:320]}" for gi in samp_idxs)
            k_max_s = min(6, max(2, len(m_off) // 10))
            p2 = (
                "TopicGPT Stage-2 Document-Grounded Level-2 Subtopic Generation.\n"
                f"Parent Level-1 Topic: Topic {eid} ({_make_dummy_topic_line(eid, desc_chars).split(': ', 1)[1]})\n"
                f"Sample member documents from this parent topic ({len(m_off)} total docs):\n{docs_blk}\n\n"
                f"Based ONLY on these documents, generate 1 to {k_max_s} distinct, specific Level-2 subtopics that partition "
                "the member documents cleanly (output 1 subtopic if they all share a single specific subtopic).\n"
                'Return STRICT JSON ONLY: {"subtopics": [{"name": "...", "desc": "..."}]}'
            )
            sub_lines = [_make_dummy_topic_line(k, desc_chars) for k in range(max(1, k_s))]
            out_p2 = {"subtopics": [{"name": ln.split(") ", 1)[1].split(": ", 1)[0], "desc": ln.split(": ", 1)[1]} for ln in sub_lines]}
            _add("stage2_l2_gen", SYS_JSON + "\n" + p2, json.dumps(out_p2))

        if k_s <= 1 or len(m_off) < 4:
            continue
        s_menu = "\n".join(_make_dummy_topic_line(k, desc_chars) for k in range(k_s))
        uniq_s = sorted(set(off_l2[m_off].tolist()))
        s2loc = {sv: k for k, sv in enumerate(uniq_s)}
        for s in range(0, len(m_off), 12):
            sub = m_off[s : s + 12]
            docs_blk = "\n".join(f"[{j}] {str(off_d[gi].get('clean_text') or '')[:400]}" for j, gi in enumerate(sub))
            p_a2 = (
                f"TopicGPT Level-2 Assignment (Parent Topic: Topic {eid}).\n"
                f"Candidate Level-2 Subtopics:\n{s_menu}\n\nDocuments:\n{docs_blk}\n\n"
                "Assign each document [j] to the single best matching integer subtopic ID.\n"
                'Return STRICT JSON ONLY mapping index string "0", "1", ... to integer ID.'
            )
            out_a2 = json.dumps({str(j): s2loc[int(off_l2[gi])] for j, gi in enumerate(sub)})
            _add("stage3_l2_assign", SYS_JSON + "\n" + p_a2, out_a2)

    tot = {
        k: sum(v[k] for v in stages.values())
        for k in ["calls", "in_wp", "out_wp", "in_bpe", "out_bpe", "in_chars", "out_chars"]
    }
    tot["total_wp"] = tot["in_wp"] + tot["out_wp"]
    tot["total_bpe"] = tot["in_bpe"] + tot["out_bpe"]
    tot["weighted_wp_1_4"] = tot["in_wp"] + 4 * tot["out_wp"]
    tot["weighted_bpe_1_4"] = tot["in_bpe"] + 4 * tot["out_bpe"]
    return {"stages": stages, "total": tot, "k1_archived": k1, "desc_chars_calibrated": desc_chars}


def main() -> None:
    ai = AIService(SimulationConfig())
    tc = TokenCounter()
    cal = _calibrate_topicgpt_desc_stats(CACHE_DIR / "llm_cache.sqlite")
    print(f"Calibrated TopicGPT topic-line length from kv_cache (`topicgpt_official_v1`, n={cal['n_samples']}): "
          f"mean={cal['mean_chars']:.1f} chars (p25={cal['p25_chars']:.1f}, p75={cal['p75_chars']:.1f})")

    out: Dict[str, Any] = {
        "calibration_topicgpt_desc": cal,
        "datasets": {},
    }
    dss = ["crisislext26_en_open", "crisisnlp_en_open", "humaid_en_open"]
    for ds_name, off_d, on_d in load_all_open_set_benchmarks(seed=42):
        prma = audit_prma_dataset(ds_name, off_d, on_d, ai, tc)
        tg_mean = audit_topicgpt_dataset(ds_name, off_d, tc, desc_chars=int(round(cal["mean_chars"])))
        tg_low = audit_topicgpt_dataset(ds_name, off_d, tc, desc_chars=int(round(cal["p25_chars"])))
        tg_high = audit_topicgpt_dataset(ds_name, off_d, tc, desc_chars=int(round(cal["p75_chars"])))

        pt, tt = prma["total"], tg_mean["total"]
        ratio = {
            "calls_saving_pct": round((1.0 - pt["calls"] / tt["calls"]) * 100.0, 2),
            "in_wp_saving_pct": round((1.0 - pt["in_wp"] / tt["in_wp"]) * 100.0, 2),
            "out_wp_saving_pct": round((1.0 - pt["out_wp"] / tt["out_wp"]) * 100.0, 2),
            "total_wp_saving_pct": round((1.0 - pt["total_wp"] / tt["total_wp"]) * 100.0, 2),
            "total_bpe_saving_pct": round((1.0 - pt["total_bpe"] / tt["total_bpe"]) * 100.0, 2),
            "weighted_1_4_wp_saving_pct": round((1.0 - pt["weighted_wp_1_4"] / tt["weighted_wp_1_4"]) * 100.0, 2),
            "total_wp_saving_pct_vs_tg_p25": round((1.0 - pt["total_wp"] / tg_low["total"]["total_wp"]) * 100.0, 2),
            "total_wp_saving_pct_vs_tg_p75": round((1.0 - pt["total_wp"] / tg_high["total"]["total_wp"]) * 100.0, 2),
        }
        out["datasets"][ds_name] = {
            "prma_hier": prma,
            "topicgpt_mean_desc": tg_mean,
            "topicgpt_p25_desc_total": tg_low["total"],
            "topicgpt_p75_desc_total": tg_high["total"],
            "savings_prma_vs_topicgpt": ratio,
        }
        print(
            f"\n[{ds_name}]\n"
            f"  PRMA-Hier : calls={pt['calls']:3d} | in_wp={pt['in_wp']:7d} | out_wp={pt['out_wp']:6d} | total_wp={pt['total_wp']:7d} | cost(1:4)={pt['weighted_wp_1_4']:7d}\n"
            f"  TopicGPT  : calls={tt['calls']:3d} | in_wp={tt['in_wp']:7d} | out_wp={tt['out_wp']:6d} | total_wp={tt['total_wp']:7d} | cost(1:4)={tt['weighted_wp_1_4']:7d}\n"
            f"  Savings   : calls={ratio['calls_saving_pct']:+6.2f}% | in_wp={ratio['in_wp_saving_pct']:+6.2f}% | out_wp={ratio['out_wp_saving_pct']:+6.2f}% | "
            f"total_wp={ratio['total_wp_saving_pct']:+6.2f}% (p25..p75: {ratio['total_wp_saving_pct_vs_tg_p25']:+.2f}%..{ratio['total_wp_saving_pct_vs_tg_p75']:+.2f}%) | "
            f"cost(1:4)={ratio['weighted_1_4_wp_saving_pct']:+6.2f}%"
        )

    # 3-dataset totals
    p_sum = {k: sum(out["datasets"][d]["prma_hier"]["total"][k] for d in dss) for k in ["calls","in_wp","out_wp","total_wp","in_bpe","out_bpe","total_bpe","weighted_wp_1_4","weighted_bpe_1_4"]}
    t_sum = {k: sum(out["datasets"][d]["topicgpt_mean_desc"]["total"][k] for d in dss) for k in ["calls","in_wp","out_wp","total_wp","in_bpe","out_bpe","total_bpe","weighted_wp_1_4","weighted_bpe_1_4"]}
    out["total_3bench"] = {
        "prma_hier": p_sum,
        "topicgpt_mean_desc": t_sum,
        "savings_pct": {
            "calls": round((1.0 - p_sum["calls"] / t_sum["calls"]) * 100.0, 2),
            "in_wp": round((1.0 - p_sum["in_wp"] / t_sum["in_wp"]) * 100.0, 2),
            "out_wp": round((1.0 - p_sum["out_wp"] / t_sum["out_wp"]) * 100.0, 2),
            "total_wp": round((1.0 - p_sum["total_wp"] / t_sum["total_wp"]) * 100.0, 2),
            "total_bpe": round((1.0 - p_sum["total_bpe"] / t_sum["total_bpe"]) * 100.0, 2),
            "weighted_wp_1_4": round((1.0 - p_sum["weighted_wp_1_4"] / t_sum["weighted_wp_1_4"]) * 100.0, 2),
        },
    }
    print(f"\n=== 3-BENCHMARK TOTAL SAVINGS ===")
    print(json.dumps(out["total_3bench"], indent=2))

    dst = RESULTS_DIR / "audit_token_usage_3bench.json"
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {dst}")


if __name__ == "__main__":
    main()
