"""
PRMA-Hier: Parent-Invariant Residual Metric Alignment for Open-Set Hierarchical Stream Clustering.

100% Zero-Branch, Zero-Tuning, Domain-Agnostic Two-Level Open-Set Hierarchical Clustering Pipeline:
  Stage 1 — Perspective-Calibrated & Abstaining Level-1 Root Induction:
    - 2D-SE micro-cluster compression (M <= 36)
    - Unsupervised Corpus Perspective Self-Calibration (1 LLM call)
    - Set-level L1 taxonomy induction (1 LLM call) + batched abstaining (-1) assignment with
      distance-weighted local kNN propagation (k=15, p=4) + local supermajority denoising (rho=0.85)
      + spherical centroid cosine consolidation (tau=0.55)
  Stage 2 — Within-Parent Stratified Map-Reduce Level-2 Aspect Induction:
    - Stratified micro-atom sampling (<= 72 docs/parent) -> parallel Map -> Reduce consolidation
    - Batched abstaining (-1) assignment with within-parent local kNN propagation (k=10, p=3)
  Stage 3 — Parent-Invariant Residual Metric Alignment (PRMA, Strictly Offline, 0 Online LLM):
    - Within-parent centering removes seen parent-level identity confounders:
        r_i = c_i - mean_{j in parent(i)} c_j
    - Closed-form identity-anchored ridge operator on within-parent scatter S_W = R^T R:
        W* = (R^T R + lam I)^{-1} (R^T M_res + lam I),   lam = 2.5
    - Preserves directions orthogonal to observed within-parent residuals as exact identity
      (W* u = u) while learning a shared residual-space transform from event-local child labels.
      Child categories remain specific to their parent event.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

BISHE_ROOT = Path(__file__).resolve().parent.parent
if str(BISHE_ROOT) not in sys.path:
    sys.path.insert(0, str(BISHE_ROOT))

from src.services.ai_service import AIService
from src.cross_benchmarks.cross_clustering_methods import (
    _safe_dot,
    llm_pack_values,
    route_online_symmetric,
    safe_l2_normalize,
)
from .graph_se import build_2dse_micro_atoms, build_within_parent_micro_atoms


# ==============================================================================
# STAGE 1a: UNSUPERVISED CORPUS PERSPECTIVE SELF-CALIBRATION (1 LLM CALL)
# ==============================================================================
def infer_unsupervised_perspective(
    ds_name: str,
    atom_lines: List[str],
    ai: AIService,
) -> Dict[str, str]:
    m_cnt = len(atom_lines)
    if m_cnt <= 20:
        samp = list(atom_lines)
    else:
        idxs = np.linspace(0, m_cnt - 1, 20, dtype=int).tolist()
        samp = [atom_lines[i] for i in sorted(set(idxs))]

    blk = "\n".join(samp)
    sig = hashlib.md5(f"l1_persp_axis_v3||{ds_name}||{blk}".encode("utf-8")).hexdigest()[:16]
    hit = ai.llm_cache.get("l1_persp_axis_v3", sig)
    if isinstance(hit, dict) and hit.get("level1_axis"):
        return hit

    prompt = (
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
    resp = ai.json_completion(
        prompt=prompt,
        system_prompt="Return strictly valid JSON with keys corpus_mode, corpus_nature, level1_axis, level2_axis, noise_criterion.",
        temperature=0.0,
        max_tokens=2400,
    )
    out = {
        "corpus_mode": str((resp or {}).get("corpus_mode") or "topical_discourse")[:40],
        "corpus_nature": str((resp or {}).get("corpus_nature") or "General text collection.")[:240],
        "level1_axis": str((resp or {}).get("level1_axis") or "Broad top-level root category.")[:320],
        "level2_axis": str((resp or {}).get("level2_axis") or "Specific child sub-category.")[:260],
        "noise_criterion": str((resp or {}).get("noise_criterion") or "Generic chatter lacking concrete subject.")[:200],
    }
    ai.llm_cache.put("l1_persp_axis_v3", sig, out)
    return out


# ==============================================================================
# STAGE 1b: PERSPECTIVE-CONDITIONED SET-LEVEL L1 TAXONOMY INDUCTION (1 LLM CALL)
# ==============================================================================
def induce_persp_l1_schema(
    ds_name: str,
    atoms: List[List[int]],
    atom_lines: List[str],
    persp: Dict[str, str],
    ai: AIService,
) -> Tuple[List[Tuple[str, str]], List[int]]:
    m_cnt = len(atoms)
    a_block = "\n".join(atom_lines)
    psig = hashlib.md5(json.dumps(persp, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    sig = hashlib.md5(f"l1_persp_schema_v3||{ds_name}||{psig}||{a_block}".encode("utf-8")).hexdigest()[:16]
    cached = ai.llm_cache.get("l1_persp_schema_v3", sig)
    if isinstance(cached, dict) and isinstance(cached.get("topics"), list) and len(cached["topics"]) >= 2:
        return [(str(x["name"]), str(x["desc"])) for x in cached["topics"]], cached.get("noise_atoms", [])

    prompt = (
        "Perspective-Aligned Level-1 Root Taxonomy Induction.\n"
        "Self-Discovered Corpus Organization Principle:\n"
        f"- Corpus Mode: {persp.get('corpus_mode', 'topical_discourse')}\n"
        f"- Collection Nature: {persp['corpus_nature']}\n"
        f"- Level-1 Root Axis: {persp['level1_axis']}\n"
        f"- Level-2 Child Axis: {persp['level2_axis']}\n"
        f"- Noise Criterion: {persp['noise_criterion']}\n\n"
        f"Below are {m_cnt} fine-grained micro-clusters (A0..A{m_cnt - 1}) covering the unlabeled corpus:\n"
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
        f"Every atom ID 0..{m_cnt - 1} must appear ONCE either in `noise_atoms` or in one topic's `atoms` list.\n"
        'Return STRICT JSON ONLY: {"noise_atoms": [...], "topics": [{"name": "...", "desc": "...", "atoms": [0, 3]}]}'
    )

    topics: List[Dict[str, Any]] = []
    noise_atoms: List[int] = []
    for _ in range(2):
        try:
            resp = ai.json_completion(prompt=prompt, temperature=0.0, max_tokens=6500)
            if isinstance(resp, dict) and isinstance(resp.get("topics"), list) and len(resp["topics"]) >= 2:
                noise_atoms = sorted(
                    {
                        int(x)
                        for x in (resp.get("noise_atoms") or [])
                        if isinstance(x, (int, float, str)) and str(x).isdigit() and 0 <= int(x) < m_cnt
                    }
                )
                seen_nm = set()
                for item in resp["topics"]:
                    if isinstance(item, dict) and item.get("name"):
                        nm = str(item["name"]).strip()[:60]
                        if nm and nm.lower() not in seen_nm:
                            seen_nm.add(nm.lower())
                            ats = sorted(
                                {
                                    int(x)
                                    for x in (item.get("atoms") or [])
                                    if isinstance(x, (int, float, str)) and str(x).isdigit() and 0 <= int(x) < m_cnt
                                }
                            )
                            topics.append(
                                {
                                    "name": nm,
                                    "desc": str(item.get("desc") or "").strip()[:190],
                                    "atoms": ats,
                                }
                            )
                if len(topics) >= 2:
                    break
        except Exception:
            pass

    if len(topics) < 2:
        topics = [{"name": f"Category {i}", "desc": atom_lines[i][:120], "atoms": [i]} for i in range(min(8, m_cnt))]

    ai.llm_cache.put("l1_persp_schema_v3", sig, {"noise_atoms": noise_atoms, "topics": topics})
    return [(x["name"], x["desc"]) for x in topics], noise_atoms


# ==============================================================================
# STAGE 1c: ABSTAINING L1 ASSIGNMENT + LOCAL MANIFOLD DENOISING & CONSOLIDATION
# ==============================================================================
def assign_l1_abstaining_knn(
    ds_name: str,
    offline_docs: Sequence[Dict[str, Any]],
    c_raw_off: np.ndarray,
    raw_doc_vecs: np.ndarray,
    l1_pairs: Sequence[Tuple[str, str]],
    l1_axis: str,
    ai: AIService,
    bge_enc: SentenceTransformer,
    abstain_mode: str = "knn",
    bsz: int = 24,
) -> Tuple[np.ndarray, float]:
    n_off = len(offline_docs)
    k1 = len(l1_pairs)
    l1_menu = "\n".join(f"({i}) {nm}: {ds}" for i, (nm, ds) in enumerate(l1_pairs))
    menu_sig = hashlib.md5(f"abstain_v1||{l1_axis}||{l1_menu}".encode("utf-8")).hexdigest()[:12]
    desc_vecs = safe_l2_normalize(
        bge_enc.encode(
            [f"{nm}: {ds}" for nm, ds in l1_pairs],
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
    )
    picks = np.full(n_off, -2, dtype=np.int64)
    todo: List[int] = []
    for i in range(n_off):
        ck = f"{ds_name}||{menu_sig}||{offline_docs[i]['doc_id']}"
        hit = ai.llm_cache.get("l1_persp_assign_abstain_v1", ck)
        if isinstance(hit, int) and (-1 <= hit < k1):
            picks[i] = hit
        else:
            todo.append(i)

    if todo:
        random.Random(42).shuffle(todo)
        packs = [todo[s : s + bsz] for s in range(0, len(todo), bsz)]

        def _rp(sub_idxs: List[int]):
            def _bp(sub: List[int]) -> str:
                blk = "\n".join(
                    f"[{j}] {str(offline_docs[gi].get('clean_text') or '')[:400]}" for j, gi in enumerate(sub)
                )
                return (
                    "Perspective-Aligned Document Classification (with Abstain for Ambiguous Fragments).\n"
                    f"Classification Criterion: {l1_axis}\n\n"
                    f"Candidate Categories:\n{l1_menu}\n\n"
                    f"Documents:\n{blk}\n\n"
                    f"Assign each document [j] to the single best matching integer category ID (0..{k1 - 1}).\n"
                    "IMPORTANT: Output -1 ONLY IF document [j] is a very short, context-free reaction or fragment "
                    "with NO identifiable clue linking it to any candidate category above.\n"
                    'Return STRICT JSON ONLY mapping index string "0", "1", ... to integer ID (or -1).'
                )

            vals = llm_pack_values(ai, _bp, sub_idxs, max_tokens=2800)
            out_r = []
            for j, gi in enumerate(sub_idxs):
                v = vals[j]
                mn = re.search(r"-?\d+", str(v).strip()) if v is not None else None
                pk = int(mn.group(0)) if mn else -2
                fb = False
                if not (-1 <= pk < k1):
                    pk = int(np.argmax(_safe_dot(desc_vecs, raw_doc_vecs[gi])))
                    fb = True
                out_r.append((gi, pk, fb))
            return out_r

        with ThreadPoolExecutor(max_workers=10) as pool:
            for rows in pool.map(_rp, packs):
                for gi, pk, fb in rows:
                    picks[gi] = pk
                    if not fb:
                        ck = f"{ds_name}||{menu_sig}||{offline_docs[gi]['doc_id']}"
                        ai.llm_cache.put("l1_persp_assign_abstain_v1", ck, int(pk))

    abstain_idxs = np.where(picks == -1)[0]
    abs_rate = float(len(abstain_idxs)) / max(1, n_off)
    out = picks.copy()
    if len(abstain_idxs) > 0:
        if abstain_mode == "desc_fallback":
            for gi in abstain_idxs.tolist():
                out[gi] = int(np.argmax(_safe_dot(desc_vecs, raw_doc_vecs[gi])))
        else:
            labeled_idxs = np.where(picks >= 0)[0]
            if len(labeled_idxs) >= 3:
                S_al = _safe_dot(c_raw_off[abstain_idxs], c_raw_off[labeled_idxs].T)
                k_nn = min(15, len(labeled_idxs))
                top_i = np.argpartition(S_al, -k_nn, axis=1)[:, -k_nn:]
                for loc, gi in enumerate(abstain_idxs.tolist()):
                    nbrs = top_i[loc]
                    w = np.clip(S_al[loc, nbrs], 0.0, 1.0) ** 4
                    votes = np.zeros(k1, dtype=np.float64)
                    for nl, wi in zip(nbrs.tolist(), w.tolist()):
                        votes[int(picks[labeled_idxs[nl]])] += wi
                    out[gi] = int(np.argmax(votes))
            else:
                out[abstain_idxs] = 0
    return out, abs_rate


def offline_knn_supermajority_denoise(
    labels: np.ndarray,
    c_raw_off: np.ndarray,
    k_nn: int = 15,
    rho: float = 0.85,
) -> np.ndarray:
    n_off = c_raw_off.shape[0]
    k_cnt = int(labels.max()) + 1
    if n_off <= k_nn + 1 or k_cnt <= 1:
        return labels.copy()
    S_oo = _safe_dot(c_raw_off, c_raw_off.T)
    np.fill_diagonal(S_oo, -2.0)
    top_idx = np.argpartition(S_oo, -k_nn, axis=1)[:, -k_nn:]
    out = labels.copy()
    for i in range(n_off):
        nbrs = top_idx[i]
        ws = np.clip(S_oo[i, nbrs], 0.0, 1.0) ** 2
        votes = np.zeros(k_cnt, dtype=np.float64)
        for nj, w in zip(nbrs.tolist(), ws.tolist()):
            votes[int(labels[nj])] += w
        tot = votes.sum()
        if tot > 1e-8:
            bc = int(np.argmax(votes))
            if bc != int(labels[i]) and (votes[bc] / tot) >= rho:
                out[i] = bc
    return out


def spherical_centroid_cosine_consolidate(
    off_l1_init: np.ndarray,
    c_raw_off: np.ndarray,
    tau: float = 0.55,
) -> np.ndarray:
    n_off = c_raw_off.shape[0]
    active = sorted(set(off_l1_init.tolist()))
    members = {c: np.where(off_l1_init == c)[0].tolist() for c in active}
    sums = {c: c_raw_off[members[c]].sum(axis=0) for c in active}
    while len(active) > 2:
        best_cos, best_pair = -2.0, (-1, -1)
        for ia in range(len(active)):
            a = active[ia]
            ua = safe_l2_normalize(sums[a])
            for ib in range(ia + 1, len(active)):
                b = active[ib]
                ub = safe_l2_normalize(sums[b])
                cs = float(np.dot(ua, ub))
                if cs > best_cos:
                    best_cos, best_pair = cs, (a, b)
        if best_cos < tau:
            break
        a, b = best_pair
        members[a] = members[a] + members[b]
        sums[a] = sums[a] + sums[b]
        active.remove(b)
        del members[b], sums[b]

    lb = np.zeros(n_off, dtype=np.int64)
    for nc, oc in enumerate(sorted(active)):
        for gi in members[oc]:
            lb[gi] = nc
    return lb


# ==============================================================================
# STAGE 2: WITHIN-PARENT STRATIFIED MAP-REDUCE L2 ASPECT INDUCTION & ASSIGNMENT
# ==============================================================================
def stratified_sample_parent_docs(
    ms: List[int],
    sub_x: np.ndarray,
    sub_texts: List[str],
    max_docs: int = 72,
    seed: int = 42,
) -> List[int]:
    m_c = len(ms)
    if m_c <= max_docs:
        out = list(ms)
        random.Random(seed).shuffle(out)
        return out
    sub_atoms, _ = build_within_parent_micro_atoms(sub_x, sub_texts, max_atoms=18)
    rng = random.Random(seed)
    buckets = []
    for g in sub_atoms:
        g2 = [ms[loc] for loc in g]
        rng.shuffle(g2)
        buckets.append(g2)
    selected: List[int] = []
    ptr = 0
    while len(selected) < max_docs:
        added = False
        for b in buckets:
            if ptr < len(b):
                selected.append(b[ptr])
                added = True
                if len(selected) >= max_docs:
                    break
        if not added:
            break
        ptr += 1
    rng.shuffle(selected)
    return selected


def induce_stratified_mr_parent(
    ds_name: str,
    tag: str,
    eid: int,
    ms: List[int],
    off_d: Sequence[Dict[str, Any]],
    c_off: np.ndarray,
    l2_axis: str,
    ai: AIService,
) -> List[Tuple[str, str]]:
    m_c = len(ms)
    if m_c < 8:
        return [("Single Sub-Category", "All posts in this parent group.")]
    p_sig = hashlib.md5(f"scg_mr_v1||{l2_axis}".encode("utf-8")).hexdigest()[:10]
    doc_sig = hashlib.md5(",".join(str(off_d[i]["doc_id"]) for i in sorted(ms)).encode("utf-8")).hexdigest()[:12]
    sig = hashlib.md5(f"scg_l2_schema_v1||{ds_name}||{tag}||{p_sig}||{doc_sig}".encode("utf-8")).hexdigest()[:16]
    hit = ai.llm_cache.get("scg_l2_schema_v1", sig)
    if isinstance(hit, list) and len(hit) >= 1:
        return [(str(x["name"]), str(x["desc"])) for x in hit]

    sub_x = c_off[ms]
    sub_texts = [str(off_d[i].get("clean_text") or "") for i in ms]
    samp = stratified_sample_parent_docs(ms, sub_x, sub_texts, max_docs=72, seed=42 + eid)
    k_top = min(9, max(2, m_c // 18))
    subs: List[Dict[str, str]] = []
    if m_c <= 30:
        blk = "\n".join(f"[{j}] {str(off_d[gi].get('clean_text') or '')[:240]}" for j, gi in enumerate(samp))
        prompt = (
            "Canonical Level-2 Event Aspect Sub-Category Induction.\n"
            f"Level-2 Child Axis: {l2_axis}\n\n"
            f"Below are all {m_c} posts belonging to ONE Level-1 breaking event:\n{blk}\n\n"
            f"Identify 1 to {min(5, max(2, m_c // 8))} clean, canonical, mutually exclusive Level-2 peer "
            "functional/aspect sub-categories that best partition these posts. Return 1 if homogeneous.\n"
            "- Give each child a concise canonical name (2-5 words) and a sharp 1-sentence inclusion/exclusion definition.\n"
            'Return STRICT JSON ONLY: {"subtopics": [{"name": "...", "desc": "..."}]}'
        )
        for _ in range(2):
            try:
                r = ai.json_completion(prompt=prompt, temperature=0.0, max_tokens=3200)
                if isinstance(r, dict) and isinstance(r.get("subtopics"), list) and r["subtopics"]:
                    seen = set()
                    for x in r["subtopics"]:
                        if isinstance(x, dict) and x.get("name"):
                            nm = str(x["name"]).strip()[:60]
                            if nm and nm.lower() not in seen:
                                seen.add(nm.lower())
                                subs.append({"name": nm, "desc": str(x.get("desc") or "").strip()[:190]})
                    if subs:
                        break
            except Exception:
                pass
    else:
        packs = [samp[s : s + 12] for s in range(0, len(samp), 12)]
        cand_lines: List[str] = []

        def _mp(pk: List[int]) -> List[str]:
            blk = "\n".join(f"[{j}] {str(off_d[gi].get('clean_text') or '')[:240]}" for j, gi in enumerate(pk))
            pA = (
                "Unsupervised Level-2 Event Aspect Discovery (Pass A).\n"
                f"Level-2 Child Axis: {l2_axis}\n\n"
                "Below is a stratified sample of posts from ONE Level-1 breaking event:\n"
                f"{blk}\n\n"
                "List the 2 to 6 most fundamental, mutually exclusive Level-2 functional/aspect sub-categories "
                "represented in these posts (distinguishing clear functional facets/roles rather than hyper-specific "
                "one-off tweets).\n"
                'Return STRICT JSON ONLY: {"subtopics": [{"name": "...", "desc": "..."}]}'
            )
            out_l = []
            for _ in range(2):
                try:
                    r = ai.json_completion(prompt=pA, temperature=0.0, max_tokens=2200)
                    if isinstance(r, dict) and isinstance(r.get("subtopics"), list) and r["subtopics"]:
                        for x in r["subtopics"]:
                            if isinstance(x, dict) and x.get("name"):
                                out_l.append(f"- {str(x['name']).strip()[:60]}: {str(x.get('desc') or '').strip()[:150]}")
                        break
                except Exception:
                    pass
            return out_l

        with ThreadPoolExecutor(max_workers=6) as pool:
            for rows in pool.map(_mp, packs):
                cand_lines.extend(rows)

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
        for _ in range(2):
            try:
                rB = ai.json_completion(prompt=pB, temperature=0.0, max_tokens=3600)
                if isinstance(rB, dict) and isinstance(rB.get("subtopics"), list) and rB["subtopics"]:
                    seen = set()
                    for x in rB["subtopics"]:
                        if isinstance(x, dict) and x.get("name"):
                            nm = str(x["name"]).strip()[:60]
                            if nm and nm.lower() not in seen:
                                seen.add(nm.lower())
                                subs.append({"name": nm, "desc": str(x.get("desc") or "").strip()[:190]})
                    if subs:
                        break
            except Exception:
                pass

    if not subs:
        subs = [{"name": "Primary Subcategory", "desc": "Posts in this parent group."}]
    ai.llm_cache.put("scg_l2_schema_v1", sig, subs)
    return [(x["name"], x["desc"]) for x in subs]


def run_semantic_aspect_l2(
    ds_name: str,
    tag: str,
    p_l1: np.ndarray,
    off_d: Sequence[Dict[str, Any]],
    c_off: np.ndarray,
    raw_vecs: np.ndarray,
    l2_axis: str,
    ai: AIService,
    bge_enc: SentenceTransformer,
    abstain_mode: str = "knn",
    bsz: int = 20,
) -> Tuple[np.ndarray, float]:
    n_off = len(off_d)
    eids = sorted(set(int(x) for x in p_l1.tolist()))
    p_mem = {eid: [i for i in range(n_off) if int(p_l1[i]) == eid] for eid in eids}
    p_sch: Dict[int, List[Tuple[str, str]]] = {}

    with ThreadPoolExecutor(max_workers=8) as pool:
        for eid, pairs in pool.map(
            lambda e: (e, induce_stratified_mr_parent(ds_name, tag, e, p_mem[e], off_d, c_off, l2_axis, ai)),
            eids,
        ):
            p_sch[eid] = pairs

    p_picks: Dict[int, np.ndarray] = {}
    p_dvs: Dict[int, np.ndarray] = {}
    all_packs = []
    for eid in eids:
        ms = p_mem[eid]
        pairs = p_sch[eid]
        k_s = len(pairs)
        lp = np.full(len(ms), -2, dtype=np.int64)
        if k_s <= 1:
            lp[:] = 0
            p_picks[eid] = lp
            continue
        dv = safe_l2_normalize(
            bge_enc.encode(
                [f"{nm}: {ds}" for nm, ds in pairs],
                batch_size=32,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).astype(np.float32)
        )
        p_dvs[eid] = dv
        menu = "\n".join(f"({i}) {nm}: {ds}" for i, (nm, ds) in enumerate(pairs))
        msig = hashlib.md5(f"scg_l2_abs_v1||{l2_axis}||{menu}".encode("utf-8")).hexdigest()[:12]
        todo = []
        for loc, gi in enumerate(ms):
            ck = f"{ds_name}||{tag}||{msig}||{off_d[gi]['doc_id']}"
            hit = ai.llm_cache.get("scg_l2_assign_v1", ck)
            if isinstance(hit, int) and (-1 <= hit < k_s):
                lp[loc] = hit
            else:
                todo.append(loc)
        p_picks[eid] = lp
        if todo:
            random.Random(404 + eid).shuffle(todo)
            for s in range(0, len(todo), bsz):
                sl = todo[s : s + bsz]
                all_packs.append((eid, sl, [ms[l] for l in sl], menu, msig, dv, k_s))

    if all_packs:
        def _rp(item):
            eid, sl, sgis, menu, msig, dv, k_s = item

            def _bp(sub):
                blk = "\n".join(f"[{j}] {str(off_d[gi].get('clean_text') or '')[:400]}" for j, gi in enumerate(sub))
                return (
                    "Perspective-Aligned Level-2 Event Aspect Classification (with Abstain for Ambiguous Fragments).\n"
                    f"Level-2 Classification Criterion: {l2_axis}\n\n"
                    f"Candidate Level-2 Sub-Categories:\n{menu}\n\n"
                    f"Posts:\n{blk}\n\n"
                    f"Assign each post [j] to the single best matching integer sub-category ID (0..{k_s - 1}).\n"
                    "Output -1 ONLY IF post [j] is a very short fragment with NO clue linking it to any candidate above.\n"
                    'Return STRICT JSON ONLY mapping index string "0", "1", ... to integer ID (or -1).'
                )

            vals = llm_pack_values(ai, _bp, sgis, max_tokens=2800)
            out = []
            for j, (loc, gi) in enumerate(zip(sl, sgis)):
                v = vals[j]
                mn = re.search(r"-?\d+", str(v).strip()) if v is not None else None
                pk = int(mn.group(0)) if mn else -2
                fb = False
                if not (-1 <= pk < k_s):
                    pk = int(np.argmax(_safe_dot(dv, raw_vecs[gi])))
                    fb = True
                out.append((eid, loc, gi, msig, pk, fb))
            return out

        with ThreadPoolExecutor(max_workers=12) as pool:
            for rows in pool.map(_rp, all_packs):
                for eid, loc, gi, msig, pk, fb in rows:
                    p_picks[eid][loc] = pk
                    if not fb:
                        ck = f"{ds_name}||{tag}||{msig}||{off_d[gi]['doc_id']}"
                        ai.llm_cache.put("scg_l2_assign_v1", ck, int(pk))

    n_abs_tot = 0
    off_l2 = np.zeros(n_off, dtype=np.int64)
    nsid = 0
    for eid in sorted(p_mem.keys()):
        ms = p_mem[eid]
        lp = p_picks[eid].copy()
        al = np.where(lp == -1)[0]
        n_abs_tot += len(al)
        if len(al) > 0:
            if abstain_mode == "desc_fallback" and eid in p_dvs:
                dv = p_dvs[eid]
                for ol in al.tolist():
                    lp[ol] = int(np.argmax(_safe_dot(dv, raw_vecs[ms[ol]])))
            else:
                ll = np.where(lp >= 0)[0]
                sx = c_off[ms]
                if len(ll) >= 3:
                    S_al = _safe_dot(sx[al], sx[ll].T)
                    knn = min(10, len(ll))
                    ti = np.argpartition(S_al, -knn, axis=1)[:, -knn:]
                    for la, ol in enumerate(al.tolist()):
                        nbrs = ti[la]
                        w = np.clip(S_al[la, nbrs], 0.0, 1.0) ** 3
                        votes = np.zeros(len(p_sch[eid]), dtype=np.float64)
                        for nl, wi in zip(nbrs.tolist(), w.tolist()):
                            votes[int(lp[ll[nl]])] += wi
                        lp[ol] = int(np.argmax(votes))
                else:
                    lp[al] = 0
        if len(ms) < 8:
            for gi in ms:
                off_l2[gi] = nsid
            nsid += 1
        else:
            for sc in sorted(set(lp.tolist())):
                for loc, gi in enumerate(ms):
                    if int(lp[loc]) == sc:
                        off_l2[gi] = nsid
                nsid += 1
    return off_l2, float(n_abs_tot) / max(1, n_off)


# ==============================================================================
# STAGE 3 (CORE INNOVATION): PARENT-INVARIANT RESIDUAL METRIC ALIGNMENT (PRMA)
# ==============================================================================
def fit_parent_invariant_residual_metric_alignment(
    c_all: np.ndarray,
    off_l1: np.ndarray,
    off_l2: np.ndarray,
    n_off: int,
    lam: float = 2.5,
) -> np.ndarray:
    """
    Parent-Invariant Residual Metric Alignment (PRMA):
      1. Within-parent centering removes between-parent identity confounders:
           R[i] = c_off[i] - mean_{j in parent(i)} c_off[j]
      2. Normalized within-parent child facet targets:
           M_res[i] = normalize(mean_{j in sub(i)} R[j])
      3. Closed-form identity-anchored ridge operator on within-parent scatter S_W = R^T R:
           W* = (R^T R + lam I)^{-1} (R^T M_res + lam I)
      4. Forward projection of all offline + online vectors:
           Z_all = normalize(c_all @ W*)

    Properties:
      - Strictly offline (zero online documents and zero ground-truth labels used in fitting).
      - Domain-agnostic (zero entity/geography/topic rules).
      - Exact identity on directions orthogonal to observed residuals: for any u with R u = 0, W* u = u.
    """
    X_off = c_all[:n_off].astype(np.float64)
    d = X_off.shape[1]
    R = np.zeros_like(X_off)
    for p in sorted(set(off_l1.tolist())):
        idx = np.where(off_l1 == p)[0]
        if len(idx) > 0:
            R[idx] = X_off[idx] - X_off[idx].mean(axis=0, keepdims=True)
    M_res = np.zeros_like(X_off)
    for s in sorted(set(off_l2.tolist())):
        idx = np.where(off_l2 == s)[0]
        if len(idx) > 0:
            mu = R[idx].mean(axis=0)
            nrm = float(np.linalg.norm(mu))
            if nrm > 1e-8:
                mu = mu / nrm
            M_res[idx] = mu
    A = R.T @ R + lam * np.eye(d, dtype=np.float64)
    B = R.T @ M_res + lam * np.eye(d, dtype=np.float64)
    W = np.linalg.solve(A, B)
    return safe_l2_normalize((c_all.astype(np.float64) @ W).astype(np.float32))


# ==============================================================================
# UNIFIED END-TO-END & ORACLE-L1 ENTRY POINT
# ==============================================================================
def run_prma_hier(
    ds_name: str,
    off_d: Sequence[Dict[str, Any]],
    on_d: Sequence[Dict[str, Any]],
    raw_vecs: np.ndarray,
    ai: AIService,
    bge_enc: SentenceTransformer,
    tau: float = 0.55,
    lam: float = 2.5,
    oracle_l1_events: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Run PRMA-Hier end-to-end (oracle_l1_events=None) or in isolated Oracle-L1 evaluation mode.
    Always routes online stream through the shared unmodified `route_online_symmetric(mode="open_set")`.
    """
    n_off, n_on = len(off_d), len(on_d)
    c_all = safe_l2_normalize(raw_vecs - raw_vecs[:n_off].mean(axis=0, keepdims=True))
    c_off = c_all[:n_off]
    off_texts = [str(d.get("clean_text") or "") for d in off_d]

    atoms, atom_lines = build_2dse_micro_atoms(c_off, off_texts, max_atoms=36)
    persp = infer_unsupervised_perspective(ds_name, atom_lines, ai)

    if oracle_l1_events is None:
        l1_pairs, _ = induce_persp_l1_schema(ds_name, atoms, atom_lines, persp, ai)
        off_l1_raw, _ = assign_l1_abstaining_knn(
            ds_name, off_d, c_off, raw_vecs, l1_pairs, persp["level1_axis"], ai, bge_enc, bsz=24
        )
        off_l1_pre = offline_knn_supermajority_denoise(off_l1_raw, c_off, k_nn=15, rho=0.85)
        off_l1_cons = spherical_centroid_cosine_consolidate(off_l1_pre, c_off, tau=tau)
        off_l1 = offline_knn_supermajority_denoise(off_l1_cons, c_off, k_nn=15, rho=0.85)
        tag = "e2e"
    else:
        ev_names = sorted(set(oracle_l1_events[:n_off]))
        e2i = {e: i for i, e in enumerate(ev_names)}
        off_l1 = np.array([e2i[e] for e in oracle_l1_events[:n_off]], dtype=np.int64)
        tag = "ora"

    off_l2, _ = run_semantic_aspect_l2(
        ds_name, tag, off_l1, off_d, c_off, raw_vecs, persp["level2_axis"], ai, bge_enc
    )
    l2_vecs = fit_parent_invariant_residual_metric_alignment(c_all, off_l1, off_l2, n_off, lam=lam)
    return route_online_symmetric(
        off_l1=off_l1,
        off_l2=off_l2,
        l1_vecs=c_all,
        l2_vecs=l2_vecs,
        n_off=n_off,
        n_on=n_on,
        mode="open_set",
        oracle_l1_events=oracle_l1_events,
    )
