"""
Fine-Grained 9-Variant Step-by-Step Ablation Runner for PRMA-Hier
across `CrisisLexT26_en_open`, `CrisisNLP_en_open`, and `HumAID_en_open`.

Variants:
  - `Full`               : Complete PRMA-Hier (tau=0.55, lam=2.5)
  - `A1_no_persp`        : w/o Unsupervised Perspective Self-Calibration
  - `A2_no_2dse_atoms`   : w/o 2D-SE micro-cluster compression (72 random raw tweets)
  - `A3_no_l1_abstain`   : w/o L1 abstain local kNN propagation (direct description cosine fallback)
  - `A4_no_l1_denoise`   : w/o L1 85% kNN supermajority denoising
  - `A5_no_l1_cosmerge`  : w/o L1 spherical centroid cosine consolidation (tau=0.55)
  - `A6_no_l2_strat_mr`  : w/o L2 stratified Map-Reduce (20 random tweets single-pass induction)
  - `A7_no_l2_abstain`   : w/o L2 abstain within-parent kNN propagation
  - `A8_no_within_iasma` : w/o PRMA (raw centered BGE routing)
  - `A9_global_iasma`    : Global metric alignment WITHOUT within-parent centering (no confounder removal)

Usage:
  python -m open_set_hier_prma.run_ablation
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time
import warnings
from typing import Any, Dict, List, Sequence, Tuple

warnings.filterwarnings("ignore")
import numpy as np
from sentence_transformers import SentenceTransformer

BISHE_ROOT = Path(__file__).resolve().parent.parent
if str(BISHE_ROOT) not in sys.path:
    sys.path.insert(0, str(BISHE_ROOT))

from src.config import SimulationConfig
from src.services.ai_service import AIService
from src.cross_benchmarks.build_cross_datasets import preencode_clustering_dataset
from src.cross_benchmarks.cross_clustering_methods import (
    _safe_dot,
    llm_pack_values,
    route_online_symmetric,
    safe_l2_normalize,
)
from src.standalone_pheme.metrics_3level import evaluate_three_level_results
from open_set_hier_prma.datasets import load_all_open_set_benchmarks
from open_set_hier_prma.graph_se import build_2dse_micro_atoms
from open_set_hier_prma.prma_hier import (
    assign_l1_abstaining_knn,
    fit_parent_invariant_residual_metric_alignment,
    induce_persp_l1_schema,
    induce_stratified_mr_parent,
    infer_unsupervised_perspective,
    offline_knn_supermajority_denoise,
    run_semantic_aspect_l2,
    spherical_centroid_cosine_consolidate,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def fit_global_metric_alignment_no_centering(
    c_all: np.ndarray,
    off_l2: np.ndarray,
    n_off: int,
    lam: float = 2.5,
) -> np.ndarray:
    """A9: Global identity-anchored ridge alignment WITHOUT subtracting parent event means."""
    X_off = c_all[:n_off].astype(np.float64)
    d = X_off.shape[1]
    M_off = np.zeros_like(X_off)
    for s in sorted(set(off_l2.tolist())):
        idx = np.where(off_l2 == s)[0]
        if len(idx) > 0:
            mu = X_off[idx].mean(axis=0)
            nrm = float(np.linalg.norm(mu))
            if nrm > 1e-8:
                mu = mu / nrm
            M_off[idx] = mu
    A = X_off.T @ X_off + lam * np.eye(d, dtype=np.float64)
    B = X_off.T @ M_off + lam * np.eye(d, dtype=np.float64)
    W = np.linalg.solve(A, B)
    return safe_l2_normalize((c_all.astype(np.float64) @ W).astype(np.float32))


def induce_uncalibrated_l1_schema(ds_name: str, atom_lines: List[str], ai: AIService) -> List[Tuple[str, str]]:
    a_block = "\n".join(atom_lines)
    sig = hashlib.md5(f"ab_nopersp_l1_v1||{ds_name}||{a_block}".encode("utf-8")).hexdigest()[:16]
    hit = ai.llm_cache.get("ab_nopersp_l1_v1", sig)
    if isinstance(hit, list) and len(hit) >= 2:
        return [(str(x["name"]), str(x["desc"])) for x in hit]
    prompt = (
        "Unsupervised Top-Level Topic Taxonomy Induction.\n"
        f"Below are {len(atom_lines)} micro-clusters (A0..A{len(atom_lines)-1}) extracted from an unlabeled text corpus:\n"
        f"{a_block}\n\n"
        "Group these micro-clusters into clean, mutually exclusive top-level topic categories.\n"
        "Give each category a concise name (2-5 words) and a 1-sentence description.\n"
        'Return STRICT JSON ONLY: {"topics": [{"name": "...", "desc": "..."}]}'
    )
    topics = []
    for _ in range(2):
        try:
            r = ai.json_completion(prompt=prompt, temperature=0.0, max_tokens=4000)
            if isinstance(r, dict) and isinstance(r.get("topics"), list) and len(r["topics"]) >= 2:
                seen = set()
                for x in r["topics"]:
                    if isinstance(x, dict) and x.get("name"):
                        nm = str(x["name"]).strip()[:60]
                        if nm and nm.lower() not in seen:
                            seen.add(nm.lower())
                            topics.append({"name": nm, "desc": str(x.get("desc") or "").strip()[:190]})
                if len(topics) >= 2:
                    break
        except Exception:
            pass
    if len(topics) < 2:
        topics = [{"name": f"Topic {i}", "desc": atom_lines[i][:120]} for i in range(min(8, len(atom_lines)))]
    ai.llm_cache.put("ab_nopersp_l1_v1", sig, topics)
    return [(x["name"], x["desc"]) for x in topics]


def induce_raw_sample_l1_schema(
    ds_name: str, off_texts: Sequence[str], persp: Dict[str, str], ai: AIService, n_samp: int = 72
) -> List[Tuple[str, str]]:
    idxs = list(range(len(off_texts)))
    random.Random(42).shuffle(idxs)
    samp = sorted(idxs[: min(n_samp, len(idxs))])
    blk = "\n".join(f"[{j}] {off_texts[i][:160]}" for j, i in enumerate(samp))
    psig = hashlib.md5(json.dumps(persp, sort_keys=True).encode("utf-8")).hexdigest()[:10]
    sig = hashlib.md5(f"ab_no2dse_l1_v1||{ds_name}||{psig}||{blk}".encode("utf-8")).hexdigest()[:16]
    hit = ai.llm_cache.get("ab_no2dse_l1_v1", sig)
    if isinstance(hit, list) and len(hit) >= 2:
        return [(str(x["name"]), str(x["desc"])) for x in hit]
    prompt = (
        "Perspective-Aligned Level-1 Root Taxonomy Induction (from Random Sampled Posts).\n"
        f"- Corpus Mode: {persp.get('corpus_mode')}\n"
        f"- Level-1 Root Axis: {persp['level1_axis']}\n"
        f"- Noise Criterion: {persp['noise_criterion']}\n\n"
        f"Below are {len(samp)} randomly sampled posts from the unlabeled corpus:\n{blk}\n\n"
        "Construct a clean, mutually exclusive Level-1 root taxonomy strictly following the Level-1 Root Axis "
        "(ignoring generic context-free chatter). Give each root a concise name (2-5 words) and 1-sentence scope.\n"
        'Return STRICT JSON ONLY: {"topics": [{"name": "...", "desc": "..."}]}'
    )
    topics = []
    for _ in range(2):
        try:
            r = ai.json_completion(prompt=prompt, temperature=0.0, max_tokens=4500)
            if isinstance(r, dict) and isinstance(r.get("topics"), list) and len(r["topics"]) >= 2:
                seen = set()
                for x in r["topics"]:
                    if isinstance(x, dict) and x.get("name"):
                        nm = str(x["name"]).strip()[:60]
                        if nm and nm.lower() not in seen:
                            seen.add(nm.lower())
                            topics.append({"name": nm, "desc": str(x.get("desc") or "").strip()[:190]})
                if len(topics) >= 2:
                    break
        except Exception:
            pass
    if len(topics) < 2:
        topics = [{"name": "Event 0", "desc": "Primary"}, {"name": "Event 1", "desc": "Secondary"}]
    ai.llm_cache.put("ab_no2dse_l1_v1", sig, topics)
    return [(x["name"], x["desc"]) for x in topics]


def induce_singlepass_random20_parent(
    ds_name: str, tag: str, eid: int, ms: List[int], off_d: Sequence[Dict[str, Any]], l2_axis: str, ai: AIService
) -> List[Tuple[str, str]]:
    m_c = len(ms)
    if m_c < 8:
        return [("Single Sub-Category", "All posts in this parent group.")]
    p_sig = hashlib.md5(f"ab_rand20_v1||{l2_axis}".encode("utf-8")).hexdigest()[:10]
    doc_sig = hashlib.md5(",".join(str(off_d[i]["doc_id"]) for i in sorted(ms)).encode("utf-8")).hexdigest()[:12]
    sig = hashlib.md5(f"ab_l2_rand20_v1||{ds_name}||{tag}||{p_sig}||{doc_sig}".encode("utf-8")).hexdigest()[:16]
    hit = ai.llm_cache.get("ab_l2_rand20_v1", sig)
    if isinstance(hit, list) and len(hit) >= 1:
        return [(str(x["name"]), str(x["desc"])) for x in hit]
    shuf = list(ms)
    random.Random(42 + eid).shuffle(shuf)
    samp = shuf[: min(20, m_c)]
    k_top = min(9, max(2, m_c // 18))
    blk = "\n".join(f"[{j}] {str(off_d[gi].get('clean_text') or '')[:240]}" for j, gi in enumerate(samp))
    prompt = (
        "Level-2 Sub-Category Induction (from 20 Random Sampled Posts).\n"
        f"Level-2 Child Axis: {l2_axis}\n\n"
        f"Below are {len(samp)} randomly sampled posts from ONE Level-1 group ({m_c} total posts):\n{blk}\n\n"
        f"Identify 2 to {k_top} clean, mutually exclusive Level-2 sub-categories that partition this group.\n"
        'Return STRICT JSON ONLY: {"subtopics": [{"name": "...", "desc": "..."}]}'
    )
    subs = []
    for _ in range(2):
        try:
            r = ai.json_completion(prompt=prompt, temperature=0.0, max_tokens=2800)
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
    if not subs:
        subs = [{"name": "Primary Subcategory", "desc": "Posts in this group."}]
    ai.llm_cache.put("ab_l2_rand20_v1", sig, subs)
    return [(x["name"], x["desc"]) for x in subs]


def run_l2_rand20(
    ds_name: str,
    tag: str,
    p_l1: np.ndarray,
    off_d: Sequence[Dict[str, Any]],
    c_off: np.ndarray,
    raw_vecs: np.ndarray,
    l2_axis: str,
    ai: AIService,
    bge_enc: SentenceTransformer,
    bsz: int = 20,
) -> Tuple[np.ndarray, float]:
    n_off = len(off_d)
    eids = sorted(set(int(x) for x in p_l1.tolist()))
    p_mem = {eid: [i for i in range(n_off) if int(p_l1[i]) == eid] for eid in eids}
    p_sch = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for eid, pairs in pool.map(
            lambda e: (e, induce_singlepass_random20_parent(ds_name, tag, e, p_mem[e], off_d, l2_axis, ai)),
            eids,
        ):
            p_sch[eid] = pairs

    p_picks: Dict[int, np.ndarray] = {}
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
            bge_enc.encode([f"{nm}: {ds}" for nm, ds in pairs], batch_size=32, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        )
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

    n_abs = 0
    off_l2 = np.zeros(n_off, dtype=np.int64)
    nsid = 0
    for eid in sorted(p_mem.keys()):
        ms = p_mem[eid]
        lp = p_picks[eid].copy()
        al = np.where(lp == -1)[0]
        n_abs += len(al)
        if len(al) > 0:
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
        for sc in sorted(set(lp.tolist())):
            for loc, gi in enumerate(ms):
                if int(lp[loc]) == sc:
                    off_l2[gi] = nsid
            nsid += 1
    return off_l2, float(n_abs) / max(1, n_off)


def main() -> None:
    ai = AIService(SimulationConfig())
    bge_enc = SentenceTransformer("BAAI/bge-base-en-v1.5")

    out_path = RESULTS_DIR / "ablation_9variants_3bench.json"
    all_out: Dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    variants = [
        "Full",
        "A1_no_persp",
        "A2_no_2dse_atoms",
        "A3_no_l1_abstain",
        "A4_no_l1_denoise",
        "A5_no_l1_cosmerge",
        "A6_no_l2_strat_mr",
        "A7_no_l2_abstain",
        "A8_no_within_iasma",
        "A9_global_iasma",
    ]

    GENERIC_L1 = "Broad top-level topic categories grouping generally related documents."
    GENERIC_L2 = "Fine-grained subtopic categories within each top-level category."

    for ds_name, off_d, on_d in load_all_open_set_benchmarks(seed=42):
        n_off, n_on = len(off_d), len(on_d)
        rep = preencode_clustering_dataset(ds_name, off_d, on_d, ai, proj_dim=512)
        raw_vecs = rep["raw_doc_vecs"]
        c_all = safe_l2_normalize(raw_vecs - raw_vecs[:n_off].mean(axis=0, keepdims=True))
        c_off = c_all[:n_off]
        off_texts = [str(d.get("clean_text") or "") for d in off_d]
        all_ev = [d["eval_only"]["level1_event"] for d in off_d] + [d["eval_only"]["level1_event"] for d in on_d]
        ev_names = sorted(set(all_ev[:n_off]))
        e2i = {e: i for i, e in enumerate(ev_names)}
        off_l1_ora = np.array([e2i[e] for e in all_ev[:n_off]], dtype=np.int64)

        atoms, atom_lines = build_2dse_micro_atoms(c_off, off_texts, max_atoms=36)
        persp = infer_unsupervised_perspective(ds_name, atom_lines, ai)
        l1_pairs_full, _ = induce_persp_l1_schema(ds_name, atoms, atom_lines, persp, ai)
        ds_res = all_out.setdefault(ds_name, {})

        print(f"\n==================== ABLATION: {ds_name.upper()} ====================", flush=True)
        for vkey in variants:
            if vkey in ds_res:
                r = ds_res[vkey]
                print(
                    f"  [CACHE {vkey:20s}] L1({r['L1_NMI']:.3f}/{r['L1_Hung']*100:5.2f}%/{r['L1_On']*100:5.2f}%) | "
                    f"E2E({r['E2E_ARI']:.3f}/{r['E2E_Hyb']*100:5.2f}%) | ORA({r['ORA_ARI']:.3f}/{r['ORA_Hyb']*100:5.2f}%)",
                    flush=True,
                )
                continue
            t0 = time.time()
            if vkey == "A1_no_persp":
                l1_ax, l2_ax = GENERIC_L1, GENERIC_L2
                l1_pairs = induce_uncalibrated_l1_schema(ds_name, atom_lines, ai)
            elif vkey == "A2_no_2dse_atoms":
                l1_ax, l2_ax = persp["level1_axis"], persp["level2_axis"]
                l1_pairs = induce_raw_sample_l1_schema(ds_name, off_texts, persp, ai, n_samp=72)
            else:
                l1_ax, l2_ax = persp["level1_axis"], persp["level2_axis"]
                l1_pairs = l1_pairs_full

            l1_abs_mode = "desc_fallback" if vkey == "A3_no_l1_abstain" else "knn"
            off_l1_raw, l1_abs = assign_l1_abstaining_knn(
                ds_name, off_d, c_off, raw_vecs, l1_pairs, l1_ax, ai, bge_enc, abstain_mode=l1_abs_mode
            )
            if vkey == "A4_no_l1_denoise":
                off_l1 = spherical_centroid_cosine_consolidate(off_l1_raw, c_off, tau=0.55)
            elif vkey == "A5_no_l1_cosmerge":
                off_l1 = offline_knn_supermajority_denoise(off_l1_raw, c_off, k_nn=15, rho=0.85)
            else:
                pre = offline_knn_supermajority_denoise(off_l1_raw, c_off, k_nn=15, rho=0.85)
                cons = spherical_centroid_cosine_consolidate(pre, c_off, tau=0.55)
                off_l1 = offline_knn_supermajority_denoise(cons, c_off, k_nn=15, rho=0.85)

            tag_e = "e2e" if vkey not in ("A1_no_persp", "A6_no_l2_strat_mr") else f"e2e_{vkey}"
            tag_o = "ora" if vkey not in ("A1_no_persp", "A6_no_l2_strat_mr") else f"ora_{vkey}"
            l2_abs_mode = "desc_fallback" if vkey == "A7_no_l2_abstain" else "knn"
            if vkey == "A6_no_l2_strat_mr":
                off_l2_e, l2_abs = run_l2_rand20(ds_name, tag_e, off_l1, off_d, c_off, raw_vecs, l2_ax, ai, bge_enc)
                off_l2_o, _ = run_l2_rand20(ds_name, tag_o, off_l1_ora, off_d, c_off, raw_vecs, l2_ax, ai, bge_enc)
            else:
                off_l2_e, l2_abs = run_semantic_aspect_l2(
                    ds_name, tag_e, off_l1, off_d, c_off, raw_vecs, l2_ax, ai, bge_enc, abstain_mode=l2_abs_mode
                )
                off_l2_o, _ = run_semantic_aspect_l2(
                    ds_name, tag_o, off_l1_ora, off_d, c_off, raw_vecs, l2_ax, ai, bge_enc, abstain_mode=l2_abs_mode
                )

            if vkey == "A8_no_within_iasma":
                l2_ve, l2_vo = c_all, c_all
            elif vkey == "A9_global_iasma":
                l2_ve = fit_global_metric_alignment_no_centering(c_all, off_l2_e, n_off, lam=2.5)
                l2_vo = fit_global_metric_alignment_no_centering(c_all, off_l2_o, n_off, lam=2.5)
            else:
                l2_ve = fit_parent_invariant_residual_metric_alignment(c_all, off_l1, off_l2_e, n_off, lam=2.5)
                l2_vo = fit_parent_invariant_residual_metric_alignment(c_all, off_l1_ora, off_l2_o, n_off, lam=2.5)

            o1, o2, on1, on2 = route_online_symmetric(off_l1, off_l2_e, c_all, l2_ve, n_off, n_on, mode="open_set")
            me = evaluate_three_level_results(off_d, on_d, o1, o2, [None] * n_off, on1, on2, [None] * n_on, raw_vecs)
            oo1, oo2, oon1, oon2 = route_online_symmetric(
                off_l1_ora, off_l2_o, c_all, l2_vo, n_off, n_on, mode="open_set", oracle_l1_events=all_ev
            )
            mo = evaluate_three_level_results(
                off_d, on_d, oo1, oo2, [None] * n_off, oon1, oon2, [None] * n_on, raw_vecs
            )["level2_subtopics"]

            r = {
                "elapsed_s": round(time.time() - t0, 1),
                "l1_abstain_rate": round(l1_abs, 4),
                "l2_abstain_rate_e2e": round(l2_abs, 4),
                "L1_K": int(me["level1_offline"]["n_discovered_events"]),
                "L1_NMI": float(me["level1_offline"]["nmi"]),
                "L1_ARI": float(me["level1_offline"]["ari"]),
                "L1_Pur": float(me["level1_offline"]["event_purity"]),
                "L1_Hung": float(me["level1_offline"]["hungarian_acc"]),
                "L1_On": float(me["level1_online"]["online_event_routing_acc"]),
                "E2E_K": int(me["level2_subtopics"]["n_total_discovered_subtopics"]),
                "E2E_NMI": float(me["level2_subtopics"]["overall_subtopic_nmi"]),
                "E2E_ARI": float(me["level2_subtopics"]["overall_subtopic_ari"]),
                "E2E_Pur": float(me["level2_subtopics"]["overall_subtopic_purity"]),
                "E2E_Hyb": float(me["level2_subtopics"]["online_hybrid_subtopic_routing_acc"]),
                "ORA_K": int(mo["n_total_discovered_subtopics"]),
                "ORA_NMI": float(mo["overall_subtopic_nmi"]),
                "ORA_ARI": float(mo["overall_subtopic_ari"]),
                "ORA_Pur": float(mo["overall_subtopic_purity"]),
                "ORA_Hyb": float(mo["online_hybrid_subtopic_routing_acc"]),
            }
            ds_res[vkey] = r
            out_path.write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f"  [{vkey:20s} {r['elapsed_s']:5.1f}s] L1({r['L1_NMI']:.3f}/{r['L1_Hung']*100:5.2f}%/{r['L1_On']*100:5.2f}%) | "
                f"E2E({r['E2E_ARI']:.3f}/{r['E2E_Hyb']*100:5.2f}%) | ORA({r['ORA_ARI']:.3f}/{r['ORA_Hyb']*100:5.2f}%)",
                flush=True,
            )


if __name__ == "__main__":
    main()
