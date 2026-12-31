"""
Supplement Experiment 1 (Response to Review Point #2):
Streaming Granularity & Strict Single-Document Causal Online Routing Stress Test
across ALL THREE benchmarks (`CrisisLexT26_en_open`, `CrisisNLP_en_open`, `HumAID_en_open`).

Compares `PRMA-Hier` against `BERTopic`, `TopicGPT (NAACL'24)`, `Matryoshka-Hier (ACL'25)`,
`CobwebTM (ACL-F'26)`, `Ours 0-LLM`, and `PRMA-Hier (w/o PRMA)` across 4 streaming regimes:
  1. `block_180`         : Original shared micro-block router (block_size=180)
  2. `block_60`          : Tighter micro-block router (block_size=60)
  3. `block_30`          : Fine micro-block router (block_size=30)
  4. `strict_1doc_causal`: 100% strictly single-document sequential causal streaming
                           (doc t processed strictly before seeing doc t+1; zero intra-block lookahead;
                           same offline quantile thresholds p30/p25 calibrated strictly on [:n_off]).

Usage:
  python -m open_set_hier_prma.run_supp_streaming_granularity
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys
import time
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    make_fair_bertopic_fn,
    make_fair_cobwebtm_2026_fn,
    route_online_symmetric,
    run_fair_matryoshka_hier_2025,
    run_fair_topicgpt_cross,
    run_ours_cross_l1_l2,
    run_wrapped_baseline_symmetric,
    safe_l2_normalize,
)
from src.standalone_pheme.metrics_3level import evaluate_three_level_results
from open_set_hier_prma.datasets import load_all_open_set_benchmarks
from open_set_hier_prma.graph_se import build_2dse_micro_atoms
from open_set_hier_prma.prma_hier import (
    assign_l1_abstaining_knn,
    fit_parent_invariant_residual_metric_alignment,
    induce_persp_l1_schema,
    infer_unsupervised_perspective,
    offline_knn_supermajority_denoise,
    run_semantic_aspect_l2,
    spherical_centroid_cosine_consolidate,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def route_online_strict_1doc_causal(
    off_l1: np.ndarray,
    off_l2: np.ndarray,
    l1_vecs: np.ndarray,
    l2_vecs: np.ndarray,
    n_off: int,
    n_on: int,
    oracle_l1_events: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    100% Strictly Single-Document Causal Open-Set Online Router (block_size=1, ZERO future lookahead).
    Uses the EXACT SAME offline empirical-quantile calibration (p30 for L1, p25 for L2, fit strictly on [:n_off])
    and processes each online document j=0..n_on-1 sequentially one by one:
      - If similarity to best existing prototype >= tau, assign & update running prototype sum.
      - Otherwise spawn a brand-new prototype immediately (visible only to future documents > j).
    """
    off_l1 = np.asarray(off_l1, dtype=np.int64).copy()
    off_l2 = np.asarray(off_l2, dtype=np.int64).copy()
    on_l1 = np.zeros(n_on, dtype=np.int64)
    on_l2 = np.zeros(n_on, dtype=np.int64)
    if n_on == 0:
        return off_l1, off_l2, on_l1, on_l2

    l1_sums: Dict[int, np.ndarray] = {}
    l1_cents: Dict[int, np.ndarray] = {}
    l1_sub_protos: Dict[int, List[np.ndarray]] = defaultdict(list)
    l2_sums_by_eid: Dict[int, Dict[int, np.ndarray]] = defaultdict(dict)
    l2_cents_by_eid: Dict[int, Dict[int, np.ndarray]] = defaultdict(dict)

    eids_off = sorted(set(off_l1.tolist()) - {-1})
    off_l1_self_sims: List[float] = []
    off_l2_self_sims: List[float] = []

    for eid in eids_off:
        m_e = [i for i in range(n_off) if int(off_l1[i]) == eid]
        if not m_e:
            continue
        s1 = l1_vecs[m_e].sum(axis=0).astype(np.float64)
        mu1 = safe_l2_normalize(s1).astype(np.float32)
        l1_sums[eid] = s1
        l1_cents[eid] = mu1
        sids_e = sorted(set(int(off_l2[i]) for i in m_e) - {-1})
        for sid in sids_e:
            ms = [i for i in m_e if int(off_l2[i]) == sid]
            if ms:
                s2 = l2_vecs[ms].sum(axis=0).astype(np.float64)
                c2 = safe_l2_normalize(s2).astype(np.float32)
                l2_sums_by_eid[eid][sid] = s2
                l2_cents_by_eid[eid][sid] = c2
                l1_sub_protos[eid].append(safe_l2_normalize(l1_vecs[ms].mean(axis=0)))
                off_l2_self_sims.extend(_safe_dot(l2_vecs[ms], c2).tolist())
        sub_mat = np.vstack(l1_sub_protos[eid]) if l1_sub_protos[eid] else mu1.reshape(1, -1)
        s_mean = _safe_dot(l1_vecs[m_e], mu1)
        s_maxc = np.max(_safe_dot(l1_vecs[m_e], sub_mat.T), axis=1)
        off_l1_self_sims.extend((0.50 * s_mean + 0.50 * s_maxc).tolist())

    tau1 = float(np.clip(np.percentile(off_l1_self_sims, 30), 0.28, 0.52)) if off_l1_self_sims else 0.38
    tau2 = float(np.clip(np.percentile(off_l2_self_sims, 25), 0.30, 0.58)) if off_l2_self_sims else 0.44

    next_eid = (max(eids_off) + 1) if eids_off else 0
    sids_all_off = sorted(set(off_l2.tolist()) - {-1})
    next_sid = (max(sids_all_off) + 1) if sids_all_off else 0

    oracle_e2i: Dict[str, int] = {}
    if oracle_l1_events is not None:
        for i in range(n_off):
            ev_s = oracle_l1_events[i]
            if ev_s not in oracle_e2i and int(off_l1[i]) >= 0:
                oracle_e2i[ev_s] = int(off_l1[i])

    # Strictly 1-by-1 causal loop over j = 0 .. n_on-1
    for j in range(n_on):
        g_j = n_off + j
        v1 = l1_vecs[g_j]
        v2 = l2_vecs[g_j]

        if oracle_l1_events is not None:
            ev_s = oracle_l1_events[g_j]
            if ev_s not in oracle_e2i:
                oracle_e2i[ev_s] = next_eid
                next_eid += 1
            eid = oracle_e2i[ev_s]
        else:
            best_e, best_s = -1, -2.0
            for ek, mu_e in l1_cents.items():
                sm = float(_safe_dot(mu_e, v1))
                sp = l1_sub_protos.get(ek)
                sc = max(float(_safe_dot(p, v1)) for p in sp) if sp else sm
                score = 0.50 * sm + 0.50 * sc
                if score > best_s:
                    best_s, best_e = score, ek
            if best_e >= 0 and best_s >= tau1:
                eid = best_e
                l1_sums[eid] = l1_sums[eid] + v1.astype(np.float64)
                l1_cents[eid] = safe_l2_normalize(l1_sums[eid]).astype(np.float32)
            else:
                eid = next_eid
                next_eid += 1
                l1_sums[eid] = v1.astype(np.float64).copy()
                l1_cents[eid] = safe_l2_normalize(v1).astype(np.float32)
                l1_sub_protos[eid].append(l1_cents[eid])
        on_l1[j] = eid

        # Strictly 1-by-1 causal L2 inside eid
        s_map = l2_cents_by_eid[eid]
        if s_map:
            best_sid, best_s2 = -1, -2.0
            for sk, c2 in s_map.items():
                sc2 = float(_safe_dot(c2, v2))
                if sc2 > best_s2:
                    best_s2, best_sid = sc2, sk
            if best_sid >= 0 and best_s2 >= tau2:
                on_l2[j] = best_sid
                l2_sums_by_eid[eid][best_sid] = l2_sums_by_eid[eid][best_sid] + v2.astype(np.float64)
                s_map[best_sid] = safe_l2_normalize(l2_sums_by_eid[eid][best_sid]).astype(np.float32)
            else:
                ns = next_sid
                next_sid += 1
                on_l2[j] = ns
                l2_sums_by_eid[eid][ns] = v2.astype(np.float64).copy()
                s_map[ns] = safe_l2_normalize(v2).astype(np.float32)
                l1_sub_protos[eid].append(safe_l2_normalize(v1).astype(np.float32))
        else:
            ns = next_sid
            next_sid += 1
            on_l2[j] = ns
            l2_sums_by_eid[eid][ns] = v2.astype(np.float64).copy()
            s_map[ns] = safe_l2_normalize(v2).astype(np.float32)

    return off_l1, off_l2, on_l1, on_l2


def main() -> None:
    ai = AIService(SimulationConfig())
    bge_enc = SentenceTransformer("BAAI/bge-base-en-v1.5")

    out_path = RESULTS_DIR / "supp_streaming_granularity_3bench.json"
    all_out: Dict[str, Any] = {}

    regimes = [
        ("block_180", 180),
        ("block_60", 60),
        ("block_30", 30),
        ("strict_1doc_causal", 1),
    ]

    for ds_name, off_d, on_d in load_all_open_set_benchmarks(seed=42):
        print(f"\n==================== STREAMING GRANULARITY TEST: {ds_name.upper()} ====================", flush=True)
        n_off, n_on = len(off_d), len(on_d)
        all_docs = off_d + on_d
        all_ev = [d["eval_only"]["level1_event"] for d in all_docs]
        ev_names = sorted(set(all_ev[:n_off]))
        e2i = {e: i for i, e in enumerate(ev_names)}
        off_l1_ora = np.array([e2i[e] for e in all_ev[:n_off]], dtype=np.int64)

        rep = preencode_clustering_dataset(ds_name, off_d, on_d, ai, proj_dim=512)
        raw_vecs = rep["raw_doc_vecs"]
        c_all = safe_l2_normalize(raw_vecs - raw_vecs[:n_off].mean(axis=0, keepdims=True))
        c_off = c_all[:n_off]
        off_texts = [str(d.get("clean_text") or "") for d in off_d]

        # Extract frozen offline trees for all methods (0 new LLM calls!)
        bt_fn = make_fair_bertopic_fn(all_docs, raw_vecs)
        cob_fn, cob_vecs = make_fair_cobwebtm_2026_fn(raw_vecs, n_off)
        c_cob = safe_l2_normalize(cob_vecs - cob_vecs[:n_off].mean(axis=0, keepdims=True))

        e_bt = run_wrapped_baseline_symmetric(bt_fn, n_off, n_on, c_all, online_mode="open_set")
        o_bt = run_wrapped_baseline_symmetric(bt_fn, n_off, n_on, c_all, online_mode="open_set", oracle_l1_events=all_ev)
        e_tg = run_fair_topicgpt_cross(off_d, on_d, ai, ds_name, raw_doc_vecs=raw_vecs, online_mode="open_set")
        o_tg = run_fair_topicgpt_cross(off_d, on_d, ai, ds_name, raw_doc_vecs=raw_vecs, online_mode="open_set", oracle_l1_events=all_ev)
        e_ma = run_fair_matryoshka_hier_2025(raw_vecs, n_off, n_on, online_mode="open_set")
        o_ma = run_fair_matryoshka_hier_2025(raw_vecs, n_off, n_on, online_mode="open_set", oracle_l1_events=all_ev)
        e_cb = run_wrapped_baseline_symmetric(cob_fn, n_off, n_on, c_cob, online_mode="open_set")
        o_cb = run_wrapped_baseline_symmetric(cob_fn, n_off, n_on, c_cob, online_mode="open_set", oracle_l1_events=all_ev)
        e_0l = run_ours_cross_l1_l2(off_d, on_d, rep, online_mode="open_set")
        o_0l = run_ours_cross_l1_l2(off_d, on_d, rep, online_mode="open_set", oracle_l1_events=all_ev)

        atoms, atom_lines = build_2dse_micro_atoms(c_off, off_texts, max_atoms=36)
        persp = infer_unsupervised_perspective(ds_name, atom_lines, ai)
        l1_pairs, _ = induce_persp_l1_schema(ds_name, atoms, atom_lines, persp, ai)
        off_l1_raw, _ = assign_l1_abstaining_knn(ds_name, off_d, c_off, raw_vecs, l1_pairs, persp["level1_axis"], ai, bge_enc, bsz=24)
        off_l1_pre = offline_knn_supermajority_denoise(off_l1_raw, c_off, k_nn=15, rho=0.85)
        off_l1_cons = spherical_centroid_cosine_consolidate(off_l1_pre, c_off, tau=0.55)
        off_l1_m2 = offline_knn_supermajority_denoise(off_l1_cons, c_off, k_nn=15, rho=0.85)
        off_l2_e, _ = run_semantic_aspect_l2(ds_name, "e2e", off_l1_m2, off_d, c_off, raw_vecs, persp["level2_axis"], ai, bge_enc)
        off_l2_o, _ = run_semantic_aspect_l2(ds_name, "ora", off_l1_ora, off_d, c_off, raw_vecs, persp["level2_axis"], ai, bge_enc)
        z_prma_e = fit_parent_invariant_residual_metric_alignment(c_all, off_l1_m2, off_l2_e, n_off, lam=2.5)
        z_prma_o = fit_parent_invariant_residual_metric_alignment(c_all, off_l1_ora, off_l2_o, n_off, lam=2.5)

        methods_spec = [
            ("bertopic", e_bt[0], e_bt[1], c_all, c_all, o_bt[0], o_bt[1], c_all, c_all),
            ("topicgpt", e_tg[0], e_tg[1], c_all, c_all, o_tg[0], o_tg[1], c_all, c_all),
            ("matryoshka_2025", e_ma[0], e_ma[1], c_all, c_all, o_ma[0], o_ma[1], c_all, c_all),
            ("cobwebtm_2026", e_cb[0], e_cb[1], c_cob, c_cob, o_cb[0], o_cb[1], c_cob, c_cob),
            ("ours_0llm", e_0l[0], e_0l[1], c_all, c_all, o_0l[0], o_0l[1], c_all, c_all),
            ("prma_wo_prma", off_l1_m2, off_l2_e, c_all, c_all, off_l1_ora, off_l2_o, c_all, c_all),
            ("prma_hier_ours", off_l1_m2, off_l2_e, c_all, z_prma_e, off_l1_ora, off_l2_o, c_all, z_prma_o),
        ]

        ds_res: Dict[str, Any] = {}
        for rname, bsize in regimes:
            ds_res[rname] = {}
            print(f"\n  --- Regime: {rname} (block_size={bsize}) ---", flush=True)
            for mkey, ol1, ol2, v1e, v2e, ool1, ool2, v1o, v2o in methods_spec:
                if rname == "strict_1doc_causal":
                    o1, o2, on1, on2 = route_online_strict_1doc_causal(ol1, ol2, v1e, v2e, n_off, n_on)
                    oo1, oo2, oon1, oon2 = route_online_strict_1doc_causal(ool1, ool2, v1o, v2o, n_off, n_on, oracle_l1_events=all_ev)
                else:
                    o1, o2, on1, on2 = route_online_symmetric(ol1, ol2, v1e, v2e, n_off, n_on, mode="open_set", block_size=bsize)
                    oo1, oo2, oon1, oon2 = route_online_symmetric(ool1, ool2, v1o, v2o, n_off, n_on, mode="open_set", oracle_l1_events=all_ev, block_size=bsize)
                me = evaluate_three_level_results(off_d, on_d, o1, o2, [None]*n_off, on1, on2, [None]*n_on, raw_vecs)
                mo = evaluate_three_level_results(off_d, on_d, oo1, oo2, [None]*n_off, oon1, oon2, [None]*n_on, raw_vecs)["level2_subtopics"]
                row = {
                    "L1_On": float(me["level1_online"]["online_event_routing_acc"]),
                    "E2E_NMI": float(me["level2_subtopics"]["overall_subtopic_nmi"]),
                    "E2E_ARI": float(me["level2_subtopics"]["overall_subtopic_ari"]),
                    "E2E_Pur": float(me["level2_subtopics"]["overall_subtopic_purity"]),
                    "E2E_Hyb": float(me["level2_subtopics"]["online_hybrid_subtopic_routing_acc"]),
                    "ORA_NMI": float(mo["overall_subtopic_nmi"]),
                    "ORA_ARI": float(mo["overall_subtopic_ari"]),
                    "ORA_Pur": float(mo["overall_subtopic_purity"]),
                    "ORA_Hyb": float(mo["online_hybrid_subtopic_routing_acc"]),
                }
                ds_res[rname][mkey] = row
                print(
                    f"    [{mkey:16s}] L1_On={row['L1_On']*100:5.2f}% | "
                    f"E2E(ARI={row['E2E_ARI']:.3f}, Hyb={row['E2E_Hyb']*100:5.2f}%) | "
                    f"ORA(ARI={row['ORA_ARI']:.3f}, Pur={row['ORA_Pur']*100:5.2f}%, Hyb={row['ORA_Hyb']*100:5.2f}%)",
                    flush=True,
                )
        all_out[ds_name] = ds_res
        out_path.write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nSaved streaming granularity results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
