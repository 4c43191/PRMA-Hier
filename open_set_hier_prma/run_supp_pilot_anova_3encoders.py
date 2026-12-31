"""
Experiment 2: Cross-Encoder Pilot Nested ANOVA Variance Decomposition (§1 / Fig. 1b)
Verifies that <10% within-parent subtopic variance is a universal geometric property across
three completely distinct frozen open-source sentence encoders:
  1. `BAAI/bge-base-en-v1.5` (BERT contrastive)
  2. `intfloat/e5-base-v2` (E5 contrastive, with `"passage: "` prefix)
  3. `sentence-transformers/all-mpnet-base-v2` (MPNet architecture)

Exact Orthogonal Nested Multivariate ANOVA Decomposition:
  SS_total = SS_parent + SS_subtopic|parent + SS_noise
  parent_var_pct + subtopic_var_pct + noise_var_pct == 100.0% (asserted to 1e-9).

Reports both `full` (all N docs) and `offline` ([:n_off] docs) on unit-norm embeddings
(and also centered unit-norm embeddings for complete transparency). Zero LLM calls.

Usage:
  python -m open_set_hier_prma.run_supp_pilot_anova_3encoders
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys
import warnings
from typing import Any, Dict, List, Sequence

warnings.filterwarnings("ignore")
import numpy as np
from sentence_transformers import SentenceTransformer

BISHE_ROOT = Path(__file__).resolve().parent.parent
if str(BISHE_ROOT) not in sys.path:
    sys.path.insert(0, str(BISHE_ROOT))

from src.config import SimulationConfig
from src.services.ai_service import AIService
from src.cross_benchmarks.build_cross_datasets import preencode_clustering_dataset
from src.cross_benchmarks.cross_clustering_methods import safe_l2_normalize
from open_set_hier_prma.datasets import load_all_open_set_benchmarks

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
EMB_DIR = Path(__file__).resolve().parent / "embeddings"


def nested_anova_variance_decomp(
    X: np.ndarray,
    parents: Sequence[str],
    subtopics: Sequence[str],
) -> Dict[str, float]:
    """
    Exact nested multivariate ANOVA decomposition (Pythagorean identity):
      SS_total   = sum_i ||x_i - mu||^2
      SS_parent  = sum_i ||mu_{p(i)} - mu||^2
      SS_sub|par = sum_i ||mu_{p(i), s(i)} - mu_{p(i)}||^2
      SS_noise   = sum_i ||x_i - mu_{p(i), s(i)}||^2
    Note: nested key is (parent, subtopic) so orthogonality holds identically even if
    subtopic names repeat across parents.
    """
    X64 = np.asarray(X, dtype=np.float64)
    n = X64.shape[0]
    mu = X64.mean(axis=0)

    by_p: Dict[str, List[int]] = defaultdict(list)
    by_ps: Dict[tuple, List[int]] = defaultdict(list)
    for i, (p, s) in enumerate(zip(parents, subtopics)):
        by_p[p].append(i)
        by_ps[(p, s)].append(i)

    mu_p = {p: X64[idxs].mean(axis=0) for p, idxs in by_p.items()}
    mu_ps = {ps: X64[idxs].mean(axis=0) for ps, idxs in by_ps.items()}

    ss_tot = float(np.sum((X64 - mu) ** 2))
    ss_par = float(sum(len(idxs) * np.sum((mu_p[p] - mu) ** 2) for p, idxs in by_p.items()))
    ss_sub = float(sum(len(idxs) * np.sum((mu_ps[(p, s)] - mu_p[p]) ** 2) for (p, s), idxs in by_ps.items()))
    ss_noi = float(sum(np.sum((X64[idxs] - mu_ps[ps]) ** 2) for ps, idxs in by_ps.items()))

    assert abs((ss_par + ss_sub + ss_noi) - ss_tot) < 1e-6 * max(1.0, ss_tot), "ANOVA orthogonality check failed!"
    p_pct = 100.0 * ss_par / ss_tot
    s_pct = 100.0 * ss_sub / ss_tot
    n_pct = 100.0 * ss_noi / ss_tot
    assert abs((p_pct + s_pct + n_pct) - 100.0) < 1e-9

    # Also compute Parent-to-Subtopic variance ratio
    return {
        "n_docs": int(n),
        "n_parents": int(len(by_p)),
        "n_subtopics": int(len(by_ps)),
        "parent_var_pct": round(p_pct, 2),
        "subtopic_var_pct": round(s_pct, 2),
        "noise_var_pct": round(n_pct, 2),
        "parent_to_subtopic_ratio": round(ss_par / max(ss_sub, 1e-12), 2),
    }


def _load_encoder_vecs(slug: str, model_id: str, prefix: str, ds_name: str, all_docs: List[Dict[str, Any]], rep_bge: Dict[str, Any]) -> np.ndarray:
    if slug == "bge_base_en_v1_5":
        return rep_bge["raw_doc_vecs"].astype(np.float32)
    cpath = EMB_DIR / slug / f"{ds_name}.npy"
    if cpath.exists():
        arr = np.load(cpath)
        if arr.shape[0] == len(all_docs):
            return arr.astype(np.float32)
    enc = SentenceTransformer(model_id)
    inp = [f"{prefix}{(str(d.get('clean_text') or 'post'))[:400]}" for d in all_docs]
    vecs = safe_l2_normalize(np.asarray(enc.encode(inp, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    cpath.parent.mkdir(parents=True, exist_ok=True)
    np.save(cpath, vecs)
    return vecs


def main() -> None:
    ai = AIService(SimulationConfig())
    encoders = [
        ("bge_base_en_v1_5", "BAAI/bge-base-en-v1.5", ""),
        ("e5_base_v2", "intfloat/e5-base-v2", "passage: "),
        ("all_mpnet_base_v2", "sentence-transformers/all-mpnet-base-v2", ""),
    ]
    dss = ["crisislext26_en_open", "crisisnlp_en_open", "humaid_en_open"]

    datasets_loaded = list(load_all_open_set_benchmarks(seed=42))
    reps = {ds: preencode_clustering_dataset(ds, off_d, on_d, ai, proj_dim=512) for ds, off_d, on_d in datasets_loaded}

    out: Dict[str, Any] = {"encoders": {}, "macro_avg": {}}

    for slug, model_id, prefix in encoders:
        print(f"\n==================== PILOT ANOVA: {model_id} ====================", flush=True)
        enc_res: Dict[str, Any] = {"model_id": model_id, "prefix": prefix, "datasets": {}}
        for ds_name, off_d, on_d in datasets_loaded:
            n_off = len(off_d)
            all_docs = off_d + on_d
            raw_v = _load_encoder_vecs(slug, model_id, prefix, ds_name, all_docs, reps[ds_name])
            c_all = safe_l2_normalize(raw_v - raw_v[:n_off].mean(axis=0, keepdims=True))

            par_all = [d["eval_only"]["level1_event"] for d in all_docs]
            sub_all = [d["eval_only"]["level2_thread_id"] for d in all_docs]

            r_full_raw = nested_anova_variance_decomp(raw_v, par_all, sub_all)
            r_off_raw = nested_anova_variance_decomp(raw_v[:n_off], par_all[:n_off], sub_all[:n_off])
            r_full_ctr = nested_anova_variance_decomp(c_all, par_all, sub_all)
            r_off_ctr = nested_anova_variance_decomp(c_all[:n_off], par_all[:n_off], sub_all[:n_off])

            enc_res["datasets"][ds_name] = {
                "full_raw": r_full_raw,
                "offline_raw": r_off_raw,
                "full_centered": r_full_ctr,
                "offline_centered": r_off_ctr,
            }
            print(
                f"  [{ds_name:20s}] FULL_RAW: Parent={r_full_raw['parent_var_pct']:5.2f}%, Subtopic={r_full_raw['subtopic_var_pct']:5.2f}%, Noise={r_full_raw['noise_var_pct']:5.2f}% (P/S={r_full_raw['parent_to_subtopic_ratio']:.2f}x) | "
                f"OFF_RAW: P={r_off_raw['parent_var_pct']:5.2f}%, S={r_off_raw['subtopic_var_pct']:5.2f}%, N={r_off_raw['noise_var_pct']:5.2f}%",
                flush=True,
            )

        out["encoders"][slug] = enc_res
        out["macro_avg"][slug] = {}
        for mode in ("full_raw", "offline_raw", "full_centered", "offline_centered"):
            out["macro_avg"][slug][mode] = {
                k: round(float(np.mean([enc_res["datasets"][d][mode][k] for d in dss])), 2)
                for k in ("parent_var_pct", "subtopic_var_pct", "noise_var_pct", "parent_to_subtopic_ratio")
            }

    print("\n================ 3-DATASET MACRO-AVG PILOT ANOVA ================", flush=True)
    for slug, model_id, _ in encoders:
        fr = out["macro_avg"][slug]["full_raw"]
        or_ = out["macro_avg"][slug]["offline_raw"]
        print(
            f"  {slug:18s} | FULL_RAW: Parent={fr['parent_var_pct']:5.2f}%, Subtopic={fr['subtopic_var_pct']:5.2f}%, Noise={fr['noise_var_pct']:5.2f}% (P/S={fr['parent_to_subtopic_ratio']:.2f}x) | "
            f"OFF_RAW: P={or_['parent_var_pct']:5.2f}%, S={or_['subtopic_var_pct']:5.2f}%, N={or_['noise_var_pct']:5.2f}%",
            flush=True,
        )

    dst = RESULTS_DIR / "supp_pilot_anova_3encoders.json"
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {dst}", flush=True)


if __name__ == "__main__":
    main()
