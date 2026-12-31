# PRMA-Hier: Axis-Calibrated Hierarchy Induction and Parent-Residual Alignment for Social Event Clustering

Anonymous source code, complete LLM prompt templates, and experimental audit logs accompanying the submission:
**"Axis-Calibrated Hierarchy Induction and Parent-Residual Alignment for Social Event Clustering"**.

## Overview

**PRMA-Hier** addresses open-set two-level social event clustering across an offline archive ($M_0$, offline-only LLM calls) and sequential arriving blocks ($M_1, \dots, M_T$, zero online LLM calls, zero future lookahead):

1. **Stage 1 (`open_set_hier_prma/graph_se.py`, `prma_hier.py`)**: CSLS mutual-$k$NN graph construction, parameter-free 2D Structural Entropy micro-atoms, single-call corpus axis calibration, global Level-1 event catalog construction, and abstaining judgment with local $k$NN label propagation.
2. **Stage 2 (`open_set_hier_prma/prma_hier.py`)**: Event-isolated 2D-SE stratified Map-Reduce subtopic induction and within-parent abstaining $k$NN propagation.
3. **Stage 3 (`open_set_hier_prma/prma_hier.py`, `src/cross_benchmarks/cross_clustering_methods.py`)**: Closed-form **Parent-Residual Metric Alignment (PRMA)** via identity-anchored ridge regression on parent-centered residuals ($\mathbf{W}^* = (\mathbf{R}^\top\mathbf{R} + \lambda\mathbf{I}_d)^{-1}(\mathbf{R}^\top\mathbf{M}^{\mathrm{res}} + \lambda\mathbf{I}_d)$) coupled with a decoupled zero-LLM open-set block router.

## Repository Structure

```text
PRMA-Hier/
├── open_set_hier_prma/
│   ├── prma_hier.py                          # Core Stage 1-3 implementation & PRMA closed-form solver
│   ├── graph_se.py                           # CSLS mutual-kNN & 2D Structural Entropy minimization
│   ├── datasets.py                           # Chronological loaders for CrisisLexT26, CrisisNLP, HumAID
│   ├── run_baselines_and_main.py             # Main open-set comparison (Table 2)
│   ├── run_ablation.py                       # Stage-ordered component ablations (Table 5)
│   ├── run_plugin_universality.py            # Cross-backbone PRMA transfer (Figure 6)
│   ├── run_supp_sed_l1_baselines.py          # Recursive SED baselines: HISEvent, HyperSED, LSED (Table 2)
│   ├── run_supp_2026_baselines.py            # LLM clustering baselines: k-LLMmeans, BoT (Table 2)
│   ├── run_supp_prma_vs_linear_and_lambda.py # Controlled linear operators & lambda sweep (Table 4, Fig. 7)
│   ├── run_supp_operator_alternatives.py     # Curated Stage-3 alternatives: Procrustes, Mahalanobis, etc. (Table 4)
│   ├── run_supp_multifold_33events.py        # 11-fold K=33 event holdout & 4 temporal splits (Table 6d)
│   ├── run_supp_second_encoder_prma.py       # Cross-encoder validation: E5 & MPNet (Table 6c)
│   ├── run_supp_pilot_anova_3encoders.py     # Cross-encoder nested variance decomposition (Section 1)
│   ├── run_supp_paper_tables_gapfill.py      # Block-wise M0-M5 trajectories & CrisisNLP-Full (Table 3, Fig. 3)
│   ├── run_supp_natural_unbalanced_stream.py # CrisisNLP-Full uncapped stream (Table 6a)
│   ├── run_supp_full_unbalanced_2bench.py    # CrisisLex-Full & HumAID-Full uncapped streams (Table 6a)
│   ├── run_supp_sigir_p0_suite.py            # Faceted retrieval, novel-event detection, LODO/unsup CV (Table 6b, §5.2, §5.7)
│   ├── audit_token_usage.py                  # Offline LLM call & WordPiece/BPE token audit (§4.5)
│   └── audit_fairness.py                     # Automated fairness & leakage audit
├── src/                                      # Shared online router, metrics, encoder/LLM caching utilities
├── third_party/                              # Vendored baseline implementations (TraCo, BoxTM, Matryoshka, CobwebTM)
├── prompts/
│   └── ALL_PROMPTS.md                        # Complete verbatim Stage-1 and Stage-2 LLM prompt templates
├── results/                                  # Complete JSON evaluation outputs & token/call audit logs
├── requirements.txt
└── .env.example
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Fill in LLM_API_KEY and LLM_BASE_URL for an OpenAI-compatible endpoint
# (Paper experiments use DeepSeek-V4.1-Flash-1214 and frozen BAAI/bge-base-en-v1.5)
```

### Public Benchmark Datasets

Download the three public English social event benchmarks and place them under `data/external_benchmarks/`:

1. **CrisisLexT26** (`data/external_benchmarks/CrisisLex/`): Olteanu et al. (ICWSM 2015)
2. **CrisisNLP / CrisisBench** (`data/external_benchmarks/CrisisBench_english/humanitarian/`): Imran et al. (LREC 2016) / Alam et al. (ICWSM 2021)
3. **HumAID** (`data/external_benchmarks/HumAID_events/`): Alam et al. (ICWSM 2021)

## Fixed Global Hyperparameters (Matches Paper Section 5.1)

All benchmarks use identical fixed defaults without per-dataset tuning:
- **Stage 1**: `k = 15`, `M_max = 36`, `m_cal = 20`, `B_jud = 32`, `p_1 = 4`, `rho = 0.85`, `tau_merge = 0.55`
- **Stage 2**: `18` stratified buckets, `N_rep = 72`, `k = 10`, `p_2 = 3`
- **Stage 3 & Online Router**: `lambda = 2.5`, `alpha = 0.50`, `tau_1 = clip(P_30, 0.28, 0.52)`, `tau_2 = clip(P_25, 0.30, 0.58)`, `n_min = 6`, `B = 180`

## Reproducing Paper Tables and Figures

```bash
# Main 11-baseline open-set comparison (Table 2)
python -m open_set_hier_prma.run_baselines_and_main
python -m open_set_hier_prma.run_supp_sed_l1_baselines
python -m open_set_hier_prma.run_supp_2026_baselines

# Controlled linear operators, alternatives, and lambda sweep (Table 4, Figure 7)
python -m open_set_hier_prma.run_supp_prma_vs_linear_and_lambda
python -m open_set_hier_prma.run_supp_operator_alternatives

# Stage-ordered ablations and cross-backbone transfer (Table 5, Figure 6)
python -m open_set_hier_prma.run_ablation
python -m open_set_hier_prma.run_plugin_universality

# External validity: uncapped streams, retrieval, cross-encoder, K=33 holdout (Table 6)
python -m open_set_hier_prma.run_supp_natural_unbalanced_stream
python -m open_set_hier_prma.run_supp_full_unbalanced_2bench
python -m open_set_hier_prma.run_supp_sigir_p0_suite
python -m open_set_hier_prma.run_supp_second_encoder_prma
python -m open_set_hier_prma.run_supp_multifold_33events

# Offline LLM call & token usage audit (Section 4.5)
python -m open_set_hier_prma.audit_token_usage
```

All pre-computed JSON metrics and token/call audit logs corresponding to every table in the manuscript are provided under `results/`.
