"""
PRMA-Hier: Parent-Invariant Residual Metric Alignment for Open-Set Hierarchical Stream Clustering.

Self-contained, zero-branch, domain-agnostic two-level open-set hierarchical clustering package
covering `CrisisLexT26_en_open`, `CrisisNLP_en_open`, and `HumAID_en_open`.
"""
from .datasets import (
    build_crisislext26_open,
    build_crisisnlp_open,
    build_humaid_open,
    load_all_open_set_benchmarks,
)
from .prma_hier import (
    fit_parent_invariant_residual_metric_alignment,
    run_prma_hier,
)

__all__ = [
    "build_crisislext26_open",
    "build_crisisnlp_open",
    "build_humaid_open",
    "load_all_open_set_benchmarks",
    "fit_parent_invariant_residual_metric_alignment",
    "run_prma_hier",
]
