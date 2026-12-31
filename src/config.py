"""
Central configuration for Part 1: Belief-Driven Cognitive Agents Rumor Simulation.
Restores all mechanism & calibration parameters from the TCSS paper (Table V, Appendix B & C)
and original framework bytecode constants, without any Elasticsearch dependency.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


BISHE_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = BISHE_ROOT.parent
DATASETS_ROOT = WORKSPACE_ROOT / "datasets"
DATA_DIR = BISHE_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = BISHE_ROOT / "results"


def _load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


_load_dotenv(BISHE_ROOT / ".env")


# 8-dimensional Plutchik emotion dimensions (restored from initialize_db.pyc)
PLUTCHIK_EMOTIONS: List[str] = [
    "joy", "sadness", "anger", "fear",
    "surprise", "trust", "disgust", "anticipation",
]

# OCEAN personality dimensions
PERSONALITY_DIMENSIONS: List[str] = ["O", "C", "E", "A", "N"]

# 7 Rhetorical Primitives in RPAM (TCSS Appendix B, Fig. 13 & ContentGenerator.pyc)
RPAM_PRIMITIVES: List[str] = [
    "FindStrongestSupport",
    "FindEvidenceCluster",
    "IdentifyContradiction",
    "DismantleSupport",
    "TraceNegativeCascade",
    "SeekCommonGround",
    "StateSimpleFacts",
]

# Exact 7x5 Personality-Influence Matrix (PIM) restored from ContentGenerator.pyc & Fig. 13
PIM_MATRIX: Dict[str, Dict[str, float]] = {
    "FindStrongestSupport":  {"O":  0.2, "C":  0.8, "E":  0.2, "A":  0.1, "N":  0.1},
    "FindEvidenceCluster":   {"O":  0.7, "C":  0.4, "E":  0.5, "A":  0.2, "N": -0.2},
    "IdentifyContradiction": {"O":  0.3, "C":  0.5, "E": -0.2, "A": -0.8, "N":  0.6},
    "DismantleSupport":      {"O":  0.4, "C":  0.7, "E": -0.3, "A": -0.9, "N":  0.4},
    "TraceNegativeCascade":  {"O": -0.2, "C": -0.3, "E": -0.4, "A": -0.5, "N":  0.9},
    "SeekCommonGround":      {"O":  0.6, "C":  0.2, "E":  0.4, "A":  0.9, "N": -0.7},
    "StateSimpleFacts":      {"O": -0.8, "C":  0.6, "E": -0.3, "A":  0.1, "N": -0.1},
}

# Dynamic trait -> rhetorical bias matrix W_dyn (s_i, v_i, e_i) from TCSS Section III.E Eq.
W_DYN_MATRIX: Dict[str, List[float]] = {
    "FindStrongestSupport":  [ 0.15,  0.20, -0.10],
    "FindEvidenceCluster":   [ 0.25,  0.35, -0.15],
    "IdentifyContradiction": [ 0.45,  0.25,  0.20],
    "DismantleSupport":      [ 0.50,  0.40,  0.05],
    "TraceNegativeCascade":  [-0.35, -0.25,  0.65],
    "SeekCommonGround":      [ 0.10,  0.15, -0.35],
    "StateSimpleFacts":      [ 0.35,  0.45, -0.40],
}

# Fine-grained 9 relation types and signed propagation factors phi_e (restored from belief_module.py)
SUPPORT_RELATIONS: Dict[str, float] = {
    "imply":               0.85,
    "is_prerequisite_for": 0.80,
    "causes":              0.75,
    "is_reason_for":       0.75,
    "is_evidence_for":     0.70,
    "is_example_of":       0.55,
    "correlates_with":     0.45,
}

CONTRADICT_RELATIONS: Dict[str, float] = {
    "excludes":               -0.90,
    "is_incompatible_with":   -0.85,
    "is_counter_evidence_to": -0.80,
    "diminishes":             -0.65,
    "weakens":                -0.65,
    "is_exception_to":        -0.50,
}

RELATION_CATEGORIES = {
    "SUPPORT": "支持",
    "CONTRADICT": "反驳",
    "UNRELATED": "无关",
}


@dataclass
class SimulationConfig:
    # API configuration
    api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", os.getenv("OPENAI_API_KEY", "")))
    base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"))
    chat_model: str = field(default_factory=lambda: os.getenv("LLM_CHAT_MODEL", "deepseek-v4.1-flash-1214"))
    fast_model: str = field(default_factory=lambda: os.getenv("LLM_FAST_MODEL", "deepseek-v4.1-flash-1214"))
    fallback_model: str = field(default_factory=lambda: os.getenv("LLM_FALLBACK_MODEL", "deepseek-v4.1-flash-1214"))
    reasoning_effort: str = field(default_factory=lambda: os.getenv("LLM_REASONING_EFFORT", "low"))
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5"))
    embedding_dim: int = field(default_factory=lambda: int(os.getenv("EMBEDDING_DIM", "768")))
    max_workers: int = field(default_factory=lambda: int(os.getenv("MAX_WORKERS", "12")))

    # Population & Horizon (TCSS Table V)
    num_agents: int = 100
    num_steps: int = 30
    active_agents_per_step: int = 28
    proactive_speakers_per_step: int = 18
    top_k_memory: int = 5
    num_communities: int = 3
    same_community_boost: float = 5.5
    follower_cap_ratio: float = 0.25
    initial_rumor_seeds: int = 2

    # Message Reception & Belief Revision (TCSS Table V)
    alpha_msg: float = 0.24
    theta_0: float = 0.30
    theta_s: float = -0.50
    theta_v: float = -0.30
    theta_e: float = 0.40
    theta_a: float = 0.60
    belief_match_threshold: float = 0.72
    stm_conflict_threshold: float = 0.02

    # Operational S / I / R Mapping Thresholds (TCSS Section III.B & Table V)
    tau_engage: int = 2
    tau_amp: float = 0.60
    tau_corr: float = 0.50

    # Trait Adaptation (TCSS Section III.D & Table V)
    eta_s: float = 0.055
    eta_v: float = 0.048
    eta_e: float = 0.30

    # Cognitive Conflict Cascade - Algorithm 1 (TCSS Appendix C & belief_module.py L1522-1643)
    alpha_plus: float = 2.40
    alpha_minus: float = 3.20
    eta_resist: float = 0.20
    theta_prop: float = 0.08
    gamma_gain: float = 0.30
    gamma_loss: float = 0.40
    w_sk: float = 0.40
    w_ve: float = 0.30
    w_ev: float = 0.30

    # RPAM temperature (restored from ContentGenerator.pyc: 2.5)
    rpam_temperature: float = 2.5

    # Variant Switches for Baseline Ladder & Component Ablations
    variant_name: str = "full_model"
    use_belief_graph: bool = True          # False in B1 (scalar_abm) & B2 (blackbox_llm)
    use_llm_agent: bool = True             # False in B1 (scalar_abm)
    use_belief_cascade: bool = True        # False in A1 (no_cascade)
    use_fact_resurgence_shield: bool = True  # verified-fact shield against rumor resurgence (decoupled from cascade; audit sec. 2)
    use_dynamic_traits: bool = True        # False in A2 / B3 (no_dynamic_traits)
    use_episodic_clustering: bool = True   # False in A3 (no_memory_clustering)
    episodic_single_trace_gain: float = 0.95  # gain used when episodic clustering is OFF (legacy A3 = 0.95; A3a = 1.15)
    use_rpam: bool = True                  # False in A4 / B4 (no_rpam) & B2
    topic_clustering_mode: str = "none"    # Module 2: 'none' | 'flat_kmeans' | 'l1_only' | 'hierarchical'
    debunker_strategy: str = "none"        # Module 2 Debunker: 'none' | 'random' | 'global_hot' | 'flat_kmeans_hot' | 'hierarchical_hot' | 'hierarchical_3level_hot'
    use_citizen_stage3_kb: bool = True     # True in Module 1; False in Module 2 Debunker experiments (no omniscient citizen KB)
    debunker_steps: tuple = (16, 18, 20, 22, 24, 26, 28, 30)  # Post-outbreak 8-reply budget across 8 subtopics


def make_variant_config(variant: str, **overrides) -> SimulationConfig:
    """Factory for all 7 comparison and ablation configurations."""
    cfg = SimulationConfig(variant_name=variant, **overrides)
    if variant == "B1_scalar_abm":
        cfg.use_belief_graph = False
        cfg.use_llm_agent = False
        cfg.use_belief_cascade = False
        cfg.use_fact_resurgence_shield = False
        cfg.use_dynamic_traits = False
        cfg.use_episodic_clustering = False
        cfg.use_rpam = False
    elif variant == "B2_blackbox_llm":
        cfg.use_belief_graph = False
        cfg.use_llm_agent = True
        cfg.use_belief_cascade = False
        cfg.use_fact_resurgence_shield = False
        cfg.use_dynamic_traits = False
        cfg.use_episodic_clustering = False
        cfg.use_rpam = False
    elif variant == "A1_no_cascade":
        # Legacy combined ablation (cascade propagation + resurgence shield removed together).
        cfg.use_belief_cascade = False
        cfg.use_fact_resurgence_shield = False
    elif variant == "A1a_no_cascade_propagation":
        cfg.use_belief_cascade = False
    elif variant == "A1b_no_resurgence_shield":
        cfg.use_fact_resurgence_shield = False
    elif variant == "A2_no_dynamic_traits":
        cfg.use_dynamic_traits = False
    elif variant == "A3_no_episodic_memory":
        # Legacy combined ablation (clustering removed AND single-trace gain lowered 1.15 -> 0.95).
        cfg.use_episodic_clustering = False
    elif variant == "A3a_no_memory_fixed_gain":
        cfg.use_episodic_clustering = False
        cfg.episodic_single_trace_gain = 1.15
    elif variant == "A4_no_rpam":
        cfg.use_rpam = False
    elif variant == "full_model":
        pass
    elif variant == "M2_no_clustering":
        cfg.topic_clustering_mode = "none"
    elif variant == "M2_flat_kmeans":
        cfg.topic_clustering_mode = "flat_kmeans"
    elif variant == "M2_l1_only":
        cfg.topic_clustering_mode = "l1_only"
    elif variant == "M2_hierarchical":
        cfg.topic_clustering_mode = "hierarchical"
    elif variant == "D1_random":
        cfg.debunker_strategy = "random"
        cfg.use_citizen_stage3_kb = False
    elif variant == "D2_global_hot":
        cfg.debunker_strategy = "global_hot"
        cfg.use_citizen_stage3_kb = False
    elif variant == "D3_flat_kmeans_hot":
        cfg.debunker_strategy = "flat_kmeans_hot"
        cfg.use_citizen_stage3_kb = False
    elif variant == "D4_hierarchical_hot":
        cfg.debunker_strategy = "hierarchical_hot"
        cfg.use_citizen_stage3_kb = False
    elif variant == "D5_hierarchical_3level":
        cfg.debunker_strategy = "hierarchical_3level_hot"
        cfg.use_citizen_stage3_kb = False
    elif variant == "A1_only_l3":
        cfg.debunker_strategy = "abl_only_l3"
        cfg.use_citizen_stage3_kb = False
    elif variant == "A2_no_l2":
        cfg.debunker_strategy = "abl_no_l2"
        cfg.use_citizen_stage3_kb = False
    elif variant == "A3_no_l3":
        # Fair A3 (audit sec. 2): keep L2 cluster aggregation + cluster RAG budget, drop ONLY the L3 support filter.
        cfg.debunker_strategy = "abl_no_l3_support_filter"
        cfg.use_citizen_stage3_kb = False
    elif variant == "A3_legacy_no_l3":
        cfg.debunker_strategy = "hierarchical_hot"
        cfg.use_citizen_stage3_kb = False
    elif variant == "A4_no_anchor":
        cfg.debunker_strategy = "abl_no_anchor"
        cfg.use_citizen_stage3_kb = False
    elif variant == "A5_no_bg_sub":
        cfg.debunker_strategy = "abl_no_bg_sub"
        cfg.use_citizen_stage3_kb = False
    elif variant == "A6_no_cluster_rag":
        cfg.debunker_strategy = "abl_no_cluster_rag"
        cfg.use_citizen_stage3_kb = False
    elif variant == "S1_influencer_rarg":
        cfg.debunker_strategy = "sota_influencer_rarg"
        cfg.use_citizen_stage3_kb = False
    elif variant == "S2_checkworthiness_rarg":
        cfg.debunker_strategy = "sota_checkworthiness_rarg"
        cfg.use_citizen_stage3_kb = False
    elif variant == "S3_bertopic":
        cfg.debunker_strategy = "sota_bertopic"
        cfg.use_citizen_stage3_kb = False
    elif variant == "S4_hisevent":
        cfg.debunker_strategy = "sota_hisevent"
        cfg.use_citizen_stage3_kb = False
    elif variant == "S5_hypersed":
        cfg.debunker_strategy = "sota_hypersed"
        cfg.use_citizen_stage3_kb = False
    elif variant == "S6_topicgpt":
        cfg.debunker_strategy = "sota_topicgpt"
        cfg.use_citizen_stage3_kb = False
    elif variant == "H1_hisevent_l3":
        cfg.debunker_strategy = "hybrid_hisevent_l3"
        cfg.use_citizen_stage3_kb = False
    elif variant == "H2_topicgpt_l3":
        cfg.debunker_strategy = "hybrid_topicgpt_l3"
        cfg.use_citizen_stage3_kb = False
    else:
        raise ValueError(f"Unknown experiment variant: {variant}")
    return cfg
