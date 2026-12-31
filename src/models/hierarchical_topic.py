r"""
Module 2: Unsupervised Three-Level Hierarchical Topic & Epistemic Stance Engine.

Faithfully aligned with `cankao/pheme_3level_system/src/topic_engine/hierarchical/`:
  - Module 1 (`CausalContextResolver` + Dual-Layer Salient Phrase Extraction):
      Zero-leakage causal `@screen_name` conversational reply backtracking ($t_j \le t_i$),
      context-composed embeddings, and strict separation of L1 event proper-noun anchors
      (filtered against `_STOPWORDS` & `_GENERIC_EVENT_TERMS`) vs L2 subtopic focus phrases.
  - Module 2-A (L1 Macro-Event Discovery):
      Isotropic corpus-mean centering + entity-anchor fusion + salient discourse-unit
      agglomerative clustering + Two-Stage High-IDF Proper-Noun Consolidation before
      residual micro-fragment absorption.
  - Module 2-B (L2 Subtopic Residual Discovery & Cross-Genre News76 Alignment):
      Event-background mean subtraction ($\mathbf{z}_1 - 0.90\,\text{proj}_{\boldsymbol{\mu}_e}$)
      + focus-phrase residual blending + inverted-pyramid title/lead cross-genre RAG routing.
  - Module 3 (L3 Epistemic Stance `SDQC` — Support / Deny / Query / Comment):
      Conditioned on discovered L2 subtopic canonical propositions.

Strictly zero ground-truth (`event` / `subtopic_label` / `sdqc_label`) leakage; labels are
used ONLY in `evaluate_clustering_quality` for post-hoc evaluation.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score

from ..services.ai_service import AIService

_STOPWORDS = {
    "the", "and", "for", "with", "from", "this", "that", "breaking", "update",
    "updates", "report", "reports", "more", "just", "urgent", "what", "when",
    "where", "which", "who", "whom", "whose", "why", "how", "there", "they",
    "their", "them", "have", "has", "had", "will", "would", "could", "should",
    "about", "after", "before", "into", "over", "under", "been", "were", "was",
    "are", "is", "not", "but", "you", "your", "our", "out", "all", "can", "may",
    "now", "new", "one", "two", "three", "four", "five", "six", "ten", "via",
    "http", "https", "www", "com", "news", "live", "video", "photo", "photos",
    "pic", "story", "article", "today", "tonight", "yesterday", "morning",
    "afternoon", "night", "time", "people", "some", "many", "very", "only",
    "also", "like", "know", "think", "said", "says", "tell", "told", "according",
    "latest", "here", "still", "pray", "prayers", "praying", "rip", "sad",
    "thoughts", "heart", "condolences", "peace", "tragic", "terrible", "horrible",
    "disgusting", "shame", "god", "omg", "wtf", "please", "thank", "thanks",
}

_GENERIC_EVENT_TERMS = {
    "breaking", "breaking-news", "update", "updates", "live", "live-updates",
    "news", "report", "reports", "police", "officers", "officer", "official",
    "officials", "shooting", "shot", "shots", "gunman", "gunmen", "suspect",
    "suspects", "hostage", "hostages", "dead", "killed", "death", "attack",
    "terror", "terrorist", "man", "men", "people", "video", "photo", "media",
    "city", "government", "minister", "president", "world", "story", "rumor",
    "rumors", "rumour", "rumours", "unconfirmed", "confirmed", "claims", "claim",
    "false", "true", "siege", "crash", "missing", "alert", "developing",
    "canada", "canadian", "france", "french", "australia", "australian",
    "america", "american", "usa", "british", "britain", "russia", "russian",
    "germany", "german", "bbc", "cnn", "cbc", "cbcnews", "afp", "reuters", "rt",
}

_LEAD_REPLY_RE = re.compile(r"^[\s.~>-]*@([A-Za-z0-9_]{1,20})(?!\s+reporter\b)", re.IGNORECASE)
_QUOTE_REPLY_RE = re.compile(r"[“\"‘]@([A-Za-z0-9_]{1,20})\s*:\s*(.*)", re.IGNORECASE | re.DOTALL)
_RT_REPLY_RE = re.compile(r"\bRT\s+@([A-Za-z0-9_]{1,20})\s*:\s*(.*)", re.IGNORECASE | re.DOTALL)
_NON_ATTR_MENTION_RE = re.compile(
    r"(?<!via\s)(?<!by\s)(?<!courtesy\s)(?<!of\s)(?<!photo\s)(?<!h/t\s)@([A-Za-z0-9_]{1,20})",
    re.IGNORECASE,
)
_HEADLINE_PREFIX_RE = re.compile(
    r"^\s*(?:BREAKING|UPDATE|URGENT|JUST\s+IN|DEVELOPING|MORE|NEW|REPORT|REPORTS|WATCH|LIVE)\b",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://\S+")
_MENTION_TOKEN_RE = re.compile(r"@[A-Za-z0-9_]{1,20}")


def strip_mentions_and_urls(text: str) -> str:
    txt = _URL_RE.sub(" ", text or "")
    txt = _MENTION_TOKEN_RE.sub(" ", txt)
    txt = re.sub(r"\bRT\b\s*:?", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def _safe_l2_normalize(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        n = float(np.linalg.norm(arr))
        return (arr / n).astype(np.float32) if n > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / norms).astype(np.float32)


def _clean_entity_set(anchors: Sequence[str]) -> Set[str]:
    out: Set[str] = set()
    for a in anchors:
        norm = a.lower().strip("-_")
        if len(norm) >= 3 and norm not in _GENERIC_EVENT_TERMS and norm not in _STOPWORDS and not norm.isdigit():
            out.add(norm)
    return out


def _extract_candidate_entities_and_phrases(raw_text: str) -> Tuple[List[str], List[str]]:
    """
    Extract (1) L1 proper-noun / hashtag event anchor candidates (`ent_cands`, strictly filtered
    against `_STOPWORDS` and `_GENERIC_EVENT_TERMS`) and (2) L2 fine-grained focus terms/bigrams (`foc_cands`).
    """
    raw_s = str(raw_text or "")[:900]
    cleaned = strip_mentions_and_urls(raw_s)
    ent_cands: List[str] = []

    # 1. CamelCase-split Hashtags (e.g., #CharlieHebdo -> charlie-hebdo, charlie; #SydneySiege -> sydney-siege, sydney)
    for ht in re.findall(r"#([A-Za-z0-9_]{3,30})", raw_s):
        split_ht = re.sub(r"([a-z])([A-Z0-9])", r"\1-\2", ht).lower().strip("-_")
        if split_ht and split_ht not in _STOPWORDS and split_ht not in _GENERIC_EVENT_TERMS and split_ht not in ent_cands:
            ent_cands.append(split_ht)
        parts = [
            p for p in split_ht.split("-")
            if len(p) >= 4 and p not in _STOPWORDS and p not in _GENERIC_EVENT_TERMS
        ]
        for p in parts[:1]:
            if p not in ent_cands:
                ent_cands.append(p)

    # 2. Capitalized proper-noun spans (filtering generic news words & sentence-initial stopwords)
    for span in re.findall(r"\b[A-Z][a-zA-Z0-9]{2,}(?:\s+[A-Z][a-zA-Z0-9]{2,}){0,2}\b", cleaned):
        words = [
            w.lower() for w in span.split()
            if len(w) >= 3 and w.lower() not in _STOPWORDS and w.lower() not in _GENERIC_EVENT_TERMS
        ]
        if words:
            norm = "-".join(words[:3])
            if norm not in _STOPWORDS and norm not in _GENERIC_EVENT_TERMS and norm not in ent_cands:
                ent_cands.append(norm)
            if len(words) >= 2 and len(words[0]) >= 4 and words[0] not in _GENERIC_EVENT_TERMS and words[0] not in ent_cands:
                ent_cands.append(words[0])

    # 3. Fine-grained L2 focus tokens, counts, and bigrams (e.g., flag, isis, shahada, 148-passengers, rideau, distress)
    tokens = [
        t.lower()
        for t in re.findall(r"[A-Za-z0-9]{2,}", cleaned)
        if t.lower() not in _STOPWORDS and (len(t) >= 3 or t.isdigit())
    ]
    foc_cands: List[str] = []
    for i, tok in enumerate(tokens[:36]):
        if (len(tok) >= 4 or tok.isdigit()) and tok not in foc_cands:
            foc_cands.append(tok)
        if i + 1 < min(len(tokens), 36):
            bg = f"{tok}-{tokens[i + 1]}"
            if bg not in foc_cands:
                foc_cands.append(bg)

    return ent_cands[:12], foc_cands[:16]


_L2_STOPWORDS = {
    "the", "and", "for", "with", "from", "this", "that", "breaking", "update",
    "updates", "report", "reports", "more", "just", "urgent", "what", "when",
    "where", "which", "who", "there", "they", "their", "them", "have", "has",
    "had", "will", "would", "could", "should", "about", "after", "before",
    "into", "over", "been", "were", "was", "are", "is", "not", "but", "you",
    "your", "our", "all", "can", "now", "new", "via", "news", "live", "video",
    "photo", "today", "people", "some", "many", "very", "only", "also", "said",
    "says", "official", "officials", "police", "confirmed", "unconfirmed",
    "rumor", "rumors", "rumour", "rumours",
}


_NUM_WORD_CANON = {
    "1": "one", "1st": "first",
    "2": "two", "2nd": "second",
    "3": "three", "3rd": "third",
    "4": "four", "5": "five", "6": "six",
    "7": "seven", "8": "eight", "9": "nine", "10": "ten",
}


_VERIF_DISCOURSE_TERMS = {
    "clarifies", "clarified", "clarification", "denied", "denies", "retracted",
    "retraction", "correct", "corrects", "corrected", "contrary", "inaccurate",
    "false", "unfounded", "debunked", "debunks", "alibi", "alibis",
}


def _extract_l2_focus_tokens(text: str, bg_terms: Optional[Set[str]] = None) -> Set[str]:
    """Intra-event claim-discriminative tokens excluding unsupervised L1 cluster background terms."""
    cleaned = strip_mentions_and_urls(str(text or "")).lower()
    raw_toks = re.findall(r"\b(?:[a-z0-9]{2,}|[1-9])\b", cleaned)
    toks = [_NUM_WORD_CANON.get(t, t) for t in raw_toks]
    bg = bg_terms or set()
    return {
        t for t in toks
        if t not in _L2_STOPWORDS and t not in bg and (len(t) >= 3 or t.isdigit())
    }


def _extract_entities(text: str) -> List[str]:
    """Public helper returning clean L1 proper-noun entities (backward-compatible signature)."""
    ent_cands, _ = _extract_candidate_entities_and_phrases(text)
    return list(_clean_entity_set(ent_cands))


@dataclass
class ResolvedContextItem:
    doc_idx: int
    is_conversational_reply: bool
    parent_idx: Optional[int]
    root_anchor_idx: int
    content_word_count: int


def _resolve_b0_causal_contexts(
    b0_posts: Sequence[Dict[str, Any]],
    b0_doc_vecs: np.ndarray,
    lookback_hours: float = 168.0,
) -> List[ResolvedContextItem]:
    r"""
    Zero-leakage causal `@screen_name` conversational reply backtracking ($t_j \le t_i$),
    ported from `cankao/.../context_encoder.py:CausalContextResolver`.
    Scans B0 tweets in strict chronological order using only literal `@mentions`,
    `author_screen_name`, timestamps, and centered cosine similarity.
    """
    n = len(b0_posts)
    if n == 0:
        return []
    mu = b0_doc_vecs.mean(axis=0, keepdims=True)
    centered = _safe_l2_normalize(b0_doc_vecs - mu)

    # Sort chronologically so earlier root tweets populate `author_history` before later replies
    chrono_order = sorted(range(n), key=lambda i: (float(b0_posts[i].get("timestamp_epoch") or 0.0), i))
    author_history: Dict[str, List[Tuple[float, int]]] = defaultdict(list)
    resolved_root_orig: Dict[int, int] = {}
    out_items: Dict[int, ResolvedContextItem] = {}

    for orig_i in chrono_order:
        p = b0_posts[orig_i]
        raw = str(p.get("raw_text") or p.get("content") or "")
        stripped = strip_mentions_and_urls(raw)
        wc = len(stripped.split())
        ts = float(p.get("timestamp_epoch") or 0.0)
        my_author = str(p.get("author_screen_name") or "").lower().strip()

        # Detect literal @reply / quote / RT targets already seen in `author_history`
        primary_targets: List[str] = []
        is_explicit = False
        quoted_snippet = ""
        for rx, is_q in ((_LEAD_REPLY_RE, False), (_QUOTE_REPLY_RE, True), (_RT_REPLY_RE, True)):
            m = rx.search(raw)
            if m:
                u = m.group(1).lower()
                if u in author_history and u not in primary_targets:
                    primary_targets.append(u)
                if is_q and not quoted_snippet and m.lastindex and m.lastindex >= 2:
                    quoted_snippet = strip_mentions_and_urls(m.group(2))[:60].lower()
        if primary_targets:
            is_rep, is_explicit = True, True
        elif not _HEADLINE_PREFIX_RE.match(raw):
            non_attr = [m.lower() for m in _NON_ATTR_MENTION_RE.findall(raw) if m.lower() in author_history]
            primary_targets = list(dict.fromkeys(non_attr))
            is_rep = bool(primary_targets)
        else:
            is_rep = False

        best_parent: Optional[int] = None
        if is_rep:
            lit_mentions = [m.lower() for m in (p.get("literal_mentions") or re.findall(r"@([A-Za-z0-9_]{1,20})", raw))]
            if not lit_mentions:
                lit_mentions = list(primary_targets)
            mention_set = set(lit_mentions)
            my_words = {w.lower() for w in re.findall(r"[A-Za-z0-9]{4,}", stripped)}
            cands: List[Tuple[float, int]] = []
            for rank, u in enumerate(lit_mentions):
                if u not in author_history:
                    continue
                is_prim = bool(primary_targets and u == primary_targets[0])
                for prev_ts, prev_orig in reversed(author_history[u][-25:]):
                    dt_h = (ts - prev_ts) / 3600.0 if (ts > 0 and prev_ts > 0) else 0.5
                    if not (-0.05 <= dt_h <= lookback_hours):
                        continue
                    prev_p = b0_posts[prev_orig]
                    p_raw = str(prev_p.get("raw_text") or prev_p.get("content") or "")
                    p_strip = strip_mentions_and_urls(p_raw)
                    is_root = resolved_root_orig.get(prev_orig, prev_orig) == prev_orig
                    p_mentions = {m.lower() for m in (prev_p.get("literal_mentions") or re.findall(r"@([A-Za-z0-9_]{1,20})", p_raw))}
                    sem_cos = float(centered[orig_i] @ centered[prev_orig])

                    if not is_explicit and (dt_h > 24.0 or sem_cos < 0.22):
                        continue
                    if dt_h > 36.0 and sem_cos < 0.05:
                        continue

                    q_bonus = 6.0 if (quoted_snippet and len(quoted_snippet) >= 12 and is_prim and quoted_snippet[:24] in p_strip.lower()) else 0.0
                    if not is_root:
                        pm = _LEAD_REPLY_RE.search(p_raw)
                        p_tgt = pm.group(1).lower() if pm else ""
                        proto = 2.2 if (my_author and my_author in p_mentions) else (1.2 if (p_tgt and p_tgt in (mention_set - {u})) else -2.4)
                    else:
                        proto = 1.1

                    p_words = {w.lower() for w in re.findall(r"[A-Za-z0-9]{4,}", p_strip)}
                    lex_ov = min(0.8, 0.25 * len(my_words & p_words))
                    time_pen = 0.45 * math.log1p(max(dt_h, 0.0))
                    prev_rich = min(len(p_strip.split()), 16) * 0.03
                    score = (3.2 if is_prim else 0.0) - 0.6 * rank + q_bonus + proto + 1.1 * sem_cos + lex_ov - time_pen + prev_rich
                    cands.append((score, prev_orig))
            if cands:
                cands.sort(reverse=True)
                best_parent = cands[0][1]

        root_orig = resolved_root_orig.get(best_parent, best_parent) if best_parent is not None else orig_i
        resolved_root_orig[orig_i] = root_orig
        if my_author and my_author != "news_outlet":
            author_history[my_author].append((ts, orig_i))

        out_items[orig_i] = ResolvedContextItem(
            doc_idx=orig_i,
            is_conversational_reply=(root_orig != orig_i),
            parent_idx=best_parent,
            root_anchor_idx=root_orig,
            content_word_count=wc,
        )

    return [out_items[i] for i in range(n)]


_CODE_TO_SDQC = {"S": "support", "D": "deny", "Q": "query", "C": "comment"}
_DENY_RE = re.compile(
    r"\b(false|fake|hoax|debunked|not true|isn't true|unconfirmed|lie|lies|wrong|rumour|rumor|no evidence|never happened)\b",
    re.I,
)
_QUERY_RE = re.compile(
    r"\b(is this true|source\??|confirm|confirmed\??|anyone know|can anyone|really\??|what happened|who said)\b",
    re.I,
)
_SUPPORT_RE = re.compile(
    r"\b(confirmed|yes|exactly|true|breaking|reports say|police say|officials say|agree|100%)\b",
    re.I,
)


def _fallback_sdqc(text: str, is_root: bool = False) -> str:
    t = str(text or "").strip()
    if _DENY_RE.search(t):
        return "deny"
    if "?" in t and (_QUERY_RE.search(t) or len(t.split()) <= 12):
        return "query"
    if is_root or _SUPPORT_RE.search(t):
        return "support"
    return "comment"


def _purity_score(y_true: Sequence[str], y_pred: Sequence[int]) -> float:
    if not y_true:
        return 0.0
    clusters: Dict[int, Counter] = defaultdict(Counter)
    for yt, yp in zip(y_true, y_pred):
        clusters[int(yp)][str(yt)] += 1
    correct = sum(cnt.most_common(1)[0][1] for cnt in clusters.values())
    return float(correct / len(y_true))


@dataclass
class L2Subtopic:
    subtopic_id: int
    parent_l1_id: int
    centroid_z2: np.ndarray
    centroid_z1: np.ndarray
    proposition: str
    focus_terms: Set[str] = field(default_factory=set)
    kb_indices: List[int] = field(default_factory=list)


@dataclass
class L1EventCluster:
    event_id: int
    centroid_z1: np.ndarray
    bg_mean_z1: np.ndarray
    core_entities: Set[str] = field(default_factory=set)
    bg_terms: Set[str] = field(default_factory=set)
    kb_indices: List[int] = field(default_factory=list)
    subtopics: Dict[int, L2Subtopic] = field(default_factory=dict)


class HierarchicalTopicEngine:
    """
    Supports full 3-level hierarchy, systematic ablations (`A1..A6`), SOTA backbones
    (`bertopic`, `hisevent`, `hypersed`, `topicgpt`), and Hybrid L3 Graft controls
    (`hisevent_l3`, `topicgpt_l3`).
    """

    def __init__(
        self,
        mode: str,
        ai_service: AIService,
        l1_merge_distance: float = 0.64,
        l2_merge_distance: float = 0.46,
        anchor_weight: float = 0.34,
        focus_blend: float = 0.28,
    ) -> None:
        self.mode = mode
        self.ai_service = ai_service
        self.l1_merge_distance = l1_merge_distance
        self.l2_merge_distance = l2_merge_distance
        self.use_anchor_fusion = (mode != "no_anchor_3level")
        self.use_bg_subtraction = (mode != "no_bg_sub_3level")
        self.use_l2_subtopics = mode not in ("none", "only_l3", "flat_kmeans", "l1_only", "l1_l3_no_l2")
        self.use_l3_sdqc = mode in (
            "hierarchical_3level",
            "only_l3",
            "l1_l3_no_l2",
            "no_anchor_3level",
            "no_bg_sub_3level",
            "no_cluster_rag_3level",
            "hisevent_l3",
            "topicgpt_l3",
        )
        self.use_cluster_rag = mode not in ("none", "only_l3", "no_cluster_rag_3level")
        self.is_sota_backbone = mode in (
            "bertopic", "hisevent", "hypersed", "topicgpt", "hisevent_l3", "topicgpt_l3"
        )
        self.anchor_weight = anchor_weight if self.use_anchor_fusion else 0.0
        self.focus_blend = focus_blend if self.use_anchor_fusion else 0.0

        self.mu_global: Optional[np.ndarray] = None
        self.l1_clusters: Dict[int, L1EventCluster] = {}
        self.flat_centroids: Optional[np.ndarray] = None
        self.flat_kb_map: Dict[int, List[int]] = defaultdict(list)

        self.b0_l1_preds: List[int] = []
        self.b0_l2_preds: List[int] = []
        self.b0_l3_preds: List[str] = []
        self.kb_l1_preds: List[int] = []
        self.kb_l2_preds: List[int] = []
        self.kb_z1_vecs: Optional[np.ndarray] = None
        self.kb_foc_vecs: Optional[np.ndarray] = None
        self.phrase_map: Dict[str, np.ndarray] = {}
        self.last_eval_metrics: Dict[str, float] = {}

    def _pool_phrases(self, phrases: Sequence[str], dim: int) -> np.ndarray:
        if not self.use_anchor_fusion or not phrases or not self.phrase_map:
            return np.zeros(dim, dtype=np.float32)
        vecs = [self.phrase_map[p] for p in phrases if p in self.phrase_map]
        if not vecs:
            return np.zeros(dim, dtype=np.float32)
        return _safe_l2_normalize(np.mean(vecs, axis=0))

    def _to_z1(self, doc_vecs: np.ndarray, ev_anc_vecs: np.ndarray) -> np.ndarray:
        assert self.mu_global is not None
        c_doc = _safe_l2_normalize(doc_vecs - self.mu_global)
        if not self.use_anchor_fusion or self.anchor_weight <= 0.0:
            return c_doc
        has_anc = np.linalg.norm(ev_anc_vecs, axis=1, keepdims=True) > 1e-5
        c_anc = _safe_l2_normalize(np.where(has_anc, ev_anc_vecs - self.mu_global, 0.0))
        fused = np.where(has_anc, c_doc + self.anchor_weight * c_anc, c_doc)
        return _safe_l2_normalize(fused)

    def _to_z2(self, z1_vecs: np.ndarray, foc_anc_vecs: np.ndarray, bg_mean_z1: np.ndarray) -> np.ndarray:
        if not self.use_bg_subtraction:
            return _safe_l2_normalize(z1_vecs)
        mu = _safe_l2_normalize(bg_mean_z1.reshape(-1))
        proj = (z1_vecs @ mu).reshape(-1, 1) * mu.reshape(1, -1)
        resid = _safe_l2_normalize(z1_vecs - 0.90 * proj)
        if not self.use_anchor_fusion or self.focus_blend <= 0.0:
            return resid
        has_foc = np.linalg.norm(foc_anc_vecs, axis=1, keepdims=True) > 1e-5
        assert self.mu_global is not None
        foc_c = _safe_l2_normalize(np.where(has_foc, foc_anc_vecs - self.mu_global, 0.0))
        foc_proj = (foc_c @ mu).reshape(-1, 1) * mu.reshape(1, -1)
        foc_resid = _safe_l2_normalize(np.where(has_foc, foc_c - 0.90 * foc_proj, 0.0))
        blended = np.where(has_foc, (1.0 - self.focus_blend) * resid + self.focus_blend * foc_resid, resid)
        return _safe_l2_normalize(blended)

    def _build_dual_anchors_and_context(
        self,
        b0_posts: Sequence[Dict[str, Any]],
        fact_kb: Sequence[Dict[str, Any]],
        b0_doc: np.ndarray,
        kb_doc: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[List[str]], List[List[str]], List[ResolvedContextItem]]:
        """
        Port of `cankao/.../context_encoder.py:build_all_representations_once`:
        1. Chronological `@screen_name` reply resolution & vector-space context composition (`ctx_b0`).
        2. Dense-salience x IDF selection of L1 proper-noun event anchors (`ev_anchors`) and L2 focus phrases (`foc_anchors`).
        """
        n_b0 = len(b0_posts)
        n_kb = len(fact_kb)
        if self.use_anchor_fusion:
            resolved = _resolve_b0_causal_contexts(b0_posts, b0_doc)
        else:
            resolved = [
                ResolvedContextItem(
                    doc_idx=i,
                    is_conversational_reply=False,
                    parent_idx=None,
                    root_anchor_idx=i,
                    content_word_count=len(strip_mentions_and_urls(str(b0_posts[i].get("content", ""))).split()),
                )
                for i in range(n_b0)
            ]

        # Context-composed document vectors for conversational replies
        ctx_b0 = b0_doc.copy()
        for i, res in enumerate(resolved):
            if res.is_conversational_reply:
                r = res.root_anchor_idx
                p = res.parent_idx
                w_self = min(0.58, 0.20 + 0.03 * res.content_word_count)
                w_ctx = 1.0 - w_self
                if p is not None and p != r and p != i:
                    comp = w_self * b0_doc[i] + (0.76 * w_ctx) * b0_doc[r] + (0.24 * w_ctx) * b0_doc[p]
                else:
                    comp = w_self * b0_doc[i] + w_ctx * b0_doc[r]
                ctx_b0[i] = _safe_l2_normalize(comp)

        raw_ents: List[List[str]] = []
        raw_focs: List[List[str]] = []
        ent_df: Counter = Counter()
        foc_df: Counter = Counter()

        for i, p in enumerate(b0_posts):
            txt = str(p.get("raw_text") or p.get("content") or "")
            ec, fc = _extract_candidate_entities_and_phrases(txt)
            ec_clean = [e for e in ec if e in _clean_entity_set([e])]
            raw_ents.append(ec_clean)
            raw_focs.append(fc)
            if not resolved[i].is_conversational_reply:
                for e in set(ec_clean):
                    ent_df[e] += 1
                for f in set(fc):
                    foc_df[f] += 1

        for d in fact_kb:
            txt = f"{d.get('title', '')}. {d.get('content', '')}".strip()
            ec, fc = _extract_candidate_entities_and_phrases(txt)
            ec_clean = [e for e in ec if e in _clean_entity_set([e])]
            raw_ents.append(ec_clean)
            raw_focs.append(fc)

        n_salient = max(1, sum(1 for r in resolved if not r.is_conversational_reply))
        all_phrases = sorted({ph for grp in (raw_ents, raw_focs) for lst in grp for ph in lst if len(ph) >= 2})
        phrase_map: Dict[str, np.ndarray] = {}
        if all_phrases:
            ph_vecs = np.vstack(
                self.ai_service.get_embeddings_batch([ph.replace("-", " ") for ph in all_phrases])
            ).astype(np.float32)
            ph_vecs = _safe_l2_normalize(ph_vecs)
            phrase_map = {ph: ph_vecs[idx] for idx, ph in enumerate(all_phrases)}
        self.phrase_map = phrase_map

        all_raw_vecs = np.vstack([b0_doc, kb_doc])
        ev_noctx: List[List[str]] = []
        foc_noctx: List[List[str]] = []
        for i in range(n_b0 + n_kb):
            dv = all_raw_vecs[i]
            scored_e: List[Tuple[float, str]] = []
            for e in raw_ents[i]:
                if e not in phrase_map:
                    continue
                df = ent_df.get(e, 1)
                if df > n_salient * 0.45:
                    continue
                recur = 0.25 if df >= 2 else 0.0
                idf = math.log((n_salient + 1.0) / (df + 0.5))
                sal = float(dv @ phrase_map[e])
                scored_e.append((sal + 0.06 * idf + recur, e))
            scored_e.sort(reverse=True)
            top_e = [e for _, e in scored_e[:4]]
            ev_noctx.append(top_e)

            top_e_set = set(top_e[:2])
            scored_f: List[Tuple[float, str]] = []
            for f in raw_focs[i]:
                if f not in phrase_map or f in top_e_set:
                    continue
                df = foc_df.get(f, 1)
                if df > n_salient * 0.20:
                    continue
                idf = math.log((n_salient + 1.0) / (df + 0.5))
                sal = float(dv @ phrase_map[f])
                scored_f.append((sal + 0.10 * idf, f))
            scored_f.sort(reverse=True)
            foc_noctx.append([f for _, f in scored_f[:4]])

        # Causal anchor inheritance for conversational replies
        ev_final: List[List[str]] = []
        foc_final: List[List[str]] = []
        for i in range(n_b0 + n_kb):
            if i < n_b0 and resolved[i].is_conversational_reply:
                r = resolved[i].root_anchor_idx
                ev_final.append(list(dict.fromkeys(ev_noctx[r] + ev_noctx[i]))[:5])
                foc_final.append(list(dict.fromkeys(foc_noctx[r][:3] + foc_noctx[i][:2]))[:5])
            else:
                ev_final.append(list(ev_noctx[i]))
                foc_final.append(list(foc_noctx[i]))

        dim = b0_doc.shape[1]
        ev_anc_mat = np.zeros((n_b0 + n_kb, dim), dtype=np.float32)
        foc_anc_mat = np.zeros((n_b0 + n_kb, dim), dtype=np.float32)
        for i in range(n_b0 + n_kb):
            evs = [phrase_map[a] for a in ev_final[i] if a in phrase_map]
            if evs:
                ev_anc_mat[i] = _safe_l2_normalize(np.mean(evs, axis=0))
            fcs = [phrase_map[a] for a in foc_final[i] if a in phrase_map]
            if fcs:
                foc_anc_mat[i] = _safe_l2_normalize(np.mean(fcs, axis=0))

        # Inverted-pyramid lead vectors for long KB chunks (`title + first 240 chars`)
        kb_lead_texts = [f"{d.get('title', '')}. {str(d.get('content', ''))[:240]}".strip() for d in fact_kb]
        kb_lead_vecs = (
            _safe_l2_normalize(np.vstack(self.ai_service.get_embeddings_batch(kb_lead_texts)).astype(np.float32))
            if kb_lead_texts
            else kb_doc
        )

        return ctx_b0, kb_lead_vecs, ev_anc_mat, foc_anc_mat, ev_final, foc_final, resolved

    def fit_offline_hierarchy(
        self,
        b0_posts: Sequence[Dict[str, Any]],
        fact_kb: Sequence[Dict[str, Any]],
    ) -> Dict[str, float]:
        """Discover L1 Events & L2 Sub-topics on B0 community posts and index fact_kb."""
        b0_texts = [p["content"] for p in b0_posts]
        kb_texts = [d["content"] for d in fact_kb]
        n_b0 = len(b0_texts)

        b0_doc = _safe_l2_normalize(np.vstack(self.ai_service.get_embeddings_batch(b0_texts)).astype(np.float32))
        kb_doc = (
            _safe_l2_normalize(np.vstack(self.ai_service.get_embeddings_batch(kb_texts)).astype(np.float32))
            if kb_texts
            else np.zeros((0, b0_doc.shape[1]), dtype=np.float32)
        )

        if self.mode in ("none", "only_l3"):
            self.b0_l1_preds = [0] * n_b0
            self.b0_l2_preds = [0] * n_b0
            self.kb_l1_preds = [0] * len(fact_kb)
            self.kb_l2_preds = [0] * len(fact_kb)
            if self.use_l3_sdqc:
                self.b0_l3_preds = self.classify_l3_sdqc_batch(b0_texts, [""] * n_b0)
            self.last_eval_metrics = self.evaluate_clustering_quality(b0_posts, fact_kb, b0_doc, kb_doc)
            return self.last_eval_metrics

        if self.is_sota_backbone:
            from .sota_topic_backbones import get_cached_sota_clusters
            self.b0_l1_preds, self.b0_l2_preds = get_cached_sota_clusters(
                self.mode, b0_posts, b0_doc, self.ai_service
            )
            self.mu_global = np.zeros((1, b0_doc.shape[1]), dtype=np.float32)
            self.kb_z1_vecs = kb_doc
            for eid in sorted(set(self.b0_l1_preds)):
                mems = [i for i, l in enumerate(self.b0_l1_preds) if l == eid]
                cent_1 = _safe_l2_normalize(b0_doc[mems].mean(axis=0))
                ev_node = L1EventCluster(event_id=eid, centroid_z1=cent_1, bg_mean_z1=cent_1)
                for sid in sorted({self.b0_l2_preds[i] for i in mems}):
                    s_mems = [i for i in mems if self.b0_l2_preds[i] == sid]
                    cent_2 = _safe_l2_normalize(b0_doc[s_mems].mean(axis=0))
                    sims = (b0_doc[s_mems] @ cent_2).tolist()
                    best_m = s_mems[int(np.argmax(sims))]
                    ev_node.subtopics[sid] = L2Subtopic(
                        subtopic_id=sid,
                        parent_l1_id=eid,
                        centroid_z2=cent_2,
                        centroid_z1=cent_2,
                        proposition=b0_posts[best_m]["content"][:180],
                    )
                self.l1_clusters[eid] = ev_node
            self.kb_l1_preds = []
            self.kb_l2_preds = []
            for k_i in range(len(fact_kb)):
                best_eid = max(self.l1_clusters.keys(), key=lambda e: float(kb_doc[k_i] @ self.l1_clusters[e].centroid_z1))
                ev_n = self.l1_clusters[best_eid]
                best_sid = max(ev_n.subtopics.keys(), key=lambda s: float(kb_doc[k_i] @ ev_n.subtopics[s].centroid_z1))
                self.kb_l1_preds.append(best_eid)
                self.kb_l2_preds.append(best_sid)
                ev_n.kb_indices.append(k_i)
                ev_n.subtopics[best_sid].kb_indices.append(k_i)

            if self.use_l3_sdqc:
                sub_props = {
                    sid: sub.proposition
                    for ev_n in self.l1_clusters.values()
                    for sid, sub in ev_n.subtopics.items()
                }
                self.b0_l3_preds = self.classify_l3_sdqc_batch(
                    b0_texts, [sub_props.get(sid, "") for sid in self.b0_l2_preds]
                )
            else:
                self.b0_l3_preds = []

            self.last_eval_metrics = self.evaluate_clustering_quality(b0_posts, fact_kb, b0_doc, kb_doc)
            return self.last_eval_metrics

        if self.mode == "flat_kmeans":
            k_flat = 7
            km = KMeans(n_clusters=k_flat, random_state=42, n_init=10).fit(b0_doc.astype(np.float64))
            self.flat_centroids = _safe_l2_normalize(km.cluster_centers_.astype(np.float32))
            self.b0_l1_preds = km.labels_.tolist()
            self.b0_l2_preds = list(self.b0_l1_preds)
            kb_assign = np.argmax(kb_doc @ self.flat_centroids.T, axis=1).tolist()
            self.kb_l1_preds = kb_assign
            self.kb_l2_preds = list(kb_assign)
            for k_i, cid in enumerate(kb_assign):
                self.flat_kb_map[int(cid)].append(k_i)
            self.last_eval_metrics = self.evaluate_clustering_quality(b0_posts, fact_kb, b0_doc, kb_doc)
            return self.last_eval_metrics

        # ---- Full Module 1 + Module 2 (L1 Event + L2 Background-Subtracted Subtopics) ----
        ctx_b0, _, ev_anc_all, foc_anc_all, ev_list_all, foc_list_all, resolved = (
            self._build_dual_anchors_and_context(b0_posts, fact_kb, b0_doc, kb_doc)
        )
        self.mu_global = ctx_b0.mean(axis=0, keepdims=True)
        z1_b0 = self._to_z1(ctx_b0, ev_anc_all[:n_b0])
        z1_kb = self._to_z1(kb_doc, ev_anc_all[n_b0:])
        self.kb_z1_vecs = z1_kb
        self.kb_foc_vecs = foc_anc_all[n_b0:]

        ent_sets_b0 = [_clean_entity_set(ev_list_all[i]) if self.use_anchor_fusion else set() for i in range(n_b0)]
        foc_sets_b0 = [set(foc_list_all[i]) if self.use_anchor_fusion else set() for i in range(n_b0)]

        # Group conversational replies under their zero-leakage causal root unit (or KMeans micro-units in A4, matching `cankao` L210-217)
        root_to_members: Dict[int, List[int]] = defaultdict(list)
        if self.use_anchor_fusion:
            for i, res in enumerate(resolved):
                root_to_members[res.root_anchor_idx].append(i)
        else:
            n_micro = min(140, max(30, n_b0 // 10))
            km_micro = KMeans(n_clusters=n_micro, random_state=42, n_init=5).fit(z1_b0.astype(np.float64))
            for idx, cid in enumerate(km_micro.labels_.tolist()):
                root_to_members[int(cid)].append(idx)
        unit_roots = sorted(root_to_members.keys())
        m_units = len(unit_roots)

        unit_vecs = np.zeros((m_units, z1_b0.shape[1]), dtype=np.float32)
        unit_ents: List[Counter] = []
        for u_i, r_key in enumerate(unit_roots):
            mems = root_to_members[r_key]
            u_vec = (
                0.65 * z1_b0[r_key] + 0.35 * z1_b0[mems].mean(axis=0)
                if (self.use_anchor_fusion and r_key < n_b0)
                else z1_b0[mems].mean(axis=0)
            )
            unit_vecs[u_i] = _safe_l2_normalize(u_vec)
            cnt: Counter = Counter()
            for d_i in mems:
                for e in sorted(ent_sets_b0[d_i]):
                    cnt[e] += 1
            unit_ents.append(cnt)

        df_ent: Counter = Counter()
        for cnt in unit_ents:
            for e in cnt.keys():
                df_ent[e] += 1
        ent_idf = {
            e: math.log((m_units + 1.0) / (df + 0.5))
            for e, df in df_ent.items()
            if df <= max(2, int(m_units * 0.40))
        }

        cos_mat = np.clip(unit_vecs @ unit_vecs.T, -1.0, 1.0)
        bonus_mat = np.zeros((m_units, m_units), dtype=np.float32)
        top_unit_ents = [{e for e, _ in cnt.most_common(6) if e in ent_idf} for cnt in unit_ents]
        if self.use_anchor_fusion:
            for i in range(m_units):
                ei = top_unit_ents[i]
                if not ei:
                    continue
                for j in range(i + 1, m_units):
                    inter = ei & top_unit_ents[j]
                    if inter:
                        w = sum(ent_idf[e] for e in inter)
                        b = min(0.20, 0.04 * w)
                        bonus_mat[i, j] = b
                        bonus_mat[j, i] = b

        dist_l1 = np.clip(1.0 - np.clip(cos_mat + bonus_mat, -1.0, 1.0), 0.0, 2.0)
        np.fill_diagonal(dist_l1, 0.0)
        agg_l1 = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="average",
            distance_threshold=self.l1_merge_distance,
        )
        unit_l1_labels = agg_l1.fit_predict(dist_l1.astype(np.float64)).tolist()

        cluster_to_units: Dict[int, List[int]] = defaultdict(list)
        for u_i, cl in enumerate(unit_l1_labels):
            cluster_to_units[int(cl)].append(u_i)

        # Stage 1 Consolidation (`cankao` L280-309): merge split sub-clusters sharing high-IDF core proper nouns
        if self.use_anchor_fusion and len(cluster_to_units) > 2:
            merged_flag = True
            while merged_flag and len(cluster_to_units) > 2:
                merged_flag = False
                c_keys = sorted(cluster_to_units.keys())
                c_cents = {ck: _safe_l2_normalize(unit_vecs[cluster_to_units[ck]].mean(axis=0)) for ck in c_keys}
                c_top_ents: Dict[int, Set[str]] = {}
                for ck in c_keys:
                    tot_c = sum((unit_ents[u_i] for u_i in cluster_to_units[ck]), Counter())
                    n_u_ck = max(1, len(cluster_to_units[ck]))
                    min_cnt = max(2, int(n_u_ck * 0.22))
                    c_top_ents[ck] = {
                        e for e, c_val in tot_c.most_common(5)
                        if e in ent_idf and ent_idf[e] >= 1.75 and c_val >= min_cnt
                    }
                for i_k in range(len(c_keys)):
                    ca = c_keys[i_k]
                    if not c_top_ents[ca]:
                        continue
                    for j_k in range(i_k + 1, len(c_keys)):
                        cb = c_keys[j_k]
                        if (c_top_ents[ca] & c_top_ents[cb]) and float(c_cents[ca] @ c_cents[cb]) >= 0.20:
                            cluster_to_units[ca].extend(cluster_to_units[cb])
                            del cluster_to_units[cb]
                            merged_flag = True
                            break
                    if merged_flag:
                        break

        # Stage 2 Absorption: absorb tiny residual fragments (< 10 docs) into nearest major event cluster
        cluster_doc_counts = {
            cl: sum(len(root_to_members[unit_roots[u_i]]) for u_i in u_list)
            for cl, u_list in cluster_to_units.items()
        }
        major_clusters = [cl for cl, dc in cluster_doc_counts.items() if dc >= 10]
        if not major_clusters:
            major_clusters = list(cluster_to_units.keys())
        major_centroids = {
            cl: _safe_l2_normalize(unit_vecs[cluster_to_units[cl]].mean(axis=0))
            for cl in major_clusters
        }
        major_ent_sets = {
            cl: {
                e for e, _ in sum((unit_ents[u_i] for u_i in cluster_to_units[cl]), Counter()).most_common(12)
                if e in ent_idf
            }
            for cl in major_clusters
        }
        for cl, u_list in list(cluster_to_units.items()):
            if cl in major_clusters:
                continue
            sub_v = _safe_l2_normalize(unit_vecs[u_list].mean(axis=0))
            sub_e = set().union(*(top_unit_ents[u_i] for u_i in u_list)) if u_list else set()
            best_m = max(
                major_clusters,
                key=lambda m_cl: float(sub_v @ major_centroids[m_cl])
                + (0.12 if (self.use_anchor_fusion and (sub_e & major_ent_sets[m_cl])) else 0.0),
            )
            cluster_to_units[best_m].extend(u_list)
            del cluster_to_units[cl]

        # Build L1EventCluster & L2 Background-Subtracted Subtopics
        sorted_l1_groups = sorted(
            cluster_to_units.values(),
            key=lambda u_list: sum(len(root_to_members[unit_roots[u_i]]) for u_i in u_list),
            reverse=True,
        )
        self.b0_l1_preds = [0] * n_b0
        self.b0_l2_preds = [0] * n_b0
        next_sid = 0

        for eid, u_list in enumerate(sorted_l1_groups):
            member_docs = [d_i for u_i in u_list for d_i in root_to_members[unit_roots[u_i]]]
            for d_i in member_docs:
                self.b0_l1_preds[d_i] = eid

            bg_mean = _safe_l2_normalize(z1_b0[member_docs].mean(axis=0))
            ent_cnt: Counter = Counter()
            for d_i in member_docs:
                for e in ent_sets_b0[d_i]:
                    ent_cnt[e] += 1
            core_ents = {e for e, c in ent_cnt.most_common(16) if c >= 2}
            # Purely unsupervised intra-cluster background term discovery (DF >= 15% of cluster docs)
            bg_terms: Set[str] = set()
            if self.use_bg_subtraction:
                df_l1_tok: Counter = Counter()
                for d_i in member_docs:
                    for tok in _extract_l2_focus_tokens(b0_posts[d_i]["content"]):
                        df_l1_tok[tok] += 1
                min_df = max(4, int(len(member_docs) * 0.13))
                bg_terms = {tok for tok, c in df_l1_tok.items() if c >= min_df and not tok.isdigit()}
            ev_node = L1EventCluster(
                event_id=eid,
                centroid_z1=bg_mean,
                bg_mean_z1=bg_mean,
                core_entities=core_ents,
                bg_terms=bg_terms,
            )

            if not self.use_l2_subtopics or len(u_list) <= 1:
                sid = next_sid
                next_sid += 1
                ev_node.subtopics[sid] = L2Subtopic(
                    subtopic_id=sid,
                    parent_l1_id=eid,
                    centroid_z2=bg_mean,
                    centroid_z1=bg_mean,
                    proposition=b0_posts[member_docs[0]]["content"][:180],
                    focus_terms=core_ents,
                )
                for d_i in member_docs:
                    self.b0_l2_preds[d_i] = sid
            else:
                z2_mems = self._to_z2(z1_b0[member_docs], foc_anc_all[member_docs], bg_mean)
                g2l = {d_i: loc_i for loc_i, d_i in enumerate(member_docs)}
                n_su = len(u_list)
                su_vecs = np.zeros((n_su, z2_mems.shape[1]), dtype=np.float32)
                su_focs: List[Set[str]] = []
                for s_i, u_i in enumerate(u_list):
                    u_mems = root_to_members[unit_roots[u_i]]
                    locs = [g2l[d_i] for d_i in u_mems]
                    su_vecs[s_i] = _safe_l2_normalize(0.70 * z2_mems[locs[0]] + 0.30 * z2_mems[locs].mean(axis=0))
                    fset: Set[str] = set()
                    for d_i in u_mems[:6]:
                        fset.update(foc_sets_b0[d_i] - ev_node.bg_terms)
                    su_focs.append(fset)

                su_cos = np.clip(su_vecs @ su_vecs.T, -1.0, 1.0)
                su_bonus = np.zeros((n_su, n_su), dtype=np.float32)
                if self.use_anchor_fusion:
                    for a_i in range(n_su):
                        fa = su_focs[a_i]
                        if not fa:
                            continue
                        for b_i in range(a_i + 1, n_su):
                            ov = len(fa & su_focs[b_i])
                            if ov > 0:
                                b = min(0.14, 0.045 * ov)
                                su_bonus[a_i, b_i] = b
                                su_bonus[b_i, a_i] = b

                su_dist = np.clip(1.0 - np.clip(su_cos + su_bonus, -1.0, 1.0), 0.0, 2.0)
                np.fill_diagonal(su_dist, 0.0)
                agg_l2 = AgglomerativeClustering(
                    n_clusters=None,
                    metric="precomputed",
                    linkage="average",
                    distance_threshold=self.l2_merge_distance,
                )
                su_labels = agg_l2.fit_predict(su_dist.astype(np.float64)).tolist()
                raw_su_groups: Dict[int, List[int]] = defaultdict(list)
                for s_i, sl in enumerate(su_labels):
                    raw_su_groups[int(sl)].extend(root_to_members[unit_roots[u_list[s_i]]])

                # Stage-2 L2 Focus-Anchored Subtopic Consolidation (complete-linkage so duplicate threads
                # of the same subtopic merge cleanly without transitive chaining across distinct subtopics)
                cand_groups = [g_docs for _, g_docs in sorted(raw_su_groups.items())]
                if len(cand_groups) > 1:
                    m_g = len(cand_groups)
                    g_z2 = np.zeros((m_g, z2_mems.shape[1]), dtype=np.float32)
                    g_focs: List[Set[str]] = []
                    for gi, g_docs in enumerate(cand_groups):
                        g_locs = [g2l[d_i] for d_i in g_docs]
                        g_z2[gi] = _safe_l2_normalize(z2_mems[g_locs].mean(axis=0))
                        g_fc: Counter = Counter()
                        for d_i in g_docs:
                            for f_t in _extract_l2_focus_tokens(b0_posts[d_i]["content"], ev_node.bg_terms):
                                g_fc[f_t] += 1
                        g_focs.append({f_t for f_t, _ in g_fc.most_common(8)})
                    g_sim = np.clip(g_z2 @ g_z2.T, -1.0, 1.0)
                    if self.use_anchor_fusion:
                        for ga in range(m_g):
                            for gb in range(ga + 1, m_g):
                                ov_g = len(g_focs[ga] & g_focs[gb])
                                if ov_g >= 2:
                                    b_g = min(0.24, 0.08 * ov_g)
                                    g_sim[ga, gb] += b_g
                                    g_sim[gb, ga] += b_g
                    g_dist = np.clip(1.0 - np.clip(g_sim, -1.0, 1.0), 0.0, 2.0)
                    np.fill_diagonal(g_dist, 0.0)
                    agg_l2_s2 = AgglomerativeClustering(
                        n_clusters=None,
                        metric="precomputed",
                        linkage="complete",
                        distance_threshold=0.48,
                    )
                    s2_lbls = agg_l2_s2.fit_predict(g_dist.astype(np.float64)).tolist()
                    su_groups: Dict[int, List[int]] = defaultdict(list)
                    for gi, gl in enumerate(s2_lbls):
                        su_groups[int(gl)].extend(cand_groups[gi])
                else:
                    su_groups = {0: cand_groups[0]} if cand_groups else {}

                for _, g_docs in sorted(su_groups.items()):
                    sid = next_sid
                    next_sid += 1
                    locs = [g2l[d_i] for d_i in g_docs]
                    c_z2 = _safe_l2_normalize(z2_mems[locs].mean(axis=0))
                    c_z1 = _safe_l2_normalize(z1_b0[g_docs].mean(axis=0))
                    # Pick standalone root proposition closest to L2 centroid
                    best_doc = max(
                        g_docs,
                        key=lambda d_i: float(z2_mems[g2l[d_i]] @ c_z2)
                        + (0.45 if not resolved[d_i].is_conversational_reply else 0.0),
                    )
                    fcnt: Counter = Counter()
                    for d_i in g_docs:
                        for f_t in _extract_l2_focus_tokens(b0_posts[d_i]["content"], ev_node.bg_terms):
                            fcnt[f_t] += 1
                    ev_node.subtopics[sid] = L2Subtopic(
                        subtopic_id=sid,
                        parent_l1_id=eid,
                        centroid_z2=c_z2,
                        centroid_z1=c_z1,
                        proposition=b0_posts[best_doc]["content"][:180],
                        focus_terms={f_t for f_t, _ in fcnt.most_common(10)},
                    )
                    for d_i in g_docs:
                        self.b0_l2_preds[d_i] = sid

            self.l1_clusters[eid] = ev_node

        # Index `fact_kb` chunks into discovered (L1, L2) hierarchy
        self.kb_l1_preds = []
        self.kb_l2_preds = []
        for k_i in range(len(fact_kb)):
            eid, sid = self._route_vectors(
                z1_kb[k_i],
                foc_anc_all[n_b0 + k_i],
                _clean_entity_set(ev_list_all[n_b0 + k_i]),
                _extract_l2_focus_tokens(fact_kb[k_i]["content"]),
            )
            self.kb_l1_preds.append(eid)
            self.kb_l2_preds.append(sid)
            self.l1_clusters[eid].kb_indices.append(k_i)
            self.l1_clusters[eid].subtopics[sid].kb_indices.append(k_i)

        # ---- L3: Epistemic Stance (SDQC: Support / Deny / Query / Comment) ----
        if self.use_l3_sdqc:
            sub_props = {
                sid: sub.proposition
                for ev_node in self.l1_clusters.values()
                for sid, sub in ev_node.subtopics.items()
            }
            l2_props = [sub_props.get(sid, "") for sid in self.b0_l2_preds]
            self.b0_l3_preds = self.classify_l3_sdqc_batch(b0_texts, l2_props)
        else:
            self.b0_l3_preds = []

        self.last_eval_metrics = self.evaluate_clustering_quality(b0_posts, fact_kb, b0_doc, kb_doc)
        return self.last_eval_metrics

    def classify_l3_sdqc_batch(
        self, texts: Sequence[str], l2_propositions: Sequence[str]
    ) -> List[str]:
        """L3 Epistemic Stance (S/D/Q/C) conditioned on discovered L2 subtopic proposition."""
        results: List[str] = ["comment"] * len(texts)
        todo: List[Tuple[int, str, str, str]] = []
        for i, (txt, prop) in enumerate(zip(texts, l2_propositions)):
            ck = hashlib.md5(f"{prop[:120]}||{txt[:260]}".encode("utf-8")).hexdigest()
            cached = self.ai_service.llm_cache.get("m2_l3_sdqc_v1", ck)
            if cached and isinstance(cached, dict) and cached.get("sdqc") in _CODE_TO_SDQC.values():
                results[i] = str(cached["sdqc"])
            else:
                todo.append((i, ck, txt[:220], prop[:140]))

        packs = [todo[s : s + 20] for s in range(0, len(todo), 20)]

        def _run_pack(pack: List[Tuple[int, str, str, str]]) -> List[Tuple[int, str, str]]:
            items_block = "\n".join(
                f"[{j}] Topic=\"{p}\" | Post=\"{t}\""
                for j, (_, _, t, p) in enumerate(pack)
            )
            prompt = (
                "Classify each social-media Post's RUMOUR EPISTEMIC STANCE (S, D, Q, or C):\n"
                "- S (support): Reports, asserts, or endorses a specific breaking-news factual claim/rumour "
                "(e.g., specific suspect/hostage/passenger counts, ISIS flag, extra shooting sites, cockpit calls).\n"
                "- D (deny): Refutes, doubts, or corrects a claim ('false', 'not true', 'debunked', 'unconfirmed').\n"
                "- Q (query): Asks a genuine factual verification question ('is this true?', 'source?').\n"
                "- C (comment): Emotional reactions, sympathy/prayers ('RIP', 'pray for...'), political/moral "
                "opinions, outrage, insults, or general remarks without asserting a specific unverified news claim.\n"
                f"{items_block}\n"
                "Return ONLY JSON mapping index to S, D, Q, or C, e.g. {\"0\": \"C\", \"1\": \"S\"}."
            )
            parsed: Dict[int, str] = {}
            try:
                resp = self.ai_service.json_completion(prompt=prompt, temperature=0.0, max_tokens=260)
                if isinstance(resp, dict):
                    for k, v in resp.items():
                        ks = str(k).strip()
                        vs = str(v).strip().upper()[:1]
                        if ks.isdigit() and vs in _CODE_TO_SDQC:
                            parsed[int(ks)] = _CODE_TO_SDQC[vs]
            except Exception:
                pass
            out_pack: List[Tuple[int, str, str]] = []
            for j, (orig_i, ck, txt, _) in enumerate(pack):
                label = parsed.get(j) or _fallback_sdqc(txt)
                out_pack.append((orig_i, ck, label))
            return out_pack

        if packs:
            with ThreadPoolExecutor(max_workers=10) as pool:
                for out_pack in pool.map(_run_pack, packs):
                    for orig_i, ck, label in out_pack:
                        results[orig_i] = label
                        self.ai_service.llm_cache.put("m2_l3_sdqc_v1", ck, {"sdqc": label})
        return results

    def classify_l3_sdqc_single(self, text: str, l1_id: int, l2_id: int) -> str:
        """Online L3 SDQC classification for a newly arriving stream post."""
        if not self.use_l3_sdqc:
            return "comment"
        ev_node = self.l1_clusters.get(l1_id)
        prop = ev_node.subtopics[l2_id].proposition if (ev_node and l2_id in ev_node.subtopics) else ""
        return self.classify_l3_sdqc_batch([text], [prop])[0]

    def route_and_classify_batch(
        self,
        items: Sequence[Tuple[str, str]],
        post_topic_map: Dict[str, Tuple[int, int]],
        post_l3_map: Dict[str, str],
    ) -> None:
        """Batch-route `(post_id, text)` items to `(L1, L2)` and batch-classify L3 SDQC."""
        if not items:
            return
        texts = [t for _, t in items]
        vecs = self.ai_service.get_embeddings_batch(texts)
        props: List[str] = []
        for (pid, txt), vec in zip(items, vecs):
            l1_id, l2_id = self.route_text(txt, raw_vec=vec)
            post_topic_map[pid] = (l1_id, l2_id)
            if self.use_l3_sdqc:
                ev_n = self.l1_clusters.get(l1_id)
                props.append(ev_n.subtopics[l2_id].proposition if (ev_n and l2_id in ev_n.subtopics) else "")
        if self.use_l3_sdqc:
            l3_labels = self.classify_l3_sdqc_batch(texts, props)
            for (pid, _), lbl in zip(items, l3_labels):
                post_l3_map[pid] = lbl

    def _route_vectors(
        self,
        z1_vec: np.ndarray,
        foc_anc_vec: np.ndarray,
        ev_ents: Set[str],
        foc_terms: Set[str],
    ) -> Tuple[int, int]:
        best_eid = -1
        best_l1_score = -1e9
        for eid, ev in self.l1_clusters.items():
            sim = float(z1_vec @ ev.centroid_z1)
            overlap = len(ev_ents & ev.core_entities) if self.use_anchor_fusion else 0
            score = sim + min(0.20, 0.06 * overlap)
            if score > best_l1_score:
                best_l1_score = score
                best_eid = eid

        ev_node = self.l1_clusters[best_eid]
        if not self.use_l2_subtopics or len(ev_node.subtopics) <= 1:
            only_sid = next(iter(ev_node.subtopics.keys()))
            return best_eid, only_sid

        z2_q = self._to_z2(z1_vec.reshape(1, -1), foc_anc_vec.reshape(1, -1), ev_node.bg_mean_z1)[0]
        best_sid = -1
        best_l2_score = -1e9
        for sid, sub in ev_node.subtopics.items():
            sim2 = float(z2_q @ sub.centroid_z2)
            clean_foc = foc_terms - ev_node.bg_terms
            foc_ov = len(clean_foc & sub.focus_terms) if self.use_anchor_fusion else 0
            score2 = sim2 + min(0.16, 0.045 * foc_ov)
            if score2 > best_l2_score:
                best_l2_score = score2
                best_sid = sid
        return best_eid, best_sid

    def route_text(self, text: str, raw_vec: Optional[np.ndarray] = None) -> Tuple[int, int]:
        """Online routing of an incoming post or agent belief to (L1_event, L2_subtopic)."""
        if self.mode in ("none", "only_l3"):
            return 0, 0
        if raw_vec is None:
            raw_vec = self.ai_service.get_embedding(text)
        raw_vec = _safe_l2_normalize(raw_vec)
        if self.mode == "flat_kmeans" and self.flat_centroids is not None:
            cid = int(np.argmax(self.flat_centroids @ raw_vec))
            return cid, cid
        if self.is_sota_backbone and self.l1_clusters:
            best_eid = max(self.l1_clusters.keys(), key=lambda e: float(raw_vec @ self.l1_clusters[e].centroid_z1))
            ev_n = self.l1_clusters[best_eid]
            best_sid = max(ev_n.subtopics.keys(), key=lambda s: float(raw_vec @ ev_n.subtopics[s].centroid_z1))
            return best_eid, best_sid

        ec, fc = _extract_candidate_entities_and_phrases(text)
        ev_set = _clean_entity_set(ec)
        foc_set = _extract_l2_focus_tokens(text)
        dim = raw_vec.shape[0]
        ev_anc = self._pool_phrases(sorted(ev_set)[:6], dim)
        foc_anc = self._pool_phrases(fc[:6], dim)
        z1 = self._to_z1(raw_vec.reshape(1, -1), ev_anc.reshape(1, -1))[0]
        return self._route_vectors(z1, foc_anc, ev_set, foc_set)

    def retrieve_top_k_kb_docs(
        self,
        query_text: str,
        query_vec: np.ndarray,
        kb_vecs: np.ndarray,
        fact_kb: Optional[Sequence[Dict[str, Any]]] = None,
        top_k: int = 3,
        cluster_claims: Optional[Sequence[str]] = None,
        routed_topic: Optional[Tuple[int, int]] = None,
    ) -> Tuple[List[int], float, int, int]:
        """
        Retrieve Top-K matching authoritative KB chunks scoped by clustering mode.
        In hierarchical modes, leverages L2 Cluster-Context (blending query + sibling cluster claims
        with L2 subtopic residual centroid & focus phrases, plus parent-article chunk deduplication)
        for cross-genre short-tweet -> long-news alignment.
        """
        if len(kb_vecs) == 0:
            return [], 0.0, 0, 0
        raw_sims = kb_vecs @ query_vec

        if not self.use_cluster_rag or self.mode in ("none", "only_l3"):
            ranked = np.argsort(-raw_sims)[:top_k].tolist()
            return [int(i) for i in ranked], float(raw_sims[ranked[0]]), 0, 0

        if self.mode == "flat_kmeans":
            cid = routed_topic[0] if routed_topic is not None else self.route_text(query_text, query_vec)[0]
            cand = self.flat_kb_map.get(cid, [])
            if not cand:
                ranked = np.argsort(-raw_sims)[:top_k].tolist()
                return [int(i) for i in ranked], float(raw_sims[ranked[0]]), cid, cid
            ranked = sorted(cand, key=lambda idx: float(raw_sims[idx]), reverse=True)[:top_k]
            return ranked, float(raw_sims[ranked[0]]), cid, cid

        if routed_topic is not None and routed_topic[0] in self.l1_clusters:
            eid, sid = routed_topic
        else:
            eid, sid = self.route_text(query_text, query_vec)
        ev_node = self.l1_clusters.get(eid)
        if ev_node is None:
            ranked = np.argsort(-raw_sims)[:top_k].tolist()
            return [int(i) for i in ranked], float(raw_sims[ranked[0]]), 0, 0

        ev_cands = ev_node.kb_indices
        if ev_cands:
            if not self.is_sota_backbone and self.use_l2_subtopics and self.kb_z1_vecs is not None:
                ec, fc_q = _extract_candidate_entities_and_phrases(query_text)
                sub_obj = ev_node.subtopics.get(sid)
                q_spec = _extract_l2_focus_tokens(query_text, ev_node.bg_terms) | (
                    sub_obj.focus_terms if sub_obj else set()
                )
                q_blend = query_vec
                if cluster_claims:
                    for cl_txt in cluster_claims[:4]:
                        q_spec |= _extract_l2_focus_tokens(cl_txt, ev_node.bg_terms)
                        _, fc_cl = _extract_candidate_entities_and_phrases(cl_txt)
                        fc_q.extend(fc_cl[:3])
                    cl_vecs = self.ai_service.get_embeddings_batch(list(cluster_claims[:4]))
                    if cl_vecs:
                        cl_mean = _safe_l2_normalize(np.mean(np.vstack(cl_vecs), axis=0))
                        q_blend = _safe_l2_normalize(0.65 * query_vec + 0.35 * cl_mean)

                dim = q_blend.shape[0]
                ev_anc = self._pool_phrases(sorted(_clean_entity_set(ec))[:5], dim)
                foc_anc_q = self._pool_phrases(list(dict.fromkeys(fc_q))[:6], dim)
                z1_q = self._to_z1(q_blend.reshape(1, -1), ev_anc.reshape(1, -1))[0]
                if sub_obj is not None:
                    z1_q = _safe_l2_normalize(0.60 * z1_q + 0.40 * sub_obj.centroid_z1)
                z2_q = self._to_z2(z1_q.reshape(1, -1), foc_anc_q.reshape(1, -1), ev_node.bg_mean_z1)[0]
                if sub_obj is not None:
                    z2_q = _safe_l2_normalize(0.55 * z2_q + 0.45 * sub_obj.centroid_z2)

                kb_foc = (
                    self.kb_foc_vecs[ev_cands]
                    if (self.kb_foc_vecs is not None and len(self.kb_foc_vecs) > max(ev_cands))
                    else np.zeros((len(ev_cands), dim), dtype=np.float32)
                )
                z2_kb = self._to_z2(self.kb_z1_vecs[ev_cands], kb_foc, ev_node.bg_mean_z1)
                resid_sims = z2_kb @ z2_q
                blend_sims = kb_vecs[ev_cands] @ q_blend
                bonuses = np.zeros(len(ev_cands), dtype=np.float32)
                for pos, idx in enumerate(ev_cands):
                    if self.kb_l2_preds[idx] == sid:
                        bonuses[pos] += 0.16
                    if fact_kb is not None and self.use_anchor_fusion:
                        kb_raw_toks = set(re.findall(r"\b[a-z]{4,}\b", fact_kb[idx]["content"].lower()))
                        if kb_raw_toks & _VERIF_DISCOURSE_TERMS:
                            bonuses[pos] += 0.14 if self.kb_l2_preds[idx] == sid else 0.06
                        kb_spec = _extract_l2_focus_tokens(fact_kb[idx]["content"], ev_node.bg_terms)
                        ov = len(q_spec & kb_spec)
                        if ov > 0:
                            density = float(ov) / float(np.sqrt(len(kb_spec) + 3.0))
                            bonuses[pos] += min(0.28, 0.045 * ov + 0.14 * density)
                scores = 0.62 * resid_sims + 0.38 * blend_sims + bonuses
                full_order = np.argsort(-scores).tolist()

                # Parent-article deduplication + Maximal Marginal Relevance (MMR) diversification:
                # prevents 3 near-duplicate breaking wire leads (`cos ~ 0.90`) from crowding out
                # complementary investigative/prosecutor verification sources in the same L2 cluster
                cand_pool_pos: List[int] = []
                if fact_kb is not None:
                    seen_articles: Set[str] = set()
                    for p in full_order:
                        kb_idx = ev_cands[int(p)]
                        parent_id = str(fact_kb[kb_idx].get("doc_id", kb_idx)).split("_ch")[0]
                        if parent_id not in seen_articles:
                            seen_articles.add(parent_id)
                            cand_pool_pos.append(int(p))
                            if len(cand_pool_pos) >= max(top_k * 4, 12):
                                break
                else:
                    cand_pool_pos = [int(p) for p in full_order[: max(top_k * 4, 12)]]

                ranked: List[int] = []
                while cand_pool_pos and len(ranked) < top_k:
                    if not ranked:
                        best_p = cand_pool_pos[0]
                    else:
                        best_p = max(
                            cand_pool_pos,
                            key=lambda p: float(scores[p])
                            - 0.25 * max(float(kb_vecs[ev_cands[p]] @ kb_vecs[r_idx]) for r_idx in ranked),
                        )
                    cand_pool_pos.remove(best_p)
                    ranked.append(ev_cands[best_p])

                if len(ranked) < top_k:
                    for p in full_order:
                        kb_idx = ev_cands[int(p)]
                        if kb_idx not in ranked:
                            ranked.append(kb_idx)
                            if len(ranked) >= top_k:
                                break
            else:
                ranked = sorted(ev_cands, key=lambda idx: float(raw_sims[idx]), reverse=True)[:top_k]
            return ranked, float(raw_sims[ranked[0]]), eid, sid

        ranked = np.argsort(-raw_sims)[:top_k].tolist()
        return [int(i) for i in ranked], float(raw_sims[ranked[0]]), eid, sid

    def retrieve_best_kb_doc(
        self,
        query_text: str,
        query_vec: np.ndarray,
        kb_vecs: np.ndarray,
        fact_kb: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Tuple[int, float, int, int]:
        ranked, sim, eid, sid = self.retrieve_top_k_kb_docs(
            query_text, query_vec, kb_vecs, fact_kb=fact_kb, top_k=1
        )
        return (ranked[0] if ranked else -1), sim, eid, sid

    def evaluate_clustering_quality(
        self,
        b0_posts: Sequence[Dict[str, Any]],
        fact_kb: Sequence[Dict[str, Any]],
        b0_doc_vecs: np.ndarray,
        kb_doc_vecs: np.ndarray,
    ) -> Dict[str, float]:
        """Post-hoc clustering & retrieval accuracy metrics against PHEME labels."""
        true_l1 = [str(p.get("event", "unknown")) for p in b0_posts]
        true_l2 = [str(p.get("subtopic_label", "unknown")) for p in b0_posts]

        l1_nmi = float(normalized_mutual_info_score(true_l1, self.b0_l1_preds))
        l1_ari = float(adjusted_rand_score(true_l1, self.b0_l1_preds))
        l1_purity = _purity_score(true_l1, self.b0_l1_preds)

        l2_nmi = float(normalized_mutual_info_score(true_l2, self.b0_l2_preds))
        l2_ari = float(adjusted_rand_score(true_l2, self.b0_l2_preds))
        l2_purity = _purity_score(true_l2, self.b0_l2_preds)

        rumor_queries = [
            (i, p) for i, p in enumerate(b0_posts)
            if p.get("category") == "focal_rumor_seed" or float(p.get("stance_score", 0.0)) >= 0.35
        ]
        ev_hits = 0
        sub_hits = 0
        focal_seed_queries = [(i, p) for i, p in enumerate(b0_posts) if p.get("category") == "focal_rumor_seed"]
        for idx, p in rumor_queries:
            best_kb_i, _, _, _ = self.retrieve_best_kb_doc(p["content"], b0_doc_vecs[idx], kb_doc_vecs, fact_kb=fact_kb)
            if best_kb_i >= 0 and fact_kb[best_kb_i].get("event") == p.get("event"):
                ev_hits += 1
        for idx, p in focal_seed_queries:
            top3, _, _, _ = self.retrieve_top_k_kb_docs(p["content"], b0_doc_vecs[idx], kb_doc_vecs, fact_kb=fact_kb, top_k=3)
            if any(fact_kb[k_i].get("subtopic_label") == p.get("subtopic_label") for k_i in top3):
                sub_hits += 1
        kb_event_acc = float(ev_hits / max(1, len(rumor_queries)))
        kb_subtopic_acc = float(sub_hits / max(1, len(focal_seed_queries)))

        out = {
            "l1_nmi": l1_nmi,
            "l1_ari": l1_ari,
            "l1_purity": l1_purity,
            "l2_nmi": l2_nmi,
            "l2_ari": l2_ari,
            "l2_purity": l2_purity,
            "kb_event_acc": kb_event_acc,
            "kb_subtopic_acc": kb_subtopic_acc,
            "num_l1_clusters": float(len(set(self.b0_l1_preds))),
            "num_l2_clusters": float(len(set(self.b0_l2_preds))),
        }
        if self.b0_l3_preds and any("sdqc_label" in p for p in b0_posts):
            true_l3 = [str(p.get("sdqc_label", "comment")).lower() for p in b0_posts]
            l3_acc = float(sum(1 for yt, yp in zip(true_l3, self.b0_l3_preds) if yt == yp) / len(true_l3))
            l3_f1 = float(f1_score(true_l3, self.b0_l3_preds, average="macro", zero_division=0))
            out["l3_acc"] = l3_acc
            out["l3_macro_f1"] = l3_f1
        return out
