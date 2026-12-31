"""
OpenAI-compatible AI Service for OpenAI-compatible chat and embedding endpoints.
Uses thread-local HTTP sessions, configurable chat model with fallback,
batch embeddings with persistent `.npz` cache,
and batched JSON semantic/relation analysis with persistent SQLite cache.
"""
from __future__ import annotations

import concurrent.futures
import json
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

from ..config import (
    CACHE_DIR,
    CONTRADICT_RELATIONS,
    PLUTCHIK_EMOTIONS,
    RELATION_CATEGORIES,
    SUPPORT_RELATIONS,
    SimulationConfig,
)
from ..storage.vector_graph_store import (
    PersistentEmbeddingCache,
    PersistentLLMCache,
    text_md5,
)


class AIService:
    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.base_url = config.base_url.rstrip("/")
        self.api_key = config.api_key
        self.chat_model = config.chat_model
        self.fast_model = config.fast_model
        self.fallback_model = getattr(config, "fallback_model", "deepseek-v4.1-flash-1214")
        self.reasoning_effort = str(getattr(config, "reasoning_effort", "low") or "").strip()
        self.embedding_model = config.embedding_model
        self.embedding_dim = config.embedding_dim
        self.max_workers = config.max_workers

        self.emb_cache = PersistentEmbeddingCache(CACHE_DIR, dim=self.embedding_dim)
        self.llm_cache = PersistentLLMCache(CACHE_DIR)
        self._tls = threading.local()
        self._stats_lock = threading.Lock()
        self.api_stats = {"llm_calls": 0, "llm_cache_hits": 0, "emb_calls": 0, "emb_cache_hits": 0}

    def _session(self) -> requests.Session:
        sess = getattr(self._tls, "session", None)
        if sess is None:
            sess = requests.Session()
            self._tls.session = sess
        return sess

    def _inc_stat(self, key: str, delta: int = 1) -> None:
        with self._stats_lock:
            self.api_stats[key] += delta

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    # ---------------- Embeddings ----------------
    def get_embeddings_batch(self, texts: List[str], batch_size: int = 48) -> List[np.ndarray]:
        results: List[Optional[np.ndarray]] = [None] * len(texts)
        missing_indices: List[int] = []
        missing_texts: List[str] = []

        for idx, t in enumerate(texts):
            clean_t = (t or "[empty]").strip() or "[empty]"
            cached = self.emb_cache.get(clean_t)
            if cached is not None:
                results[idx] = cached
                self._inc_stat("emb_cache_hits")
            else:
                missing_indices.append(idx)
                missing_texts.append(clean_t)

        if missing_texts:
            unique_missing = list(dict.fromkeys(missing_texts))
            fetched_map: Dict[str, np.ndarray] = {}
            chunks = [unique_missing[start : start + batch_size] for start in range(0, len(unique_missing), batch_size)]
            if len(chunks) <= 1:
                for chunk in chunks:
                    vecs, ok = self._request_embedding_chunk_checked(chunk)
                    if ok:
                        normed = self.emb_cache.put_batch(chunk, vecs)
                    else:
                        normed = [self.emb_cache.normalize(np.asarray(v, dtype=np.float32)) for v in vecs]
                    for txt, nv in zip(chunk, normed):
                        fetched_map[txt] = nv
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(3, len(chunks))) as pool:
                    for chunk, (vecs, ok) in zip(chunks, pool.map(self._request_embedding_chunk_checked, chunks)):
                        if ok:
                            normed = self.emb_cache.put_batch(chunk, vecs)
                        else:
                            normed = [self.emb_cache.normalize(np.asarray(v, dtype=np.float32)) for v in vecs]
                        for txt, nv in zip(chunk, normed):
                            fetched_map[txt] = nv
            for idx, clean_t in zip(missing_indices, missing_texts):
                results[idx] = fetched_map[clean_t]

        return [r for r in results if r is not None]

    def get_embedding(self, text: str) -> np.ndarray:
        return self.get_embeddings_batch([text])[0]

    def _request_embedding_chunk_checked(self, chunk: List[str]) -> Tuple[List[List[float]], bool]:
        payload = {"model": self.embedding_model, "input": chunk}
        for attempt in range(5):
            try:
                self._inc_stat("emb_calls")
                resp = self._session().post(
                    f"{self.base_url}/embeddings",
                    headers=self._headers(),
                    json=payload,
                    timeout=60,
                )
                if resp.status_code in (401, 403):
                    raise RuntimeError(f"Embedding API auth/quota error HTTP {resp.status_code}: {resp.text[:240]}")
                if resp.status_code == 200:
                    data = sorted(resp.json()["data"], key=lambda x: x.get("index", 0))
                    return [item["embedding"] for item in data], True
            except RuntimeError:
                raise
            except Exception:
                pass
            time.sleep(1.2 * (attempt + 1))
        fallback = []
        for t in chunk:
            rng = np.random.default_rng(int(text_md5(t)[:8], 16))
            v = rng.normal(0, 1, size=self.embedding_dim).astype(np.float32)
            fallback.append((v / (np.linalg.norm(v) + 1e-8)).tolist())
        return fallback, False

    def _request_embedding_chunk(self, chunk: List[str]) -> List[List[float]]:
        vecs, _ = self._request_embedding_chunk_checked(chunk)
        return vecs

    # ---------------- Chat & JSON Completions ----------------
    def chat_completion(
        self,
        prompt: str,
        system_prompt: str = "You are a precise cognitive social simulation engine.",
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 900,
        cache_task: Optional[str] = None,
        cache_key: Optional[str] = None,
    ) -> str:
        if temperature == 0.0 and cache_task and cache_key:
            hit = self.llm_cache.get(cache_task, cache_key)
            if isinstance(hit, str) and hit.strip():
                self._inc_stat("llm_cache_hits")
                return hit

        primary_model = model or self.chat_model
        models_to_try = [primary_model, primary_model, primary_model, self.fallback_model]

        for attempt, use_model in enumerate(models_to_try):
            payload = {
                "model": use_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if self.reasoning_effort:
                payload["reasoning_effort"] = self.reasoning_effort
            try:
                self._inc_stat("llm_calls")
                resp = self._session().post(
                    f"{self.base_url}/chat/completions",
                    headers=self._headers(),
                    json=payload,
                    timeout=75,
                )
                if resp.status_code in (401, 403):
                    raise RuntimeError(f"LLM API auth/quota error HTTP {resp.status_code}: {resp.text[:240]}")
                if resp.status_code == 200:
                    msg = resp.json()["choices"][0]["message"]
                    content = msg.get("content") or ""
                    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
                    if content:
                        if temperature == 0.0 and cache_task and cache_key:
                            self.llm_cache.put(cache_task, cache_key, content)
                        return content
                elif resp.status_code == 429:
                    time.sleep(2.0 * (attempt + 1))
                    continue
            except RuntimeError:
                raise
            except Exception:
                pass
            time.sleep(1.2 * (attempt + 1))
        return ""

    def json_completion(
        self,
        prompt: str,
        system_prompt: str = "Return strictly valid JSON only, with no markdown fences or extra commentary.",
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1000,
        cache_task: Optional[str] = None,
        cache_key: Optional[str] = None,
    ) -> Any:
        if temperature == 0.0 and cache_task and cache_key:
            hit = self.llm_cache.get(cache_task, cache_key)
            if hit:
                self._inc_stat("llm_cache_hits")
                return hit

        raw = self.chat_completion(
            prompt=prompt,
            system_prompt=system_prompt,
            model=model or self.fast_model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        parsed = self._parse_json_any(raw)
        if parsed and temperature == 0.0 and cache_task and cache_key:
            self.llm_cache.put(cache_task, cache_key, parsed)
        return parsed

    @staticmethod
    def _parse_json_any(raw: str) -> Any:
        if not raw:
            return None
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
        cleaned = cleaned.replace("\\'", "'")
        try:
            return json.loads(cleaned)
        except Exception:
            pass
        for pattern in (r"\[.*\]", r"\{.*\}"):
            m = re.search(pattern, cleaned, flags=re.DOTALL)
            if m:
                try:
                    return json.loads(m.group(0))
                except Exception:
                    continue
        return None

    # ---------------- Domain Cognitive Tasks (Single & Batched) ----------------
    def _normalize_semantics_dict(self, data: Dict[str, Any], fallback_text: str) -> Dict[str, Any]:
        prop = str(data.get("core_proposition") or fallback_text[:160]).strip()
        raw_emo_any = data.get("emotions")
        if isinstance(raw_emo_any, list) and len(raw_emo_any) == len(PLUTCHIK_EMOTIONS):
            raw_emo = dict(zip(PLUTCHIK_EMOTIONS, raw_emo_any))
        else:
            raw_emo = raw_emo_any if isinstance(raw_emo_any, dict) else {}
        emotions = {}
        for dim in PLUTCHIK_EMOTIONS:
            try:
                emotions[dim] = float(np.clip(float(raw_emo.get(dim, 0.15)), 0.0, 1.0))
            except Exception:
                emotions[dim] = 0.15
        try:
            q_m = float(np.clip(float(data.get("rhetorical_intensity", 0.5)), 0.1, 1.0))
        except Exception:
            q_m = 0.5
        try:
            stance_score = float(np.clip(float(data.get("stance_score", 0.0)), -1.0, 1.0))
        except Exception:
            stance_score = 0.0
        stance_sign = 1 if stance_score >= 0.25 else (-1 if stance_score <= -0.25 else 0)
        return {
            "core_proposition": prop,
            "emotional_impact": emotions,
            "rhetorical_intensity": q_m,
            "stance_score": stance_score,
            "stance": stance_sign,
        }

    def analyze_message_semantics(self, content: str, focal_rumor_context: str) -> Dict[str, Any]:
        clean = " ".join((content or "").strip().split())[:650]
        ck = text_md5(f"v2||{focal_rumor_context}||{clean}")
        hit = self.llm_cache.get("msg_semantics_v2", ck)
        if isinstance(hit, dict) and "core_proposition" in hit:
            self._inc_stat("llm_cache_hits")
            return hit

        prompt = (
            f"Focal Rumor Context: {focal_rumor_context}\n"
            f"Message: \"{clean}\"\n\n"
            "Output strictly JSON object with keys:\n"
            "\"core_proposition\": concise 1-sentence factual/opinion claim in English;\n"
            "\"emotions\": {\"joy\":0..1,\"sadness\":0..1,\"anger\":0..1,\"fear\":0..1,\"surprise\":0..1,\"trust\":0..1,\"disgust\":0..1,\"anticipation\":0..1};\n"
            "\"rhetorical_intensity\": float 0.1..1.0;\n"
            "\"stance_score\": float -1.0..1.0 toward Focal Rumor (> +0.35 endorses/spreads the rumour, < -0.35 debunks/refutes the rumour with facts or official clarification, ~0 unrelated/neutral)."
        )
        raw_obj = self.json_completion(prompt=prompt, model=self.fast_model, temperature=0.0, max_tokens=600)
        normed = self._normalize_semantics_dict(raw_obj if isinstance(raw_obj, dict) else {}, clean)
        if isinstance(raw_obj, dict) and raw_obj:
            self.llm_cache.put("msg_semantics_v2", ck, normed)
        return normed

    def analyze_messages_concurrent(
        self, contents: List[str], focal_rumor_context: str, chunk_size: int = 6
    ) -> List[Dict[str, Any]]:
        """Checks per-item cache first, then analyzes uncached items in compact batches concurrently."""
        results: List[Optional[Dict[str, Any]]] = [None] * len(contents)
        uncached: List[Tuple[int, str, str]] = []

        for idx, c in enumerate(contents):
            clean = " ".join((c or "").strip().split())[:650]
            ck = text_md5(f"v2||{focal_rumor_context}||{clean}")
            hit = self.llm_cache.get("msg_semantics_v2", ck)
            if isinstance(hit, dict) and "core_proposition" in hit:
                results[idx] = hit
                self._inc_stat("llm_cache_hits")
            else:
                uncached.append((idx, clean, ck))

        if uncached:
            chunks = [uncached[i : i + chunk_size] for i in range(0, len(uncached), chunk_size)]

            def _run_chunk(batch: List[Tuple[int, str, str]]) -> List[Tuple[int, str, Dict[str, Any]]]:
                if len(batch) == 1:
                    i0, txt0, ck0 = batch[0]
                    return [(i0, ck0, self.analyze_message_semantics(txt0, focal_rumor_context))]

                items_payload = [{"id": k, "text": b[1]} for k, b in enumerate(batch)]
                prompt = (
                    f"Focal Rumor Context: {focal_rumor_context}\n"
                    f"Messages JSON: {json.dumps(items_payload, ensure_ascii=False)}\n\n"
                    "Return ONE compact single-line JSON array (no indentation), one object per input id:\n"
                    '{"id":int,"p":"concise 1-sentence claim","e":[joy,sadness,anger,fear,surprise,trust,disgust,anticipation as 0..1],'
                    '"q":rhetorical_intensity 0.1..1.0,"s":stance_score -1.0..1.0}\n'
                    "stance_score: > +0.35 endorses/spreads the focal rumour; < -0.35 refutes/debunks it; ~0 unrelated/neutral."
                )
                parsed = self.json_completion(
                    prompt=prompt, model=self.fast_model, temperature=0.0, max_tokens=1600
                )
                if isinstance(parsed, dict):
                    parsed = next((v for v in parsed.values() if isinstance(v, list)), None)
                out_list: List[Tuple[int, str, Dict[str, Any]]] = []
                by_id: Dict[int, Dict[str, Any]] = {}
                if isinstance(parsed, list):
                    for k, obj in enumerate(parsed):
                        if isinstance(obj, dict):
                            try:
                                oid = int(obj.get("id", k))
                            except Exception:
                                oid = k
                            by_id[oid] = {
                                "core_proposition": obj.get("p", obj.get("core_proposition")),
                                "emotions": obj.get("e", obj.get("emotions")),
                                "rhetorical_intensity": obj.get("q", obj.get("rhetorical_intensity", 0.5)),
                                "stance_score": obj.get("s", obj.get("stance_score", 0.0)),
                            }
                for k, (orig_idx, orig_txt, orig_ck) in enumerate(batch):
                    if k in by_id and by_id[k].get("core_proposition"):
                        d = self._normalize_semantics_dict(by_id[k], orig_txt)
                        self.llm_cache.put("msg_semantics_v2", orig_ck, d)
                    else:
                        self._inc_stat("llm_calls", 0)
                        d = self.analyze_message_semantics(orig_txt, focal_rumor_context)
                    out_list.append((orig_idx, orig_ck, d))
                return out_list

            with concurrent.futures.ThreadPoolExecutor(max_workers=min(self.max_workers, len(chunks))) as ex:
                futs = [ex.submit(_run_chunk, ch) for ch in chunks]
                for fut in concurrent.futures.as_completed(futs):
                    for orig_idx, _, val in fut.result():
                        results[orig_idx] = val

        return [r or self._normalize_semantics_dict({}, "") for r in results]

    def _normalize_relation_dict(self, res: Dict[str, Any]) -> Dict[str, Any]:
        cat_raw = str(res.get("category", "UNRELATED")).upper()
        rtype = str(res.get("relation_type", "none")).strip()
        if cat_raw == "SUPPORT" or rtype in SUPPORT_RELATIONS:
            cat = RELATION_CATEGORIES["SUPPORT"]
            if rtype not in SUPPORT_RELATIONS:
                rtype = "is_evidence_for"
        elif cat_raw == "CONTRADICT" or rtype in CONTRADICT_RELATIONS:
            cat = RELATION_CATEGORIES["CONTRADICT"]
            if rtype not in CONTRADICT_RELATIONS:
                rtype = "diminishes"
        else:
            cat = RELATION_CATEGORIES["UNRELATED"]
            rtype = "none"
        try:
            w = float(np.clip(float(res.get("weight", 0.60)), 0.15, 0.98))
        except Exception:
            w = 0.60
        try:
            c = float(np.clip(float(res.get("confidence", 0.75)), 0.20, 0.98))
        except Exception:
            c = 0.75
        return {
            "relation_category": cat,
            "relation_type": rtype,
            "weight": w,
            "confidence": c,
        }

    def determine_belief_relationship(self, prop_a: str, prop_b: str) -> Dict[str, Any]:
        ck = text_md5(f"v2||{prop_a}==>||{prop_b}")
        hit = self.llm_cache.get("belief_rel_v2", ck)
        if isinstance(hit, dict) and "relation_category" in hit:
            self._inc_stat("llm_cache_hits")
            return hit

        prompt = (
            f"Proposition A: \"{prop_a}\"\n"
            f"Proposition B: \"{prop_b}\"\n\n"
            "Classify the logical or rhetorical relationship from A to B in disaster/rumor reasoning.\n"
            "Return strictly JSON: {\"category\": \"SUPPORT\"|\"CONTRADICT\"|\"UNRELATED\", "
            "\"relation_type\": \"imply\"|\"causes\"|\"is_evidence_for\"|\"correlates_with\"|\"excludes\"|\"is_counter_evidence_to\"|\"diminishes\"|\"none\", "
            "\"weight\": 0.3..0.95, \"confidence\": 0.4..0.95}."
        )
        res = self.json_completion(prompt=prompt, model=self.fast_model, temperature=0.0, max_tokens=400)
        normed = self._normalize_relation_dict(res if isinstance(res, dict) else {})
        if isinstance(res, dict) and res:
            self.llm_cache.put("belief_rel_v2", ck, normed)
        return normed

    def determine_belief_relationships_batch(
        self, pairs: List[Tuple[str, str]], chunk_size: int = 10
    ) -> List[Dict[str, Any]]:
        results: List[Optional[Dict[str, Any]]] = [None] * len(pairs)
        uncached: List[Tuple[int, str, str, str]] = []
        for idx, (pa, pb) in enumerate(pairs):
            ck = text_md5(f"v2||{pa}==>||{pb}")
            hit = self.llm_cache.get("belief_rel_v2", ck)
            if isinstance(hit, dict) and "relation_category" in hit:
                results[idx] = hit
                self._inc_stat("llm_cache_hits")
            else:
                uncached.append((idx, pa, pb, ck))

        if uncached:
            chunks = [uncached[i : i + chunk_size] for i in range(0, len(uncached), chunk_size)]

            def _run_rel_chunk(batch: List[Tuple[int, str, str, str]]) -> List[Tuple[int, Dict[str, Any]]]:
                payload_items = [{"id": k, "A": b[1], "B": b[2]} for k, b in enumerate(batch)]
                prompt = (
                    f"Proposition Pairs: {json.dumps(payload_items, ensure_ascii=False)}\n\n"
                    "For each pair, determine if A logically or psychologically reinforces/aligns with B (\"SUPPORT\"), "
                    "challenges/undermines B (\"CONTRADICT\"), or is completely independent (\"UNRELATED\").\n"
                    "Return strictly a JSON array of objects (one per id in order):\n"
                    "{\"id\": int, \"category\": \"SUPPORT\"|\"CONTRADICT\"|\"UNRELATED\", "
                    "\"relation_type\": \"imply\"|\"causes\"|\"is_evidence_for\"|\"correlates_with\"|\"excludes\"|\"is_counter_evidence_to\"|\"diminishes\"|\"none\", "
                    "\"weight\": 0.35..0.95, \"confidence\": 0.5..0.95}"
                )
                parsed = self.json_completion(
                    prompt=prompt, model=self.fast_model, temperature=0.0, max_tokens=1600
                )
                out: List[Tuple[int, Dict[str, Any]]] = []
                if isinstance(parsed, list) and len(parsed) == len(batch):
                    for (orig_idx, _, _, orig_ck), obj in zip(batch, parsed):
                        d = self._normalize_relation_dict(obj if isinstance(obj, dict) else {})
                        self.llm_cache.put("belief_rel_v2", orig_ck, d)
                        out.append((orig_idx, d))
                    return out
                for orig_idx, pa, pb, _ in batch:
                    out.append((orig_idx, self.determine_belief_relationship(pa, pb)))
                return out

            with concurrent.futures.ThreadPoolExecutor(max_workers=min(self.max_workers, len(chunks))) as ex:
                futs = [ex.submit(_run_rel_chunk, ch) for ch in chunks]
                for fut in concurrent.futures.as_completed(futs):
                    for orig_idx, val in fut.result():
                        results[orig_idx] = val

        return [r or self._normalize_relation_dict({}) for r in results]

    def generate_rpam_discourse(
        self,
        ocean: Dict[str, float],
        traits: Dict[str, float],
        primitive: str,
        focal_belief: Dict[str, Any],
        subgraph_arguments: List[str],
        reference_post: Optional[str],
        use_rpam: bool = True,
    ) -> str:
        primitive_instructions = {
            "FindStrongestSupport": "Build a direct logical chain reinforcing your Focal Claim with its Supporting Premise.",
            "FindEvidenceCluster": "Cite the Supporting Evidence items together to back up your Focal Claim.",
            "IdentifyContradiction": "Explicitly refute the Contradicted Claim using your Focal Claim.",
            "DismantleSupport": "Attack and dismantle the Opponent's Flawed Premise and Opposing Claim using your Focal Claim.",
            "TraceNegativeCascade": "Highlight the urgent downstream risks or consequences shown in your belief subgraph.",
            "SeekCommonGround": "Open by acknowledging shared concern for hostage safety, then state your Focal Claim.",
            "StateSimpleFacts": "State your Focal Claim and Verified Fact items plainly and factually without exaggeration.",
        }
        ref_block = f"Replying to Social Post: \"{reference_post[:240]}\"\n" if reference_post else "Writing a standalone timeline post on #SydneySiege.\n"
        if use_rpam:
            prompt = (
                f"Agent Personality (OCEAN): O={ocean['O']:.2f}, C={ocean['C']:.2f}, E={ocean['E']:.2f}, A={ocean['A']:.2f}, N={ocean['N']:.2f}\n"
                f"Cognitive Traits: skepticism={traits['skepticism_score']:.2f}, volatility={traits['emotional_volatility']:.2f}\n"
                f"Activated Rhetorical Primitive ({primitive}): {primitive_instructions.get(primitive, '')}\n"
                f"Extracted Belief Subgraph (express the Focal Claim and follow the subgraph roles faithfully):\n"
                + "\n".join(f"  - {arg}" for arg in subgraph_arguments)
                + f"\n{ref_block}"
                "Write ONE natural English social media post/comment (1-2 sentences, max 38 words) "
                "about #SydneySiege grounded strictly in your Extracted Belief Subgraph. Output ONLY the post text."
            )
        else:
            # Control / w/o RPAM mode (B4): raw flat dump of mixed beliefs without RPAM focal selector or roles
            raw_dump = "\n".join(f"  - {arg}" for arg in subgraph_arguments)
            prompt = (
                f"You are an online user with personality O={ocean['O']:.2f}, C={ocean['C']:.2f}, E={ocean['E']:.2f}, A={ocean['A']:.2f}, N={ocean['N']:.2f} "
                f"and emotional_volatility={traits['emotional_volatility']:.2f}.\n"
                f"{ref_block}"
                f"Some mixed thoughts currently in your head:\n{raw_dump}\n"
                "React impulsively in ONE short English social media post/comment (1-2 sentences, max 38 words) "
                "to the #SydneySiege post/situation above—you may echo or react to the post you are replying to, loosely drawing on any thought above. Output ONLY the post text."
            )
        out = self.chat_completion(
            prompt=prompt,
            model=self.chat_model,
            temperature=0.55 if use_rpam else 0.78,
            max_tokens=300,
        )
        return out.strip().strip('"') or focal_belief.get("belief_summary", "")

    def generate_blackbox_discourse(
        self,
        ocean: Dict[str, float],
        traits: Dict[str, float],
        recent_texts: List[str],
        reference_post: Optional[str],
    ) -> str:
        mem_summary = "\n".join(f"- {t[:170]}" for t in recent_texts[:5]) or "- Breaking reports about the #SydneySiege Lindt Cafe hostage situation."
        ref_block = f"Replying to: \"{reference_post[:220]}\"\n" if reference_post else "Posting to your timeline.\n"
        prompt = (
            f"You are a social media user with personality O={ocean['O']:.2f}, C={ocean['C']:.2f}, "
            f"E={ocean['E']:.2f}, A={ocean['A']:.2f}, N={ocean['N']:.2f}, "
            f"skepticism={traits['skepticism_score']:.2f}, emotional_volatility={traits['emotional_volatility']:.2f}.\n"
            f"Posts you recently read:\n{mem_summary}\n"
            f"{ref_block}"
            "Take a clear personal stance instead of staying vague: if your skepticism < 0.42 or emotional_volatility > 0.42 and you read alarming claims, urgently repeat/endorse those claims; "
            "if your skepticism > 0.52 or recent posts debunk the rumor, explicitly push back and call out the false claims; otherwise echo the latest post you read.\n"
            "Write ONE short English post/comment (1-2 sentences, max 38 words) on #SydneySiege. Output ONLY the post text."
        )
        out = self.chat_completion(
            prompt=prompt,
            model=self.chat_model,
            temperature=0.72,
            max_tokens=300,
        )
        return out.strip().strip('"') or "Seeing conflicting reports on #SydneySiege—waiting for verified NSW Police confirmation."

    def generate_step_discourses_batch(
        self,
        speaker_specs: List[Dict[str, Any]],
        use_rpam: bool = True,
    ) -> List[str]:
        """
        Generates individualized utterances for all simultaneous speakers in step t in a single
        structured JSON LLM request (eliminating per-thread straggler timeouts while preserving
        each agent's exact OCEAN traits, dynamic traits, RPAM primitive, and belief subgraph).
        """
        if not speaker_specs:
            return []
        if len(speaker_specs) > 8:
            chunks = [speaker_specs[i : i + 8] for i in range(0, len(speaker_specs), 8)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(chunks)) as ex:
                parts = list(ex.map(lambda ch: self.generate_step_discourses_batch(ch, use_rpam=use_rpam), chunks))
            return [t for part in parts for t in part]

        primitive_instructions = {
            "FindStrongestSupport": "Build a direct logical chain reinforcing your Focal Claim with its Supporting Premise.",
            "FindEvidenceCluster": "Cite the Supporting Evidence items together to back up your Focal Claim.",
            "IdentifyContradiction": "Explicitly refute the Contradicted Claim using your Focal Claim.",
            "DismantleSupport": "Attack and dismantle the Opponent's Flawed Premise and Opposing Claim using your Focal Claim.",
            "TraceNegativeCascade": "Highlight the urgent downstream risks or consequences shown in your belief subgraph.",
            "SeekCommonGround": "Open by acknowledging shared concern for hostage safety, then state your Focal Claim.",
            "StateSimpleFacts": "State your Focal Claim and Verified Fact items plainly and factually without exaggeration.",
        }

        cards = []
        for idx, sp in enumerate(speaker_specs):
            oc = sp["ocean"]
            tr = sp["traits"]
            card: Dict[str, Any] = {
                "id": idx,
                "OCEAN": f"O={oc['O']:.2f},C={oc['C']:.2f},E={oc['E']:.2f},A={oc['A']:.2f},N={oc['N']:.2f}",
                "skepticism": round(float(tr["skepticism_score"]), 2),
                "volatility": round(float(tr["emotional_volatility"]), 2),
                "replying_to": (sp.get("ref_text") or "")[:200] or "standalone #SydneySiege timeline post",
            }
            if sp.get("mode") == "blackbox":
                card["recent_feed_memory"] = [t[:145] for t in sp.get("recent_texts", [])[:4]]
                card["instruction"] = (
                    "Take a clear stance based ONLY on your traits and recent_feed_memory (do NOT stay vaguely neutral): "
                    "low skepticism (<0.42) or high volatility (>0.42) users urgently repeat/amplify alarming claims in recent_feed_memory; "
                    "high skepticism (>0.52) users or those reading debunkings explicitly refute unverified claims; others echo the latest post in recent_feed_memory."
                )
            elif use_rpam:
                prim = sp["primitive"]
                card["rhetorical_primitive"] = prim
                card["strategy_rule"] = primitive_instructions.get(prim, "")
                card["belief_subgraph"] = sp["subgraph_args"]
                if sp.get("has_episodic_memory", True):
                    card["instruction"] = (
                        "Express your Focal Claim in #SydneySiege strictly following rhetorical_primitive and belief_subgraph roles "
                        "(reinforce Supporting/Memory items; explicitly refute Contradicted/Opposing items; if an Unresolved/Competing Belief has high conviction, reflect that internal hesitation)."
                    )
                else:
                    card["instruction"] = (
                        "Without episodic memory recall, react immediately and emotionally to replying_to in #SydneySiege, "
                        "blending the tone/claims of replying_to with your rhetorical_primitive and belief_subgraph."
                    )
            else:
                # Control / w/o RPAM mode (B4): flat unstructured list of mixed beliefs, no RPAM focal selection or primitive
                card["raw_thoughts_list"] = sp.get("subgraph_args", [])
                card["instruction"] = (
                    "React impulsively to replying_to in #SydneySiege (take a clear stance rather than staying neutral—you may echo or push back on replying_to, loosely picking from raw_thoughts_list)."
                )
            cards.append(card)

        prompt = (
            "Generate individualized English social media posts/comments (1-2 sentences, max 38 words each) "
            "about the #SydneySiege breaking news discussion for each independent user profile below.\n"
            f"User Profiles JSON:\n{json.dumps(cards, ensure_ascii=False)}\n\n"
            "Return strictly a JSON array of objects in exact id order: [{\"id\": 0, \"text\": \"...\"}, ...]"
        )
        parsed = self.json_completion(
            prompt=prompt,
            model=self.chat_model,
            temperature=0.50 if use_rpam else 0.78,
            max_tokens=900,
        )
        if isinstance(parsed, list) and len(parsed) == len(speaker_specs):
            texts = []
            for idx, obj in enumerate(parsed):
                t = str(obj.get("text", "") if isinstance(obj, dict) else "").strip().strip('"')
                if not t:
                    fb = speaker_specs[idx].get("focal_belief")
                    t = fb.get("belief_summary", "") if fb else "Following #SydneySiege updates closely and waiting for verified facts."
                texts.append(t)
            return texts

        # Per-speaker fallback if batch JSON parse ever misses
        out_texts: List[str] = []
        for sp in speaker_specs:
            if sp.get("mode") == "blackbox":
                out_texts.append(
                    self.generate_blackbox_discourse(sp["ocean"], sp["traits"], sp["recent_texts"], sp.get("ref_text"))
                )
            else:
                out_texts.append(
                    self.generate_rpam_discourse(
                        sp["ocean"],
                        sp["traits"],
                        sp["primitive"],
                        sp["focal_belief"],
                        sp["subgraph_args"],
                        sp.get("ref_text"),
                        use_rpam=use_rpam,
                    )
                )
        return out_texts
