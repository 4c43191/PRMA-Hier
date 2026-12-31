# Complete LLM Prompt Templates (PRMA-Hier)

All offline LLM calls in `open_set_hier_prma/prma_hier.py` use the same fixed instruction-tuned checkpoint (`DeepSeek-V4.1-Flash-1214`) with deterministic SQLite response caching and zero online LLM calls.

---

## Stage 1A — Single-Call Unsupervised Corpus Axis Calibration (`infer_unsupervised_perspective`)

**System Prompt:**
```text
Return strictly valid JSON with keys corpus_mode, corpus_nature, level1_axis, level2_axis, noise_criterion.
```

**User Prompt:**
```text
Unsupervised Two-Level Corpus Organization Axis Induction.
Below are {len(samp)} diverse local document clusters extracted from an unlabeled text collection:
{micro_atom_summaries}

Task: Identify which of three universal corpus modes best fits this collection, and define its single most natural two-level hierarchical organization principle:
1. `corpus_mode`: Choose ONE of:
   - "subject_definitions": short encyclopedic/catalog entries defining individual named subjects ('X is a ...').
   - "incident_stream": short social-media replies/comments reacting to specific breaking incidents or rumors.
   - "topical_discourse": forum posts, research abstracts, bills, or articles discussing broader domains/topics.
2. `corpus_nature`: 1 short sentence describing what kind of texts make up this collection.
3. `level1_axis`: 1 clear sentence specifying the primary Level-1 root criterion matching `corpus_mode`:
   - If "subject_definitions": define Level-1 strictly by the BROADEST fundamental IS-A kind of referent X (merging narrower subtypes of the same fundamental kind into one root, and NEVER merging different kinds of referents merely because they share a thematic word).
   - If "incident_stream": define each Level-1 root as ONE specific, concrete incident or rumor (never merging distinct incidents at different places/times into a broad thematic domain, and ignoring tone/chatter).
   - If "topical_discourse": define Level-1 by standard, well-established primary domains/fields/areas (neither 3-4 overly vague mega-umbrellas nor 25+ narrow specializations).
4. `level2_axis`: 1 clear sentence specifying what defines a Level-2 child category inside a Level-1 root.
5. `noise_criterion`: 1 short sentence specifying whether this collection contains generic context-free reaction/chatter clusters lacking any concrete subject or occurrence, and how to recognize them.

Return STRICT JSON ONLY with keys: corpus_mode, corpus_nature, level1_axis, level2_axis, noise_criterion.
```

---

## Stage 1B — Perspective-Aligned Level-1 Event Catalog Induction (`induce_persp_l1_schema`)

```text
Perspective-Aligned Level-1 Root Taxonomy Induction.
Self-Discovered Corpus Organization Principle:
- Corpus Mode: {corpus_mode}
- Collection Nature: {corpus_nature}
- Level-1 Root Axis: {level1_axis}
- Level-2 Child Axis: {level2_axis}
- Noise Criterion: {noise_criterion}

Below are {m_cnt} fine-grained micro-clusters (A0..A{m_cnt - 1}) covering the unlabeled corpus:
{all_micro_atom_summaries}

Task: Strictly following the Corpus Mode and Level-1 Root Axis above (remembering that finer Level-2 distinctions belong inside each Level-1 root in Stage 2), construct the clean, mutually exclusive Level-1 root taxonomy:
1. `noise_atoms`: List any atom IDs matching the Noise Criterion (pure context-free chatter, generic emotional reactions, insults, condolences, or cross-cutting commentary/meta-talk without a single concrete root subject/incident). Leave `noise_atoms` as [] if all atoms are substantive.
2. `topics`: Partition ALL remaining substantive atoms into clean, canonical, mutually exclusive Level-1 root categories strictly aligned with the Corpus Mode and Level-1 Root Axis:
   - For "subject_definitions": produce the BROADEST fundamental IS-A root classes (typically 6-12 roots), merging narrower subtypes of the same fundamental kind into ONE root, while keeping incompatible kinds of referents cleanly separate.
   - For "incident_stream": produce ONE Level-1 root per distinct concrete incident or rumor (merging side-angles/reactions of the exact same incident, NEVER merging distinct incidents at different places/times, and putting pure chatter/meta-commentary atoms in `noise_atoms`).
   - For "topical_discourse": produce standard, well-established primary domains/fields (typically 6-20 roots, merging Level-2 specializations of the same primary field into ONE root, while NOT collapsing distinct primary fields into 3-4 overly vague mega-umbrellas).
   - Give each Level-1 root a concise canonical name (2-5 words) and a crisp 1-sentence inclusion/exclusion scope description so an individual document can be assigned unambiguously.
Every atom ID 0..{m_cnt - 1} must appear ONCE either in `noise_atoms` or in one topic's `atoms` list.
Return STRICT JSON ONLY: {"noise_atoms": [...], "topics": [{"name": "...", "desc": "...", "atoms": [0, 3]}]}
```

---

## Stage 1C — Batched Level-1 Abstaining Judgment (`assign_l1_abstaining_knn`)

```text
Perspective-Aligned Document Classification (with Abstain for Ambiguous Fragments).
Classification Criterion: {l1_axis}

Candidate Categories:
{l1_menu}

Documents:
{batch_documents}

Assign each document [j] to the single best matching integer category ID (0..{k1 - 1}).
IMPORTANT: Output -1 ONLY IF document [j] is a very short, context-free reaction or fragment with NO identifiable clue linking it to any candidate category above.
Return STRICT JSON ONLY mapping index string "0", "1", ... to integer ID (or -1).
```

---

## Stage 2A — Direct Within-Event Subtopic Proposal for Small Parents (`|D_p| <= 30`, `induce_stratified_mr_parent`)

```text
Canonical Level-2 Event Aspect Sub-Category Induction.
Level-2 Child Axis: {l2_axis}

Below are all {m_c} posts belonging to ONE Level-1 breaking event:
{parent_posts}

Identify 1 to {max_k} clean, canonical, mutually exclusive Level-2 peer functional/aspect sub-categories that best partition these posts. Return 1 if homogeneous.
- Give each child a concise canonical name (2-5 words) and a sharp 1-sentence inclusion/exclusion definition.
Return STRICT JSON ONLY: {"subtopics": [{"name": "...", "desc": "..."}]}
```

---

## Stage 2B — Stratified Map-Reduce Subtopic Induction for Larger Parents (`|D_p| > 30`, `induce_stratified_mr_parent`)

**Map Prompt (Pass A):**
```text
Unsupervised Level-2 Event Aspect Discovery (Pass A).
Level-2 Child Axis: {l2_axis}

Below is a stratified sample of posts from ONE Level-1 breaking event:
{stratified_pack_posts}

List the 2 to 6 most fundamental, mutually exclusive Level-2 functional/aspect sub-categories represented in these posts (distinguishing clear functional facets/roles rather than hyper-specific one-off tweets).
Return STRICT JSON ONLY: {"subtopics": [{"name": "...", "desc": "..."}]}
```

**Reduce Prompt (Pass B):**
```text
Canonical Level-2 Event Aspect Consolidation (Pass B).
Level-2 Child Axis: {l2_axis}

Below are candidate Level-2 sub-categories proposed across {num_packs} stratified samples of ONE Level-1 breaking event ({m_c} posts):
{candidate_subtopics}

Task: Consolidate these candidates into 2 to {k_top} clean, canonical, mutually exclusive Level-2 peer functional/aspect sub-categories that best partition this event:
- Merge synonyms, overlapping variants, and narrow tweet-level fragments into their standard functional/aspect category.
- Keep genuinely distinct peer functional/aspect categories cleanly separated with sharp non-overlapping scope.
- Give each child a concise canonical name (2-5 words) and a crisp 1-sentence inclusion/exclusion definition.
Return STRICT JSON ONLY: {"subtopics": [{"name": "...", "desc": "..."}]}
```

---

## Stage 2C — Batched Level-2 Abstaining Judgment (`run_semantic_aspect_l2`)

```text
Perspective-Aligned Level-2 Event Aspect Classification (with Abstain for Ambiguous Fragments).
Level-2 Classification Criterion: {l2_axis}

Candidate Level-2 Sub-Categories:
{l2_menu}

Posts:
{batch_posts}

Assign each post [j] to the single best matching integer sub-category ID (0..{k_s - 1}).
Output -1 ONLY IF post [j] is a very short fragment with NO clue linking it to any candidate above.
Return STRICT JSON ONLY mapping index string "0", "1", ... to integer ID (or -1).
```
