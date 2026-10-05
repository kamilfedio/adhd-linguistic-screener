# ADHD Linguistic Screener

Bachelor thesis project (`adhd-screener` 0.1.0). Builds an **operational rule base of linguistic ADHD markers** from scientific literature, intended for later use by an NLP system that analyzes **patient ↔ clinician/chatbot conversation transcripts**.

> **Scope today:** literature → chunk → LLM rule extraction → citation verify → semantic dedup.  
> **Not yet implemented:** applying rules to patient transcripts, mark/score engine, classification, clinical diagnosis, or a working RAG retrieval loop over conversations.

This README is written for research / optimization agents: it documents what exists, what is stubbed, model/decoding choices, and high-leverage surfaces for improvement (prompts, structured decoding, RAG, mark engines, evals).

---

## Problem statement

Clinical–linguistic literature reports measurable differences in ADHD discourse (length, lexical diversity/density, cohesion, verbosity, narrative organization, disfluency, syntactic simplicity, digression, etc.). The project aims to:

1. Mine those findings from papers into **machine-operational rules** (local vs global windows, Polish 1st-person pos/neg examples, grounded source quotes).
2. Eventually use that rule set to **screen conversational transcripts** without external clinical history or longitudinal trajectory data.

This is a **screening research tool**, not a diagnostic system. No patient transcript scoring pipeline exists yet.

## End-to-end architecture (implemented)

```
PDF / MD / DOCX / …
  → DocumentLoader (Docling → markdown)
  → DocumentCleaner (boilerplate, formulas, ligatures)
  → DocumentChunker (sentence windows; config max_chars=2300, overlap=3 sentences)
  → ExtractRulesStep
        LLM.ask(chunk, system=prompts/extract_rules.txt)
        → free-form JSON → Pydantic ExtractRulesResponse
  → VerifySourceFragmentsStep
        source_fragment must match chunk (NFKC / casefold heuristics)
  → DeduplicationStep
        embed(name + description) → cosine
        ≥ hard threshold → drop later duplicate
        soft band → LLM judge (prompts/extract_rules_similarity_check.txt)
  → print / context.deduplicated_rules
```

`HumanApprovalStep` exists (sets `status="waiting"`) but is **not** wired into the CLI pipeline.

### Offline research loop (not product runtime)

```
1. propose
   articles + data/features.json
   → Gemini GOD (per chunk, sequential Existing Rules within one article)
   → one review queue JSON per article under data/datasets/extract/review/

2. human review (edit the queue JSON)
   pending → approved | rejected
   optional: copy proposed_output → reviewed_output and fix rules
   after editing an earlier chunk: refresh from that chunk onward

3. export (only fully resolved articles: every chunk approved/rejected)
   → golden_dataset.jsonl   # goldens for GEPA / evals
   → golden_manifest.json   # train/holdout assigment + counts (audit only)

4. prompt optimization
   GEPA reads split=train from golden_dataset.jsonl
   → target LLM gets chunk + existing_rules (same contract as ExtractRulesStep)
   → judge: OpenAI gpt-4o-mini GEval
   → write prompts/extract_rules.optimized.txt
```

---

## Rule schema (contract)

```python
RuleExample:  text, label ∈ {positive, negative}
RuleSchema:   name, description, source_fragment, examples[], chunk_index?
ExtractRulesResponse: explanation, rules[]
```

| Field             | Contract (prompt-level)                                                                 |
| ----------------- | --------------------------------------------------------------------------------------- |
| `name`            | Polish kebab-case (GOD path: from `features.json`; runtime: invented from chunk)        |
| `source_fragment` | Verbatim quote ≤2 sentences, original language                                          |
| `examples`        | ≥1 positive and ≥1 negative; Polish 1st-person patient dialogue; **no ellipses**        |
| Empty `rules`     | Valid when chunk has no new primary finding (or all findings already in Existing Rules) |

**Gap:** Pydantic validates shape only. Prompt constraints (pos+neg, no ellipsis, kebab-case, local=1 sentence) are **not** enforced in schema validators on the production path.

---

## Feature taxonomy (domain ontology)

Human notes: `notes/cechy_jezykow.txt`, `notes/cechy_wedlug_zrodel.txt` (header: “ADHD – cechy językowe (RAG)”).  
Machine form for GOD labeling: `data/features.json`.

| Feature (PL)                                | Type         | Sources (in notes / features.json) |
| ------------------------------------------- | ------------ | ---------------------------------- |
| Zmniejszona długość wypowiedzi              | quantitative | Frontiers 2025                     |
| Zmniejszona różnorodność leksykalna         | lexical      | Kim, Gregg, Frontiers              |
| Zmniejszona gęstość leksykalna              | lexical      | Frontiers                          |
| Obniżona spójność wypowiedzi                | qualitative  | Frontiers, Coelho                  |
| Zwiększona liczba zdań                      | syntactic    | Kim _(PDF not in repo)_            |
| Uproszczona struktura składniowa            | syntactic    | Kim, Engelhardt                    |
| Zmniejszone użycie wybranych kategorii słów | lexical      | Kim                                |
| Zwiększone użycie przymiotników             | lexical      | Kim                                |
| Gadatliwość (verbosity)                     | discourse    | Gregg, Coelho                      |
| Obniżona jakość pisania                     | general      | Gregg _(PDF not in repo)_          |
| Problemy z organizacją narracji             | discourse    | Coelho, Hill                       |
| Nadmiar informacji / dygresyjność           | discourse    | Coelho                             |
| Niepłynność                                 | discourse    | Engelhardt                         |
| Mniejsza złożoność i informatywność         | discourse    | Engelhardt                         |

**Papers present under `data/articles/`:** Frontiers 2025, Coelho 2018/2021, Engelhardt 2011, Hill 2025.  
**Literature tension (unreconciled in code):** shorter texts (Frontiers) vs verbosity (Coelho/Gregg).

**Important:** production extract invents kebab names freely from chunk text. GOD labeling is constrained to candidate features in `features.json`. Ontology is **not wired** into runtime extract — a major consistency risk for any future mark engine.

---

## Models, decoding, and clients

| Role                         | Model / stack                                                                                   | Settings                                                                                                         | Structured output?                                           |
| ---------------------------- | ----------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| Runtime extract + soft dedup | Local OpenAI-compatible (`http://127.0.0.1:8080/`), default `mlx-community/gemma-4-e4b-it-4bit` | temp often `0.0` (config) / step default `0.1`; `max_completion_tokens` 8192; thinking disabled via `extra_body` | **No** — free text + fence strip + retry                     |
| Embeddings (dedup only)      | `OPI-PIB/PolDense-400M` (SentenceTransformers, L2-normalized)                                   | used as `name: description`                                                                                      | N/A                                                          |
| GOD golden builder           | Gemini `gemini-3.8-flash`                                                                       | temp `0.0`                                                                                                       | **Yes** — `response_schema=ExtractRulesResponse`             |
| DeepEval judge / GEPA        | OpenAI `gpt-4o-mini` (override with `--model`)                                                  | temp `0.0`                                                                                                       | Via DeepEval `OpenAIModel`                                   |
| Vector DB                    | `qdrant-client` in dependencies                                                                 | —                                                                                                                | **Unused** (zero imports in project code)                    |
| `mlx-lm`                     | listed dependency                                                                               | —                                                                                                                | Assumed external server; not imported as library in app code |

JSON post-processing (`pipelines/utils.extract_json_content`): strip optional \`\`\`json fences, then Pydantic. Empty heuristics: `{}`, `rules: []`, `rules: {}`. Failures after retries → Polish empty fallback.

Dedup thresholds (note mismatch):

| Location                              | soft     | hard    |
| ------------------------------------- | -------- | ------- |
| `DeduplicationStep.__init__` defaults | 0.9      | 0.95    |
| CLI `__main__` wiring                 | **0.75** | **0.9** |

Hard hit → auto-drop later rule. Soft band → LLM boolean judge; invalid parse after retries → **fail-open** (treat as non-duplicate).

---

## Prompts

| File                                                                   | Purpose                                                                                 |
| ---------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| `prompts/extract_rules.txt`                                            | Production extract system prompt (EN instructions; PL user-facing JSON fields)          |
| `prompts/extract_rules.optimized.txt`                                  | GEPA output slot (currently ≈ identical to baseline)                                    |
| `prompts/extract_rules_similarity_check.txt`                           | Dedup judge: same symptom? → `{"result": true\|false}`                                  |
| Inline `GOD_MODEL_INSTRUCTIONS` in `tools/extract_data_preparation.py` | Stricter EN expert prompt + feature matching + atomic multi-rule + Existing Rules dedup |

**Config smell:** `Config.extract_rules_step.system_prompt_path` defaults to `./prompts/rule_prompt.txt` (**missing**). Runtime `ExtractRulesStep` hard-defaults to `./prompts/extract_rules.txt`.

---

## Evaluation & prompt optimization

### Golden dataset pipeline (`tools/extract_data_preparation.py`)

| Step    | Command / action                   | Output                                                                                  |
| ------- | ---------------------------------- | --------------------------------------------------------------------------------------- |
| Propose | `propose --path … --features …`    | `data/datasets/extract/review/<article_id>.json` — one queue per article                |
| Review  | Edit queue JSON by hand            | Set each record `status` to `approved` or `rejected`; optionally set `reviewed_output`  |
| Refresh | `refresh --queue … --from-chunk N` | Recomputes `existing_rules` from earlier decisions; re-proposes later `pending`/`error` |
| Export  | `export --overwrite`               | `golden_dataset.jsonl` + `golden_manifest.json`                                         |

**Review contract (per chunk record):**

- `input` — chunk text
- `existing_rules` — `[{name, description}, …]` already accepted earlier **in this article only**
- `proposed_output` — Gemini suggestion (`ExtractRulesResponse`)
- `reviewed_output` — optional human override; export prefers this over `proposed_output`
- `status` — `pending` \| `approved` \| `rejected` \| `error`
- Model failure → `error` (never treated as an empty golden)

**Export rules:**

- Article is exported only when every chunk is `approved` or `rejected`.
- Approved chunks become goldens; rejected chunks are skipped but do not add to later `existing_rules`.
- Document-level `split`: whole article → `train` or `holdout` (see manifest).
- Balancing: keep **all** goldens with `rules` non-empty; randomly subsample empty (`rules == []`) down to that count (`--balance-seed`). Review queues are never trimmed.

**Exported golden line:**

```json
{
    "article_id": "…",
    "chunk_index": 0,
    "input": "<chunk>",
    "existing_rules": [{ "name": "…", "description": "…" }],
    "expected_output": { "explanation": "…", "rules": [/* 0..N RuleSchema */] },
    "split": "train"
}
```

`golden_manifest.json` is audit-only (article → split, before/after balance counts). GEPA does not load it.

### Prompt optimization (`tools/prompt_optimalization.py`)

| Setting     | Behaviour                                                                                          |
| ----------- | -------------------------------------------------------------------------------------------------- |
| Dataset     | `data/datasets/extract/golden_dataset.jsonl` (default)                                             |
| Split       | `--split train` by default (`holdout` / `all` available)                                           |
| Target call | Local Gemma via `LLMClient`; prompt built with `build_extract_chunk_prompt(chunk, existing_rules)` |
| Judge       | OpenAI `gpt-4o-mini` GEval (`--model`); JsonCorrectness skipped to cut cost                        |
| Defaults    | iterations 20, minibatch 4, pareto 8, patience 8                                                   |

Pytest DeepEval harness under `tests/evals/` is still WIP and may not yet consume `existing_rules` / full multi-rule expected output.

---

## What is NOT implemented (explicit)

These are intentional gaps / roadmap — primary hunt areas for research models:

1. **Mark / score / classify engine** — no code applies rules to patient transcripts or computes ADHD risk.
2. **RAG over conversations or literature** — notes say “RAG”; embeddings exist only for rule–rule dedup; Qdrant unused.
3. **Rule store / persistence** — `BaseStoreSchema` exists; no DB write path.
4. **Human-in-the-loop approval** — stub step only.
5. **Constrained decoding on local Gemma** — only Gemini GOD path uses JSON schema.
6. **Patient sample transcripts** — eval inputs are article chunks, not dialogues.
7. **Screening ≠ diagnosis disclaimer** — not yet documented in product UX (keep ethical framing in any clinical-facing work).
8. **Ontology-aligned extract** — runtime does not force `features.json` names/types.

---

## Optimization surfaces (for research agents)

Prioritize by leverage against current code:

### A. Rule extraction quality

- Unify GOD vs production prompts (empty policy, caps, feature ontology, type tables).
- Add structured decoding / JSON schema / constrained decoding on the local MLX Gemma path.
- Enforce prompt constraints in Pydantic validators (pos+neg, no ellipsis, local sentence count).
- Section-/finding-aware chunking; better table handling after cleaner; tune 2300 / overlap=3.
- Stronger source grounding than substring match (span alignment, forced quote copy, citation offsets).

### B. Deduplication

- Calibrate soft/hard thresholds (CLI vs class defaults diverge).
- Enrich embed text beyond `name: description` (include examples, indicators).
- Revisit first-wins policy and fail-open LLM judge.
- Optional: cluster / merge instead of drop.

### C. Eval & prompt search

- Grow non-empty goldens (today export size is capped by how many approved chunks have rules).
- Wire `tests/evals/` to the new golden shape (`existing_rules` + full `ExtractRulesResponse`).
- Add deterministic gates (source grounding, reference-rule match) alongside GEval.
- Align judge–target models or measure judge bias (OpenAI judging Gemma).
- Accept GEPA winner into `extract_rules.optimized.txt` only when train (and ideally holdout) GEval improves.
- Cost-aware inclusion of JsonCorrectness in optimizer.

### D. Future mark engine / RAG (designed for, not built)

- Index curated rules (and/or literature chunks) in Qdrant; retrieve by transcript window.
- Implement `local` (utterance) vs `global` (sliding window) detectors matching the rule `type` contract.
- Hybrid: symbolic indicators from `features.json` + LLM verification + classical NLP counts (TTR, pause markers, cohesion proxies).
- Resolve literature conflicts (short vs verbose) via context, subtype, or weighted ensembles.
- Language transfer: literature EN, operational examples PL — evaluate cross-lingual robustness.

### E. Hygiene before bigger bets

- Fix dead `rule_prompt.txt` config path.
- Decide Qdrant: implement or drop dependency.
- Sync temperature defaults (0.0 vs 0.1).
- Wire poe `extract_data_preparation` with required `--features`.

---

## Quick start (engineers)

```bash
uv sync
# Start local OpenAI-compatible server with the configured Gemma MLX model on :8080

poe pipeline_extract --path ./data/articles/<paper>.pdf
poe load_document --path ./data/articles/<paper>.pdf
poe llm_ask --prompt "..."
poe embed --text "nieplynnosc: wahania i poprawki w mowie"

uv run ruff check .
uv run ruff format .
uv run pytest
```

Golden dataset + GEPA (needs `GEMINI_API_KEY`/`GOOGLE_API_KEY` for propose/refresh;
`OPENAI_API_KEY` for GEPA judge; local Gemma server for the target model):

```bash
# 1) Proposals → one JSON queue per article
uv run python -m tools.extract_data_preparation propose \
  --path ./data/articles --features ./data/features.json

# 2) Review each data/datasets/extract/review/<article>.json
#    For every record set status to approved or rejected.
#    To fix a proposal: set reviewed_output, then status=approved.
#    If you changed an earlier chunk, refresh later ones:
# uv run python -m tools.extract_data_preparation refresh \
#   --queue data/datasets/extract/review/<article>.json --from-chunk N

# 3) Export approved goldens (skips articles still pending/error)
uv run python -m tools.extract_data_preparation export --overwrite
# → data/datasets/extract/golden_dataset.jsonl
# → data/datasets/extract/golden_manifest.json

# 4) Optimize system prompt on split=train (passes existing_rules to the target)
uv run python -m tools.prompt_optimalization \
  --output prompts/extract_rules.optimized.txt
```

---

## Key source files (index)

| Path                                         | Role                                                            |
| -------------------------------------------- | --------------------------------------------------------------- |
| `src/adhd_screener/pipelines/extract.py`     | Full extract pipeline + CLI                                     |
| `src/adhd_screener/pipelines/utils.py`       | JSON unwrap, fragment match, rule embed texts                   |
| `src/adhd_screener/clients/llm.py`           | OpenAI-compatible chat wrapper                                  |
| `src/adhd_screener/clients/embeddings.py`    | SentenceTransformer wrapper                                     |
| `src/adhd_screener/services/document_*.py`   | Load / clean / chunk                                            |
| `src/adhd_screener/schemas.py`               | Rule / response models                                          |
| `prompts/extract_rules.txt`                  | Extract system prompt                                           |
| `prompts/extract_rules_similarity_check.txt` | Dedup judge                                                     |
| `tools/extract_data_preparation.py`          | GOD propose / refresh / export (review queues → goldens)        |
| `tools/prompt_optimalization.py`             | GEPA on exported goldens (`split=train`, with `existing_rules`) |
| `tests/evals/`                               | DeepEval extract evals (WIP vs new golden shape)                |
| `data/datasets/extract/review/`              | Per-article human review queues                                 |
| `data/datasets/extract/golden_dataset.jsonl` | Exported goldens for GEPA                                       |
| `data/datasets/extract/golden_manifest.json` | Split + balance audit manifest                                  |
| `data/features.json`                         | Feature ontology for GOD labeling                               |
| `notes/cechy_*.txt`                          | Domain notes for RAG/mark design                                |

---

## Bottom line for optimizers

Treat this repository as an **extract-and-curate-rules research stack** with:

- a thin local LLM runtime (Gemma MLX, unconstrained JSON),
- Polish dense embeddings for rule dedup only,
- strong offline scaffolding (Gemini GOD goldens, DeepEval, GEPA),
- an explicit but **unimplemented** next stage: mark engine + optional RAG over rules/transcripts.

Do not assume a complete ADHD screener product exists. Highest-value work is improving rule fidelity and building the missing transcript application layer on top of curated `RuleSchema` markers.
