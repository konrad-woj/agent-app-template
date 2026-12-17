# Plan: Decision Models (CPU) for Routing, Evals and PHI — with LLM Fallback

Status: **Phases 0–2 done (2026-12-14); Phase 3 tooling done (2026-12-15), training waits for teacher-LLM data from the Mac.** Nothing in `app/` has changed; the harness is in `evals/decision_bench/`.

## Table of Contents

- [Context](#context)
- [Goals and Non-Goals](#goals-and-non-goals)
- [Landscape Update (2026-12)](#landscape-update-2026-12)
- [Core Pattern: Decision Model First, LLM on Low Confidence](#core-pattern-decision-model-first-llm-on-low-confidence)
- [Serving Under 10–50 Concurrent Requests](#serving-under-1050-concurrent-requests)
- [Track A — Routing](#track-a--routing)
- [Track B — Evals](#track-b--evals)
- [Track C — PHI (input and output)](#track-c--phi-input-and-output)
- [Candidate Models](#candidate-models)
- [Fine-Tuning Strategy (little or no labeled data)](#fine-tuning-strategy-little-or-no-labeled-data)
- [Bake-Off Design](#bake-off-design)
- [Phases](#phases)
- [EKS Notes (back of the head)](#eks-notes-back-of-the-head)
- [Risks and Open Questions](#risks-and-open-questions)
- [Evidence and Sources](#evidence-and-sources)

---

## Context

`agent-app` is a healthcare-adjacent LangGraph research assistant. Today:

| Concern | Current implementation | Weakness |
|---|---|---|
| Guard | `GLiGuardClient` (`app/guards/gliguard.py`), `fastino/gliguard-LLMGuardrails-300M`, one shared model, `asyncio.Semaphore(4)` + `to_thread`, one text per call | No batching; calls queue under load; the guard runs 4 times per request (`input_guard`, `planner`, `resume_guard`, `output_guard`) |
| Input topic check | `input_guard` layer 3: LLM call (~300 ms) | Slow and nondeterministic for a closed-set decision |
| Routing | None. Fixed graph; only `NodeLLMConfig` picks a model per node | No intent, tool or model-tier routing |
| PII redaction | `output_guard`: six labels (email, phone, card, SSN, API key, IP) | No HIPAA identifier categories (names, dates, MRN, ...); no input-side PHI handling |
| Evals | `evals/evaluators.py`: free-form LLM rubric judge + deterministic trace assertions | Judge is nondeterministic, slow, and sees PHI-like data |

**Demo environment:** all local, Apple Silicon Mac, CPU inference. Plan for **10–50 concurrent requests** to the decision model. Production target is AWS EKS; the design must carry over (see [EKS Notes](#eks-notes-back-of-the-head)).

## Goals and Non-Goals

**Goals**
- Reduce latency and run-to-run nondeterminism of three decision types without losing quality: **routing**, **evals**, **PHI detection/redaction**.
- Decision model answers first; **fall back to the LLM when confidence is low**.
- Choose models on measured results on our own (synthetic + clinician-reviewed) healthcare data, not vendor numbers.
- Keep each track independently evaluable and independently shippable.

**Non-goals (for now)**
- No EKS deployment, autoscaling or GPU serving.
- No changes to `app/` before the bake-off picks winners (feature-flagged wiring comes in Phase 4).
- Not a general-purpose guardrail overhaul; harm-category coverage stays with the existing GLiGuard unless the bake-off says otherwise.

## Landscape Update (2026-12)

Re-check two months after the first research pass. **Verdict: no new clear winner.** No successor to GLiNER2.5-Decide or Vela 2.0 was found. The newer evidence changes *who is in the bake-off* and *how much we trust confidence scores*, not the overall design.

What changed in this plan as a result:

| Change | Why |
|---|---|
| Routing adds **OpenDecision-Small (70.6M)** and **Bosun v3.1 0.6B** as candidates | OpenDecision-Small's card reports higher macro-F1 than GLiNER2.5-small and Decide on its suite at a fraction of the size; Bosun v3.1 tops the vendor's own DecisionBench |
| Routing adds a **fine-tuned plain encoder classifier** (DeBERTa-v3-small/xsmall) as a control | A controlled comparison found a fine-tuned DeBERTa-v3-large beat decision models on every labeled task but one (0.953 vs 0.913 for Jev) |
| PHI primary pipeline becomes **regex + OpenMed-PII-SuperClinical token classifier**; GLiNER2.5 and Vela become comparators | Span-level PHI is a token-classification job; OpenMed ships Small-44M (141M in total) and Large-434M Apache-2.0 clinical PII models, plus a German Small |
| Confidence gate requires **temperature scaling** | OpenDecision-Small's card says probabilities are overconfident without temperature scaling; DecisionPivot shows ranking ≠ correctness. The app is English-only; one paper shows a single threshold gives unequal coverage across languages, so per-language checks are needed only if another language is added |
| Fallback-rate expectations raised | Jev-as-a-Judge (accept/escalate cascade) escalated 23–74% depending on version and threshold, and judges were confidently wrong on reference-free prose |
| GLiFormer demoted to optional | 547 ms CPU (vendor) and no compelling new evidence |
| Decision 3.0 (vLLM-SR) not added | Multimodal, mostly GPU-oriented, needs a newer vLLM; smallest size ~0.6B |

**Caveats on the new evidence:** much of it comes from search summaries, vendor pages and aggregator sites with inconsistent details; primary model cards were not read in the re-check. Phase 0 verifies each candidate's card, license, confidence output and CPU latency before anything else. **Update 2026-12-10:** Phase 0 is done on Linux; see the [Phase 0 results](../docs/research/2026-12-decision-models-phase0.md).

## Core Pattern: Decision Model First, LLM on Low Confidence

One shared pattern for all three tracks, implemented once:

```
request ─► cache lookup (hash(text) + label-set version + model version)
        ─► decision model (CPU, batched)
        ─► confidence gate
              ├─ accept  ─► decision (deterministic path)
              └─ reject  ─► LLM fallback (temperature 0, structured output) ─► decision
        ─► log {track, label, confidence, path=decision|fallback, latencies}
```

**Design rules**
1. **One interface, three tracks.** A `DecisionClient` protocol (`classify`, `extract_spans`) with a result type carrying `label`, `confidence`, `abstained`, `spans`, `model_version`, `label_set_version`. Concrete clients wrap each candidate model; tests inject a mock, mirroring `GLiGuardClient` (lazy `load()`, no import-time side effects).
2. **Confidence gate per track and per label**, not a global threshold (and per language, if another language is ever added). Raw scores are **temperature-scaled** (or isotonic-calibrated) on held-out data first, then thresholds are set on the gold set to hit a target (see below), stored in config, and versioned. Never select thresholds on the evaluation set itself — that gives an optimistic bound, not a calibrated gate.
3. **What "confidence" means must be verified per model in Phase 0.** Vela exposes probabilities for choice/score questions. The Decide model card (as relayed by third parties) documents a label string or labels above `cls_threshold` but *not* a full probability vector — if so, abstention = "no label above threshold" or a margin we compute ourselves. Do not assume; test. *Phase 0 confirmed it: the GLiNER2 models return only the top label's confidence. The gate per model is fixed in the [Phase 0 results](../docs/research/2026-12-decision-models-phase0.md).*
4. **Fallback is asymmetric by track.**
   - Routing: fall back to the existing LLM prompt (today's topic check).
   - Evals: fall back to the existing LLM rubric judge.
   - PHI: **fail closed.** Low confidence on a possible PHI span means redact (or block), and the LLM is only used to *downgrade* a redaction when it is a local/in-VPC model. Recall targets dominate precision.
5. **Determinism boundary.** The decision-model path must give identical output for identical input across repeats, thread counts and batch compositions. The fallback path is only as deterministic as the LLM (temperature 0, structured output, response caching). Report both separately and report the **fallback rate**, because it sets the effective determinism and latency of the cascade.
6. **Fallback outputs are not labels.** LLM answers on fallback cases feed a *review queue*; only clinician-reviewed items enter training data (avoids training the small model on LLM noise).

**Cascade metrics (all tracks):** selective accuracy (accuracy on accepted items), end-to-end accuracy vs LLM-only, fallback rate, expected latency = `decision_ms + fallback_rate × llm_ms`, cost per 1,000 requests, and **expected calibration error** before and after scaling. Plan capacity for a fallback rate anywhere from ~20% to ~75% until measured — published cascades landed across that whole range.

## Serving Under 10–50 Concurrent Requests

Findings that drive the design:
- A single GLiNER forward pass keeps only 2–3 cores busy; concurrent batches gave 1.84x at 5 batches, throughput peaked at about half of torch's thread count, and each extra batch cost ~1.7 GB (one project's test, not documented behavior).
- Thread safety of the Python `gliner2` batch APIs is empirical, not documented — verify with identical-output tests.
- Some community ports of Decide (GGUF, LiteRT) do not batch or cap input length (198 / 512 tokens). Use the Python package or ONNX for the bake-off.
- The current guard (`Semaphore(4)`, batch size 1) makes a burst of 50 wait roughly `50 × service_time / 4` (back-of-envelope, e.g. ~1–2 s at 100–170 ms).
- No public benchmark compares torch-CPU, MPS, CoreML and ONNX for small encoders on Apple Silicon. We measure.

**Serving variants to compare** (same models, same load):

| Variant | Description |
|---|---|
| S1 baseline | Current design: semaphore + `to_thread`, batch size 1 |
| S2 micro-batcher | Async queue collects requests for 5–10 ms (or N items), one padded batch call, fan results back to waiters; length-bucketing; max batch cap |
| S3 worker pool | 2–3 worker processes, each with its own model copy and pinned threads, behind S2 |

**Knobs:** torch thread count, batch cap, batch window, backend (torch CPU / MPS / ONNX Runtime CPU / ONNX+CoreML EP / CoreML port), INT8 where supported (re-check accuracy after quantizing), warm-up, input truncation.

**Reduce calls, not just latency:** merge tasks into one encoder pass where the model supports it (GLiNER2 entities + classification in one schema; Vela multi-signal questions in one call). The four guard call sites per request make this the biggest lever.

**Load generator:** open-loop arrivals at concurrency 1 / 10 / 25 / 50, bursty and steady, mixed text lengths. Report p50/p95/p99, queue wait, throughput, RSS memory, CPU utilization. Pin everything else on the host (vendor benchmarks needed a clean-host rerun because shared hosts skewed results).

## Track A — Routing

**Decisions to route**

| Decision | Labels (examples) | Fallback |
|---|---|---|
| Scope / topic (replaces `input_guard` layer 3 LLM check) | `in_scope_research`, `out_of_scope`, `clinical_advice_request`, `unclear` | Existing topic-check LLM prompt |
| Tool / sub-agent selection before ReAct | `web_search`, `fetch_url`, `fact_check`, `none` | LLM tool planner |
| Model tier per node | `fast`, `strong`, `strong+thinking` | Default to `strong` |

**Evidence and caveats**
- Decide reports 75.3% (support intent) and 64.3% (banking intent) on Fastino's own suite; an independent DecisionBench run reports very different numbers on a different benchmark. Treat as unverified.
- vLLM-SR's Kai→Vega cascade went 65.8% → 82.3% (large model alone 87.9%) on 231 public items with ~54% estimated cost savings (assumes equal per-call cost). This supports the cascade pattern, not specific numbers.
- Vela's router decision schema accepts only choice / yes-no / score questions; set and span questions are rejected there ([issue #4638]). We use Vela directly, not through that router.
- One post reports label wording changed Decide's answers → label sets are versioned artifacts and need paraphrase-robustness tests.
- **When labels exist, a fine-tuned plain encoder is a strong baseline.** A controlled comparison (arXiv 2610.00346) found a fine-tuned DeBERTa-v3-large had the best accuracy on every labeled task but one; smaller trained classifiers stayed competitive on intents. Encoder-based decision checkpoints collapsed when option text exceeded their input budget. Our label sets are small and fixed, so the fine-tuned classifier is a serious contender, not just a control.
- Joint scoring (context + all options in one pass) is sensitive to option order; per-option scoring is not but costs more encoder passes (arXiv 2610.30970). Add option-order permutation to the robustness tests.
- OpenDecision-Small reports 79.3 macro-F1 vs 74.4 (GLiNER2.5-small) and 72.2 (Decide) on its own suite, but 44.2 vs Decide's 56.1 on unseen label sets — fine for fixed routes, weaker if labels change often.
- Bosun v3.1 (Qwen3-based, GGUF) leads the vendor's own DecisionBench, but an independent paper found it cleared its confidence threshold on only ~3% of requests at best. Phase 0: about 350 ms CPU p50 in fp32 (x86, 4 vCPUs), and its answer can change with candidate order (`row_id`).

**Candidates (Track A):** GLiNER2.5 small/base, GLiNER2.5-Decide, OpenDecision-Small, Bosun v3.1 0.6B, fine-tuned DeBERTa-v3-small/xsmall classifier (control and contender).

**Evaluation:** macro-F1 and per-label recall on a healthcare routing set (synthetic + reviewed); abstain rate; selective accuracy; repeat/thread/batch determinism; paraphrase robustness (3–5 rewrites of each label description); latency by serving variant.

**Integration point (Phase 4, flagged):** `input_guard` layer 3; a new `route` step before `react_researcher`; `NodeLLMConfig` selection.

## Track B — Evals

**Where decision models fit.** Short, typed, bounded checks — not open-ended critique:
- "Is this claim supported by this snippet?" (verification results)
- "Did the answer refuse / hedge appropriately?" / "Does it contain a clinical-advice statement?"
- Rubric sub-questions with a small ordinal scale (Phase 5b's `CriterionVerdict` scores) answered as `score` questions.

The LLM judge stays for open-ended rubric scoring and for every low-confidence case. Deterministic trace assertions (`evals/trace_assertions.py`) are unchanged.

**Constraints:** encoder context is limited (Decide ports 198–512 tokens; Vela 0.3B 8,192). Long answer + evidence pairs will be chunked per claim; truncation must be measured, not assumed harmless. Vela's hallucination result (0.774 example-F1 on RAGTruth) is for the 9B; no 0.3B figure was found.

**Cascade evidence:** Jev-as-a-Judge (arXiv 2609.26550) is the closest published version of our pattern — accept confident verdicts, escalate the rest to a frontier judge. Across paper versions it recovered ~99–100% of the frontier judge's accuracy at ~41–76% of its cost, escalating 23–74% of items depending on threshold and workload. It weakened on style-adversarial pairs and failed on reference-free prose, where all judges were near chance yet confident. → Keep decision-model eval checks to reference-backed questions (claim vs snippet), never free-standing prose quality.

**Reference:** Jev (hosted, proprietary, no weights) showed far lower judge variance in LangChain's narrow test. It cannot see raw PHI; allowed only as an *optional* reference on synthetic/de-identified data. Not a deployment candidate.

**Evaluation:** agreement (Cohen's κ / accuracy) with a clinician-reviewed gold set; **run-to-run variance over 100 repeats** (decision path vs LLM judge); selective accuracy; fallback rate; wall-clock for a 200-item eval run at concurrency 1/10/25/50; cost.

**Integration point (Phase 4, flagged):** `evals/evaluators.py` — a `decision_judge` evaluator beside `make_quality_score_evaluator`, same `Evaluation` return type, so Langfuse plumbing is unchanged.

## Track C — PHI (input and output)

**Scope (as decided):** detect/redact PHI in **user input** and in **agent output**. PHI-aware routing and trace/eval-data de-identification are out of scope for this plan (noted as follow-ups).

**What the evidence says**
- Generic PII models degrade badly on clinical text: GLiNER-style models ~0.41 F1 on clinical datasets (vendor posts); six open taggers at recall 0.18–0.48 on i2b2 2014 (TIDE 2.0 preprint). A GLiNER fine-tuned on one site's psychiatric EHRs reached 0.98 F1 — fine-tuning is the lever, but that result is single-site.
- A 125M DeBERTa PHI detector (blog post): ~29 ms on CPU, good on names/places/dates, poor on structured IDs (MRN, license numbers). → deterministic regex for structured identifiers in front of the model.
- Vela 0.3B reports 0.995 F1 on **short-text** PII; this is not clinical text.
- **OpenMed-PII-SuperClinical** (Small-44M, 141M in total, and Large-434M token classifiers, Apache-2.0, 54 PII types) reports 0.954 micro-F1 (44M) on a synthetic Nemotron-PII test split; an author-run on-device PHI benchmark reports the 44M model alone leaked identifiers in roughly 5–15% of synthetic clinical notes. Both synthetic, neither i2b2.
- Meddies-PII (fine-tuned 350M, claims to beat GLiNER2 and OpenAI Privacy Filter) is not released yet — watch, don't plan on it.
- The current `output_guard` handles six labels only.

**Pipeline**
1. Deterministic layer: regex/checksum patterns for structured IDs (SSN, phone, email, MRN-like formats, dates, URLs, IPs, device/plate-like IDs).
2. **Token classifier** (OpenMed-PII-SuperClinical Small-44M first, Large-434M if recall requires it) span extraction over the HIPAA Safe Harbor categories (names, geography smaller than state, dates except year, ages > 89, phone, fax, email, SSN, MRN, health plan numbers, account numbers, license numbers, vehicle/device IDs, URLs, IPs, biometric IDs, photos [N/A to text], other unique IDs).
3. Confidence gate with **asymmetric thresholds (recall-first)**; spans below the accept threshold but above a floor go to a local LLM fallback only to *remove* a redaction; spans below the floor are redacted by default.
4. Redact with typed placeholders (reuse `redact()` / `[REDACTED:<type>]`), keeping offsets for evaluation.

**Comparators and controls in the bake-off:** GLiNER2.5 base and Vela 0.3B span extraction (comparators — the decision-model route); existing `GLiGuard` (PII labels), Presidio, and one dedicated PII GLiNER model (e.g. NVIDIA `gliner-PII`) as controls. These tell us whether the primary pipeline beats what is already available. Map each model's label set onto the HIPAA categories before scoring.

**Evaluation:** span-level (strict and relaxed) precision/recall/F1 **per HIPAA category**, recall first; leakage rate = fraction of documents with ≥1 missed identifier; over-redaction rate on clinically important non-PHI tokens (drug names, doses, lab values); latency at concurrency levels. Primary acceptance criterion is recall per category, not average F1.

**Data (cold start):** synthetic clinical notes and chat-style queries generated with fake identifiers (including adversarial formats: names that are common words, partial dates, MRNs embedded in sentences), plus a clinician-reviewed gold set. No real PHI enters the repo or any hosted service.

## Candidate Models

| Model | Size | License | Track / role | Known risk |
|---|---|---|---|---|
| GLiNER2.5 small (74M) / base (194M) | boundary encoders | Apache-2.0 | A: candidate · C: comparator | Community benchmarks are small; weaker on clinical text out of the box |
| GLiNER2.5-Decide (486M; 1B and multilingual siblings exist) | encoder | Apache-2.0 | A, B: candidate; LoRA adapters 2–10 MB | 167 ms p50 at batch 1 on 48 vCPUs (vendor), 248 ms on 4 vCPUs (Phase 0); label-wording sensitivity; top-label confidence only |
| **OpenDecision-Small** (Tokz Labs) — *new* | 70.6M, DeBERTa-v3-xsmall | Apache-2.0 | A: candidate | Weak on unseen label sets; overconfident without temperature scaling (its `policy` saturated at 1.0 in Phase 0); no batch API |
| **Bosun v3.1 0.6B** (Hanno Labs) — *new* | 0.6B, Qwen3-0.6B base + LoRA + decision-token readout; GGUF | Apache-2.0 | A, B: candidate | ~350 ms CPU p50 fp32 (Phase 0); answer depends on candidate order; low threshold coverage in an independent paper; benchmark is the vendor's own |
| **Fine-tuned DeBERTa-v3-small/xsmall classifier** — *new* | 22–44M backbone | MIT | A: control and contender | Needs labels (synthetic + gold); retrain when labels change |
| Vela-2.0-0.3B (vLLM-SR / KR Labs) | 0.3B ModernBERT encoder | Apache-2.0 | A/B guard signals · C: comparator | ~79–128 ms CPU p50 vs ~16 ms for Vela 1.0 (~560-token schema per request); Vela 0.8B on CPU ~2.8 s → not used |
| **OpenMed-PII-SuperClinical Small-44M (141M) / Large-434M** — *new* | token classifiers | Apache-2.0 | C: primary | Scores are on synthetic data; no i2b2 result found |
| fastino/gliguard-LLMGuardrails-300M | 208M | Apache-2.0 | Current guard; control for guard + PII | Batch size 1 in the current wrapper |
| Presidio, NVIDIA `gliner-PII` | — | — | C: controls | Not clinical-tuned |
| GLiFormer (Knowledgator) — *demoted* | base → large | Apache-2.0 | Optional structuring control | 547 ms CPU for structuring (vendor) |
| Jev (hosted) | — | proprietary | B: optional reference on synthetic data only | No weights; cannot see raw PHI |

Watched, not in the bake-off: Decision 3.0 (vLLM-SR; GPU-oriented; since Nov 2026 vllm-metal serves it on MLX for text-only choice, yes/no and score questions, a possible Mac GPU path for Track A), Meddies-PII (unreleased), Crivo compact encoders (arXiv 2610.30970; weight availability unconfirmed), Laya (193–464 ms CPU per roundups).

All vendor-reported figures above are unverified until reproduced in Phase 2.

## Fine-Tuning Strategy (little or no labeled data)

1. **Define schemas first:** route labels + descriptions, eval questions + scales, HIPAA span labels. Version each as `label_set_version`.
2. **Synthetic generation** with a strong teacher LLM *inside the trust boundary* (local model for demo; in-VPC in production): diverse phrasing, hard negatives, and adversarial cases per label.
3. **Gold set:** a few hundred clinician-reviewed examples per track, used **only** for validation, calibration and final reporting — never for training.
4. **Train a plain classifier head** (DeBERTa-v3-small/xsmall) on the same synthetic data for Track A as the control every decision model must beat.
5. **Train LoRA adapters** (GLiNER2 recipe: `use_lora=True`, r=8, alpha=16; early stopping on validation) per track on Decide / GLiNER2.5 base, Vela 0.3B, OpenDecision-Small and Bosun 0.6B where fine-tuning is supported (Bosun is itself a Qwen3 LoRA). Adapters are 2–10 MB and hot-swappable. Phase 0 found no user fine-tuning recipe for Vela or Bosun (Vela's `TRAINING.md` only describes how it was trained); Phase 3 adds our own Vela recipe based on it (`evals/decision_bench/finetune_vela.py`). OpenDecision does have one: Phase 0 missed it, but the package ships its trainer (`opendecision.training`), used as is in `finetune_opendecision.py`.
6. **Fine-tune the PHI token classifier** (OpenMed 44M) on synthetic clinical notes with HIPAA-mapped labels if zero-shot recall misses the gate.
7. **Calibrate the gate:** pick thresholds on the gold set (per label) for a target selective precision (routing/evals) or target recall (PHI); report the resulting fallback rate. Temperature-scale first. Re-check calibration after any quantization or adapter change.
8. **Close the loop:** fallback cases → review queue → clinician-reviewed → next training round.

## Bake-Off Design

A standalone harness under `agent-app/evals/decision_bench/` (no changes to `app/`):

```
evals/decision_bench/
├── datasets/           # synthetic + gold sets per track (no real PHI)
├── clients/            # one adapter per model/backend (DecisionClient)
├── serving/            # S1 baseline, S2 micro-batcher, S3 worker pool
├── loadgen.py          # open-loop concurrency 1/10/25/50
├── metrics.py          # accuracy/F1, selective accuracy, fallback rate, determinism, latency
├── cascade.py          # decision → gate → LLM fallback (uses build_llm())
└── run.py              # matrix runner → JSON + markdown report
```

**Matrix:** track × model × backend × serving variant × concurrency × {zero-shot, fine-tuned}.

**Acceptance gates (initial, to be refined in Phase 0):**
- Routing/evals: cascade accuracy within 2 points of LLM-only on the gold set at ≤ 50% fallback rate; p95 end-to-end decision latency ≤ 200 ms at concurrency 25 on the demo machine.
- PHI: per-category recall ≥ the best control and ≥ 0.95 on structured IDs and names (target; revise with clinicians); leakage rate reported with confidence intervals.
- Determinism (revised after Phase 0): bit-exact outputs across 100 repeats and under concurrency at a pinned thread count; identical labels and probabilities within 1e-3 across thread counts {1, 2, 4, 8} and batch compositions; identical labels across option orderings. Bit-exact output across thread counts and batches is not achievable for Decide, OpenDecision, Bosun or any batched path.
- Calibration: expected calibration error reported per track after temperature scaling (English only; the app has no other language).
- Every decision-model candidate must beat the fine-tuned DeBERTa control on Track A, or the control wins.

## Phases

### Phase 0 — Verify assumptions (small)
- Read each candidate's primary model card and confirm license, size, label/question format and fine-tuning path (the 2026-12 re-check relied on secondary sources).
- Install `gliner2` and `transformers`; load Decide, GLiNER2.5 small/base, OpenDecision-Small, Bosun 0.6B (GGUF via llama.cpp and HF weights), Vela 0.3B and OpenMed-PII 44M on the Mac; record what each exposes (confidence/probabilities, abstention, batch API, max tokens, fine-tuning support) and a single-request CPU latency.
- Confirm thread-safety and batch-invariance with identical-output tests.
- **Done when:** a table of per-model signals exists and the confidence-gate definition per model is fixed.
- **Status (2026-12-10): done on Linux x86.** Results, the gate per model and the probe script are in the [Phase 0 results](../docs/research/2026-12-decision-models-phase0.md). Still to run on the Mac: the same probe, Bosun GGUF through llama.cpp, and Decision 3.0 through vllm-metal.

### Phase 1 — Datasets and metrics
- Label schemas, synthetic generators, first gold sets per track; `metrics.py` with tests.
- **Done when:** each track has a validated dataset and reproducible metrics on a trivial baseline (regex / LLM-only).
- **Status (2026-12-14): done for Tracks A, B and C.** The harness is in [`evals/decision_bench/README.md`](evals/decision_bench/README.md): versioned label sets, seeded generators, draft gold sets (372 items, not yet reviewed by a person; the PHI set was checked against Safe Harbor, the i2b2 2014 guidelines and identifier-format references, and keeps i2b2's stricter marking of staff names, ward contacts and staff badges), metrics, rule baselines and an LLM-only baseline for Tracks A and B; `uv run python evals/run.py decision_baseline` (rules) and `decision_llm_baseline` (needs an LLM). Track B covers claim support (three labels, collapsed to the verifier's yes/no), refusal fit, personal clinical advice and key-point coverage (0–4). Before Phase 2: review the gold sets (clinician review for PHI) and grow them, since 30–60 items give confidence intervals 25–35 points wide; run `decision_llm_baseline` on the deployment model.

### Phase 2 — Zero-shot bake-off
- Run the matrix zero-shot; serving variants S1–S3; produce the report.
- **Done when:** the report shows per-track winners (or "no model clears the gate") with latency at 1/10/25/50.
- **Status (2026-12-14): done on Linux x86 (4 vCPUs), without Bosun.** Results in the [Phase 2 note](../docs/research/2026-12-decision-models-phase2.md). Zero-shot leaders: Vela 0.3B for routing (80–96% accuracy against 40–60% for the rules), refusal fit and clinical advice; regex followed by OpenMed-PII for PHI (passes the recall gate, 21.7% of documents still leak a character). No model beats the rules on key-point coverage, and none is good on claim support. No model meets p95 ≤ 200 ms at concurrency 25 on that machine: it needs about 125 req/s, and the best is about 10 req/s for Vela and 74 req/s for OpenMed. Still to run on the Mac: the latency matrix (`evals/decision_bench/bakeoff.sh`) and `decision_llm_baseline`, which the quality gate needs.

### Phase 3 — Fine-tune and calibrate
- LoRA adapters for the top two models per track; calibrate gates; re-run the matrix.
- **Done when:** cascade metrics (selective accuracy, fallback rate, end-to-end accuracy) are reported against the acceptance gates.
- **Status (2026-12-15): tooling done; training waits for teacher data.** Built: a teacher-LLM generator for Tracks A and B (`generate/teacher.py`; run it on the Mac), LoRA fine-tuning of GLiNER2.5 small, base and Decide (one adapter per model, shared by every label set), our own recipe for Vela 2.0 (no official one exists; LoRA on the encoder plus the choice heads, `finetune_vela.py`) OpenDecision-Small with the package's own trainer (`finetune_opendecision.py`), and the DeBERTa-v3-small control (`finetune.py`), and the cascade scorer with cross-fitted thresholds (`cascade.py`). Checked end to end on Linux using the template data, a pipeline check only. Track C (OpenMed) comes later. Steps are in the [decision bench README](evals/decision_bench/README.md#phase-3-fine-tuning).

### Phase 4 — Integrate behind flags
- `AGENT_DECISION_*` settings; wire winners into `input_guard` layer 3, a route step, `output_guard`/input PHI, and the `decision_judge` evaluator; keep the LLM path as the default when the flag is off.
- Replace the guard's per-call semaphore with the shared micro-batcher.
- **Done when:** existing tests pass with flags off; new tests cover cascade behavior (accept, fallback, fail-closed PHI, timeout → fallback).

### Phase 5 — Operational hardening (optional)
- Metrics for fallback rate and drift; review-queue tooling; dataset refresh loop.

## EKS Notes (back of the head)

- The S2 micro-batcher becomes the model server; run it as a **shared service per decision type**, not a sidecar per agent pod (warm models, batching works, adapters hot-swap). Call it from an agent middleware or Envoy `ext_proc`.
- ONNX Runtime INT8 on Graviton3 (AWS reports up to ~30% on some NLP models); pin threads and cores; autoscale on queue depth/CPU. Re-validate accuracy after quantization.
- PHI: models self-hosted with open weights; fallback LLM in-VPC; audit-log decisions (label, confidence, path) without logging raw PHI.
- Public guidance on sidecar-vs-shared placement is thin; this is engineering judgment to be validated by load tests.

## Risks and Open Questions

- **Vendor numbers may not reproduce.** Mitigation: Phase 2 reproduces them on our hardware and data.
- **Confidence may not be calibrated or even exposed.** Phase 0: the GLiNER2 models expose the top label's confidence only, and OpenDecision's distribution saturates. Mitigation: the gates fixed in Phase 0, temperature scaling and a calibration set.
- **Apple Silicon ≠ Graviton/Xeon.** Latency and backend ranking may differ on EKS; keep the harness runnable on Linux x86/ARM.
- **Label-wording sensitivity** can make routing brittle; paraphrase tests and versioned label sets.
- **Zero-shot PHI recall may be too low to be useful**; fine-tuning and the regex layer are likely mandatory, and a fail-closed default is required.
- **Synthetic data may not reflect real clinical text.** Gold sets must be clinician-reviewed; real-note validation (de-identified, approved) is a later step outside this plan.
- **Encoder context limits** for eval checks on long answers; encoder decision checkpoints can collapse once option text exceeds the input budget.
- **Confident-but-wrong failures.** Calibration can look fine on average while failing on specific input types (contrast pairs, reference-free prose). Mitigation: contrast-pair tests, per-slice calibration, fail-closed PHI.
- **Unequal coverage across languages** under one threshold: not a risk while the app is English-only; per-language thresholds if that changes.
- **Noisy secondary sources.** The 2026 decision-model space has many look-alike names and aggregator pages with conflicting numbers; pin exact Hugging Face repo IDs and revisions.
- **Licenses and model naming** across vLLM-SR docs (Vela / Decision 2.0 / Kai–Vega) are inconsistent; pin exact artifact names and revisions in the harness.
- **Open:** acceptable fallback rate and latency budget per track; who provides clinician review and how much; whether `input_guard` should keep GLiGuard for harm categories alongside a new scope router.

## Evidence and Sources

Unverified vendor or third-party claims unless noted. Official model cards for Decide and several vLLM-SR pages could not be read directly in the research session; details were taken from search summaries and third-party pages.

- Vela 2.0 launch: https://vllm-sr.ai/blog/vela-2-0-open-foundation-routing-models/
- Vela-2.0-0.3B model card: https://huggingface.co/vllm-sr/Vela-2.0-0.3B
- Vela CPU latency issue: https://github.com/vllm-project/semantic-router/issues/4668
- Router decision schema limitation [issue #4638]: https://github.com/vllm-project/semantic-router/issues/4638
- Decision model cascade ("Decision Models Need a Router, Too"): https://vllm-sr.ai/blog/system-one-auto/
- GLiNER2.5-Decide launch (Fastino): https://fastino.ai/blog/gliner-2-5-decide-open-weight-decision-model
- Decide label-wording analysis: https://huggingface.co/blog/Hanno-Labs/less-is-more-gliner25-decide-and-the-shape-of-a-de
- Independent DecisionBench result: https://github.com/Hanno-Labs/decision-bench-results/pull/69
- GLiNER2 training (LoRA, data format): https://github.com/fastino-ai/GLiNER2#-training-custom-models
- GLiFormer: https://github.com/Knowledgator/GLiFormer
- GLiNER concurrency findings (cognee PR): https://github.com/topoteretes/cognee/pull/5213
- LangChain × Jev: https://www.langchain.com/blog/jev-is-now-available-in-langsmith-evals
- Clinical de-identification: https://www.johnsnowlabs.com/clinical-de-identification-benchmarks-2026-john-snow-labs-against-openai-databricks-presidio-and-llm-apis/ · https://arxiv.org/html/2610.07224 · https://intuitionlabs.ai/articles/open-source-phi-de-identification-tools
- Small PHI detector write-up: https://dev.to/raihan-js/where-small-models-beat-frontier-llms-and-where-they-dont-a-125m-phi-detector-4edb
- PII models: https://huggingface.co/nvidia/gliner-PII · https://arxiv.org/pdf/2605.09973
- LLM-as-judge in healthcare: https://arxiv.org/html/2605.25273v1
- *Added 2026-12:*
  - OpenDecision-Small: https://huggingface.co/Tokz-labs/OpenDecision-Small
  - Bosun v3.1 and DecisionBench: https://huggingface.co/blog/Hanno-Labs/decisionbench-bosun-v3-1 · https://hannolabs.ai/field-notes/decisionbench
  - Threshold coverage across languages: https://arxiv.org/html/2610.37688
  - Decision models vs trained classifiers: https://arxiv.org/pdf/2610.00346
  - Joint vs per-option compact encoders: https://arxiv.org/abs/2610.30970
  - DecisionPivot: https://arxiv.org/html/2610.28522
  - Jev-as-a-Judge cascade: https://arxiv.org/pdf/2609.26550
  - Decision 3.0: https://vllm-sr.ai/docs/model-runtime/supported-models/decision-3/overview/
  - OpenMed-PII-SuperClinical: https://huggingface.co/OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1
  - On-device PHI redaction benchmark: https://github.com/DJLougen/scrub-n-paste
  - Meddies-PII: https://arxiv.org/pdf/2611.29491
- Graviton ONNX INT8: https://aws.amazon.com/blogs/machine-learning/accelerate-nlp-inference-with-onnx-runtime-on-aws-graviton-processors/
