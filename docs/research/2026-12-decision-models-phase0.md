# Decision models: Phase 0 results (2026-12-10)

Phase 0 of [`agent-app/PLAN-decision-models.md`](../../agent-app/PLAN-decision-models.md) asks for two
things: a table of what each candidate model exposes, and a fixed confidence-gate definition per model.
This note records both, plus latency and identical-output checks.

**What was run:** every candidate was loaded from its pinned Hugging Face revision and called through
its own Python API, using 4 short support-queue texts (4 labels) and 4 short PII sentences.

**Where:** a Linux x86 container (Intel Xeon 2.3 GHz with AVX-512, 4 vCPUs, 15 GB RAM).

**Versions:** torch 2.12.0, transformers 5.22.2, gliner2 2.1.0, opendecision 0.1.0.post1, peft 0.21.2.
They were installed with `--exclude-newer "30 days"`, like the project lock.

**Not covered yet:** the Mac numbers and the Bosun GGUF/llama.cpp path. Both still need a run on the Mac.

## Model facts (from the primary model cards and the loaded weights)

| Model (HF id) | Parameters | License | Loads with | Max input |
|---|---|---|---|---|
| `fastino/gliner2.5-small-v1` | 73.9M | Apache-2.0 | `gliner2.AutoExtractor` | 512 positions; `*_long` methods chunk up to 4,096 |
| `fastino/gliner2.5-base-v1` | 193.6M | Apache-2.0 | `gliner2.AutoExtractor` | 512 positions; `*_long` methods chunk up to 4,096 |
| `fastino/GLiNER2.5-Decide` | **486M** (the plan said 340M) | Apache-2.0 | `gliner2.AutoExtractor` | 512 positions |
| `fastino/gliguard-LLMGuardrails-300M` | **208M** | Apache-2.0 | `gliner2.AutoExtractor` | 512 positions |
| `Tokz-labs/OpenDecision-Small` | 70.6M | Apache-2.0 | `opendecision.OpenDecision` | 512 positions |
| `Hanno-Labs/bosun-v3.1-0.6b` | 41 MB LoRA adapter + decision embeddings on `Qwen/Qwen3-0.6B` (pinned revision) | Apache-2.0 | `AutoModelForCausalLM`, `trust_remote_code` | Qwen3 context, no truncation |
| `vllm-sr/Vela-2.0-0.3B` | 309M | Apache-2.0 | `AutoModel`, `trust_remote_code` | 8,192 tokens |
| `OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1` | **141M** in total (44M is the backbone only) | Apache-2.0 | transformers `token-classification` pipeline | 512 positions (a 733-token input still worked) |

Size corrections to the plan:

- The 335M OpenMed model doesn't exist. The siblings are Small-44M (141M in total) and Large-434M.
- A German Small variant exists: `OpenMed-PII-German-SuperClinical-Small-44M-v1`.

None of these models is gated.

### Remote code review

The remote code for Bosun and Vela was read before running it:

- **Bosun** (`modeling_bosun.py`, `configuration_bosun.py`): uses peft and `hf_hub_download`. It makes no other network calls and runs no shell commands.
- **Vela** (`modeling_vela2.py`, `vela2_inference.py`, `vela2_serve.py`): uses `snapshot_download`. `vela2_serve.py` is an optional FastAPI server that nothing imports.

Pin both by revision in the harness. Bosun is at `5e78a37c8d86860ebac9ef2d5327d6299498498e`, and Vela at `d6f03aa9baca4f9017fa8f8e9c2764d3bed3f409`.

## Signals each model exposes

| Model | Confidence output | Abstention | Batch API | Fine-tuning path |
|---|---|---|---|---|
| GLiNER2.5 small / base / Decide, GLiGuard | `classify_text(..., include_confidence=True)` gives the **top label's** confidence only; there's no full probability vector | None built in; `threshold` applies to multi-label tasks | `batch_classify_text`, `batch_extract_*`, plus `*_long` | `gliner2` trainer with LoRA (cards; Decide's card also links a training-data guide) |
| OpenDecision-Small | `decide()` gives `best`, `policy` (a full normalised distribution), `value` (independent per-label scores), `selected`, `score_expectation` | None built in; `Bool()` and `MultiLabel` question types | **None**: `decide()` handles one text per call | The card says to fine-tune on a new schema. The package ships a trainer, `opendecision.training` (missed here; found in Phase 3) |
| Bosun v3.1 0.6B | `predict()` gives `probabilities` (aligned to the candidates), `slot_probabilities`, `slot_logits` | One null slot (index 255) for every decision | **None**: `predict()` handles one row per call | It is itself a Qwen3 LoRA; the card has no recipe for retraining it |
| Vela-2.0-0.3B | `system_one()` gives `choice`, `confidence` and the full `probabilities` for choice and score questions | `abstain=True` on `classify_text`; `noul` questions; calibration temperatures and thresholds ship in `calibration.json` | **None** in practice: `predict(list)` loops over the items | `TRAINING.md` describes how Vela was trained, but there's no user fine-tuning recipe |
| OpenMed-PII Small | A `score` for each span (`entity_group`, `word`, `start`, `end`) | Not applicable (NER) | The pipeline takes a list with `batch_size` | Standard transformers token-classification fine-tuning |

## CPU latency (single request, warm, 4 threads)

These are Linux x86 numbers. Don't read them as Mac numbers.

| Model | p50 ms | p90 ms | Load s |
|---|---|---|---|
| GLiNER2.5 small | 24.5 | 26.0 | 3.7 |
| OpenMed-PII Small | 33.0 | 35.6 | 2.2 |
| OpenDecision-Small | 35.5 | 45.7 | 2.6 |
| Vela-2.0-0.3B | 43.5 | 49.9 | 1.7 |
| GLiGuard 300M | 69.9 | 74.5 | 4.3 |
| GLiNER2.5 base | 70.4 | 80.7 | 5.6 |
| GLiNER2.5-Decide | 247.7 | 256.3 | 6.5 |
| Bosun 0.6B (fp32) | 346.0 | 384.2 | 4.6 |
| Bosun 0.6B (bf16, the checkpoint's `dtype="auto"`) | 908.2 | 933.8 | 4.6 |

Inputs were 8 to 25 words with a 4-label schema, so these are lower bounds. Longer texts and schemas
cost more; Vela's published p50 of 79 to 128 ms comes from a schema of about 560 tokens.

On this CPU, Bosun runs 2.5 times faster in fp32 than in bf16. Load it with `dtype=torch.float32` on CPU.

## Identical-output checks

Each model was loaded once. The four text inputs were each run as a reference, and then compared
against five variations:

1. **Repeats:** each input run 3 more times.
2. **Thread count:** `torch.set_num_threads(1)` versus 4.
3. **Batch:** each item inside a mixed-length batch of 4 versus run on its own.
4. **Concurrency:** 4 Python threads sharing one model, 16 calls.
5. **Order (Bosun only):** 8 different `row_id` values.

| Model | Repeats | Threads 1 vs 4 | Batch vs single | 4 threads, shared model | Option order |
|---|---|---|---|---|---|
| GLiNER2.5 small | exact | exact | within 1e-4, same labels | exact | not tested |
| GLiNER2.5 base | exact | exact | within 1e-4, same labels | exact | not tested |
| GLiNER2.5-Decide | exact | within 1e-4, same labels | within 1e-4, same labels | exact | not tested |
| GLiGuard | exact | exact | within 1e-4, same labels | exact | not tested |
| OpenDecision-Small | exact | within 1e-4, same labels | no batch API | exact | not tested |
| OpenMed-PII Small | exact | exact | within 1e-4, same spans | exact | not applicable |
| Vela-2.0-0.3B | exact | exact | no batch API | exact | not tested |
| Bosun 0.6B (fp32) | exact | within 1e-4, same labels | no batch API | exact | **label changed** |
| Bosun 0.6B (bf16) | exact | **beyond 1e-4**, same labels | no batch API | exact | **label changed** |

### Findings

1. **Bosun's answer depends on `row_id`.**
   - Bosun shuffles the order in which it presents the candidates, using `sha256(seed:row_id)`.
   - On the ambiguous text "Can I add three more seats to our team plan?", 8 `row_id`s gave sales 5 times, billing twice and technical once in bf16. In fp32 they gave sales 7 times and technical once.
   - The top probability moved by up to 0.46 across `row_id`s.
   - For a fixed `row_id`, the output is fully repeatable. But that hides an order bias; it doesn't remove it.
2. **Bit-identical output across thread counts and batches is not achievable for every model.**
   - The plan's determinism gate asks for 100% identical outputs across thread counts and batch compositions. Decide, OpenDecision and Bosun fail that bit-for-bit. So do all batched paths.
   - Every one of them still gave the same labels.
3. **All eight are safe to share across threads.** Concurrent calls on one shared instance matched the single-threaded reference exactly. The guard's `asyncio.Semaphore(4)` plus `to_thread` pattern holds for all of them.
4. **Bosun doesn't load offline by repo id.**
   - With `HF_HUB_OFFLINE=1`, `from_pretrained("Hanno-Labs/bosun-v3.1-0.6b")` fails even when every file is cached. The tokenizer lookup in a subfolder misses the cache.
   - Loading from the local snapshot path works. In containers, run `snapshot_download` online at build time, then load from the returned path; the probe does this.
5. **OpenDecision's `policy` saturates.**
   - On the clear billing example it gave 1.0 to one label and 0.0 to the others. GLiNER2.5 small gave 0.998, and Vela gave 0.989 with a full distribution.
   - This matches the card's warning that OpenDecision is overconfident without temperature scaling.
6. **Zero-shot labels differ even on 4 easy texts.**
   - For the seat-purchase request, Decide, base, GLiGuard, Vela and Bosun chose sales; GLiNER2.5 small and OpenDecision chose account.
   - Decide's sample confidence on the clear billing text was only 0.68, against 0.998 for small.
   - With only 4 texts, this says nothing about accuracy. It only shows that Phase 2 needs the gold set.
7. **OpenMed splits phone numbers.** "+49 30 1234567" came back as two `phone_number` spans, "+" and "30 1234567", and the country code was lost. Merge adjacent spans of the same type before redacting, and test the formats in Phase 1.

## Confidence-gate definitions (fixed for Phase 2)

A decision is accepted when the gate passes; otherwise the request falls back to the LLM. Fit each
threshold τ (and the temperature T, where listed) on the Phase 1 calibration split, separately per track
(English only; the app has no other language).

| Model | Gate |
|---|---|
| GLiNER2.5 small / base / Decide, GLiGuard | top-label `confidence ≥ τ`. There's no margin, because only the top label's score is exposed. Phase 2 tests whether the multi-label mode returns per-label scores that a margin could use. |
| OpenDecision-Small | `max softmax(log(policy)/T) ≥ τ` **and** margin (top 1 minus top 2) `≥ δ`. Temperature scaling is mandatory. Compare against a gate on `value` instead. |
| Vela-2.0-0.3B | Use the shipped calibrated `confidence ≥ τ`; an abstain or null answer is a fallback. Start from the thresholds in `calibration.json`, then refit. |
| Bosun 0.6B | Top `probabilities ≥ τ` **and** the same label for K fixed `row_id`s (K = 3: `"0"`, `"1"`, `"2"`); the null slot is a fallback. K calls cost K times the latency, about 1 s on this CPU in fp32. So Bosun is a candidate for the evals track (B), not for the 200 ms routing gate, unless the Mac or GGUF numbers change that. |
| OpenMed-PII Small | Not a fallback gate. PHI is recall-first: redact every span with `score ≥ τ_low`, and send the text to the LLM-based check when any span falls between `τ_low` and `τ_high`. |

## Changes this makes to the plan

- **Fix sizes and IDs:** Decide is 486M; GLiGuard is 208M; OpenMed is Small-44M (141M in total) or Large-434M, and there is no 335M; Bosun needs the Qwen3-0.6B base.
- **Determinism gate:**
  - Bit-exact output on repeats and under concurrency, with a fixed thread count.
  - The same labels, and probabilities within 1e-3, across thread counts and batch compositions.
  - Pin `torch.set_num_threads` in production.
  - For Bosun, add the order-agreement check above.
- **Still to do on the Mac:**
  - The same probe on Apple Silicon (CPU, plus MPS where the library supports it).
  - Bosun through llama.cpp with the GGUF repo `Hanno-Labs/bosun-v3.1-0.6b-GGUF`.
  - Decision 3.0 through vllm-metal, as a possible GPU path for Track A.

## Reproduce

Run [`2026-12-decision-models-phase0-probe.py`](2026-12-decision-models-phase0-probe.py) once per
model; the command is in its docstring. It needs no project install, and the Mac run uses the same code.
The first run downloads about 8 GB of weights. Phase 1 can move it into `agent-app/evals/` with the harness.
