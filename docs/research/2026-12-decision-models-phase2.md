# Decision models: Phase 2 zero-shot bake-off (2026-12-14)

Phase 2 of [`agent-app/PLAN-decision-models.md`](../../agent-app/PLAN-decision-models.md) asks for a zero-shot
report with per-track winners, or "no model clears the gate", and latency at 1, 10, 25 and 50 requests in
flight. The full generated report is in [2026-12-decision-models-phase2-report.md](2026-12-decision-models-phase2-report.md);
this note gives the verdict.

**What was run:** 6 classifiers on Tracks A and B (GLiNER2.5 small and base, GLiNER2.5-Decide, GLiGuard,
OpenDecision-Small, Vela-2.0 0.3B) and 5 span detectors on Track C (OpenMed-PII 44M, regex followed by
OpenMed, and the span heads of GLiNER2.5 base, Vela and GLiGuard), all zero-shot, against the Phase 1 draft
gold sets. Bosun was left out. The models get the label set's own question and label descriptions; nothing
was tuned on the gold sets.

**Where:** a Linux x86 container (Intel Xeon 2.3 GHz, 4 vCPUs), torch 2.12.0, transformers 5.22.2,
gliner2 2.1.0, opendecision 0.1.0.post1. The plan's latency gate is set for the demo machine (the Mac), so
re-run the latency part there before calling it.

**Not run yet:** the LLM-only baseline (`decision_llm_baseline`, to be run on the Mac). Without it the
quality gate (within 2 points of LLM-only at ≤ 50% fallback) can't be judged; the report shows accuracy on
the 50% of items each model is most confident about as a stand-in.

## Verdict

| Track | Zero-shot leader | Quality (vs Phase 1 rules) | Latency gate here (p95 ≤ 200 ms at 25 in flight) |
|---|---|---|---|
| A — routing | Vela 0.3B | 80.0 / 95.8 / 80.0% accuracy on scope / tool / tier (rules: 60.0 / 39.6 / 55.6); 91–100% on its most confident half | fails: p95 2.6 s at 25, about 10 req/s |
| B — refusal fit, clinical advice | Vela 0.3B | 77.8% and 95.0% (rules: 62.2% and 62.5%) | fails: p95 2.3 s at 25 |
| B — claim support | none | best is GLiNER2.5 base at 57.8%, kappa 0.37 (rules 44.4%) | — |
| B — key points (0–4) | none | every model is at 17–23%, below the rules' 40% | — |
| C — PHI | regex, then OpenMed | relaxed recall 96.1%, 100% on every gated category; 21.7% of documents still leak a character (rules alone: 67.4%) | fails: p95 424 ms at 25 with the micro-batcher, about 74 req/s |

So, on this machine, **no model clears the latency gate**. On quality, Vela is the zero-shot candidate for
routing, refusal fit and clinical advice, and regex followed by OpenMed is the candidate for PHI. Claim
support and key-point coverage need fine-tuning (Phase 3) or should stay with the LLM.

## What the numbers mean

- **Latency is a throughput limit, not a model-speed limit.** By Little's law, 25 requests in flight at a
  p95 of 200 ms needs roughly 125 requests per second. On 4 vCPUs the best throughput is about 21 req/s for
  the small classifiers (OpenDecision and GLiNER2.5 small with two worker processes), about 10 req/s for
  Vela and about 74 req/s for OpenMed with micro-batching. At one request in flight, Vela takes about 160 ms
  at p50 and 200 ms at p95, OpenDecision about 110 ms, and OpenMed about 50 ms. Meeting the gate at 25 needs
  more cores or replicas, a smaller fine-tuned model, or sending only part of the traffic through the model.
- **Serving variant.** Two worker processes (S3) give the best p95 for the single-item classifiers; the
  micro-batcher (S2) helps OpenMed about 3× but helps GLiNER2 and OpenDecision less, because their
  batches mix inputs of very different length. Vela has no batch path. Every variant returned exactly the
  same labels as the shared model.
- **Thread overhead in the app's pattern.** GLiNER2.5 small takes about 67 ms per item called directly
  and about 110 ms through `asyncio.to_thread`, which the app uses; a dedicated worker thread or
  `OMP_WAIT_POLICY=PASSIVE` doesn't remove it. The per-item numbers in the report are direct calls; the
  latency matrix includes this overhead.
- **Decide is accurate but slow.** It is close to Vela on routing and clinical advice but takes 410–590 ms per
  item, so it's out on latency.
- **GLiGuard is a guardrail model, not a general classifier.** It is near or below chance on every Track A
  and B set, and its span head returns nothing even at a 0.01 threshold. The same happens under gliner2
  1.3.1, the version the app pins, so it isn't a loading problem.
- **PHI leaks come from partial spans and `other_id`.** Regex followed by OpenMed finds every name and gated
  identifier (relaxed match), but misses all 3 `other_id` spans and one date, and some relaxed matches don't
  cover every character. 10 of the 46 documents with PHI leak at least one character. Over-redaction is 6.7%.
- **The PHI recall gate rests on very few items.** Most gated identifier types have 1 to 4 spans in the gold
  set, so 100% recall on them is not evidence of 95% recall. Grow the PHI gold set before relying on the gate.
- **Uncertainty.** With 30 to 60 items per set, the 95% intervals are 20 to 30 points wide. Vela's lead on
  routing_tool (95.8% against 72.9% for the next model) is clear; most other gaps between the top two
  models are not.

## Next

1. On the Mac: run `decision_llm_baseline` with the deployment model to settle the quality gate, and re-run
   the latency matrix with `evals/decision_bench/bakeoff.sh --models vela opendecision openmed regex+openmed`.
2. Phase 3: fine-tune Vela and OpenDecision for routing, refusal fit and clinical advice; fine-tune for claim
   support and key points, or keep the LLM for them; fine-tune OpenMed on `other_id` and dates.
3. Grow and review the gold sets, especially the PHI identifier categories.
4. Not run here: the Presidio and NVIDIA GLiNER-PII controls, Bosun, and the fine-tuned DeBERTa control
   (Phase 3).
