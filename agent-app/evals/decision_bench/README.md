# Decision bench

This folder holds the harness for the decision-model bake-off in
[`PLAN-decision-models.md`](../../PLAN-decision-models.md). Phase 1 added two parts:

- datasets and metrics for Track A (routing) and Track C (PHI)
- rule baselines that every decision model has to beat

Track B (eval checks) comes next. All datasets are in English.

```bash
uv run python evals/run.py decision_baseline           # score the baselines on the gold sets
uv run python -m evals.decision_bench.generate         # regenerate the *.synthetic.yaml files
uv run pytest tests/evals/decision_bench               # schemas, metrics, generators, baselines
```

The scoring command needs no LLM, model download, app server or database.

## Layout

```
evals/decision_bench/
├── label_sets/     # versioned label sets: routing_scope, routing_tool, routing_tier, phi_hipaa (v1)
├── datasets/       # *.gold.yaml: hand-written draft gold sets; *.synthetic.yaml: generated
├── generate/       # routing.py and phi.py templates (seeded); paraphrase.py (optional LLM pass)
├── schemas.py      # pydantic models, PHI markup parser, dataset loader and validator
├── metrics.py      # classification, cascade, calibration, spans, leakage, determinism, latency
├── baselines.py    # KeywordRouter (Track A) and RegexPhiDetector (Track C)
└── run.py          # the `decision_bench` runner behind evals/run.py
```

## Datasets

| File | Items | What it's for |
|---|---|---|
| `routing_scope.gold.yaml` | 60 | Scope (input_guard layer 3): in scope / clinical advice / out of scope / unclear |
| `routing_tool.gold.yaml` | 48 | First tool: web_search / fetch_url / fact_check / none |
| `routing_tier.gold.yaml` | 45 | Model tier: fast / strong / strong+thinking |
| `phi.gold.yaml` | 50 | PHI spans over the 18 Safe Harbor categories, plus protected clinical text |
| `*.synthetic.yaml` | 60 / 60 / 45 / 130 | Template data for coverage and, later, training. Not for reporting. |

**Gold sets are drafts.**

- One person wrote and labelled every gold item. All are marked `review_status: draft`, and the runner reports how many are still unreviewed.
- To promote an item, a second reviewer agrees with the label and sets `review_status: reviewed`. For PHI, the plan wants a clinician to do this.
- Gold sets are for validation, calibration and reporting only. Never train on them.
- Hard cases carry tags (`hard_negative`, `impersonal_advice`, `common_word_name`, `partial_date`, …) so results can be broken down by them.

**Synthetic files are generated.**

- Don't edit them by hand. Change the templates and regenerate.
- A test fails when a committed file no longer matches a fresh generation.
- Structured identifiers come only from ranges reserved for fiction or documentation:
  - phones: 555-01xx
  - email and URLs: `example.*`
  - IPs: RFC 5737
  - SSNs: area numbers 9xx, which are never issued

  A test checks each of these.

**Optional: add more natural wording with an LLM.**

- `generate/paraphrase.py` asks the configured LLM (via `build_llm`, so it can be a local model) for rewrites of the routing items.
- Its output is draft and needs review.
- PHI items are never sent to it.

## PHI markup and annotation rules

PHI items are stored as one marked-up string, and the loader computes the character offsets:

```yaml
marked: "Pt [[name:Sofia Lindqvist]], [[age_over_89:92]] yo, on {{drug:apixaban}} {{dose:5 mg twice daily}}."
```

`[[label:value]]` marks PHI. `{{kind:value}}` marks clinically important text that must not be
redacted (`drug`, `dose`, `lab_value`, `condition`, `year`); it is used to measure over-redaction.

Annotation rules:

1. **Values only.** A span covers the value, not its cue word: `MRN [[mrn:4471920]]`, `fax [[fax:(212) 555-0177]]`, `DOB [[date:1941-07-30]]`.
2. **Names.** Titles stay outside the span: `Dr. [[name:Okafor]]`. Names of patients, relatives, employers and staff are all PHI.
3. **Dates.** A date span covers the whole expression, year included. Partial and relative dates (`April 3`, `the 4th of May`) are PHI. A year on its own is `{{year:...}}`.
4. **Ages.** Only ages of 90 and over are PHI, and the span is the number. Ages 89 and under are not marked.
5. **Geography.** Street address, city and ZIP are separate `geo` spans. States, countries and clinic names are not PHI.
6. **Overlaps.** No two spans overlap. Words that are also names (`hope`, `will`, `May`) are marked only when they name a person.

## Metrics

| Track | Reported |
|---|---|
| A | accuracy with a 95% Wilson interval; macro-F1 over every label; per-label precision/recall; confusion matrix; coverage, accuracy on the items answered and fallback rate at a threshold; risk–coverage curve; expected calibration error |
| C | strict span P/R/F1 (same offsets and label) and relaxed (overlap, same label), per label; leaked documents (any PHI character left unredacted, whatever label the prediction had), with a 95% Wilson interval; over-redaction of protected text |
| All | determinism across runs (exact rate, label agreement, largest probability change); latency p50/p90/p95/p99 |

An abstention counts as wrong for accuracy and recall, and never as a false positive.

## Baseline results (2026-12-13, draft gold sets)

`KeywordRouter` uses first-match keyword rules and abstains when nothing matches.
`RegexPhiDetector` covers structured identifiers only; it can't find names or places.

| Dataset | Accuracy % (95% CI) | Macro-F1 % | Coverage % | Accuracy when answered % |
|---|---|---|---|---|
| routing_scope | 60.0 (47.4–71.4) | 68.2 | 70.0 | 85.7 |
| routing_tool | 39.6 (27.0–53.7) | 47.2 | 41.7 | 95.0 |
| routing_tier | 55.6 (41.2–69.1) | 69.2 | 60.0 | 92.6 |

| Dataset | Strict P/R/F1 % | Relaxed P/R/F1 % | Leaked documents % (95% CI) | Over-redaction % |
|---|---|---|---|---|
| phi | 95.7 / 53.0 / 68.2 | 100.0 / 55.4 / 71.3 | 57.9 (42.2–72.1) | 0.0 |

What these numbers mean:

- **Routing.** The rules are precise when they fire but often don't fire. The cascade has to beat that coverage without losing accuracy on the items it answers.
- **PHI.** Regex alone leaks PHI in more than half the documents that contain any, almost all through names and places. That is the token classifier's job.
- **Uncertainty.** With 45 to 60 items per set, each confidence interval spans about 25 points. Grow the gold sets before drawing conclusions in Phase 2.
