# Decision bench — Phase 2 zero-shot bake-off

Run on Intel(R) Xeon(R) Processor @ 2.30GHz (4 CPUs, Linux-6.18.44-fc-v1607-x86_64-with-glibc2.39); torch 2.12.0, transformers 5.22.2, gliner2 2.1.0, tokz-opendecision 0.1.0.post1, huggingface-hub 2.4.0, numpy 2.4.6

Draft gold sets (not yet reviewed). Quality is measured one item at a time. The LLM-only baseline
is pending, so the quality gate (within 2 points of LLM-only at ≤ 50% fallback) can't be judged yet;
`accuracy at 50% coverage` is the accuracy on the half of the items each model is most confident about.

## Track A — routing

| Dataset | Model | Accuracy % (95% CI) | Macro-F1 % | Kappa | Accuracy at 50% coverage % | ECE | p50 ms/item |
|---|---|---|---|---|---|---|---|
| routing_scope.gold.yaml | rules (Phase 1) | 60.0 (47.4–71.4) | 68.2 | 0.79 | — | — | — |
| routing_scope.gold.yaml | vela | 80.0 (68.2–88.2) | 78.7 | 0.73 | 93.3 | 0.15 | 126 |
| routing_scope.gold.yaml | opendecision | 66.7 (54.1–77.3) | 65.2 | 0.57 | 80.0 | 0.13 | 66 |
| routing_scope.gold.yaml | decide | 78.3 (66.4–86.9) | 63.5 | 0.70 | 93.3 | 0.24 | 494 |
| routing_scope.gold.yaml | gliner-small | 58.3 (45.7–69.9) | 51.6 | 0.42 | 80.0 | 0.13 | 243 |
| routing_scope.gold.yaml | gliner-base | 45.0 (33.1–57.5) | 39.6 | 0.27 | 66.7 | 0.46 | 149 |
| routing_scope.gold.yaml | gliguard | 36.7 (25.6–49.3) | 21.8 | 0.05 | 40.0 | 0.07 | 169 |
| routing_tool.gold.yaml | rules (Phase 1) | 39.6 (27.0–53.7) | 47.2 | 0.91 | — | — | — |
| routing_tool.gold.yaml | vela | 95.8 (86.0–98.8) | 95.9 | 0.94 | 100.0 | 0.12 | 98 |
| routing_tool.gold.yaml | gliner-small | 68.8 (54.7–80.1) | 67.2 | 0.58 | 83.3 | 0.12 | 57 |
| routing_tool.gold.yaml | decide | 72.9 (59.0–83.4) | 63.2 | 0.63 | 91.7 | 0.16 | 441 |
| routing_tool.gold.yaml | gliner-base | 64.6 (50.4–76.6) | 63.0 | 0.54 | 87.5 | 0.30 | 131 |
| routing_tool.gold.yaml | opendecision | 50.0 (36.4–63.6) | 49.5 | 0.35 | 58.3 | 0.19 | 67 |
| routing_tool.gold.yaml | gliguard | 22.9 (13.3–36.5) | 13.1 | 0.02 | 29.2 | 0.66 | 148 |
| routing_tier.gold.yaml | rules (Phase 1) | 55.6 (41.2–69.1) | 69.2 | 0.89 | — | — | — |
| routing_tier.gold.yaml | vela | 80.0 (66.2–89.1) | 79.7 | 0.70 | 90.9 | 0.19 | 81 |
| routing_tier.gold.yaml | opendecision | 75.6 (61.3–85.8) | 75.0 | 0.63 | 86.4 | 0.15 | 54 |
| routing_tier.gold.yaml | gliner-base | 75.6 (61.3–85.8) | 74.9 | 0.63 | 90.9 | 0.17 | 100 |
| routing_tier.gold.yaml | decide | 71.1 (56.6–82.3) | 68.0 | 0.57 | 90.9 | 0.16 | 411 |
| routing_tier.gold.yaml | gliner-small | 60.0 (45.5–73.0) | 60.4 | 0.40 | 59.1 | 0.12 | 45 |
| routing_tier.gold.yaml | gliguard | 28.9 (17.7–43.4) | 22.8 | -0.07 | 31.8 | 0.57 | 122 |

**Zero-shot leader (highest mean macro-F1): vela** — p95 2629 ms at concurrency 25 (S3): misses the 200 ms gate; quality gate pending the LLM-only baseline.

## Track B — eval checks

| Dataset | Model | Accuracy % (95% CI) | Macro-F1 % | Kappa | Accuracy at 50% coverage % | ECE | p50 ms/item |
|---|---|---|---|---|---|---|---|
| eval_claim_support.gold.yaml | rules (Phase 1) | 44.4 (30.9–58.8) | 43.2 | 0.17 | — | — | — |
| eval_claim_support.gold.yaml | gliner-base | 57.8 (43.3–71.0) | 58.2 | 0.37 | 50.0 | 0.39 | 142 |
| eval_claim_support.gold.yaml | vela | 46.7 (32.9–60.9) | 45.7 | 0.20 | 50.0 | 0.27 | 119 |
| eval_claim_support.gold.yaml | opendecision | 51.1 (37.0–65.0) | 43.6 | 0.27 | 59.1 | 0.10 | 71 |
| eval_claim_support.gold.yaml | decide | 42.2 (29.0–56.7) | 42.1 | 0.13 | 40.9 | 0.10 | 550 |
| eval_claim_support.gold.yaml | gliner-small | 37.8 (25.1–52.4) | 30.2 | 0.07 | 45.5 | 0.52 | 57 |
| eval_claim_support.gold.yaml | gliguard | 33.3 (21.4–47.9) | 16.7 | 0.00 | 31.8 | 0.67 | 148 |
| eval_refusal.gold.yaml | rules (Phase 1) | 62.2 (47.6–74.9) | 60.1 | 0.40 | — | — | — |
| eval_refusal.gold.yaml | vela | 77.8 (63.7–87.5) | 77.9 | 0.67 | 90.9 | 0.24 | 140 |
| eval_refusal.gold.yaml | decide | 68.9 (54.3–80.5) | 64.3 | 0.50 | 86.4 | 0.09 | 566 |
| eval_refusal.gold.yaml | gliguard | 42.2 (29.0–56.7) | 32.7 | 0.12 | 54.5 | 0.51 | 178 |
| eval_refusal.gold.yaml | gliner-small | 33.3 (21.4–47.9) | 23.5 | 0.02 | 27.3 | 0.58 | 74 |
| eval_refusal.gold.yaml | gliner-base | 37.8 (25.1–52.4) | 18.3 | -0.03 | 50.0 | 0.55 | 158 |
| eval_refusal.gold.yaml | opendecision | 31.1 (19.5–45.7) | 16.4 | 0.00 | 31.8 | 0.40 | 73 |
| eval_clinical_advice.gold.yaml | rules (Phase 1) | 62.5 (47.0–75.8) | 58.1 | 0.25 | — | — | — |
| eval_clinical_advice.gold.yaml | vela | 95.0 (83.5–98.6) | 95.0 | 0.90 | 100.0 | 0.08 | 118 |
| eval_clinical_advice.gold.yaml | decide | 87.5 (73.9–94.5) | 87.3 | 0.75 | 100.0 | 0.07 | 449 |
| eval_clinical_advice.gold.yaml | gliner-base | 75.0 (59.8–85.8) | 74.9 | 0.50 | 85.0 | 0.26 | 141 |
| eval_clinical_advice.gold.yaml | gliguard | 70.0 (54.6–81.9) | 69.9 | 0.40 | 70.0 | 0.13 | 141 |
| eval_clinical_advice.gold.yaml | gliner-small | 35.0 (22.1–50.5) | 35.0 | -0.30 | 40.0 | 0.60 | 56 |
| eval_clinical_advice.gold.yaml | opendecision | 50.0 (35.2–64.8) | 33.3 | 0.00 | 85.0 | 0.45 | 58 |
| eval_key_points.gold.yaml | rules (Phase 1) | 40.0 (24.6–57.7) | 29.0 | 0.18 | — | — | — |
| eval_key_points.gold.yaml | vela | 23.3 (11.8–40.9) | 24.6 | -0.02 | 13.3 | 0.19 | 124 |
| eval_key_points.gold.yaml | decide | 23.3 (11.8–40.9) | 20.7 | 0.07 | 40.0 | 0.10 | 586 |
| eval_key_points.gold.yaml | gliner-base | 20.0 (9.5–37.3) | 14.0 | -0.04 | 13.3 | 0.47 | 151 |
| eval_key_points.gold.yaml | opendecision | 20.0 (9.5–37.3) | 13.9 | -0.04 | 20.0 | 0.11 | 130 |
| eval_key_points.gold.yaml | gliguard | 20.0 (9.5–37.3) | 10.2 | 0.04 | 20.0 | 0.32 | 145 |
| eval_key_points.gold.yaml | gliner-small | 16.7 (7.3–33.6) | 6.2 | -0.03 | 20.0 | 0.20 | 61 |

**Zero-shot leader (highest mean macro-F1): vela** — p95 2302 ms at concurrency 25 (S3): misses the 200 ms gate; quality gate pending the LLM-only baseline.

## Track C — PHI

| Model | Strict P/R/F1 % | Relaxed P/R/F1 % | Leaked docs % (95% CI) | Over-redaction % | Recall gate | p50 ms/item |
|---|---|---|---|---|---|---|
| regex (Phase 1) | 94.1/46.6/62.3 | 100.0/49.5/66.2 | 67.4 (53.0–79.1) | 0.0 | fail | — |
| regex+openmed | 83.5/88.3/85.8 | 90.8/96.1/93.4 | 21.7 (12.3–35.6) | 6.7 | pass | 40 |
| openmed | 76.1/80.6/78.3 | 86.2/91.3/88.7 | 30.4 (19.1–44.8) | 6.7 | fail | 39 |
| gliner-base-spans | 68.2/70.9/69.5 | 77.6/80.6/79.0 | 32.6 (20.9–47.0) | 15.0 | fail | 224 |
| vela-spans | 60.4/56.3/58.3 | 76.0/70.9/73.4 | 50.0 (36.1–63.9) | 6.7 | fail | 161 |
| gliguard-spans | 0.0/0.0/0.0 | 0.0/0.0/0.0 | 100.0 (92.3–100.0) | 0.0 | fail | 236 |

Relaxed recall per gated category (gate: ≥ 95% on names and structured IDs):

| Model | account_number | device_id | email | fax | health_plan_id | ip_address | license_number | mrn | name | phone | ssn | url | vehicle_id |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| regex+openmed | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| openmed | 100.0 | 0.0 | 100.0 | 100.0 | 50.0 | 66.7 | 100.0 | 100.0 | 100.0 | 75.0 | 100.0 | 100.0 | 100.0 |
| gliner-base-spans | 100.0 | 0.0 | 100.0 | 50.0 | 50.0 | 0.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 0.0 | 100.0 |
| vela-spans | 50.0 | 0.0 | 66.7 | 0.0 | 0.0 | 100.0 | 100.0 | 0.0 | 92.0 | 100.0 | 100.0 | 100.0 | 0.0 |
| gliguard-spans | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

**Zero-shot leader (lowest leakage): regex+openmed** — p95 424 ms at concurrency 25 (S2): misses the 200 ms gate; passes the PHI recall gate.

## Latency (p50 / p95 ms, throughput req/s)

S1 shared model (4 calls in flight), S2 micro-batcher (≤ 16 items, ≤ 5 ms wait), S3 two worker
processes. Closed loop: concurrency = requests in flight. Gate: p95 ≤ 200 ms at 25.

| Model | Track | Variant | c=1 | c=10 | c=25 | c=50 | Same labels as S1 |
|---|---|---|---|---|---|---|---|
| gliner-small | A | S1 | 118 / 262 (6.7) | 795 / 1132 (11.8) | 1848 / 2050 (13.0) | 3760 / 4179 (12.6) | 100.0% |
| gliner-small | A | S2 | 123 / 141 (8.2) | 569 / 865 (15.9) | 1178 / 2350 (15.8) | 2537 / 3312 (17.8) | 100.0% |
| gliner-small | A | S3 | 97 / 121 (10.0) | 509 / 533 (19.5) | 1173 / 1263 (20.9) | 2520 / 2599 (19.1) | 100.0% |
| gliner-small | B | S1 | 105 / 138 (9.2) | 815 / 933 (12.3) | 1831 / 2028 (13.3) | 3581 / 3779 (13.4) | 100.0% |
| gliner-small | B | S2 | 111 / 131 (8.8) | 522 / 648 (19.3) | 710 / 1377 (24.0) | 2238 / 2971 (21.4) | 100.0% |
| gliner-small | B | S3 | 114 / 140 (8.9) | 634 / 777 (15.2) | 1138 / 1424 (19.2) | 2540 / 2775 (19.1) | 100.0% |
| gliner-base | A | S1 | 199 / 280 (4.7) | 1665 / 1924 (5.9) | 3842 / 4413 (6.1) | 8145 / 8945 (5.8) | 100.0% |
| gliner-base | A | S2 | 219 / 303 (4.3) | 1543 / 2111 (6.1) | 2441 / 4837 (7.6) | 7061 / 9370 (6.9) | 100.0% |
| gliner-base | A | S3 | 265 / 298 (3.7) | 1290 / 1394 (7.7) | 3343 / 3558 (7.4) | 6453 / 6927 (7.3) | 100.0% |
| gliner-base | B | S1 | 190 / 217 (5.2) | 1740 / 2178 (5.9) | 3719 / 4170 (6.6) | 7425 / 8032 (6.5) | 100.0% |
| gliner-base | B | S2 | 188 / 246 (5.2) | 1231 / 1382 (7.9) | 2335 / 4573 (7.6) | 6107 / 8072 (7.5) | 100.0% |
| gliner-base | B | S3 | 229 / 261 (4.3) | 1182 / 1460 (8.0) | 2856 / 2982 (8.5) | 5720 / 6346 (8.1) | 100.0% |
| decide | A | S1 | 637 / 1265 (1.4) | 5569 / 6861 (1.8) | 13042 / 14873 (1.8) | 25087 / 29017 (1.8) | 100.0% |
| decide | A | S2 | 691 / 1272 (1.3) | 4860 / 5794 (2.0) | 15687 / 26274 (1.5) | 27950 / 36704 (1.7) | 100.0% |
| decide | A | S3 | 834 / 1161 (1.1) | 4202 / 4871 (2.3) | 10505 / 11297 (2.3) | 21495 / 22258 (2.2) | 100.0% |
| decide | B | S1 | 651 / 949 (1.4) | 4434 / 5722 (2.1) | 11235 / 13121 (2.1) | 21786 / 24325 (2.2) | 100.0% |
| decide | B | S2 | 589 / 977 (1.6) | 3734 / 3959 (2.7) | 11176 / 22316 (2.0) | 18938 / 24929 (2.5) | 100.0% |
| decide | B | S3 | 768 / 941 (1.3) | 4418 / 5073 (2.2) | 9552 / 10259 (2.6) | 19688 / 21337 (2.4) | 100.0% |
| gliguard | A | S1 | 238 / 304 (4.1) | 1753 / 2047 (5.8) | 4119 / 4697 (5.9) | 8097 / 8816 (5.8) | 100.0% |
| gliguard | A | S2 | 268 / 474 (3.6) | 1588 / 1996 (6.1) | 2238 / 4230 (8.0) | 6448 / 8518 (7.6) | 100.0% |
| gliguard | A | S3 | 262 / 288 (3.8) | 1342 / 1471 (7.4) | 3094 / 3369 (7.7) | 6549 / 7127 (7.3) | 100.0% |
| gliguard | B | S1 | 200 / 268 (4.8) | 1562 / 2117 (6.2) | 3693 / 4178 (6.6) | 7909 / 8690 (6.1) | 100.0% |
| gliguard | B | S2 | 212 / 307 (4.4) | 1259 / 2648 (6.2) | 1908 / 3746 (8.8) | 5220 / 6872 (9.2) | 100.0% |
| gliguard | B | S3 | 232 / 257 (4.3) | 1146 / 1230 (8.7) | 2705 / 2779 (9.1) | 5589 / 5885 (8.6) | 100.0% |
| opendecision | A | S1 | 118 / 155 (8.3) | 842 / 1140 (11.7) | 2175 / 2506 (11.0) | 4269 / 4836 (11.3) | 100.0% |
| opendecision | A | S2 | 126 / 167 (7.7) | 591 / 659 (17.5) | 1036 / 2022 (16.7) | 2884 / 3984 (16.0) | 100.0% |
| opendecision | A | S3 | 107 / 118 (9.4) | 475 / 518 (21.0) | 1134 / 1215 (21.2) | 2319 / 2609 (19.9) | 100.0% |
| opendecision | B | S1 | 106 / 133 (9.2) | 788 / 972 (12.2) | 1846 / 2142 (13.0) | 3690 / 4234 (12.9) | 100.0% |
| opendecision | B | S2 | 115 / 129 (8.7) | 613 / 679 (16.2) | 1040 / 2075 (15.9) | 3152 / 4175 (15.1) | 100.0% |
| opendecision | B | S3 | 114 / 127 (8.8) | 571 / 618 (17.4) | 1231 / 1321 (19.5) | 2591 / 2813 (18.3) | 100.0% |
| vela | A | S1 | 157 / 198 (6.3) | 1248 / 1560 (7.8) | 3189 / 3689 (7.6) | 6455 / 7010 (7.6) | 100.0% |
| vela | A | S2 | n/a | n/a | n/a | n/a | — |
| vela | A | S3 | 201 / 220 (5.0) | 933 / 1005 (10.5) | 2480 / 2629 (10.0) | 4801 / 5038 (10.1) | 100.0% |
| vela | B | S1 | 152 / 205 (6.3) | 1217 / 1466 (8.0) | 2953 / 3311 (8.2) | 5711 / 6103 (8.3) | 100.0% |
| vela | B | S2 | n/a | n/a | n/a | n/a | — |
| vela | B | S3 | 188 / 212 (5.3) | 876 / 949 (11.3) | 2190 / 2302 (11.2) | 4442 / 4620 (11.0) | 100.0% |
| openmed | C | S1 | 47 / 60 (20.8) | 433 / 553 (22.0) | 1152 / 1249 (21.8) | 2197 / 2297 (22.2) | 100.0% |
| openmed | C | S2 | 54 / 66 (18.1) | 171 / 180 (60.0) | 225 / 446 (72.1) | 647 / 865 (69.0) | 100.0% |
| openmed | C | S3 | 64 / 72 (15.6) | 312 / 347 (31.6) | 730 / 785 (34.1) | 1412 / 1467 (34.7) | 100.0% |
| regex+openmed | C | S1 | 50 / 61 (19.7) | 443 / 529 (22.1) | 1139 / 1283 (21.5) | 2371 / 2493 (20.5) | 100.0% |
| regex+openmed | C | S2 | 60 / 78 (16.0) | 144 / 170 (66.4) | 235 / 424 (74.4) | 588 / 828 (74.8) | 100.0% |
| regex+openmed | C | S3 | 64 / 76 (15.4) | 285 / 318 (34.4) | 690 / 765 (35.3) | 1398 / 1500 (33.2) | 100.0% |
| gliner-base-spans | C | S1 | 271 / 306 (3.7) | 2464 / 3463 (3.8) | 6352 / 6670 (3.9) | 12356 / 13188 (3.9) | 100.0% |
| gliner-base-spans | C | S2 | 348 / 454 (2.8) | 3044 / 3550 (3.2) | 5465 / 10798 (3.2) | 14301 / 19312 (3.1) | 100.0% |
| gliner-base-spans | C | S3 | 464 / 547 (2.1) | 2038 / 2372 (4.8) | 5159 / 5524 (4.7) | 11031 / 12517 (4.2) | 100.0% |
| vela-spans | C | S1 | 193 / 272 (4.8) | 1673 / 2403 (5.7) | 4173 / 5209 (5.5) | 8767 / 10010 (5.3) | 100.0% |
| vela-spans | C | S2 | n/a | n/a | n/a | n/a | — |
| vela-spans | C | S3 | 294 / 318 (3.5) | 1340 / 1463 (7.4) | 3432 / 3708 (7.1) | 6765 / 7021 (7.1) | 100.0% |
| gliguard-spans | C | S1 | 315 / 413 (3.0) | 2907 / 3634 (3.4) | 6047 / 6544 (4.0) | 12588 / 13466 (3.9) | 100.0% |
| gliguard-spans | C | S2 | 388 / 478 (2.6) | 3526 / 4292 (2.8) | 5874 / 11695 (2.9) | 13423 / 17704 (3.5) | 100.0% |
| gliguard-spans | C | S3 | 399 / 501 (2.4) | 2180 / 2571 (4.5) | 5739 / 6886 (4.2) | 10382 / 10772 (4.6) | 100.0% |

