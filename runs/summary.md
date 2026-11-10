| Arm | Cap | n | Accuracy | Wilson 95% CI | Hit cap | Ends in loop | Forced </think> | Acc. if finished | Mean tokens | Median tokens | s/problem (batched) | Mean latency s | Agg. tok/s | Batch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 8,192 | 100 | 6.0% (6) | 2.8% to 12.5% | 95% | 65% | 0% | 100.0% | 8,010 | 8,192 | 14.7 | 340 | 545 | 32 |
| edited | 8,192 | 100 | 13.0% (13) | 7.8% to 21.0% | 87% | 18% | 0% | 100.0% | 7,761 | 8,192 | 10.8 | 324 | 716 | 32 |
| adapter_s0.5 | 8,192 | 100 | 15.0% (15) | 9.3% to 23.3% | 86% | 27% | 0% | 100.0% | 7,671 | 8,192 | 12.6 | 395 | 607 | 32 |
| adapter_s1.0 | 8,192 | 100 | 15.0% (15) | 9.3% to 23.3% | 85% | 21% | 0% | 100.0% | 7,656 | 8,192 | 10.4 | 324 | 734 | 32 |
| adapter_s1.5 | 8,192 | 100 | 21.0% (21) | 14.2% to 30.0% | 77% | 14% | 0% | 91.3% | 7,333 | 8,192 | 10.4 | 313 | 702 | 32 |
| base_budget6k | 8,192 | 100 | 39.0% (39) | 30.0% to 48.8% | 59% | 30% | 98% | 95.1% | 7,493 | 8,192 | 11.9 | 805 | 629 | 32 |
| edited_budget6k | 8,192 | 100 | 42.0% (42) | 32.8% to 51.8% | 54% | 3% | 85% | 91.3% | 7,055 | 8,192 | 10.3 | 619 | 685 | 32 |
| base_nothink | 8,192 | 100 | 43.0% (43) | 33.7% to 52.8% | 28% | 0% | 0% | 59.7% | 3,284 | 1,194 | 5.0 | 122 | 661 | 32 |
| edited_32k | 32,768 | 100 | 54.0% (54) | 44.3% to 63.4% | 32% | 25% | 0% | 79.4% | 21,058 | 20,958 | 62.5 | 933 | 337 | 16 |

| Paired comparison (same problems) | A right, B wrong | A wrong, B right | A minus B (pp) | exact McNemar p |
|---|---|---|---|---|
| edited vs base | 9 | 2 | +7 | 0.0654 |
| adapter_s1.0 vs edited | 6 | 4 | +2 | 0.754 |
| base_budget6k vs base | 35 | 2 | +33 | 1.02e-08 |
| edited vs base_budget6k | 1 | 27 | -26 | 2.16e-07 |
| edited_budget6k vs base_budget6k | 7 | 4 | +3 | 0.549 |
| edited_budget6k vs edited | 30 | 1 | +29 | 2.98e-08 |
| adapter_s1.5 vs edited | 14 | 6 | +8 | 0.115 |
| adapter_s0.5 vs edited | 6 | 4 | +2 | 0.754 |
| base_nothink vs base | 38 | 1 | +37 | 1.46e-10 |
| edited_32k vs edited | 41 | 0 | +41 | 9.09e-13 |
| edited_32k vs base_budget6k | 18 | 3 | +15 | 0.00149 |
| edited_32k vs base_nothink | 21 | 10 | +11 | 0.0708 |

| Published reference (32,768-token cap, math-verify, 4 samples/problem) on this subset | Problems | Samples | Accuracy |
|---|---|---|---|
| edited | 100 | 400 | 56.2% |
| base | 3 | 12 | 8.3% |
