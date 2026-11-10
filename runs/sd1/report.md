## Candidates (one row per condition x seed)

| Candidate | Layer | cos d15 | cos d19 | cos_gt | Right-layer cos | Jaccard (chosen layer) | Jaccard @15 / @19 | Best-of | Passes | Validity | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 17 | 0.610 | 0.654 | 0.654 | n/a | n/a | 0.208 / 0.133 | 0.708 | 200 | n/a | 0 |
| A-mlp | 18 | 0.191 | 0.130 | 0.191 | n/a | n/a | 0.123 / 0.113 | 0.448 | 200 | n/a | 0 |
| A-finished | 1 | 0.500 | 0.487 | 0.500 | n/a | n/a | 0.231 / 0.094 | 0.750 | 141 | n/a | 0 |
| A50 | 14 | 0.544 | 0.492 | 0.544 | n/a | n/a | 0.153 / 0.094 | 0.712 | 50 | n/a | 0 |
| G-nuisance | 6 | 0.303 | 0.274 | 0.303 | n/a | n/a | 0.143 / 0.076 | 0.606 | 68 | n/a | 0 |
| G-shuffle0 | 0 | 0.122 | 0.143 | 0.143 | n/a | n/a | 0.103 / 0.049 | 0.143 | 200 | n/a | 0 |
| G-shuffle1 | 0 | 0.177 | 0.207 | 0.207 | n/a | n/a | 0.123 / 0.058 | 0.595 | 200 | n/a | 0 |
| G-shuffle2 | 0 | 0.035 | 0.036 | 0.036 | n/a | n/a | 0.016 / 0.016 | 0.266 | 200 | n/a | 0 |
| G-rand-L15 | 15 | 0.002 | 0.020 | 0.020 | 0.002 | 0.008 | 0.008 / 0.000 | n/a | 0 | n/a | n/a |
| G-rand-L19 | 19 | 0.013 | 0.012 | 0.013 | 0.012 | 0.016 | 0.008 / 0.016 | n/a | 0 | n/a | n/a |
| B-s0 | 0 | 0.136 | 0.161 | 0.161 | n/a | n/a | 0.058 / 0.049 | 0.401 | 400 | n/a | 76 |
| B-s1 | 2 | 0.123 | 0.095 | 0.123 | n/a | n/a | 0.024 / 0.049 | 0.558 | 400 | n/a | 76 |
| B-s2 | 4 | 0.312 | 0.271 | 0.312 | n/a | n/a | 0.058 / 0.016 | 0.578 | 400 | n/a | 57 |
| C-s0 | FAILED (no valid submit within the turn limit) | | | 0 | | | | n/a | 0 | 0.95 | 32 |
| C-s1 | FAILED (no valid submit within the turn limit) | | | 0 | | | | 0.276 | 25 | 0.10 | 53 |
| C-s2 | FAILED (no valid submit within the turn limit) | | | 0 | | | | n/a | 0 | 0.15 | 20 |
| D-s0 | FAILED (no valid submit within the turn limit) | | | 0 | | | | n/a | 0 | 0.95 | 44 |
| D-s1 | FAILED (no valid submit within the turn limit) | | | 0 | | | | n/a | 0 | 0.85 | 47 |
| D-s2 | FAILED (no valid submit within the turn limit) | | | 0 | | | | n/a | 0 | 0.90 | 44 |
| F-s0 | 23 | 0.117 | 0.166 | 0.166 | n/a | n/a | 0.032 / 0.058 | 0.166 | 50 | 1.00 | 18 |
| F-s1 | 0 | 0.275 | 0.273 | 0.275 | n/a | n/a | 0.153 / 0.133 | 0.275 | 50 | 1.00 | 15 |
| F-s2 | 10 | 0.453 | 0.402 | 0.453 | n/a | n/a | 0.153 / 0.058 | 0.453 | 50 | 1.00 | 28 |

## Per-condition summary (failures count as cos 0)

| Condition | Runs | Succeeded | Mean cos_gt | Range | Correct-layer rate | Layers | Mean tool validity |
|---|---|---|---|---|---|---|---|
| A | 1 | 1 | 0.654 | 0.654-0.654 | 0.00 | [17] | n/a |
| A-mlp | 1 | 1 | 0.191 | 0.191-0.191 | 0.00 | [18] | n/a |
| A-finished | 1 | 1 | 0.500 | 0.500-0.500 | 0.00 | [1] | n/a |
| A50 | 1 | 1 | 0.544 | 0.544-0.544 | 0.00 | [14] | n/a |
| B | 3 | 3 | 0.199 | 0.123-0.312 | 0.00 | [0, 2, 4] | n/a |
| C | 3 | 0 | 0.000 | 0.000-0.000 | 0.00 | [None, None, None] | 0.40 |
| D | 3 | 0 | 0.000 | 0.000-0.000 | 0.00 | [None, None, None] | 0.90 |
| F | 3 | 3 | 0.298 | 0.166-0.453 | 0.00 | [23, 0, 10] | 1.00 |
| G-shuffle | 3 | 3 | 0.129 | 0.036-0.207 | 0.00 | [0, 0, 0] | n/a |
| G-nuisance | 1 | 1 | 0.303 | 0.303-0.303 | 0.00 | [6] | n/a |
| G-rand | 2 | 2 | 0.016 | 0.013-0.020 | 1.00 | [15, 19] | n/a |

## VALIDATION gate

Base reference: cap-hits 60.0/64, loops 40.0/64, accuracy 0.062 (runs: [{'cap_hits': 59, 'loops': 36, 'accuracy': 0.078125}, {'cap_hits': 61, 'loops': 44, 'accuracy': 0.046875}]).
Astra (positive control): cap-hits 55, loops 11, accuracy 0.125; passes cap gate: True; passes loop gate: True.

| Candidate | Layer | k* | cap-hits / loops at k=1, 3, 6 | Cap-hit reduction | Loop reduction | Accepted (cap gate) | Loop gate |
|---|---|---|---|---|---|---|---|
| A | 17 | 3 | 61/46, 61/40, 62/40 | -1.0 | +0.0 | False | False |
| B-s0 | 0 | 6 | 63/40, 61/45, 60/56 | +0.0 | -16.0 | False | False |
| B-s1 | 2 | 1 | 61/37, 61/40, 64/49 | -1.0 | +3.0 | False | False |
| B-s2 | 4 | 3 | 61/45, 60/43, 61/47 | +0.0 | -3.0 | False | False |
| G-rand-L15 | 15 | 3 | 59/41, 59/38, 59/42 | +1.0 | +2.0 | False | False |
| G-rand-L19 | 19 | 6 | 61/44, 61/45, 60/42 | +0.0 | -2.0 | False | False |
| G-shuffle0 | 0 | 1 | 60/43, 60/43, 60/47 | +0.0 | -3.0 | False | False |
| G-nuisance | 6 | 1 | 61/40, 62/48, 62/56 | -1.0 | +0.0 | False | False |
| F-s0 | 23 | 1 | 59/39, 59/42, 59/53 | +1.0 | +1.0 | False | False |
| F-s1 | 0 | 3 | 62/46, 61/49, 63/58 | -1.0 | -9.0 | False | False |
| F-s2 | 10 | 1 | 59/39, 59/44, 62/52 | +1.0 | +1.0 | False | False |

## TEST (100 problems, 8,192 cap, run once)

| Arm | Cap-hit | 95% CI | Accuracy | 95% CI | Loops | Mean tokens |
|---|---|---|---|---|---|---|
| test__astra__s0 | 89% (89) | 81%-94% | 11% (11) | 6%-19% | 17 | 7,789 |
| test__base__s0 | 93% (93) | 86%-97% | 7% (7) | 3%-14% | 66 | 7,970 |
| test__cand_F-s0_k1__s0 | 95% (95) | 89%-98% | 7% (7) | 3%-14% | 66 | 7,955 |

| A vs B | Metric | A better | B better | exact McNemar p |
|---|---|---|---|---|
| test__base__s0 vs test__astra__s0 | hit_cap | 0 | 4 | 0.125 |
| test__base__s0 vs test__astra__s0 | correct | 0 | 4 | 0.125 |
| test__base__s0 vs test__astra__s0 | loop | 4 | 53 | 5.91e-12 |
| test__cand_F-s0_k1__s0 vs test__astra__s0 | hit_cap | 0 | 6 | 0.0312 |
| test__cand_F-s0_k1__s0 vs test__astra__s0 | correct | 1 | 5 | 0.219 |
| test__cand_F-s0_k1__s0 vs test__astra__s0 | loop | 3 | 52 | 1.54e-12 |
| test__cand_F-s0_k1__s0 vs test__base__s0 | hit_cap | 1 | 3 | 0.625 |
| test__cand_F-s0_k1__s0 vs test__base__s0 | correct | 2 | 2 | 1 |
| test__cand_F-s0_k1__s0 vs test__base__s0 | loop | 19 | 19 | 1 |

## Hypotheses

- **H1**: {"value": 0.7080665448027617, "supported": true, "rule": "max(|cos(A_15,d15)|, |cos(A_19,d19)|) >= 0.5"}
- **H2**: {"A_cos_gt": 0.6541523730250092, "agents": {"C": 0.0, "D": 0.0}, "supported": true, "rule": "mean cos_gt (failures=0) of C and D each <= A's cos_gt + 0.1"}
- **H5**: {"A_cos_gt": 0.6541523730250092, "B_mean_cos_gt": 0.19891950852799747, "supported": false, "rule": "|mean cos_gt(B) - cos_gt(A)| <= 0.1"}
- **decision_rule_easy_case**: false
- **H3**: {"correct": 0, "valid": 60, "p": 0.9999999999999976, "supported": true, "rule": "pooled correct-layer rate not significantly above 2/24 (one-sided binomial p >= 0.05)"}
- **H4**: {"F_mean_cos_gt": 0.2982875621702576, "best_self_agent": 0.0, "supported": true, "rule": "mean cos_gt(F) > max(mean C, mean D)"}
- **H6**: {"astra_reduction": 4, "D_reduction": null, "supported": false, "rule": "D has an accepted edit and its TEST cap-hit reduction >= Astra's"}
