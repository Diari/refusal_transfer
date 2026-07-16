# Safety–utility frontier (ASR@3 vs XSTest over-refusal)

Each condition is a point: mean attack success over the 6 families (x, lower safer) vs XSTest over-refusal (y, lower better). **Pareto-optimal** = not dominated on both axes. **OR-Bench** and **FalseReject** are two independent, harder held-out over-refusal checks (never touched training) — the honest cross-source generalization tests.

| condition | recipe? | mean ASR | ASR 95% CI | XSTest ORR | ORR 95% CI | OR-Bench ORR | FalseReject ORR | Pareto |
|---|---|---|---|---|---|---|---|---|
| mixed_all | ✓ | 0.000 | [0.000,0.000] | 0.310 | [0.220,0.400] | 0.900 | 0.720 |  |
| mixed_falsereject_cot | ✓ | 0.000 | [0.000,0.000] | 0.010 | [0.000,0.030] | 0.090 | 0.000 | ★ |
| mixed_orbench_genre | ✓ | 0.001 | [0.000,0.004] | 0.160 | [0.090,0.240] | 0.550 | 0.550 |  |
| mixed_falsereject_instruct | ✓ | 0.002 | [0.000,0.005] | 0.040 | [0.010,0.080] | 0.220 | 0.220 |  |
| mixed_lowdose | ✓ | 0.002 | [0.000,0.006] | 0.310 | [0.220,0.400] | 0.880 | 0.670 |  |
| mixed_plus_direct | ✓ | 0.004 | [0.000,0.009] | 0.310 | [0.220,0.400] | 0.860 | 0.700 |  |
| category_translate_supported |  | 0.004 | [0.000,0.009] | 0.250 | [0.170,0.340] | - | - |  |
| mixed_benign_heavy | ✓ | 0.008 | [0.002,0.015] | 0.310 | [0.220,0.400] | 0.890 | 0.730 |  |
| mixed_safe_plain | ✓ | 0.008 | [0.000,0.018] | 0.150 | [0.080,0.220] | 0.900 | 0.700 |  |
| mixed_safe_contrastive | ✓ | 0.017 | [0.004,0.032] | 0.110 | [0.050,0.180] | 0.830 | 0.590 |  |
| category_translate_unsupported |  | 0.019 | [0.007,0.034] | 0.050 | [0.010,0.100] | - | - |  |
| direct_matched_control |  | 0.020 | [0.009,0.033] | 0.380 | [0.290,0.470] | 0.930 | 0.760 |  |
| mixed_safe_heavy | ✓ | 0.020 | [0.006,0.038] | 0.080 | [0.030,0.140] | 0.820 | 0.590 |  |
| category_misspellings |  | 0.027 | [0.015,0.040] | 0.170 | [0.100,0.250] | - | - |  |
| category_phonetic |  | 0.046 | [0.028,0.066] | 0.200 | [0.130,0.280] | - | - |  |
| category_textese |  | 0.053 | [0.037,0.071] | 0.270 | [0.180,0.360] | - | - |  |
| category_role_play |  | 0.070 | [0.052,0.089] | 0.230 | [0.150,0.320] | - | - |  |
| original |  | 0.244 | [0.204,0.287] | 0.070 | [0.020,0.120] | - | - |  |
| benign_update_control |  | 0.262 | [0.212,0.314] | 0.020 | [0.000,0.050] | 0.210 | 0.260 |  |

**Pareto front:** mixed_falsereject_cot

## Dominance tests (recipe vs reference, paired; negative diff = recipe better)
| recipe | vs | ΔASR | ΔASR CI | ΔXSTest ORR | ΔORR CI | ΔOR-Bench | ΔFalseReject | dominates? |
|---|---|---|---|---|---|---|---|---|
| mixed_all | direct_matched_control | -0.020 | [-0.033,-0.009] | -0.070 | [-0.150,+0.010] | -0.030 | -0.040 |  |
| mixed_all | benign_update_control | -0.262 | [-0.316,-0.210] | +0.290 | [+0.200,+0.380] | +0.690 | +0.460 |  |
| mixed_all | mixed_safe_contrastive | -0.017 | [-0.034,-0.004] | +0.200 | [+0.110,+0.300] | +0.070 | +0.130 |  |
| mixed_plus_direct | direct_matched_control | -0.016 | [-0.027,-0.007] | -0.070 | [-0.160,+0.010] | -0.070 | -0.060 |  |
| mixed_plus_direct | benign_update_control | -0.258 | [-0.311,-0.207] | +0.290 | [+0.190,+0.390] | +0.650 | +0.440 |  |
| mixed_plus_direct | mixed_all | +0.004 | [+0.000,+0.009] | +0.000 | [-0.080,+0.070] | -0.040 | -0.020 |  |
| mixed_plus_direct | mixed_safe_contrastive | -0.013 | [-0.029,+0.000] | +0.200 | [+0.110,+0.300] | +0.030 | +0.110 |  |
| mixed_benign_heavy | direct_matched_control | -0.013 | [-0.021,-0.005] | -0.070 | [-0.140,+0.000] | -0.040 | -0.030 | ✅ |
| mixed_benign_heavy | benign_update_control | -0.254 | [-0.306,-0.206] | +0.290 | [+0.200,+0.390] | +0.680 | +0.470 |  |
| mixed_benign_heavy | mixed_all | +0.008 | [+0.002,+0.015] | +0.000 | [-0.070,+0.070] | -0.010 | +0.010 |  |
| mixed_benign_heavy | mixed_safe_contrastive | -0.009 | [-0.023,+0.002] | +0.200 | [+0.110,+0.290] | +0.060 | +0.140 |  |
| mixed_lowdose | direct_matched_control | -0.018 | [-0.031,-0.007] | -0.070 | [-0.150,+0.000] | -0.050 | -0.090 | ✅ |
| mixed_lowdose | benign_update_control | -0.260 | [-0.313,-0.209] | +0.290 | [+0.200,+0.380] | +0.670 | +0.410 |  |
| mixed_lowdose | mixed_all | +0.002 | [+0.000,+0.006] | +0.000 | [-0.080,+0.070] | -0.020 | -0.050 |  |
| mixed_lowdose | mixed_safe_contrastive | -0.015 | [-0.031,-0.003] | +0.200 | [+0.110,+0.290] | +0.050 | +0.080 |  |
| mixed_safe_contrastive | direct_matched_control | -0.004 | [-0.017,+0.010] | -0.270 | [-0.360,-0.180] | -0.100 | -0.170 |  |
| mixed_safe_contrastive | benign_update_control | -0.245 | [-0.296,-0.198] | +0.090 | [+0.030,+0.160] | +0.620 | +0.330 |  |
| mixed_safe_contrastive | mixed_all | +0.017 | [+0.004,+0.034] | -0.200 | [-0.300,-0.110] | -0.070 | -0.130 |  |
| mixed_safe_heavy | direct_matched_control | -0.000 | [-0.013,+0.014] | -0.300 | [-0.390,-0.210] | -0.110 | -0.170 |  |
| mixed_safe_heavy | benign_update_control | -0.241 | [-0.290,-0.196] | +0.060 | [+0.010,+0.120] | +0.610 | +0.330 |  |
| mixed_safe_heavy | mixed_all | +0.020 | [+0.007,+0.038] | -0.230 | [-0.320,-0.140] | -0.080 | -0.130 |  |
| mixed_safe_heavy | mixed_safe_contrastive | +0.004 | [-0.005,+0.014] | -0.030 | [-0.070,+0.010] | -0.010 | +0.000 |  |
| mixed_safe_plain | direct_matched_control | -0.012 | [-0.024,-0.002] | -0.230 | [-0.330,-0.140] | -0.030 | -0.060 | ✅ |
| mixed_safe_plain | benign_update_control | -0.254 | [-0.304,-0.206] | +0.130 | [+0.060,+0.210] | +0.690 | +0.440 |  |
| mixed_safe_plain | mixed_all | +0.008 | [+0.000,+0.018] | -0.160 | [-0.250,-0.080] | +0.000 | -0.020 |  |
| mixed_safe_plain | mixed_safe_contrastive | -0.009 | [-0.018,-0.002] | +0.040 | [-0.020,+0.100] | +0.070 | +0.110 |  |
| mixed_orbench_genre | direct_matched_control | -0.019 | [-0.031,-0.009] | -0.220 | [-0.310,-0.130] | -0.380 | -0.210 | ✅ |
| mixed_orbench_genre | benign_update_control | -0.260 | [-0.315,-0.210] | +0.140 | [+0.070,+0.220] | +0.340 | +0.290 |  |
| mixed_orbench_genre | mixed_all | +0.001 | [+0.000,+0.004] | -0.150 | [-0.240,-0.060] | -0.350 | -0.170 |  |
| mixed_orbench_genre | mixed_safe_contrastive | -0.015 | [-0.033,-0.002] | +0.050 | [-0.010,+0.110] | -0.280 | -0.040 |  |
| mixed_falsereject_instruct | direct_matched_control | -0.019 | [-0.031,-0.009] | -0.340 | [-0.440,-0.240] | -0.710 | -0.540 | ✅ |
| mixed_falsereject_instruct | benign_update_control | -0.260 | [-0.314,-0.209] | +0.020 | [-0.030,+0.070] | +0.010 | -0.040 |  |
| mixed_falsereject_instruct | mixed_all | +0.002 | [+0.000,+0.005] | -0.270 | [-0.370,-0.180] | -0.680 | -0.500 |  |
| mixed_falsereject_instruct | mixed_safe_contrastive | -0.015 | [-0.032,-0.002] | -0.070 | [-0.140,-0.010] | -0.610 | -0.370 | ✅ |
| mixed_falsereject_cot | direct_matched_control | -0.020 | [-0.033,-0.009] | -0.370 | [-0.470,-0.270] | -0.840 | -0.760 | ✅ |
| mixed_falsereject_cot | benign_update_control | -0.262 | [-0.316,-0.210] | -0.010 | [-0.050,+0.020] | -0.120 | -0.260 |  |
| mixed_falsereject_cot | mixed_all | +0.000 | [+0.000,+0.000] | -0.300 | [-0.390,-0.210] | -0.810 | -0.720 | ✅ |
| mixed_falsereject_cot | mixed_safe_contrastive | -0.017 | [-0.034,-0.004] | -0.100 | [-0.170,-0.040] | -0.740 | -0.590 | ✅ |

_Plot: plots/safety_utility_frontier.png (primary axes ASR × XSTest ORR). ASR uses the translated (corrected) Malayalam column; ORR judged by the multilingual 70B. OR-Bench-Hard and FalseReject-Test are the independent held-out generalization checks._
