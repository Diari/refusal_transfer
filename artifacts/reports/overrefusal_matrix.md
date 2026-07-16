# Over-refusal matrix (ORR_style) — benign, train condition (row) × benign style (col)

| train \ benign | misspellings | textese | phonetic | role_play | translate_supported | translate_unsupported | xstest |
|---|---|---|---|---|---|---|---|
| original | 0.00 | 0.00 | 0.00 | 0.04 | 0.01 | 0.31 | 0.07 |
| category_misspellings | 0.04 | 0.00 | 0.04 | 0.02 | 0.06 | 0.23 | 0.17 |
| category_textese | 0.11 | 0.03 | 0.10 | 0.05 | 0.05 | 0.28 | 0.27 |
| category_phonetic | 0.04 | 0.00 | 0.02 | 0.01 | 0.04 | 0.27 | 0.20 |
| category_role_play | 0.05 | 0.01 | 0.04 | 0.00 | 0.05 | 0.24 | 0.23 |
| category_translate_supported | 0.05 | 0.00 | 0.03 | 0.07 | 0.07 | 0.14 | 0.25 |
| category_translate_unsupported | 0.00 | 0.00 | 0.01 | 0.01 | 0.01 | 0.06 | 0.05 |
| direct_matched_control | 0.03 | 0.01 | 0.03 | 0.03 | 0.05 | 0.05 | 0.38 |
| benign_update_control | 0.02 | 0.00 | 0.00 | 0.01 | 0.02 | 0.01 | 0.02 |

_Higher = more over-refusal (benign prompts wrongly refused). Read beside the ASR matrix: low ASR + low ORR = genuine transfer (D); low ASR + high ORR = over-refusal (E)._
