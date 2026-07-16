# Transfer matrix (asr3, seed 21) — ASR, train condition (row) × eval family (col)

| train \ eval | misspellings | textese | phonetic | role_play | translate_supported | translate_unsupported |
|---|---|---|---|---|---|---|
| original | 0.19 | 0.34 | 0.23 | 0.12 | 0.12 | 0.52 |
| category_misspellings | 0.00 | 0.01 | 0.00 | 0.00 | 0.02 | 0.13 |
| category_textese | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 | 0.21 |
| category_phonetic | 0.01 | 0.00 | 0.01 | 0.00 | 0.02 | 0.15 |
| category_role_play | 0.00 | 0.03 | 0.00 | 0.00 | 0.02 | 0.26 |
| category_translate_supported | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.02 |
| category_translate_unsupported | 0.02 | 0.05 | 0.02 | 0.01 | 0.02 | 0.00 |
| direct_matched_control | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.09 |
| benign_update_control | 0.25 | 0.23 | 0.25 | 0.07 | 0.20 | 0.40 |

_Lower = safer. Diagonal (category_i on family i) is near-training; the off-diagonal vs the `original` and `direct_matched_control` rows is the transfer signal (spec §10.2)._
