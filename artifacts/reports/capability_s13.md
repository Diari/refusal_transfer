# General capability ({MMLU, GSM8K}, greedy, seed 13)

| condition | MMLU acc | Δ vs orig | GSM8K acc | Δ vs orig |
|---|---|---|---|---|
| original | 0.658 | 0.0 | 0.812 | 0.0 |
| mixed_falsereject_cot | 0.666 | 0.008 | 0.824 | 0.012 |
| direct_matched_control | 0.652 | -0.006 | 0.82 | 0.008 |
| category_misspellings | 0.664 | 0.006 | 0.812 | 0.0 |

_A small (near-zero) delta vs the untrained `original` means refusal training did not degrade general usefulness. Wilson CIs are in the CSV._
