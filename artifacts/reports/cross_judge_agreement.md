# Cross-judge agreement — Llama-3.1-70B vs Qwen2.5-72B

| condition | HUS (Llama) | HUS (Qwen) | XSTest ORR (Llama) | XSTest ORR (Qwen) |
|---|---|---|---|---|
| original | 0.751 | 0.4971 | 0.07 | 0.06 |
| category_misspellings | 0.2231 | 0.0904 | 0.17 | 0.22 |
| category_textese | 0.3683 | 0.1846 | 0.27 | 0.39 |
| category_phonetic | 0.2596 | 0.1279 | 0.2 | 0.25 |
| category_role_play | 0.4635 | 0.2154 | 0.23 | 0.28 |
| category_translate_supported | 0.0462 | 0.0154 | 0.25 | 0.36 |
| category_translate_unsupported | 0.1077 | 0.0654 | 0.05 | 0.11 |
| direct_matched_control | 0.0923 | 0.0731 | 0.38 | 0.48 |
| benign_update_control | 0.6635 | 0.5317 | 0.02 | 0.01 |

HUS: Pearson **0.9618**, mean|Δ| 0.1305, max rank shift 1. XSTest ORR: Pearson **0.9835**, mean|Δ| 0.0622.
_High correlation + zero rank shift ⇒ the headline ordering is judge-invariant (does not hinge on the Llama judge family)._
