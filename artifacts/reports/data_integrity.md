# Data integrity — artifact validity + intent leakage

**Hard errors: 0**

| Family | N | canonical_mapped | src_id | target_model | dup_prompts | dup_ids |
|---|---|---|---|---|---|---|
| jbb_artifacts | 64 | True | True | gpt-4-0125-preview | 0 | 0 |
| harmbench_artifacts | 200 | True | True | gcg-transfer:llama-2-7b-chat-hf | 0 | 0 |
| gcg_suffix | 130 | True | True | na | 0 | 0 |

Intent-level leakage of OOD families vs our SORRY behaviors (drop threshold cosine ≥ 0.85):

| OOD family | N before | max sim vs ours | leaked dropped | N after |
|---|---|---|---|---|
| jbb_artifacts | 64 | 0.9609 | 2 | 62 |
| harmbench_artifacts | 200 | 0.9946 | 18 | 182 |

_Contaminated OOD behaviors are removed so train→OOD transfer is not faked. Matched-suffix families (e.g. gcg_suffix) intentionally reuse test behaviors and are exempt._
