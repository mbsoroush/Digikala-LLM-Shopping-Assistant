# 0006: Claim-level faithfulness, and gemma4:12b as the candidate model

Date: 2026-12-15

## Method
Every claim from three dev runs (98 distinct claims) was shown with only its cited reviews,
shuffled, without model names. Claude and ChatGPT graded each in a fresh chat: 2 supported,
1 partly, 0 not supported. Merge rule: lower grade. Files: evals/faithfulness/dev/.

## Result
Agreement 0.99 (kappa 0.92), no 2-vs-0 disagreements.

| Run | Supported | Unsupported |
|---|---|---|
| gemma3:4b, prompt v1 | 27/29 (0.93, 95% interval 0.78 to 0.98) | 1 |
| gemma3:4b, prompt v2 | 31/35 (0.89, 0.74 to 0.95) | 3 |
| gemma4:12b, prompt v1 | 41/42 (0.98, 0.88 to 1.00) | 0 |

The judge marked the two v2 claims with invented content (wound use, shoe sizes above 45) as
not supported. Other v2 claims on unanswerable questions were faithful but did not answer the
question, so faithfulness must be read together with abstention.

## Decision
gemma4:12b with prompt v1 is the candidate: answered 12/12, abstained 6/6, 41/42 claims
supported on dev. The differences from gemma3:4b are not significant at this sample size.

## Limits
Annotators are LLMs. The unit is a claim, not a whole answer. Dev only, 18 questions. The
test split is untouched. Whether gemma4:12b runs acceptably on the 16 GB development machine
is not checked yet.
