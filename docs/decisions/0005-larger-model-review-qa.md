# 0005: Larger open model for review QA (dev result)

Date: 2026-12-15

## Setup
Same prompt (v1), same retrieved reviews, same JSON schema and settings. Only the model changed.
Requests were exported locally (`export_requests.py`), run with Ollama on a Kaggle T4
(`scripts/kaggle_ollama.py`, thinking off for gemma4) and scored locally (`score_replies.py`).
`gemma3:4b` was run on Kaggle as a control.

## Result (dev: 12 answerable, 6 unanswerable)
| Model | Answered | Abstained (unanswerable) | Citations: all / relevant / direct |
|---|---|---|---|
| gemma3:4b, Mac | 10/12 | 6/6 | 29 / 28 / 24 |
| gemma3:4b, Kaggle control | 10/12 | 6/6 | 28 / 27 / 26 |
| gemma4:12b, Kaggle | 12/12 | 6/6 | 45 / 44 / 37 |

The control made the same answer or abstain decision as the Mac run on 18 of 18 questions.
Citation counts differ slightly, from different hardware. gemma4:12b fixes the false abstention
on B1P1-Q1 without answering any unanswerable question.

## Limits
Eighteen questions: the gap between 12/12 and 10/12 is not significant. Faithfulness of claims
to their cited reviews is not measured yet, and 8 of 45 gemma4 citations are only indirect.
Latency from Kaggle is not comparable with the Mac. The test split is untouched.

## Next
Claim-level faithfulness judge on both models' dev outputs, then decide.
