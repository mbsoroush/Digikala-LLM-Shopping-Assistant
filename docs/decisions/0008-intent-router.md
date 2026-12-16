# 0008: LLM intent router

Date: 2026-12-16

## Design
gemma4:12b classifies a message into review_qa, compare, search or unsupported from the text
alone, with eight few-shot examples (none in the evaluation set) and a schema-constrained
reply. A failed call or unknown label falls back to unsupported, which runs no flow. The
prompt keeps questions about one product as review_qa even when the reviews may not hold the
answer, so abstention stays the job of the answering step.

## Evaluation set
188 queries: 36 golden review questions, 72 search queries, 40 compare and 40 unsupported
queries written by two LLMs. Two LLMs labeled every query blind: kappa 0.96 between them,
Claude matched the construction label on 188 of 188 and ChatGPT on 182. All six differences
are review questions that ChatGPT called unsupported (warranty, compatibility, age range,
cable length, cover type). They are kept, flagged, and all fall in the test half. Split by
hash within each intent: 94 dev, 94 test.

## Result (dev, 94 queries)
| System | Correct | Accuracy (95% interval) |
|---|---|---|
| gemma4:12b router | 90/94 | 0.957 (0.915 to 0.989) |
| keyword rule | 69/94 | 0.734 (0.638 to 0.819) |
| always search | 36/94 | 0.383 (0.287 to 0.489) |

No failed calls, median latency 0.5 s. Errors: three compare queries routed to search ("which
vacuum cleaner is worth more?") and one review question routed to unsupported.

## Limits
Compare versus search cannot be settled from text alone, since the annotators were told how
many products were selected and the router is not. In the product the selection count is
known and should constrain the choice, which is untested. The compare and unsupported
queries were written by the same models that labeled them, so the score is optimistic. Dev
only; the ambiguous items are all in the untouched test half.
