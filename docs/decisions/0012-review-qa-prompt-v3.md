# 0012: Review QA prompt v3 rejected

## Context
With prompt v1, answers can rely on speculative reviews and can silently skip part of a two-part question. v3 added one rule for each. One attempt was allowed, with the acceptance rule fixed before writing the prompt.

## Result (dev, 18 questions, hybrid retrieval)
| Model | Answered (answerable) | Abstained (unanswerable) | Citations (relevant, direct) |
|---|---|---|---|
| gemma4:12b | 12/12 | 6/6 | 47 (44, 37) |
| gemma3:4b | 10/12 | 6/6 | 29 (28, 26) |

The counts met the rule. Reading the changed answers (one non-blind reader) showed new faulty claims from gemma3:4b: one reversed a point about sweating, and one contradicted itself about size. No clear improvement was seen on either target problem.

## Decision
Keep v1. Both behaviours are listed as known limitations.
