# 0004: Keep review QA prompt v1

Date: 2026-12-15

## Context
Prompt v1 abstained on an answerable question (B1P1-Q1) although its context held direct
answers. Prompt v2 changes only the abstention rules: answer if any review gives relevant
information, even partly or from one buyer.

## Result (dev, gemma3:4b, hybrid context, 12 answerable and 6 unanswerable)
| Prompt | Answered (answerable) | Abstained (unanswerable) | Relevant / direct / all citations |
|---|---|---|---|
| v1 | 10/12 | 6/6 | 28 / 24 / 29 |
| v2 | 11/12 | 2/6 | 35 / 30 / 35 |

v2 fixes B1P1-Q1 but answers four unanswerable questions. Two answers are off topic. Two state
things their cited review does not say: use on wounds (B1P1-Q3) and shoe sizes above 45
(B1P3-Q3). All citation ids were valid.

## Decision
Keep v1. v2 stays in the repository as a recorded negative result.

## Consequences
- The citation id check does not measure faithfulness. A claim-level judge is needed.
- Citation precision counts indirect reviews as relevant, so it must be read with abstention.
- No further prompt tuning on this small dev set for now.
