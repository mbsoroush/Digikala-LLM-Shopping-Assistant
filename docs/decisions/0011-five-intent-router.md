# 0011: Five-intent router

Date: 2026-12-19

## Why
The analytics flow needs its own intent. Seven queries about buyer satisfaction and
recommendation statistics sat inside the "unsupported" class of the four-intent set, and there
were too few to score a new class.

## Relabeling
The pool became the 188 earlier queries plus the 34 analytics paraphrases (222 in all). Two
LLMs (Claude and ChatGPT, fresh chats) labeled every query blind with five labels and a
written definition: analytics means statistics about buyer satisfaction, recommendations or
ratings across a category or its brands; sales, returns, complaints and changes over time stay
unsupported because the data does not contain them. The two annotators agreed on all 222
(kappa 1.00) and matched the construction label everywhere except seven unsupported queries
that both now call analytics (four in dev, three in test). The earlier four-intent files stay
in the repository unchanged.

## Result (dev, 112 queries)
| System | Correct | Accuracy (95% interval) |
|---|---|---|
| gemma4:12b router | 108/112 | 0.964 (0.929 to 0.991) |
| keyword rule | 85/112 | 0.759 (0.679 to 0.839) |
| always search | 36/112 | 0.321 (0.241 to 0.411) |

Analytics 21 of 21 and unsupported 17 of 17. Errors: three compare queries sent to search or
review_qa, and one review question sent to unsupported. Median latency 0.6 s. The earlier
0.957 on the four-intent dev set is superseded and not comparable.

## Limits
The definition of analytics was written after reading some test-half queries, so it is not
independent of them. Thirty-four of the analytics queries are paraphrases of templated gold
items, which makes that class easy. The ambiguous review questions from the first round (for
example warranty and compatibility) are now unanimous because the definition names them, so
the ambiguity is settled by definition and not shown to be absent. Dev only; the test half is
untouched.
