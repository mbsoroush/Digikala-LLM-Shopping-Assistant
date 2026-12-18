# 0009: Blind type audit of search results

Date: 2026-12-18

## Why
The dev search score (41 of 41 filters correct, results equal to the gold set) counts every
product with the right category label as correct. A manual run showed the category "suitcase"
holding buckles and covers. This audit asks the shopper's question instead: is each returned
product the kind of product that was asked for?

## Method
For the 41 dev queries (informal paraphrases) the pipeline returned its top 3 products, 123
in all. Two LLMs (Claude and ChatGPT, fresh chats) saw only the query and the product title,
not the category, and graded 2 (the kind asked for), 1 (an accessory or part) or 0 (a
different kind). Merge: lower grade. Intervals resample queries.

## Result
Exact agreement 0.92, kappa 0.73. Merged grades: 98 exact, 12 accessory, 13 wrong.

| Measure | Share of results (95% interval) |
|---|---|
| Exact product type | 0.797 (0.691 to 0.894) |
| Exact type or accessory | 0.894 (0.805 to 0.967) |

By rank: 0.80, 0.80, 0.78. Four of 41 queries had no exact-type result: play mats (results
were inflatable pools), makeup remover (pads), suitcase (covers), organic spices (salep
powder). Four results were 2-versus-0 disagreements and are counted as 0; resolving them in
the best case would raise the exact-type share by at most about 0.03.

## Reading
Extraction was correct on all 41 queries, so the shortfall comes from category labels that
mix product types, not from the language model. Position in the list does not matter.

## Limits
Judges are LLMs and saw titles only. Dev queries only, 41 of them. The categories listed
are descriptive, not a sample of all categories. No fix is built: a title-type filter would
be a new component and would need its own evaluation, which this audit could serve.
