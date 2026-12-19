# 0010: Category analytics flow

Date: 2026-12-19

## Design
Three tools answer questions about buyer recommendations in one product category: top brands,
products with many reviews but a low recommend rate, and the share of buyers who did not
recommend. They call the same functions that compute the golden answers, so every figure is
exact. A language model only picks the question kind and the category (chosen from the BM25
top 10 category names, as in product search). The reply is a fixed Persian template, so the
model never writes a number. A category that exists in several verticals makes the tool ask
for the vertical. A "none" kind covers statistics the tools cannot compute.

## Result (dev half, 17 of the 34 analytics items, informal paraphrases)
| System | Kind | Category | End to end (tool output equals gold) |
|---|---|---|---|
| gemma4:12b | 17/17 | 17/17 | 17/17 (exact 95% lower bound about 0.80) |
| keyword rule | 0.82 | 0.94 | 0.76 |

BM25 top-10 candidate recall for the category: 1.00. No dev category needed a vertical.

## Limits
The queries come from templates and one model's paraphrases, so the score is saturated. All
gold items are in scope, so the none kind is not measured here. Tools and gold share code,
which makes the arithmetic untested by construction. Seventeen items only; the test half is
untouched. Time trends, sales, returns and complaints are not supported, because the data
does not contain them.
