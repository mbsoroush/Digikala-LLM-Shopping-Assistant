# 0007: Product search flow

Date: 2026-12-16

## Design
1. Extract category and price with gemma4:12b, choosing the category from the BM25 top 10.
2. Take satisfaction from the rule (strong-satisfaction marker words), not from the model.
3. Keep products of that category that pass the price band (cheapest 30%), a minimum recommend
   rate (0.7 normal, 0.85 high) and at least 20 labeled reviews.
4. If nothing passes, drop satisfaction, then price, and report what was dropped. The
   category is never relaxed.
5. Rank the matches by BM25 over title, brand and category text.

## Why the rule handles satisfaction
On the dev hard set, gemma4:12b predicted "high" for all 24 items and gemma3:4b for 11, while
the gold has 3. The rule got 22 of 24. LLM for category and price plus the rule for
satisfaction scored 0.88 all-correct with gemma4:12b and 0.83 with gemma3:4b (rule alone 0.38,
gemma3:4b alone 0.54). The rule choice was made after looking at dev errors, so the dev figure
is optimistic.

## Result (dev, 41 search items, paraphrased queries)
All 41 extractions correct, all 41 results exactly the gold set, status "ok" for every query.
BM25 alone: R-precision 0.153.

## Limits
The queries are easy and templated, and the prompts were tuned on them, so the score is
saturated and says little about hard phrasing. Gold is rule-defined, so ranking inside the
matches is not evaluated. Relaxation is covered by unit tests only. "Normal" satisfaction
still filters at a recommend rate of 0.7, which would silently exclude products for a user
who never mentioned satisfaction. The extractor schema cannot tell "not mentioned" from
"normal". The search package imports from the evaluation package, which should be
untangled before the agent is built. The test split is untouched.
