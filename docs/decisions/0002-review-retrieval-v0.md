# 0002: Review retrieval v0

Status: accepted as v0; to be revisited against the golden review-QA set

## Context

Review question answering needs evidence from one product's reviews. The reviews are
short and informal (median 29 characters), written in Persian with many spelling
variants, and a retrieval hit that has no real support is worse than no hit, because
generation would treat it as evidence.

## Decisions

- **A review is the retrieval unit.** Reviews over 700 characters are split at sentence
  boundaries with one sentence of overlap. This added about 2,300 chunks to 276,983
  reviews, under 1%.
- **Chunk text is the title, the body, and labeled pros and cons lines**, so a model can
  tell which is which.
- **BM25 with corpus-wide statistics, restricted to one product's chunks.** Building the
  index over 279,298 chunks takes about 5 seconds.
- **No frequency-based stop list by default.** A 5% document-frequency cutoff removed the
  verb fragment "می", but also the content words قیمت, کیفیت, and مناسب, because the
  fragment (7.4% of chunks) is rarer than those words (10% to 16%). "قیمت مناسب" then
  returned nothing. The option exists but is off.
- **Optional IDF coverage rule, default off.** A chunk must match a minimum share of the
  query's IDF weight, and query terms missing from the index count at maximum weight. At
  0.3 it removed spurious matches for a leak question on two products, which is the
  intended abstention behavior, but it also returned nothing for "کیفیت چطوره".

## Open questions

- Question words such as چطوره probably need to be ignored as filler.
- Near-synonyms such as "قیمت خوب" and "قیمت مناسب" are a lexical gap that dense retrieval
  should close.
- The default coverage value and the filler list are decided on labeled data, not by hand.

## Results on the golden review-QA set (dev split, 12 answerable and 6 unanswerable questions)

BM25 baseline: nDCG@5 0.645 (95% interval 0.494 to 0.799), MRR 0.90, recall@5 0.39,
recall@10 0.58. It returned reviews for 5 of the 6 unanswerable questions, so lexical
retrieval almost never abstains.

- Coverage 0.3 abstained on all 6 unanswerable questions but also on 4 of 12 answerable
  ones, with nDCG@5 down by 0.338 (interval -0.553 to -0.139). At 0.5 and 0.7 it abstained
  on 10 and 11 of 12 answerable questions.
- Frequency-based stop-term cutoffs (5% and 15%) changed nothing measurable: paired
  differences straddle zero and abstention is unchanged.

Decision: both options stay off. Abstention needs a relevance signal beyond word overlap,
which dense scores, a reranker, and the answer verifier are evaluated for next. The dev set
is small, so these are directional results; the test split is untouched.

## Update 2026-12-13

Truncated reviews were re-graded (see docs/annotation-protocol.md). BM25 dev nDCG@5 is now
0.633. Current figures are in evals/results/review_retrieval_dev.json.
