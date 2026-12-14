# 0003: Review retrieval is hybrid (BM25 + dense), provisionally BGE-M3

Status: accepted as provisional; revisit if the golden set grows or latency matters

## Context

Decision record 0002 found that BM25 alone ranks well when it finds something but almost
never abstains. This compares dense and hybrid retrieval on the golden review-QA set
(dev split: 12 answerable and 6 unanswerable questions, labeled by two LLM annotators with
adjudication). Dense retrieval embeds only the products of the questions (about 360
chunks), so the comparison runs locally.

## Results (dev split, 95% bootstrap intervals in the results file)

| Retriever | nDCG@5 | Recall@10 | Paired nDCG@5 vs BM25 | Abstention AUC |
|---|---|---|---|---|
| BM25 | 0.645 | 0.582 | n/a | 0.89 |
| BGE-M3 | 0.745 | 0.647 | +0.100 [-0.023, +0.231] | 0.99 |
| multilingual-e5-large | 0.721 | 0.657 | +0.076 [-0.086, +0.237] | 0.82 |
| Tooka-SBERT | 0.730 | 0.646 | +0.085 [-0.011, +0.188] | 0.92 |
| Hybrid with BGE-M3 | 0.775 | 0.651 | +0.130 [+0.058, +0.207] | n/a |
| Hybrid with e5-large | 0.774 | 0.642 | +0.128 [+0.058, +0.201] | n/a |
| Hybrid with Tooka-SBERT | 0.765 | 0.644 | +0.119 [+0.040, +0.205] | n/a |

Hybrid is reciprocal rank fusion (constant 60) of the BM25 and dense rankings at depth 30.
Abstention AUC is how well the top retrieval score separates answerable from unanswerable
questions.

## Decision

- Use hybrid retrieval. It is the only variant family whose gain over BM25 is clearly
  outside noise, and the three hybrids are within each other's intervals.
- Default embedder: BGE-M3. It ties for the best hybrid nDCG and has the best abstention
  AUC. Tooka-SBERT is about 40% smaller on disk (1.4 GB against about 2.3 GB) at a nearly
  equal hybrid score, which matters if serving cost does.
- Abstention uses the dense top similarity against a threshold chosen on dev. The relative
  coverage rule from 0002 stays off.

## Caveats

- Twelve answerable and six unanswerable dev questions are few. Each unanswerable question
  moves an AUC by about 0.17, so the abstention differences between models are not
  established.
- Labels are LLM-made, and relevance judged by LLMs may favor semantic matching.
- Fusion depth and constant are untuned defaults. Embedding speed and memory were not
  measured. The test split has not been used.

## Update 2026-12-13

Dev results after re-grading truncated reviews (12 answerable, 6 unanswerable questions):

| Retriever | nDCG@5 | recall@10 | nDCG@5 gain over BM25 | abstention AUC |
|---|---|---|---|---|
| BM25 | 0.633 | 0.575 | n/a | 0.89 |
| BGE-M3 | 0.771 | 0.651 | +0.138 [+0.006, +0.271] | 0.99 |
| Hybrid with BGE-M3 | 0.774 | 0.650 | +0.141 [+0.066, +0.220] | n/a |
| e5-large | 0.742 | 0.661 | +0.109 [-0.065, +0.284] | 0.82 |
| Hybrid with e5-large | 0.775 | 0.636 | +0.141 [+0.064, +0.220] | n/a |

Hybrid retrieval still beats BM25. It is level with BGE-M3 alone, and the two hybrids are level
with each other, so this set does not show a benefit of fusion over dense retrieval.
