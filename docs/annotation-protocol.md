# Review-QA annotation protocol

How the golden review-QA set is labeled, and what that labeling can and cannot support.

## Design

- 12 products, 2 from each of the 6 verticals, chosen at random with a fixed seed and
  distinct categories where possible. Each has at most 30 indexed reviews.
- 3 questions per product, 36 in total: two answerable from the reviews, one deliberately
  unanswerable. The unanswerable ones test abstention, and some have near-miss reviews on
  purpose.
- Every review is graded against every question, so the judgments are complete and carry
  no pooling bias from any retriever.
- Questions are written in colloquial Persian and reflect common shopper concerns:
  authenticity, size and fit, durability, smell, packaging, and value for the price.

## Grades

| Grade | Meaning |
|---|---|
| 2 | The review gives information that answers the question, including negative or contradicting information |
| 1 | Related, but only indirect evidence |
| 0 | Irrelevant |

Only the visible review text counts. Reviews cut off in the export are graded on what is shown.
A product's reviews are the indexed ones, so "unanswerable" means no indexed review answers
the question.

## Annotators

- The first annotator is an LLM (Claude), which also wrote the questions.
- The second annotator is a different LLM, given only the questions and the review blocks and
  never the first annotator's grades. The prompt is built by
  `digikala_assistant.evaluation.annotation_prompt`.
- Agreement is measured with Cohen's kappa and per-question disagreement lists, and every
  disagreement is adjudicated.
- The system under test (a local Gemma model) is not an annotator.

## Limits

- Labels are LLM-made with cross-model agreement. They are not human-verified.
- Both annotators may share blind spots, and neither is a native reader of colloquial Persian.
- 36 questions is small, so metrics carry wide intervals.
- A human spot check of a sample of items would upgrade the claim.
