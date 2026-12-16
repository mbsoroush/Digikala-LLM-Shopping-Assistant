"""Answer one question about one product from that product's own reviews."""

from __future__ import annotations

from digikala_assistant.generation.grounded import Generation, generate, verify
from digikala_assistant.llm.types import LLMClient
from digikala_assistant.retrieval.hybrid import HybridReviewRetriever

NO_REVIEWS = '{"abstain": true, "claims": []}'


def answer_review_question(
    client: LLMClient,
    retriever: HybridReviewRetriever,
    system_prompt: str,
    question: str,
    product_id: int,
    k: int = 5,
    depth: int = 30,
) -> Generation:
    found = retriever.retrieve(product_id, question, k, depth)
    if not found.chunks:
        answer, verdict = verify(NO_REVIEWS, 0)
        return Generation(NO_REVIEWS, answer, verdict, (), 0.0, 0, 0)
    context = [(chunk.comment_id, chunk.text) for chunk in found.chunks]
    return generate(client, question, context, system_prompt)
