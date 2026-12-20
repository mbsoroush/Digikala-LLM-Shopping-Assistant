"""Grounded review question answering: prompt, structured output, and citation checks.

The model answers from numbered reviews only. Every claim must cite review numbers from the
context, and citations are verified programmatically (valid number, none missing). Local
numbers 1..k appear in the prompt instead of long comment ids, which a small model copies
badly; they are mapped back to comment ids afterwards.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from digikala_assistant.llm.factory import make_inner_client
from digikala_assistant.llm.ledger import AccountingClient, Ledger
from digikala_assistant.llm.retry import RetryingClient
from digikala_assistant.llm.types import RUN_ABORTING, LLMClient, LLMError, Message

PROMPT_VERSION = "review_qa_v1"
PROMPT_DIR = Path(__file__).resolve().parents[3] / "prompts"
MAX_REVIEW_CHARS = 600
MAX_TOKENS = 400
ABSTAIN_TEXT = "اطلاعات کافی در نظرات وجود ندارد."

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "abstain": {"type": "boolean"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "review_ids": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["text", "review_ids"],
            },
        },
    },
    "required": ["abstain", "claims"],
}


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    review_ids: list[int]


class GroundedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    abstain: bool
    claims: list[Claim]


@dataclass(frozen=True)
class Verdict:
    parsed: bool
    abstained: bool
    n_claims: int
    cited: tuple[int, ...]
    invalid_ids: tuple[int, ...]
    uncited_claims: int
    problems: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return (
            self.parsed and not self.problems and not self.invalid_ids and self.uncited_claims == 0
        )


@dataclass(frozen=True)
class Generation:
    text: str
    answer: GroundedAnswer | None
    verdict: Verdict
    context_ids: tuple[int, ...]
    latency_s: float
    input_tokens: int
    output_tokens: int
    error: str | None = None


def verify(text: str, n_context: int) -> tuple[GroundedAnswer | None, Verdict]:
    try:
        answer = GroundedAnswer.model_validate_json(text)
    except ValueError:
        problems = ("output does not match the schema",)
        return None, Verdict(False, False, 0, (), (), 0, problems)
    cited: set[int] = set()
    invalid: set[int] = set()
    uncited = 0
    for claim in answer.claims:
        if not claim.review_ids:
            uncited += 1
        for number in claim.review_ids:
            (cited if 1 <= number <= n_context else invalid).add(number)
    problems: list[str] = []
    if answer.abstain and answer.claims:
        problems.append("abstained but returned claims")
    if not answer.abstain and not answer.claims:
        problems.append("neither claims nor abstention")
    verdict = Verdict(
        parsed=True,
        abstained=answer.abstain,
        n_claims=len(answer.claims),
        cited=tuple(sorted(cited)),
        invalid_ids=tuple(sorted(invalid)),
        uncited_claims=uncited,
        problems=tuple(problems),
    )
    return answer, verdict


def load_prompt(version: str = PROMPT_VERSION, prompt_dir: Path = PROMPT_DIR) -> str:
    return (prompt_dir / f"{version}.txt").read_text(encoding="utf-8").strip()


def format_context(context: Sequence[tuple[int, str]]) -> str:
    lines = []
    for number, (_, text) in enumerate(context, start=1):
        flat = " | ".join(part.strip() for part in text.split("\n") if part.strip())
        if len(flat) > MAX_REVIEW_CHARS:
            flat = flat[: MAX_REVIEW_CHARS - 1] + "…"
        lines.append(f"[{number}] {flat}")
    return "\n".join(lines)


def build_messages(
    question: str, context: Sequence[tuple[int, str]], system_prompt: str
) -> list[Message]:
    user = f"Question: {question}\n\nReviews:\n{format_context(context)}"
    return [Message("system", system_prompt), Message("user", user)]


def generate(
    client: LLMClient,
    question: str,
    context: Sequence[tuple[int, str]],
    system_prompt: str,
) -> Generation:
    ids = tuple(comment_id for comment_id, _ in context)
    try:
        response = client.complete(
            build_messages(question, context, system_prompt),
            temperature=0.0,
            max_tokens=MAX_TOKENS,
        )
    except RUN_ABORTING:
        raise
    except LLMError as error:
        problems = (f"llm call failed: {type(error).__name__}",)
        verdict = Verdict(False, False, 0, (), (), 0, problems)
        return Generation("", None, verdict, ids, 0.0, 0, 0, error=type(error).__name__)
    answer, verdict = verify(response.text, len(context))
    return Generation(
        text=response.text,
        answer=answer,
        verdict=verdict,
        context_ids=ids,
        latency_s=response.latency_s,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
    )


def cited_comment_ids(generation: Generation) -> list[int]:
    return [generation.context_ids[number - 1] for number in generation.verdict.cited]


def render_answer(generation: Generation) -> str:
    if generation.answer is None:
        return ""
    if generation.answer.abstain:
        return ABSTAIN_TEXT
    lines = []
    for claim in generation.answer.claims:
        ids = [
            generation.context_ids[number - 1]
            for number in claim.review_ids
            if 1 <= number <= len(generation.context_ids)
        ]
        lines.append(f"{claim.text} [{', '.join(str(i) for i in ids)}]")
    return "\n".join(lines)


def build_generation_client(model: str, base_url: str, ledger: Ledger, task: str) -> LLMClient:
    inner = make_inner_client(
        model,
        base_url=base_url,
        response_schema=RESPONSE_SCHEMA,
        num_ctx=4096,
        timeout=180.0,
        think=False if model.startswith("gemma4") else None,
    )
    return RetryingClient(AccountingClient(inner, ledger, task=task), max_attempts=3)
