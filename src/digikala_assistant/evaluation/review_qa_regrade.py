"""Re-grades for reviews that annotators first saw truncated."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from digikala_assistant.evaluation.agreement import load_json_lenient, normalize_second

Labels = Mapping[str, tuple[Sequence[int], Sequence[int]]]


def grade_of(labels: Labels, qid: str, review: int) -> int:
    grade2, grade1 = labels[qid]
    return 2 if review in grade2 else 1 if review in grade1 else 0


@dataclass(frozen=True)
class Regrade:
    cells: Mapping[str, Sequence[int]]
    first: Labels
    second: Labels
    overrides: Mapping[str, Mapping[str, int]]

    @classmethod
    def load(cls, labels_dir: Path) -> Regrade | None:
        cells_file = labels_dir / "regrade_cells.json"
        if not cells_file.exists():
            return None
        adjudication = labels_dir / "adjudication_regrade.json"
        regrade = cls(
            cells=load_json_lenient(cells_file),
            first=normalize_second(load_json_lenient(labels_dir / "regrade_claude.json")),
            second=normalize_second(load_json_lenient(labels_dir / "regrade_chatgpt.json")),
            overrides=(
                load_json_lenient(adjudication)["overrides"] if adjudication.exists() else {}
            ),
        )
        regrade.validate()
        return regrade

    def validate(self) -> None:
        if set(self.first) != set(self.second):
            raise ValueError("annotators re-graded different questions")
        if {qid.split("-")[0] for qid in self.first} != set(self.cells):
            raise ValueError("re-graded products do not match the cut reviews")
        for labels in (self.first, self.second):
            for qid, (grade2, grade1) in labels.items():
                extra = (set(grade2) | set(grade1)) - set(self.cells[qid.split("-")[0]])
                if extra:
                    raise ValueError(f"{qid} grades reviews that were not cut: {sorted(extra)}")

    def pending(self) -> list[str]:
        found = []
        for qid in sorted(self.first):
            for review in self.cells[qid.split("-")[0]]:
                a = grade_of(self.first, qid, review)
                b = grade_of(self.second, qid, review)
                if abs(a - b) == 2 and str(review) not in self.overrides.get(qid, {}):
                    found.append(f"{qid} review {review}: claude={a} chatgpt={b}")
        return found

    def apply(
        self,
        label: str,
        qid: str,
        first: Sequence[int],
        second: Sequence[int],
        overrides: Mapping[int, int],
    ) -> tuple[list[int], list[int], dict[int, int]]:
        a, b, merged_overrides = list(first), list(second), dict(overrides)
        for review in self.cells.get(label, []):
            a[review - 1] = grade_of(self.first, qid, review)
            b[review - 1] = grade_of(self.second, qid, review)
            merged_overrides.pop(review, None)
            if str(review) in self.overrides.get(qid, {}):
                merged_overrides[review] = self.overrides[qid][str(review)]
        return a, b, merged_overrides
