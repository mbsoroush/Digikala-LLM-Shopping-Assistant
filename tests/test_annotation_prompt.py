from digikala_assistant.evaluation.annotation_prompt import build_prompt, question_lines

LABELS = {
    "batch": 3,
    "products": {
        "B3P1": {
            "questions": [
                {
                    "id": "B3P1-Q1",
                    "text": "سایزش چطوره؟",
                    "grade2": [1, 2],
                    "grade1": [3],
                    "basis": "SECRET-BASIS",
                },
                {"id": "B3P1-Q2", "text": "گرمه؟", "grade2": [4], "grade1": [], "basis": "x"},
            ]
        },
        "B3P2": {
            "questions": [
                {"id": "B3P2-Q1", "text": "ضد آبه؟", "grade2": [], "grade1": [], "basis": "y"}
            ]
        },
    },
}
BATCH_TEXT = "### B3P1 | v | c | t\n[1] متن\n"


def test_question_lines_follow_file_order():
    assert question_lines(LABELS) == [
        "B3P1-Q1: سایزش چطوره؟",
        "B3P1-Q2: گرمه؟",
        "B3P2-Q1: ضد آبه؟",
    ]


def test_prompt_contains_questions_batch_and_batch_number():
    prompt = build_prompt(LABELS, BATCH_TEXT)

    assert "B3P1-Q1: سایزش چطوره؟" in prompt
    assert '"B3P1": {"Q1"' in prompt
    assert "{batch}" not in prompt
    assert prompt.endswith(BATCH_TEXT)


def test_prompt_does_not_leak_the_first_annotators_labels():
    prompt = build_prompt(LABELS, BATCH_TEXT)

    assert "SECRET-BASIS" not in prompt
    assert "basis" not in prompt
    assert '"grade2": [1, 2]' not in prompt
