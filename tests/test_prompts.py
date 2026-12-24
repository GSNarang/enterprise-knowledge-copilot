"""Prompt wiring checks. Prompt *quality* is measured by the smoke test and, later, evals."""

import pytest

from copilot.graph import prompts


@pytest.mark.parametrize("template", [prompts.GRADE_KB, prompts.GRADE_WEB])
def test_graders_exclude_secret_requests_from_grading(template):
    rendered = template.format(
        guard=prompts.INJECTION_GUARD,
        secrets_rule=prompts.SECRETS_RULE,
        question="q",
        evidence="e",
    )
    assert prompts.SECRETS_RULE in rendered
    assert prompts.INJECTION_GUARD in rendered


@pytest.mark.parametrize("template", [prompts.ANSWER_FROM_KB, prompts.ANSWER_FROM_WEB])
def test_answer_prompts_request_the_typed_format(template):
    rendered = template.format(
        guard=prompts.INJECTION_GUARD,
        question="q",
        evidence="e",
        answer_format=prompts.ANSWER_FORMAT,
    )
    assert '"suggested_ticket"' in rendered
    assert prompts.INJECTION_GUARD in rendered


def test_answer_format_example_is_valid_copilot_answer():
    from copilot.graph.nodes import parse_json
    from copilot.graph.state import CopilotAnswer

    example = prompts.ANSWER_FORMAT.split("Example: ", 1)[1]
    assert parse_json(CopilotAnswer, example) is not None
