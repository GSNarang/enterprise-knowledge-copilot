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
