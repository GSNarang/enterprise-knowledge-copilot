import os
from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import SecretStr

from copilot.checkpoint import open_checkpointer
from copilot.config import Settings
from copilot.graph.builder import ask, build_graph, decide_ticket, is_awaiting_approval
from tests.fakes import VPN_DOC, FakeTickets, make_deps
from tests.test_api import TICKET_REPLIES


@pytest.mark.parametrize("url", [None, SecretStr("")])
def test_without_a_database_runs_are_kept_in_memory(url):
    with open_checkpointer(Settings(_env_file=None, database_url=url)) as saver:
        assert isinstance(saver, InMemorySaver)


@pytest.mark.skipif(
    "TEST_DATABASE_URL" not in os.environ, reason="needs Postgres; set TEST_DATABASE_URL"
)
def test_paused_run_survives_a_restart():
    settings = Settings(_env_file=None, database_url=SecretStr(os.environ["TEST_DATABASE_URL"]))
    thread_id = str(uuid4())

    with open_checkpointer(settings) as saver:
        deps, _, _ = make_deps(*TICKET_REPLIES, docs=[VPN_DOC])
        ask(build_graph(deps, saver), "My laptop won't boot", thread_id)

    # New connections, graph and dependencies: only the database carries over.
    tickets = FakeTickets()
    with open_checkpointer(settings) as saver:
        deps, _, _ = make_deps(tickets=tickets)
        graph = build_graph(deps, saver)
        assert is_awaiting_approval(graph, thread_id)
        result = decide_ticket(graph, thread_id, approved=True)

    assert result["ticket"]["title"] == "Laptop will not boot"
    assert result["kb_docs"] == [VPN_DOC]
    assert len(tickets.calls) == 1
