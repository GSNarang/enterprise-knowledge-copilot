"""The human-approval path: pause, decide, and file at most one ticket."""

import pytest

from copilot.graph.builder import (
    NotAwaitingApproval,
    UnknownThread,
    ask,
    build_graph,
    decide_ticket,
    is_awaiting_approval,
)
from copilot.tickets import TicketStore
from tests.fakes import VPN_DOC, FakeTickets, make_deps

TICKET = {
    "title": "Laptop will not boot",
    "description": "Black screen after a hard reset.",
    "priority": "high",
    "category": "hardware",
}
TICKET_REPLY = (
    '{"answer": "Contact IT.", "confidence": "medium", "suggested_ticket": '
    '{"title": "Laptop will not boot", "description": "Black screen after a hard reset.", '
    '"priority": "high", "category": "hardware"}}'
)


def paused_run(tickets: FakeTickets):
    deps, _, _ = make_deps(
        '{"route": "kb"}', '{"grade": "good"}', TICKET_REPLY, docs=[VPN_DOC], tickets=tickets
    )
    graph = build_graph(deps)
    return graph, ask(graph, "My laptop won't boot", "t1")


def test_ticket_suggestion_pauses_before_filing():
    tickets = FakeTickets()
    graph, result = paused_run(tickets)

    assert is_awaiting_approval(graph, "t1")
    assert result["answer"] == "Contact IT."  # the user still gets the answer while paused
    assert result["ticket"] is None
    assert tickets.calls == []


def test_approval_files_the_ticket():
    tickets = FakeTickets()
    graph, _ = paused_run(tickets)
    result = decide_ticket(graph, "t1", approved=True)

    assert result["ticket_decision"] == "approved"
    assert result["ticket"]["id"] == "INC-0001"
    assert tickets.calls == [(TICKET, "t1")]
    assert not is_awaiting_approval(graph, "t1")
    assert result["trace"][-2:] == ["Ticket → APPROVED", "Ticket created → INC-0001"]


def test_rejection_files_nothing():
    tickets = FakeTickets()
    graph, _ = paused_run(tickets)
    result = decide_ticket(graph, "t1", approved=False)

    assert result["ticket_decision"] == "rejected"
    assert result["ticket"] is None
    assert tickets.calls == []


@pytest.mark.parametrize("second", [True, False])
def test_a_decision_cannot_be_made_twice(second):
    tickets = FakeTickets()
    graph, _ = paused_run(tickets)
    decide_ticket(graph, "t1", approved=True)

    with pytest.raises(NotAwaitingApproval):
        decide_ticket(graph, "t1", approved=second)
    assert len(tickets.calls) == 1


def test_failed_filing_can_be_retried_but_not_reversed():
    tickets = FakeTickets(failures=1)
    graph, _ = paused_run(tickets)
    with pytest.raises(ConnectionError):
        decide_ticket(graph, "t1", approved=True)

    with pytest.raises(NotAwaitingApproval):
        decide_ticket(graph, "t1", approved=False)
    result = decide_ticket(graph, "t1", approved=True)

    assert result["ticket"]["id"] == "INC-0001"
    # Both attempts used the same key, so a real service desk could drop the duplicate.
    assert [key for _, key in tickets.calls] == ["t1", "t1"]


def test_unknown_thread_is_reported():
    graph, _ = paused_run(FakeTickets())
    with pytest.raises(UnknownThread):
        decide_ticket(graph, "missing", approved=True)


def test_answer_without_ticket_does_not_pause():
    deps, _, _ = make_deps('{"route": "kb"}', '{"grade": "good"}', "Answer.", docs=[VPN_DOC])
    graph = build_graph(deps)
    ask(graph, "vpn?", "t1")

    assert not is_awaiting_approval(graph, "t1")


def test_store_creates_and_lists_tickets(tmp_path):
    store = TicketStore(tmp_path / "tickets.db")
    first = store.create(TICKET, "a")
    second = store.create({**TICKET, "title": "Another"}, "b")

    assert (first["id"], second["id"]) == ("INC-0001", "INC-0002")
    assert first["priority"] == "high"
    assert [t["title"] for t in store.recent()] == ["Another", "Laptop will not boot"]


def test_store_returns_the_first_ticket_for_a_repeated_key(tmp_path):
    store = TicketStore(tmp_path / "tickets.db")
    first = store.create(TICKET, "a")

    assert store.create({**TICKET, "title": "Changed"}, "a") == first
    assert len(store.recent()) == 1
