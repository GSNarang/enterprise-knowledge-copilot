"""Every branch of the corrective-RAG graph, tested offline with scripted replies."""

import logging

from copilot.graph import prompts
from copilot.graph.builder import ask, build_graph
from tests.fakes import VPN_DOC, WEB_RESULT, make_deps


def test_kb_path_answers_from_private_kb_with_citations():
    deps, kb_queries, web_queries = make_deps(
        '{"route": "kb"}',
        '{"grade": "good"}',
        "1. Install NovaSecure VPN. 2. Complete MFA.",
        docs=[VPN_DOC],
    )
    result = ask(build_graph(deps), "How do I connect to the VPN?")

    assert result["source_used"] == "private_kb"
    assert result["citations"] == [
        {"title": "company_it_handbook.md", "url": "", "kind": "private_kb"}
    ]
    assert kb_queries == ["How do I connect to the VPN?"]
    assert web_queries == []
    assert result["trace"][0] == "Router → KB"
    assert result["trace"][-1] == "Answer → PRIVATE KB"


def test_direct_path_skips_retrieval():
    deps, kb_queries, web_queries = make_deps('{"route": "direct"}', "Happy to help!")
    result = ask(build_graph(deps), "Thanks!")

    assert result["source_used"] == "direct"
    assert kb_queries == [] and web_queries == []


def test_weak_kb_falls_back_to_web():
    deps, _, web_queries = make_deps(
        '{"route": "kb"}',
        '{"grade": "weak"}',
        '{"grade": "good"}',
        "External guidance: check the status page.",
        docs=[VPN_DOC],
        web=WEB_RESULT,
    )
    result = ask(build_graph(deps), "Latest Teams outage guidance?")

    assert result["source_used"] == "web_search"
    assert result["citations"][0]["url"] == "https://status.example.com/m365"
    assert web_queries == ["Latest Teams outage guidance?"]


def test_rewrite_loop_retries_with_new_query_then_gives_up():
    deps, kb_queries, web_queries = make_deps(
        '{"route": "kb"}',
        # first pass: no KB docs, so no KB grade call; web graded weak
        '{"grade": "weak"}',
        "pune office floor 9 guest wifi credentials",
        # second pass: web graded weak again, retries exhausted
        '{"grade": "weak"}',
        docs=[],
        web=WEB_RESULT,
        max_retries=1,
    )
    result = ask(build_graph(deps), "Guest Wi-Fi password on floor 9?")

    assert result["source_used"] == "insufficient_evidence"
    assert result["answer"] == prompts.INSUFFICIENT
    assert result["citations"] == []
    assert result["retry_count"] == 1
    assert kb_queries == [
        "Guest Wi-Fi password on floor 9?",
        "pune office floor 9 guest wifi credentials",
    ]
    assert web_queries == kb_queries


def test_unparseable_router_output_defaults_to_kb():
    deps, kb_queries, _ = make_deps(
        "I think this is about VPN stuff",
        '{"grade": "good"}',
        "Answer.",
        docs=[VPN_DOC],
    )
    result = ask(build_graph(deps), "vpn?")

    assert result["route"] == "kb"
    assert kb_queries == ["vpn?"]


def test_router_json_wrapped_in_prose_is_still_parsed():
    deps, kb_queries, _ = make_deps('Sure! {"route": "direct"} Hope that helps.', "Hi!")
    result = ask(build_graph(deps), "hello")

    assert result["source_used"] == "direct"
    assert kb_queries == []


def test_empty_router_reply_is_retried_once(caplog):
    caplog.set_level(logging.WARNING, logger="copilot.graph.nodes")
    deps, kb_queries, web_queries = make_deps("", '{"route": "direct"}', "Happy to help!")
    result = ask(build_graph(deps), "Thanks!")

    assert result["route"] == "direct"
    assert result["source_used"] == "direct"
    assert kb_queries == [] and web_queries == []
    assert "retrying once" in caplog.text
    assert "Unparseable" not in caplog.text


def test_two_empty_router_replies_fall_back_to_kb():
    deps, kb_queries, web_queries = make_deps(
        "",
        "",
        # Reaching the KB answer proves exactly one retry: a second "" sent to
        # the grader would grade weak and push the run to web search.
        '{"grade": "good"}',
        "Answer.",
        docs=[VPN_DOC],
    )
    result = ask(build_graph(deps), "q")

    assert result["route"] == "kb"
    assert result["source_used"] == "private_kb"
    assert kb_queries == ["q"]
    assert web_queries == []


def test_web_search_outage_degrades_to_insufficient():
    def broken_search(query: str) -> dict:
        raise ConnectionError("search is down")

    deps, _, _ = make_deps(
        '{"route": "kb"}',
        "rewritten query",
        docs=[],
        web=broken_search,
        max_retries=1,
    )
    result = ask(build_graph(deps), "Something obscure")

    assert result["source_used"] == "insufficient_evidence"
    assert "Web search → failed" in result["trace"]


def test_empty_rewrite_keeps_previous_query():
    deps, kb_queries, _ = make_deps(
        '{"route": "kb"}',
        '{"grade": "weak"}',
        "   ",
        '{"grade": "weak"}',
        docs=[],
        web=WEB_RESULT,
    )
    ask(build_graph(deps), "original")

    assert kb_queries == ["original", "original"]
