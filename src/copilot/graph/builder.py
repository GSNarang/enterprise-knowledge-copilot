"""Wire the nodes into a LangGraph state machine."""

from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from copilot.graph.deps import CopilotDeps
from copilot.graph.nodes import (
    after_answer,
    after_approval,
    after_kb_grade,
    after_route,
    make_after_web_grade,
    make_nodes,
)
from copilot.graph.state import AgentState, initial_state


class UnknownThread(LookupError):
    """No run exists for this thread ID."""


class NotAwaitingApproval(RuntimeError):
    """The run exists but has no ticket waiting for a decision."""


def build_graph(
    deps: CopilotDeps, checkpointer: BaseCheckpointSaver | None = None
) -> CompiledStateGraph:
    graph = StateGraph(AgentState)
    for name, node in make_nodes(deps).items():
        graph.add_node(name, node)

    graph.add_edge(START, "route_question")
    graph.add_conditional_edges("route_question", after_route)
    graph.add_edge("retrieve_kb", "grade_kb")
    graph.add_conditional_edges("grade_kb", after_kb_grade)
    graph.add_edge("search_web", "grade_web")
    graph.add_conditional_edges("grade_web", make_after_web_grade(deps.settings.max_retries))
    # The corrective loop: a rewritten query goes back through KB retrieval.
    graph.add_edge("rewrite_query", "retrieve_kb")

    for answer_node in ("generate_from_kb", "generate_from_web", "insufficient"):
        graph.add_conditional_edges(answer_node, after_answer)
    graph.add_edge("direct_answer", END)

    graph.add_conditional_edges("request_approval", after_approval)
    graph.add_edge("create_ticket", END)

    # Pausing needs somewhere to keep the paused run, so there is always a checkpointer.
    return graph.compile(checkpointer=checkpointer or InMemorySaver())


def thread_config(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}}


def ask(graph: CompiledStateGraph, question: str, thread_id: str | None = None) -> AgentState:
    """Run one question on its own thread; it may pause with a ticket awaiting approval."""
    return graph.invoke(initial_state(question), thread_config(thread_id or str(uuid4())))


def is_awaiting_approval(graph: CompiledStateGraph, thread_id: str) -> bool:
    return bool(graph.get_state(thread_config(thread_id)).interrupts)


def decide_ticket(graph: CompiledStateGraph, thread_id: str, approved: bool) -> AgentState:
    """Resume a paused run with the person's decision."""
    config = thread_config(thread_id)
    snapshot = graph.get_state(config)
    if not snapshot.values:
        raise UnknownThread(thread_id)
    if snapshot.interrupts:
        return graph.invoke(Command(resume=approved), config)
    if approved and snapshot.next == ("create_ticket",):
        # Approved earlier, but filing failed. Continue from the checkpoint to retry it.
        return graph.invoke(None, config)
    raise NotAwaitingApproval(thread_id)
