"""Wire the nodes into a LangGraph state machine."""

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from copilot.graph.deps import CopilotDeps
from copilot.graph.nodes import after_kb_grade, after_route, make_after_web_grade, make_nodes
from copilot.graph.state import AgentState, initial_state


def build_graph(deps: CopilotDeps) -> CompiledStateGraph:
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

    for terminal in ("generate_from_kb", "generate_from_web", "direct_answer", "insufficient"):
        graph.add_edge(terminal, END)

    return graph.compile()


def ask(graph: CompiledStateGraph, question: str) -> AgentState:
    return graph.invoke(initial_state(question))
