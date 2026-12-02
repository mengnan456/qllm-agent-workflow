"""LangGraph state, guarded tool execution, and human interruption."""

import json
import re
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .model import Draft, decode_call


class State(TypedDict, total=False):
    user_messages: list[str]
    input_version: int
    consumed_input_version: int
    draft: dict
    draft_revision: int
    validated_revision: int
    missing_fields: list[str]
    questions: list[str]
    selected_call: dict
    selected_arguments: dict
    feedback: list[dict]
    steps: int
    status: str


def unprocessed(state):
    return state["input_version"] > state.get("consumed_input_version", 0)


def allowed_actions(state):
    if unprocessed(state):
        return ["update_draft"] if state.get("draft_revision") else ["extract_facts"]
    if "missing_fields" not in state:
        return ["validate_draft"]
    if state["missing_fields"]:
        return ["ask_user"]
    if state.get("validated_revision", -1) == state.get("draft_revision", 0):
        return ["finish"]
    return ["validate_draft"]


def review(draft, user_messages):
    """Check the demo's full cost table and simple per-row quote evidence."""
    missing = []
    if not draft.people or len(set(draft.people)) != len(draft.people):
        missing.append("有效且不重复的人员名单")
    if not draft.tasks or len(set(draft.tasks)) != len(draft.tasks):
        missing.append("有效且不重复的任务列表")
    expected = {(person, task) for person in draft.people for task in draft.tasks}
    seen = set()
    used_quotes = set()
    for cost in draft.costs:
        key = cost.person, cost.task
        cost_mention = re.search(
            rf"(?:成本(?:是|为)?|花|要|改(?:为|成))\s*{cost.value}\s*(?:元|块钱)(?!\d)", cost.quote
        )
        evidence = (any(cost.quote in text for text in user_messages)
                    and cost.person in cost.quote and cost.task in cost.quote and cost_mention)
        if key not in expected or key in seen or cost.quote in used_quotes or not evidence:
            missing.append(f"{cost.person} / {cost.task} 的成本或原文依据")
        seen.add(key)
        used_quotes.add(cost.quote)
    for person, task in sorted(expected - seen):
        missing.append(f"{person}做{task}的成本")
    return list(dict.fromkeys(missing))


def build_graph(model, checkpointer=None):
    builder = StateGraph(State)

    def decide(state):
        if state.get("steps", 0) >= 24:
            return {"status": "budget_exhausted"}
        allowed = allowed_actions(state)
        context = {
            "recent_user_messages": state["user_messages"][-4:],
            "draft": state.get("draft", {}),
            "revision": state.get("draft_revision", 0),
            "missing_fields": state.get("missing_fields", []),
        }
        try:
            call, arguments = decode_call(model.choose(context, allowed, state.get("feedback", [])), allowed)
        except (ValueError, KeyError, TypeError):
            return {"status": "invalid_tool_call"}
        return {"selected_call": call, "selected_arguments": arguments,
                "steps": state.get("steps", 0) + 1}

    def execute_tool(state):
        call = state["selected_call"]
        action = call["function"]["name"]
        if action not in allowed_actions(state):
            return {"status": "invalid_tool_call"}
        updates = {}
        if action in {"extract_facts", "update_draft"}:
            try:
                draft = model.draft(state.get("draft", {}), state["user_messages"][-1])
            except ValueError:
                return {"status": "invalid_draft"}
            revision = state.get("draft_revision", 0) + 1
            updates = {"draft": draft, "draft_revision": revision, "validated_revision": -1,
                       "consumed_input_version": state["input_version"], "missing_fields": []}
            observation = {"status": "updated", "draft_revision": revision}
        elif action == "validate_draft":
            missing = review(Draft.model_validate(state["draft"]), state["user_messages"])
            checked = -1 if missing else state["draft_revision"]
            updates = {"missing_fields": missing, "validated_revision": checked}
            observation = {"validated_revision": checked, "missing_fields": missing}
        elif action == "ask_user":
            questions = [q.strip() for q in state["selected_arguments"]["questions"] if q.strip()]
            if not questions:
                questions = ["请补充：" + "、".join(state["missing_fields"])]
            updates = {"questions": questions, "status": "waiting"}
            observation = {"status": "waiting", "questions": questions}
        else:
            # Recheck the handoff contract at execution time.
            if unprocessed(state) or state["validated_revision"] != state["draft_revision"]:
                return {"status": "stale_draft"}
            updates = {"status": "ready"}
            observation = {"status": "ready", "revision": state["draft_revision"]}
        return {**updates, "feedback": [
            {"role": "assistant", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"],
             "content": json.dumps(observation, ensure_ascii=False)},
        ]}

    def wait_for_human(state):
        answer = interrupt({"questions": state["questions"], "revision": state["draft_revision"]})
        if not isinstance(answer, str) or not answer.strip():
            return {"status": "invalid_reply"}
        return {"user_messages": [*state["user_messages"], answer],
                "input_version": state["input_version"] + 1, "status": "working"}

    builder.add_node("decide", decide)
    builder.add_node("execute_tool", execute_tool)
    builder.add_node("wait_for_human", wait_for_human)
    builder.add_edge(START, "decide")
    builder.add_conditional_edges("decide", lambda state: state["status"] == "working",
                                  {True: "execute_tool", False: END})
    builder.add_conditional_edges("execute_tool", lambda state: state["status"],
                                  {"working": "decide", "waiting": "wait_for_human",
                                   "ready": END, "invalid_tool_call": END, "invalid_draft": END,
                                   "stale_draft": END})
    builder.add_conditional_edges("wait_for_human", lambda state: state["status"],
                                  {"working": "decide", "invalid_reply": END})
    return builder.compile(checkpointer=InMemorySaver() if checkpointer is None else checkpointer)
