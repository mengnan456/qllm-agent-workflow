"""Run the reproducible fixture or connect a local Qwen service."""

import argparse
import json
from uuid import uuid4

from langgraph.types import Command

from .model import ChatModel, Cost, Draft, tool_call
from .workflow import build_graph

FIRST = "甲和乙负责盘点和配送。甲做盘点花5元。"
REPLY = "甲做盘点改为3元。甲做配送花8元。乙做盘点花6元。乙做配送花4元。"


class FixtureModel:
    """Known input/output pairs make the smoke test independent of inference."""

    def choose(self, context, allowed, feedback):
        action, = allowed
        return {"tool_calls": [tool_call(action)]}

    def draft(self, previous, user_text):
        rows = {
            FIRST: [("甲", "盘点", 5, "甲做盘点花5元")],
            REPLY: [("甲", "盘点", 3, "甲做盘点改为3元"), ("甲", "配送", 8, "甲做配送花8元"),
                    ("乙", "盘点", 6, "乙做盘点花6元"), ("乙", "配送", 4, "乙做配送花4元")],
        }
        return Draft(people=["甲", "乙"], tasks=["盘点", "配送"],
                     costs=[Cost(person=p, task=t, value=v, quote=q)
                            for p, t, v, q in rows[user_text]]).model_dump()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", help="Local chat completions endpoint")
    parser.add_argument("--model", default="qwen3-32b-awq")
    parser.add_argument("--input", help="Initial Chinese business request for live mode")
    args = parser.parse_args()
    if args.input and not args.api_url:
        parser.error("--input requires --api-url")
    graph = build_graph(ChatModel(args.api_url, args.model) if args.api_url else FixtureModel())
    config = {"configurable": {"thread_id": uuid4().hex}, "recursion_limit": 80}
    user_text = args.input or FIRST
    print(f"用户：{user_text}")
    result = graph.invoke({"user_messages": [user_text], "input_version": 1, "status": "working"}, config)
    while pending := result.get("__interrupt__"):
        print("追问：" + " / ".join(pending[0].value["questions"]))
        answer = input("补充：") if args.api_url else REPLY
        if not args.api_url:
            print(f"用户：{answer}")
        result = graph.invoke(Command(resume=answer), config)
    print(json.dumps({key: result.get(key) for key in
                      ("status", "draft_revision", "validated_revision", "draft")},
                     ensure_ascii=False, indent=2))
    return 0 if result["status"] == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
