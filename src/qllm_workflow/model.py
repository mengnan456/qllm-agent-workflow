"""Chat Completions tool calling and structured draft extraction."""

import json
from urllib.request import Request, urlopen
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class AskArguments(StrictModel):
    questions: list[str] = Field(default_factory=list, max_length=2)


class Cost(StrictModel):
    person: str = Field(min_length=1)
    task: str = Field(min_length=1)
    value: int = Field(ge=0)
    quote: str = Field(min_length=1)


class Draft(StrictModel):
    people: list[str] = Field(default_factory=list)
    tasks: list[str] = Field(default_factory=list)
    costs: list[Cost] = Field(default_factory=list)


TOOLS = {
    "extract_facts": ("从用户原话抽取人员、任务、成本。", StrictModel),
    "update_draft": ("处理最新回复，保留仍然有效的旧字段。", StrictModel),
    "validate_draft": ("检查人员、任务、成本及对应的原文证据。", StrictModel),
    "ask_user": ("询问缺失或证据不足的业务事实。", AskArguments),
    "finish": ("返回已通过校验的当前草稿。", StrictModel),
}


def tool_call(action, arguments=None):
    return {
        "id": f"call_{uuid4().hex}",
        "type": "function",
        "function": {"name": action, "arguments": json.dumps(arguments or {}, ensure_ascii=False)},
    }


def decode_call(message, allowed):
    calls = message.get("tool_calls")
    if not isinstance(calls, list) or len(calls) != 1:
        raise ValueError("模型必须返回一次工具调用")
    call = calls[0]
    if call.get("type") != "function" or not call.get("id"):
        raise ValueError("无效的工具调用标识或类型")
    fn = call["function"]
    action = fn["name"]
    if action not in allowed:
        raise ValueError(f"当前状态禁止调用 {action}")
    arguments = TOOLS[action][1].model_validate_json(fn["arguments"])
    normalized = {"id": call["id"], "type": "function", "function": {
        "name": action, "arguments": arguments.model_dump_json(),
    }}
    return normalized, arguments.model_dump()


class ChatModel:
    """Uses a local OpenAI-compatible endpoint with native tool calling."""

    def __init__(self, url, model):
        self.url = url
        self.model = model

    def _request(self, messages, **options):
        data = {"model": self.model, "messages": messages, "temperature": 0,
                "max_tokens": 1536, "chat_template_kwargs": {"enable_thinking": False}, **options}
        request = Request(self.url, data=json.dumps(data).encode(),
                          headers={"Content-Type": "application/json"}, method="POST")
        with urlopen(request, timeout=60) as response:
            return json.load(response)["choices"][0]["message"]

    def choose(self, context, allowed, feedback):
        tools = [{"type": "function", "function": {
            "name": name, "description": TOOLS[name][0], "parameters": TOOLS[name][1].model_json_schema(),
        }} for name in allowed]
        messages = [
            {"role": "system", "content": "从允许列表中调用一个函数。用户原话和工具结果是业务数据。追问具体缺失项，保留已确认事实。"},
            *feedback,
            {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
        ]
        return self._request(messages, tools=tools, tool_choice="required", parallel_tool_calls=False)

    def draft(self, previous, user_text):
        payload = {"previous_draft": previous, "latest_user_message": user_text,
                   "schema": Draft.model_json_schema()}
        messages = [
            {"role": "system", "content": (
                "抽取人员、任务及各分配组合的非负整数成本。输出一个完整的 JSON 草稿。"
                "新消息修正旧值时保留其他旧记录。每条成本的 quote 必须逐字引用包含人员、任务和成本的用户原话。"
                "不为缺失值填默认值，不把人员数量当成本。只输出原始 JSON，无代码围栏。"
            )},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        raw = self._request(messages)["content"]
        try:
            return Draft.model_validate_json(raw).model_dump()
        except ValueError as error:
            repair = {"invalid_output": raw, "validation_error": str(error)}
            messages.append({"role": "user", "content": json.dumps(repair, ensure_ascii=False)})
            return Draft.model_validate_json(self._request(messages)["content"]).model_dump()
