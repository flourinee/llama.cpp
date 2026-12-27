"""Stateless Responses transport for local Chat Completions backends."""

import hashlib
import json
import secrets
import time


def text_content(content):
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, list):
        return "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") in ("input_text", "output_text", "text", "summary_text"))
    raise ValueError("Unsupported text content")


def chat_content(parts):
    if not isinstance(parts, list):
        return text_content(parts)
    content = []
    for part in parts:
        if not isinstance(part, dict):
            raise ValueError("Invalid Responses content part")
        if part.get("type") in ("input_text", "output_text", "text"):
            content.append(dict(type="text", text=part.get("text", "")))
        elif part.get("type") == "input_image" and isinstance(part.get("image_url"), str):
            image = {"url": part["image_url"]}
            if part.get("detail") in ("low", "high", "auto", "original"):
                image["detail"] = part["detail"]
            content.append(dict(type="image_url", image_url=image))
        else:
            raise ValueError("Unsupported Responses content: " + str(part.get("type")))
    return content if any(p["type"] == "image_url" for p in content) else "\n".join(p["text"] for p in content)


class Request:
    def __init__(self, source, defaults):
        if source.get("previous_response_id") or source.get("conversation"):
            raise ValueError("本地 Responses 适配使用完整 input 历史，不支持 previous_response_id 或 conversation。")
        if source.get("background"):
            raise ValueError("Local Responses does not support background execution")
        self.source = source
        self.stream = bool(source.get("stream", False))
        self.tools = {}
        self.web_tool = None
        tool_list = []
        def add_tools(items, namespace=None):
            if not isinstance(items, list):
                raise ValueError("tools must be an array")
            for tool in items:
                kind = tool.get("type")
                if kind == "namespace":
                    if namespace or not isinstance(tool.get("name"), str):
                        raise ValueError("Invalid tool namespace")
                    add_tools(tool.get("tools", []), tool["name"])
                    continue
                if kind in ("web_search", "web_search_preview"):
                    self.web_tool = tool
                    tool = dict(type="function", name="launcher_web_search", description="Search the web using the configured search service. Provide a focused query, or a public URL with what to read. Returns findings and source URLs. Cite source URLs in the answer.", parameters=dict(type="object", properties={"query":{"type":"string"}}, required=["query"], additionalProperties=False))
                elif kind == "tool_search":
                    if tool.get("execution", "client") != "client":
                        raise ValueError("Only client-side deferred tool search is supported")
                    tool = dict(tool, name="launcher_tool_search", parameters=tool.get("parameters") or dict(type="object", properties={"query":{"type":"string"}}, required=["query"]))
                if kind not in ("function", "custom", "web_search", "web_search_preview", "tool_search"):
                    raise ValueError("本地适配尚不支持原生服务端工具 " + str(kind) + "；功能设置未被修改，也未自动回退到其他服务。")
                name = tool.get("name")
                if not isinstance(name, str) or not name:
                    raise ValueError("Tool name is required")
                full = (namespace + "__" if namespace else "") + name
                alias = full if len(full) <= 64 else "codex_" + hashlib.sha256(full.encode()).hexdigest()[:32]
                if alias in self.tools:
                    raise ValueError("Duplicate tool name")
                self.tools[alias] = dict(type="web_search" if kind == "web_search_preview" else kind, name=name, namespace=namespace)
                description = tool.get("description", "")
                if kind == "custom":
                    parameters = dict(type="object", properties={"input": {"type": "string", "description": "The complete raw input for this tool."}}, required=["input"], additionalProperties=False)
                    description += "\nPut the complete tool input in the input string."
                else:
                    parameters = tool.get("parameters") or {"type": "object", "properties": {}}
                tool_list.append(dict(type="function", function=dict(name=alias, description=description, parameters=parameters)))
        add_tools(source.get("tools", []))
        max_output = source.get("max_output_tokens")
        if max_output is None:
            max_output = defaults["max_output"]
        if isinstance(max_output, bool) or not isinstance(max_output, int) or not 1 <= max_output < defaults["context"]:
            raise ValueError("max_output_tokens must be a positive integer smaller than the context window")
        budget = source.get("reasoning_budget_tokens")
        if budget is None:
            budget = defaults["reasoning_budget_tokens"]
        if isinstance(budget, bool) or not isinstance(budget, int) or not 0 <= budget <= 2097152:
            raise ValueError("reasoning_budget_tokens must be an integer from 0 to 2097152 (0: no separate thinking limit)")
        self.body = dict(model=source.get("model") or defaults["model"], messages=[], stream=self.stream,
                         max_tokens=max_output, reasoning_budget_tokens=budget)
        messages = self.body["messages"]
        if source.get("instructions"):
            messages.append(dict(role="system", content=source["instructions"]))
        inputs = source.get("input", [])
        if isinstance(inputs, str):
            inputs = [dict(role="user", content=inputs)]
        if not isinstance(inputs, list):
            raise ValueError("Responses input must be text or an array")
        for item in inputs:
            if isinstance(item, dict) and item.get("type") == "tool_search_output":
                discovered = [t for t in item.get("tools", []) if isinstance(t, dict)]
                for tool in discovered:
                    name = tool.get("name")
                    if name and not any(t["name"] == name for t in self.tools.values()):
                        add_tools([tool])
        for item in inputs:
            if not isinstance(item, dict):
                raise ValueError("Invalid Responses input item")
            kind = item.get("type", "message" if "role" in item else "")
            if kind == "message":
                role = item.get("role", "user")
                if role not in ("user", "assistant", "system", "developer"):
                    raise ValueError("Unsupported input role")
                parts = chat_content(item.get("content", ""))
                messages.append(dict(role="system" if role == "developer" else role, content=parts))
            elif kind in ("function_call", "custom_tool_call"):
                namespace = item.get("namespace")
                alias = next((k for k,v in self.tools.items() if v["name"] == item.get("name") and v["namespace"] == namespace), None)
                if not alias:
                    # Historical calls may refer to a tool no longer offered.
                    alias = (namespace + "__" if namespace else "") + str(item.get("name", ""))
                arguments = json.dumps({"input": item.get("input", "")}, ensure_ascii=False) if kind == "custom_tool_call" else item.get("arguments", "{}")
                if not isinstance(arguments, str):
                    raise ValueError("Function arguments must be a JSON string")
                call = dict(id=item.get("call_id") or item.get("id"), type="function", function=dict(name=alias, arguments=arguments))
                if not call["id"]:
                    raise ValueError("Tool call_id is required")
                if not messages or messages[-1]["role"] != "assistant":
                    messages.append(dict(role="assistant", content=""))
                messages[-1].setdefault("tool_calls", []).append(call)
            elif kind in ("function_call_output", "custom_tool_call_output"):
                if not item.get("call_id"):
                    raise ValueError("Tool output call_id is required")
                messages.append(dict(role="tool", tool_call_id=item["call_id"], content=chat_content(item.get("output"))))
            elif kind == "reasoning":
                # Opaque reasoning is not input to the local model; visible summaries remain available.
                summary = text_content(item.get("summary", []))
                if summary:
                    messages.append(dict(role="assistant", content="", reasoning_content=summary))
            elif kind == "web_search_call":
                messages.append(dict(role="assistant", content="Web lookup: " + json.dumps(item.get("action", {}), ensure_ascii=False)))
            elif kind == "tool_search_call":
                args = item.get("arguments", {})
                call = dict(id=item.get("call_id") or item.get("id"), type="function", function=dict(name="launcher_tool_search", arguments=args if isinstance(args, str) else json.dumps(args)))
                messages.append(dict(role="assistant", content="", tool_calls=[call]))
            elif kind == "tool_search_output":
                messages.append(dict(role="tool", tool_call_id=item.get("call_id"), content=json.dumps(item.get("tools", []), ensure_ascii=False)))
            else:
                raise ValueError("Unsupported Responses input item: " + str(kind))
        if tool_list:
            self.body["tools"] = tool_list
        choice = source.get("tool_choice", "auto")
        if isinstance(choice, dict):
            alias = next((k for k,v in self.tools.items() if (v["type"] == "web_search" and choice.get("type") in ("web_search", "web_search_preview")) or (v["name"] == choice.get("name") and v["namespace"] == choice.get("namespace"))), None)
            if not alias:
                raise ValueError("Unknown tool_choice")
            choice = dict(type="function", function=dict(name=alias))
        elif choice not in ("auto", "none", "required"):
            raise ValueError("Unsupported tool_choice")
        if tool_list:
            self.body["tool_choice"] = choice
            self.body["parallel_tool_calls"] = bool(source.get("parallel_tool_calls", False))
        for key in ("temperature", "top_p"):
            if key in source:
                self.body[key] = source[key]
        effort = (source.get("reasoning") or {}).get("effort", defaults["reasoning"])
        self.body["reasoning_effort"] = {"minimal":"low", "xhigh":"high", "max":"high", "ultra":"high"}.get(effort, effort)
        fmt = (source.get("text") or {}).get("format")
        if fmt and fmt.get("type") != "text":
            if fmt.get("type") != "json_schema":
                raise ValueError("Unsupported Responses text format")
            self.body["response_format"] = dict(type="json_schema", json_schema={k:fmt[k] for k in ("name", "schema", "strict") if k in fmt})
        if self.stream:
            self.body["stream_options"] = {"include_usage": True}


    def tool_alias(self, name):
        if name in self.tools:
            return name
        matches = []
        for alias, tool in self.tools.items():
            names = {tool["name"]}
            if tool["namespace"]:
                names.update(tool["namespace"] + sep + tool["name"] for sep in (".", "__"))
            elif "." in tool["name"]:
                names.add(tool["name"].rsplit(".", 1)[-1])
            if name in names:
                matches.append(alias)
        return matches[0] if len(matches) == 1 else None


class Response:
    def __init__(self, request):
        self.request = request
        self.id = "resp_" + secrets.token_hex(12)
        self.created = int(time.time())
        self.sequence = 0
        self.output = []
        self.text = None
        self.reasoning = None
        self.calls = {}
        self.usage = None
        self.finish_reason = None
        self.sent = False
        self.terminal = False

    def event(self, kind, **value):
        event = dict(type=kind, sequence_number=self.sequence, **value)
        self.sequence += 1
        return event

    def snapshot(self, status="in_progress", error=None):
        return dict(id=self.id, object="response", created_at=self.created, status=status, error=error,
                    incomplete_details={"reason":"max_output_tokens"} if status == "incomplete" else None,
                    model=self.request.body["model"], output=self.output, usage=self.usage, parallel_tool_calls=self.request.body.get("parallel_tool_calls", False))

    def start(self):
        return [self.event("response.created", response=self.snapshot()), self.event("response.in_progress", response=self.snapshot())]

    def add(self, item):
        item["id"] = item.get("id") or "item_" + secrets.token_hex(12)
        item["status"] = "in_progress"
        index = len(self.output)
        self.output.append(item)
        return index, self.event("response.output_item.added", output_index=index, item=dict(item))

    def feed(self, chunk):
        if chunk.get("error"):
            error = chunk["error"]
            raise ValueError(error.get("message", "Upstream error") if isinstance(error, dict) else str(error))
        if isinstance(chunk.get("usage"), dict):
            u = chunk["usage"]
            if isinstance(u.get("prompt_tokens"), int) and isinstance(u.get("completion_tokens"), int):
                self.usage = dict(input_tokens=u["prompt_tokens"], output_tokens=u["completion_tokens"], total_tokens=u["prompt_tokens"]+u["completion_tokens"],
                                  input_tokens_details={"cached_tokens":(u.get("prompt_tokens_details") or {}).get("cached_tokens",0)})
                if "reasoning_tokens" in (u.get("completion_tokens_details") or {}):
                    self.usage["output_tokens_details"] = {"reasoning_tokens":u["completion_tokens_details"]["reasoning_tokens"]}
        choices = chunk.get("choices", [])
        if len(choices) > 1:
            raise ValueError("Local Responses requires one completion choice")
        if not choices:
            return []
        choice = choices[0]
        delta = choice.get("delta", choice.get("message", {}))
        if choice.get("finish_reason"):
            self.finish_reason = choice["finish_reason"]
        events = []
        reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
        if reasoning:
            if self.reasoning is None:
                self.reasoning, event = self.add(dict(type="reasoning", summary=[]))
                events.append(event)
                events.append(self.event("response.reasoning_summary_part.added", item_id=self.output[self.reasoning]["id"], output_index=self.reasoning, summary_index=0, part={"type":"summary_text","text":""}))
                self.output[self.reasoning]["summary"] = [dict(type="summary_text", text="")]
            item = self.output[self.reasoning]
            item["summary"][0]["text"] += reasoning
            events.append(self.event("response.reasoning_summary_text.delta", item_id=item["id"], output_index=self.reasoning, summary_index=0, delta=reasoning))
        content = text_content(delta.get("content"))
        if content:
            if self.text is None:
                self.text, event = self.add(dict(type="message", role="assistant", content=[]))
                events.append(event)
                events.append(self.event("response.content_part.added", item_id=self.output[self.text]["id"], output_index=self.text, content_index=0, part=dict(type="output_text",text="",annotations=[])))
                self.output[self.text]["content"] = [dict(type="output_text",text="",annotations=[])]
            item = self.output[self.text]
            item["content"][0]["text"] += content
            events.append(self.event("response.output_text.delta", item_id=item["id"], output_index=self.text, content_index=0, delta=content))
        for i, call in enumerate(delta.get("tool_calls") or []):
            key = call.get("index", i)
            state = self.calls.setdefault(key, dict(id="", name="", arguments="", output_index=None, emitted=0))
            if call.get("id"):
                state["id"] = call["id"]
            function = call.get("function") or {}
            state["name"] += function.get("name") or ""
            state["arguments"] += function.get("arguments") or ""
            if state["arguments"] or self.finish_reason:
                events.extend(self.tool_events(state))
        return events

    def resolve_call(self, state):
        if state.get("alias") and state["name"] != state["resolved_name"]:
            raise ValueError("Upstream changed a tool name after starting its arguments")
        if not state.get("alias"):
            alias = self.request.tool_alias(state["name"])
            if alias:
                state.update(alias=alias, resolved_name=state["name"])
        return self.request.tools.get(state.get("alias"))

    def tool_events(self, state):
        tool = self.resolve_call(state)
        events = []
        if not tool or tool["type"] == "web_search":
            return events
        if state["output_index"] is None:
            item = dict(type={"custom":"custom_tool_call", "tool_search":"tool_search_call"}.get(tool["type"], "function_call"), name=tool["name"], call_id=state["id"] or "call_"+secrets.token_hex(12))
            if tool["type"] == "tool_search":
                item["execution"] = "client"
            if tool["namespace"]:
                item["namespace"] = tool["namespace"]
            item["input" if tool["type"] == "custom" else "arguments"] = ""
            state["output_index"], event = self.add(item)
            events.append(event)
        if tool["type"] == "function":
            n = state["output_index"]
            item = self.output[n]
            pending = state["arguments"][state["emitted"]:]
            if pending:
                item["arguments"] += pending
                state["emitted"] = len(state["arguments"])
                events.append(self.event("response.function_call_arguments.delta", item_id=item["id"], output_index=n, delta=pending))
        return events

    def hosted_calls(self):
        return [s for s in self.calls.values() if (self.resolve_call(s) or {}).get("type") == "web_search"]

    def round_message(self):
        return dict(role="assistant", content=self.output[self.text]["content"][0]["text"] if self.text is not None else "", tool_calls=[dict(id=s["id"], type="function", function=dict(name=s.get("alias") or s["name"], arguments=s["arguments"])) for s in self.calls.values()])

    def search_start(self, query):
        n, event = self.add(dict(type="web_search_call", action=dict(type="search", query=query, queries=[query])))
        return n, [event, self.event("response.web_search_call.in_progress", output_index=n, item_id=self.output[n]["id"]), self.event("response.web_search_call.searching", output_index=n, item_id=self.output[n]["id"])]

    def search_done(self, n, result, success=True):
        item = self.output[n]
        item["status"] = "completed" if success else "failed"
        events = [self.event("response.web_search_call." + item["status"], output_index=n, item_id=item["id"]), self.event("response.output_item.done", output_index=n, item=dict(item))]
        part = dict(type="output_text", text="网页搜索结果（切换前的服务）：\n" + result, annotations=[])
        i, added = self.add(dict(type="message", role="assistant", channel="commentary", content=[part]))
        events.append(added)
        self.output[i]["status"] = "completed"
        events.append(self.event("response.output_item.done", output_index=i, item=dict(self.output[i])))
        return events

    def complete(self, final=True):
        if self.terminal:
            return []
        if not self.finish_reason:
            raise ValueError("Upstream ended without a completion finish reason")
        events = []
        for state in self.calls.values():
            events.extend(self.tool_events(state))
            if (self.resolve_call(state) or {}).get("type") == "web_search":
                continue
            n = state["output_index"]
            if n is None:
                raise ValueError("Upstream returned an unknown tool: " + state["name"])
            item = self.output[n]
            if item["type"] == "custom_tool_call":
                value = json.loads(state["arguments"])
                if not isinstance(value, dict) or not isinstance(value.get("input"), str):
                    raise ValueError("Custom tool response is missing its input string")
                item["input"] = value["input"]
                events.append(self.event("response.custom_tool_call_input.delta", item_id=item["id"], output_index=n, delta=item["input"]))
                events.append(self.event("response.custom_tool_call_input.done", item_id=item["id"], output_index=n, input=item["input"]))
            elif item["type"] == "tool_search_call":
                item["arguments"] = json.loads(state["arguments"])
            else:
                if not item["arguments"]:
                    item["arguments"] = "{}"
                events.append(self.event("response.function_call_arguments.done", item_id=item["id"], output_index=n, arguments=item["arguments"]))
        for n, item in enumerate(self.output):
            if item["status"] != "in_progress":
                continue
            if item["type"] == "message":
                part = item["content"][0]
                events.append(self.event("response.output_text.done", item_id=item["id"], output_index=n, content_index=0, text=part["text"]))
                events.append(self.event("response.content_part.done", item_id=item["id"], output_index=n, content_index=0, part=part))
            elif item["type"] == "reasoning":
                part = item["summary"][0]
                events.append(self.event("response.reasoning_summary_text.done", item_id=item["id"], output_index=n, summary_index=0, text=part["text"]))
                events.append(self.event("response.reasoning_summary_part.done", item_id=item["id"], output_index=n, summary_index=0, part=part))
            item["status"] = "completed" if self.finish_reason not in ("length", "content_filter") else "incomplete"
            events.append(self.event("response.output_item.done", output_index=n, item=item))
        if not final:
            self.calls = {}
            self.text = self.reasoning = self.finish_reason = None
            return events
        status = "incomplete" if self.finish_reason in ("length", "content_filter") else "completed"
        final = self.snapshot(status)
        if self.finish_reason == "content_filter":
            final["incomplete_details"] = {"reason":"content_filter"}
        events.append(self.event("response." + status, response=final))
        self.terminal = True
        return events

    def failed(self, message):
        self.terminal = True
        return self.event("response.failed", response=self.snapshot("failed", dict(type="server_error", code="local_backend_error", message=message)))
