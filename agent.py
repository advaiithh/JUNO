"""
JUNO agent core - a small, dependency-free LLM agent on top of Ollama tool calling.

    user text
       |
       v
  [LLM + tool schemas] --tool_calls--> [guard] --ok--> [execute tool] --result--+
       ^                                   |                                    |
       |                                blocked -> "not applicable" message     |
       +--------------------------- tool results appended to the chat <---------+
       |
   final answer (no more tool calls, or max_steps reached)

Why the guard: small local models over-use tools (in testing llama3.2:3b answered
"Who wrote Hamlet?" by calling get_time). Each tool declares the kind of request it is
for; a call that doesn't match is refused and the model is told to answer directly.
Every step is recorded (tool, arguments, result, milliseconds) so the UI and the
evaluation harness can show exactly what the agent did.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable

import requests


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict                        # JSON schema of the arguments
    func: Callable[..., object]             # returns something JSON-serialisable
    applies_to: object = None               # regex, or a function(text) -> bool: when the tool may run
    side_effect: bool = False               # changes something outside JUNO (opens apps, writes files)
    force_when: str | None = None           # strict regex: the request can ONLY be answered with this
                                            # tool (battery level, volume...). If the model skips it,
                                            # the agent retries once offering just this tool.

    def schema(self) -> dict:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}

    def allowed_for(self, user_text: str) -> bool:
        if self.applies_to is None:
            return True
        if callable(self.applies_to):
            return bool(self.applies_to(user_text))
        return re.search(self.applies_to, user_text, re.I) is not None


@dataclass
class Step:
    tool: str
    arguments: dict
    result: object
    ms: int
    blocked: bool = False


@dataclass
class AgentResult:
    reply: str
    steps: list[Step] = field(default_factory=list)
    llm_calls: int = 0
    seconds: float = 0.0

    def trace(self) -> list[dict]:
        return [{"tool": s.tool, "arguments": s.arguments, "result": s.result, "ms": s.ms, "blocked": s.blocked}
                for s in self.steps]


def looks_like_tool_call(text: str) -> bool:
    t = text.strip()
    return t.startswith("{") and ('"name"' in t or '"function"' in t or '"parameters"' in t)


class Agent:
    def __init__(self, tools: list[Tool], model: str, host: str = "http://127.0.0.1:11434",
                 system_prompt: str = "", options: dict | None = None, keep_alive: str = "60m",
                 max_steps: int = 4, use_guards: bool = True):
        self.tools = {t.name: t for t in tools}
        self.model, self.url = model, f"{host}/api/chat"
        # Low temperature: tool choice was inconsistent at 0.5 (the same request sometimes
        # called both tools, sometimes one). Temperature does not make Ollama reload the model.
        options = dict(options or {})
        options["temperature"] = min(options.get("temperature", 0.2), 0.2)
        self.system_prompt, self.options, self.keep_alive = system_prompt, options, keep_alive
        self.max_steps, self.use_guards = max_steps, use_guards
        self.http = requests.Session()

    def _chat(self, messages, with_tools=True, tokens=120, offered=None):
        body = {"model": self.model, "messages": messages, "stream": False, "keep_alive": self.keep_alive,
                "options": {**self.options, "num_predict": tokens}}
        if with_tools:
            body["tools"] = [t.schema() for t in (offered if offered is not None else self.tools.values())]
        r = self.http.post(self.url, json=body, timeout=120)
        r.raise_for_status()
        return r.json()["message"]

    def run(self, user_text: str, history: list[dict] | None = None, extra_system: str = "",
            use_tools: bool = True) -> AgentResult:
        t0 = time.time()
        system = self.system_prompt + (" " + extra_system if extra_system else "")
        messages = [{"role": "system", "content": system}, *(history or []), {"role": "user", "content": user_text}]
        result = AgentResult(reply="")
        # Dynamic tool selection: offer only the tools whose guard matches this request. General
        # questions get no tools at all (one fast call, no chance of a wrong tool), and the prompt
        # stays short even with 22 tools registered.
        offered = [t for t in self.tools.values() if not self.use_guards or t.allowed_for(user_text)]
        offered = offered if use_tools else []
        result.reply = self._tool_loop(messages, user_text, offered, result)

        # Safety net: a few requests cannot be answered without real data ("how much battery do I
        # have?"). A 3B model sometimes skips the tool and invents an answer; found while testing the
        # desktop app. Re-ask once, offering only the tool(s) that request clearly needs.
        forced = [t for t in offered if self.use_guards and t.force_when
                  and re.search(t.force_when, user_text, re.I)]
        if forced and not any(not st.blocked for st in result.steps):
            names = " or ".join(t.name for t in forced)
            messages.append({"role": "user", "content": f"Do not guess: call the {names} tool now to get the "
                                                        "real information, then answer me."})
            result.reply = self._tool_loop(messages, user_text, forced, result)

        if not result.reply or looks_like_tool_call(result.reply):
            # Small models sometimes write a (made-up) tool call as plain text instead of an
            # answer - e.g. '{"name": "wikipedia", ...}' for "What is photosynthesis?".
            messages.append({"role": "user", "content": "Answer my question directly in plain spoken sentences."})
            msg = self._chat(messages, with_tools=False)
            result.llm_calls += 1
            result.reply = (msg.get("content") or "").strip()
        result.seconds = round(time.time() - t0, 2)
        return result

    def _tool_loop(self, messages, user_text, offered, result: AgentResult) -> str:
        """LLM <-> tools until the model answers without a tool call (or max_steps)."""
        for _ in range(self.max_steps):
            msg = self._chat(messages, with_tools=bool(offered), offered=offered)
            result.llm_calls += 1
            calls = msg.get("tool_calls") or []
            if not calls:
                return (msg.get("content") or "").strip()
            messages.append({"role": "assistant", "content": msg.get("content", ""), "tool_calls": calls})
            for call in calls:
                name = call["function"]["name"]
                args = call["function"].get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                messages.append({"role": "tool", "tool_name": name,
                                 "content": json.dumps(self._execute(name, args, user_text, result), default=str)})
        # Ran out of steps: ask for a final answer without tools
        msg = self._chat(messages, with_tools=False)
        result.llm_calls += 1
        return (msg.get("content") or "").strip()

    def _execute(self, name, args, user_text, result: AgentResult):
        t = time.time()
        tool = self.tools.get(name)
        if tool is None:
            out, blocked = {"error": f"unknown tool {name}"}, True
        elif self.use_guards and not tool.allowed_for(user_text):
            out, blocked = {"error": "This tool does not apply to the user's request. "
                                     "Answer the user directly from your own knowledge."}, True
        else:
            try:
                out, blocked = tool.func(**args), False
            except TypeError as e:
                out, blocked = {"error": f"bad arguments: {e}"}, False
            except Exception as e:                      # a failing tool must not crash the agent
                out, blocked = {"error": str(e)}, False
        result.steps.append(Step(name, args, out, int((time.time() - t) * 1000), blocked))
        return out
