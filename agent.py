"""
JUNO agent core - a small, dependency-free, *streaming* LLM agent on top of Ollama tool calling.

    user text
       |
       +--> reflex skills (skills.py) ------ known command ------+   0 LLM calls
       |                                                         |
       +--> LLM + only the relevant tool schemas                 |
               |  tool_calls                                      v
               +--> guard --> [confirm?] --> run tool --> reply from the tool's own template
               |                                  (an LLM call is only needed when the answer
               +--> plain text answer, streamed token by token   must be written, e.g. a summary)

Design points
  * Guards: small local models over-use tools ("Who wrote Hamlet?" -> get_time), so each tool
    declares which requests it applies to; only matching tools are offered to the model.
  * Safety net (force_when): requests that cannot be answered without real data ("how much
    battery do I have?") must call the tool - if the model skips it, it is re-asked once.
  * Human in the loop: risky tools (lock the PC, close an app...) declare `confirm`; the agent
    asks first and only runs the tool after an explicit yes.
  * Speed: tool results are turned into spoken replies by templates (Tool.speak), so a tool
    request normally needs ONE model call (or none, via reflex skills) instead of two.
  * Everything is an event stream (route, tool_start, tool_end, confirm, text, done) so the UI can
    show the agent thinking and the server can speak the first sentence while the rest is written.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, Iterator

import requests


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict                        # JSON schema of the arguments
    func: Callable[..., object]             # returns something JSON-serialisable
    applies_to: object = None               # regex, or a function(text) -> bool: when the tool may run
    side_effect: bool = False               # changes something outside JUNO (opens apps, writes files)
    force_when: str | None = None           # strict regex: only this tool can answer (battery, volume...)
    speak: Callable[[dict, object], str] | None = None    # (arguments, result) -> spoken reply
    confirm: Callable[[dict], str] | None = None          # (arguments) -> question to ask before running
    icon: str = "🛠"
    skip_if_followed_by: tuple = ()                       # don't announce this step when one of these tools follows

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
    pending: bool = False
    icon: str = "🛠"


@dataclass
class Pending:
    id: str
    tool: str
    arguments: dict
    prompt: str
    created: float = field(default_factory=time.time)


@dataclass
class AgentResult:
    reply: str
    steps: list[Step] = field(default_factory=list)
    llm_calls: int = 0
    seconds: float = 0.0
    route: str = "chat"

    def trace(self) -> list[dict]:
        return [{"tool": s.tool, "arguments": s.arguments, "result": s.result, "ms": s.ms, "blocked": s.blocked,
                 "pending": s.pending, "icon": s.icon} for s in self.steps]


def looks_like_tool_call(text: str) -> bool:
    t = text.strip()
    return t.startswith("{") and ('"name"' in t or '"function"' in t or '"parameters"' in t)


_CHAIN_HINT = re.compile(r"\b(and then|then|after that|afterwards|next|once (that'?s|it'?s) done)\b", re.I)
PENDING_SECONDS = 90


class Agent:
    def __init__(self, tools: list[Tool], model: str, host: str = "http://127.0.0.1:11434",
                 system_prompt: str = "", options: dict | None = None, keep_alive: str = "60m",
                 max_steps: int = 4, use_guards: bool = True):
        self.tools = {t.name: t for t in tools}
        self.model, self.url = model, f"{host}/api/chat"
        # Low temperature: tool choice was inconsistent at 0.5. Temperature does not make Ollama reload.
        options = dict(options or {})
        options["temperature"] = min(options.get("temperature", 0.2), 0.2)
        self.system_prompt, self.options, self.keep_alive = system_prompt, options, keep_alive
        self.max_steps, self.use_guards = max_steps, use_guards
        self.http = requests.Session()
        self.pending: Pending | None = None

    # ── LLM access ────────────────────────────────────────────────────────────
    def _chat_stream(self, messages, offered=None, tokens=120, stream_text=True):
        """One model call, streamed. Yields {"type": "text", "delta"} while the model writes a plain
        answer and RETURNS {"content", "tool_calls"}. Text that starts with '{' is held back (small
        models sometimes write a tool call as text). With stream_text=False nothing is yielded."""
        body = {"model": self.model, "messages": messages, "stream": True, "keep_alive": self.keep_alive,
                "options": {**self.options, "num_predict": tokens}}
        if offered:
            body["tools"] = [t.schema() for t in offered]
        content, calls, started, held = "", [], False, False
        with self.http.post(self.url, json=body, stream=True, timeout=(5, 120)) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                d = json.loads(line)
                m = d.get("message") or {}
                if m.get("tool_calls"):
                    calls.extend(m["tool_calls"])
                delta = m.get("content") or ""
                if delta:
                    if not started:
                        started, held = True, delta.lstrip().startswith("{")
                    content += delta
                    if stream_text and not held:
                        yield {"type": "text", "delta": delta}
                if d.get("done"):
                    break
        return {"content": content.strip(), "tool_calls": calls, "held": held, "streamed": stream_text and not held}

    # ── the event stream ──────────────────────────────────────────────────────
    def stream(self, user_text: str, history: list[dict] | None = None, extra_system: str = "",
               use_tools: bool = True, calls: list[tuple[str, dict]] | None = None,
               tokens: int = 100) -> Iterator[dict]:
        """Yield events: route, tool_start, tool_end, confirm, text, done.
        `calls` = tool calls already decided by a reflex skill (no LLM is used to choose them)."""
        t0 = time.time()
        result = AgentResult(reply="")
        system = self.system_prompt + (" " + extra_system if extra_system else "")
        messages = [{"role": "system", "content": system}, *(history or []), {"role": "user", "content": user_text}]
        reply_parts: list[str] = []

        def emit_text(t):                      # remember what was said, and tell the caller
            reply_parts.append(t)
            return {"type": "text", "delta": t}

        if calls is not None:                                              # ── reflex route ──
            result.route = "reflex"
            yield {"type": "route", "route": "reflex"}
            batch = yield from self._exec_calls([{"function": {"name": n, "arguments": a}} for n, a in calls],
                                                user_text, result)
            text = self.pending.prompt if self.pending else self._finish_text(batch)
            if text:
                yield emit_text(text)
            return self._done(result, reply_parts, t0)

        offered =[t for t in self.tools.values() if use_tools and (not self.use_guards or t.allowed_for(user_text))]
        forced = [t for t in offered if self.use_guards and t.force_when and re.search(t.force_when, user_text, re.I)]
        result.route = "agent" if offered else "chat"
        yield {"type": "route", "route": result.route}

        used_tool = False
        for step_no in range(self.max_steps):
            # Don't stream the first answer when a tool is mandatory: if the model skips the tool,
            # its text must not be spoken (it would be a guess).
            final = yield from self._chat_stream(messages, offered or None, tokens,
                                                 stream_text=not (forced and not used_tool))
            result.llm_calls += 1
            tool_calls = final["tool_calls"]
            if not tool_calls:
                text = final["content"]
                if forced and not used_tool:
                    # Safety net: re-ask once, offering only the tool(s) this request clearly needs.
                    names = " or ".join(t.name for t in forced)
                    messages.append({"role": "user", "content": f"Do not guess: call the {names} tool now to "
                                                                "get the real information, then answer me."})
                    offered, forced = forced, []
                    continue
                if (not text) or looks_like_tool_call(text):
                    messages.append({"role": "user", "content": "Answer my question directly in plain spoken sentences."})
                    final = yield from self._chat_stream(messages, None, tokens)
                    result.llm_calls += 1
                    text = final["content"]
                    if not final["streamed"] and text:
                        yield emit_text(text)
                    else:
                        reply_parts.append(text)
                elif final["held"] or not final["streamed"]:
                    yield emit_text(text)                 # a held (non-tool) answer: say it now
                else:
                    reply_parts.append(text)              # already streamed live
                return self._done(result, reply_parts, t0)

            used_tool = True
            messages.append({"role": "assistant", "content": final["content"], "tool_calls": tool_calls})
            batch = yield from self._exec_calls(tool_calls, user_text, result, messages)
            if self.pending:                                              # waiting for the user's yes/no
                yield emit_text(self.pending.prompt)
                return self._done(result, reply_parts, t0)
            text = None if _CHAIN_HINT.search(user_text) else self._finish_text(batch)
            if text:                                                      # fast finish: no 2nd LLM call
                yield emit_text(text)
                return self._done(result, reply_parts, t0)
            # otherwise let the model see the results (summaries, chained requests, blocked tools)
            offered = offered if _CHAIN_HINT.search(user_text) else None

        final = yield from self._chat_stream(messages, None, tokens)      # out of steps: just answer
        result.llm_calls += 1
        if not final["streamed"] and final["content"]:
            yield emit_text(final["content"])
        else:
            reply_parts.append(final["content"])
        return self._done(result, reply_parts, t0)

    def run(self, user_text: str, history=None, extra_system: str = "", use_tools: bool = True,
            calls=None, tokens: int = 100) -> AgentResult:
        """Blocking version: consume the stream and return the AgentResult."""
        gen = self.stream(user_text, history, extra_system, use_tools, calls, tokens)
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            return stop.value

    # ── confirmation ──────────────────────────────────────────────────────────
    def pending_expired(self) -> bool:
        return bool(self.pending and time.time() - self.pending.created > PENDING_SECONDS)

    def resolve_pending(self, approve: bool) -> Iterator[dict]:
        """Run (approve=True) or drop (approve=False) the action waiting for confirmation."""
        t0 = time.time()
        result = AgentResult(reply="", route="confirm")
        pend, self.pending = self.pending, None
        yield {"type": "route", "route": "confirm"}
        if pend is None or time.time() - pend.created > PENDING_SECONDS:
            yield {"type": "text", "delta": "There's nothing waiting for confirmation."}
            result.reply = "There's nothing waiting for confirmation."
            return result
        if not approve:
            text = "Okay, I won't do that."
            yield {"type": "text", "delta": text}
            result.reply = text
            return result
        batch = yield from self._exec_calls([{"function": {"name": pend.tool, "arguments": pend.arguments}}],
                                            "", result, confirmed=True)
        text = self._finish_text(batch) or "Done."
        yield {"type": "text", "delta": text}
        return self._done(result, [text], t0)

    # ── internals ─────────────────────────────────────────────────────────────
    def _done(self, result: AgentResult, parts: list[str], t0: float) -> AgentResult:
        result.reply = " ".join(p.strip() for p in parts if p and p.strip())
        result.seconds = round(time.time() - t0, 2)
        return result

    def _exec_calls(self, tool_calls, user_text, result: AgentResult, messages=None, confirmed=False):
        """Run a batch of tool calls, yielding tool_start/tool_end/confirm events. Returns the steps."""
        batch: list[Step] = []
        for call in tool_calls:
            name = call["function"]["name"]
            args = call["function"].get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            tool = self.tools.get(name)
            icon = tool.icon if tool else "🛠"
            yield {"type": "tool_start", "tool": name, "arguments": args, "icon": icon}
            step = self._execute(name, args, user_text, confirmed)
            result.steps.append(step)
            batch.append(step)
            if step.pending:
                yield {"type": "confirm", "id": self.pending.id, "tool": name, "arguments": args,
                       "prompt": self.pending.prompt, "icon": icon}
            yield {"type": "tool_end", "tool": name, "arguments": args, "result": step.result, "ms": step.ms,
                   "blocked": step.blocked, "pending": step.pending, "icon": icon}
            if messages is not None:
                messages.append({"role": "tool", "tool_name": name, "content": json.dumps(step.result, default=str)})
        return batch

    def _execute(self, name, args, user_text, confirmed=False) -> Step:
        t = time.time()
        tool = self.tools.get(name)
        pending = blocked = False
        if tool is None:
            out, blocked = {"error": f"unknown tool {name}"}, True
        elif self.use_guards and user_text and not tool.allowed_for(user_text):
            out, blocked = {"error": "This tool does not apply to the user's request. "
                                     "Answer the user directly from your own knowledge."}, True
        elif tool.confirm and not confirmed:
            self.pending = Pending(uuid.uuid4().hex[:8], name, args, tool.confirm(args))
            out, pending = {"waiting_for": "confirmation", "question": self.pending.prompt}, True
        else:
            try:
                out = tool.func(**args)
            except TypeError as e:
                out = {"error": f"bad arguments: {e}"}
            except Exception as e:                      # a failing tool must not crash the agent
                out = {"error": str(e)}
        return Step(name, args, out, int((time.time() - t) * 1000), blocked, pending, tool.icon if tool else "🛠")

    def _finish_text(self, steps: list[Step]) -> str | None:
        """The spoken reply for a batch of tool steps, from the tools' own templates.
        None means 'an LLM must write the answer' (blocked tool, summary needed, no template)."""
        parts = []
        for i, s in enumerate(steps):
            tool = self.tools.get(s.tool)
            if s.blocked or tool is None:
                return None
            if tool.skip_if_followed_by and any(later.tool in tool.skip_if_followed_by for later in steps[i + 1:]):
                continue                                  # e.g. "found 3 files" before "opening it"
            if isinstance(s.result, dict) and s.result.get("error"):
                parts.append(f"Sorry, that didn't work: {s.result['error']}")
            elif tool.speak is None:
                return None
            else:
                try:
                    parts.append(tool.speak(s.arguments, s.result))
                except Exception:
                    return None
        return " ".join(p for p in parts if p) or None
