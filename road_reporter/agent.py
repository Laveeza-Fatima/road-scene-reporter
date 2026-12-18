"""Agents.

LLMAgent: Gemini decides which tools to call, reads their exact results, applies the
alert policy and answers with a level and a confidence. The tool-calling loop is
written by hand (automatic function calling is off) and every step goes in the trace.

RuleAgent: applies the same policy mechanically to the fused positions. It needs
no API key and is the reproducible baseline in the evaluation.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field

from . import config
from .fusion import LEVEL_ORDER, fused_people, policy_level
from .tools import Toolbox


@dataclass
class AgentResult:
    answer: str
    alert_level: str | None
    confidence: str | None
    trace: list[dict] = field(default_factory=list)
    alerts: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"answer": self.answer, "alert_level": self.alert_level, "confidence": self.confidence,
                "trace": self.trace, "alerts": self.alerts}


def system_prompt(tb: Toolbox) -> str:
    lidar = "lidar" in tb.modalities
    sources = ("a front camera running YOLO object detection and a roof LiDAR that measures distances"
               if lidar else "a front camera running YOLO object detection (no LiDAR or other sensor)")
    evidence = ("People's positions are MEASURED by LiDAR when its points hit the person's box "
                "(accurate to about 0.1-0.5 m); otherwise they are only ESTIMATED from the camera box height, "
                "which can be several metres off. Prefer measured positions and say which one you relied on."
                if lidar else
                "People's positions are only ESTIMATED from the camera box height (assuming a 1.7 m tall person), "
                "so they can be several metres off, especially for far, sitting or partly hidden people.")
    return f"""You are the safety reviewer for a self-driving car. You review one ~15 second recording from {sources}.
Coordinates are in the car's frame: x_m = metres ahead of the rear axle, y_m = metres to the left (negative = right).
"The car's path" is the strip straight ahead within {config.PATH_HALF_WIDTH_M:.0f} m of the centre line.

How to work:
- Use the tools. Never invent detections, times or positions: answer only from tool results.
- {evidence}
- A person seen in only one frame may be a false detection; be more confident when the same situation repeats.
- If the evidence is borderline (near a threshold) or thin, say so and lower your confidence.

Alert policy (judge the whole recording by the most serious moment):
{config.ALERT_POLICY}
If the level is medium or high, call send_alert once with a one-sentence message.

Final answer: a short report (who, where, when), then on the LAST line exactly one JSON object:
{{"alert_level": "none|low|medium|high", "confidence": "low|medium|high"}}"""


_JSON = re.compile(r"\{[^{}]*\"alert_level\"[^{}]*\}")


def parse_verdict(text: str) -> tuple[str | None, str | None]:
    for m in reversed(_JSON.findall(text or "")):
        try:
            d = json.loads(m)
        except json.JSONDecodeError:
            continue
        lvl = str(d.get("alert_level", "")).lower()
        if lvl in LEVEL_ORDER:
            return lvl, (str(d.get("confidence", "")).lower() or None)
    return None, None


@dataclass
class ToolCall:
    name: str
    args: dict


@dataclass
class Reply:
    text: str
    calls: list[ToolCall]


class GeminiBackend:
    """Talks to Gemini. start() / send_user() / send_tool_results() keep the conversation history."""

    def __init__(self, model: str = config.GEMINI_MODEL, api_key: str | None = None, min_interval_s: float = 4.5):
        from google import genai
        key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("Set GEMINI_API_KEY (see .env.example) or use --agent rules.")
        self.client = genai.Client(api_key=key)
        self.model = model
        self.min_interval_s = min_interval_s  # stay under free-tier requests-per-minute limits
        self._last = 0.0

    def start(self, system: str, declarations: list[dict]) -> None:
        from google.genai import types
        self.types = types
        self.history: list = []
        self.cfg = types.GenerateContentConfig(
            system_instruction=system, temperature=0.0,
            tools=[types.Tool(function_declarations=[types.FunctionDeclaration(**d) for d in declarations])],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))

    def _generate(self) -> Reply:
        for attempt in range(6):
            wait = self.min_interval_s - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                resp = self.client.models.generate_content(model=self.model, contents=self.history, config=self.cfg)
                break
            except Exception as e:  # rate limits and transient server errors: back off and retry
                if attempt == 5 or not any(s in str(e) for s in ("429", "500", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")):
                    raise
                time.sleep(min(60, 5 * 2 ** attempt))
        content = resp.candidates[0].content
        self.history.append(content)
        calls = [ToolCall(fc.name, dict(fc.args or {})) for fc in (resp.function_calls or [])]
        text = "".join(p.text for p in (content.parts or []) if getattr(p, "text", None))
        return Reply(text, calls)

    def send_user(self, text: str) -> Reply:
        self.history.append(self.types.Content(role="user", parts=[self.types.Part.from_text(text=text)]))
        return self._generate()

    def send_tool_results(self, results: list[tuple[ToolCall, dict]]) -> Reply:
        parts = [self.types.Part.from_function_response(name=c.name, response={"result": r}) for c, r in results]
        self.history.append(self.types.Content(role="user", parts=parts))
        return self._generate()


class LLMAgent:
    """The hand-written tool-calling loop; works with any backend that has the three methods above."""

    def __init__(self, backend, max_steps: int = config.MAX_AGENT_STEPS):
        self.backend = backend
        self.max_steps = max_steps

    def run(self, question: str, tb: Toolbox) -> AgentResult:
        self.backend.start(system_prompt(tb), tb.declarations())
        reply = self.backend.send_user(question)
        trace: list[dict] = []
        for _ in range(self.max_steps):
            if not reply.calls:
                break
            results = []
            for c in reply.calls:
                r = tb.call(c.name, c.args)
                trace.append({"tool": c.name, "args": c.args, "result": r})
                results.append((c, r))
            reply = self.backend.send_tool_results(results)
        else:
            reply = self.backend.send_user("Stop calling tools and give your final answer in the required format.")
        level, conf = parse_verdict(reply.text)
        if level is None:
            fix = self.backend.send_user('Repeat only the final JSON line: {"alert_level": ..., "confidence": ...}')
            level, conf = parse_verdict(fix.text)
        return AgentResult(reply.text.strip(), level, conf, trace, tb.alerts)


class GeminiAgent(LLMAgent):
    def __init__(self, model: str = config.GEMINI_MODEL, **kw):
        super().__init__(GeminiBackend(model), **kw)


class RuleAgent:
    """The policy applied mechanically to fused positions (LiDAR when available, else camera estimate)."""

    def run(self, question: str, tb: Toolbox) -> AgentResult:
        level, when = policy_level(tb.log)
        rows = [r for r in fused_people(tb.log) if r["t"] == when and r["level"] == level] if when is not None else []
        if rows:
            r = min(rows, key=lambda r: r["x_m"])
            report = (f"Person {r['x_m']:.1f} m ahead, {abs(r['y_m']):.1f} m {'left' if r['y_m'] >= 0 else 'right'} "
                      f"at t={when}s ({r['position_from'].replace('_', ' ')}).")
        else:
            report = "No pedestrian or cyclist within 40 m ahead."
        if LEVEL_ORDER[level] >= LEVEL_ORDER["medium"]:
            tb.send_alert(level, report)
        conf = "high" if not rows or rows[0]["position_from"] == "lidar" else "medium"
        return AgentResult(f"{report}\n{json.dumps({'alert_level': level, 'confidence': conf})}",
                           level, conf, [{"tool": "policy", "args": {}, "result": report}], tb.alerts)
