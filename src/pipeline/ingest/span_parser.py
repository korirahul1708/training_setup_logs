"""
OpenTelemetry span parser.

Parses JSONL files containing OTel-style spans and groups them into Sessions
by traceId.
"""
from __future__ import annotations

import json
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

from pipeline.schema import Event, EventType, Session

# ---------------------------------------------------------------------------
# Span-name → event-type mapping
# ---------------------------------------------------------------------------

_LLM_SPAN_NAMES = {"llm.call", "chat.completion", "llm.completion", "llm.generate"}
_TOOL_SPAN_NAMES = {"tool.call", "function.call", "tool.invoke", "function.invoke"}
_ERROR_SPAN_NAMES = {"error", "exception"}


def _classify_span(name: str) -> str:
    """Return 'llm', 'tool', 'error', or 'unknown'."""
    name_lower = name.lower()
    if any(name_lower == s or name_lower.startswith(s + ".") for s in _LLM_SPAN_NAMES):
        return "llm"
    for s in _LLM_SPAN_NAMES:
        if name_lower == s:
            return "llm"
    if name_lower in _LLM_SPAN_NAMES:
        return "llm"
    if name_lower in _TOOL_SPAN_NAMES:
        return "tool"
    if "tool" in name_lower or "function" in name_lower:
        return "tool"
    if name_lower in _ERROR_SPAN_NAMES or "error" in name_lower or "exception" in name_lower:
        return "error"
    if "llm" in name_lower or "chat" in name_lower or "completion" in name_lower:
        return "llm"
    return "unknown"


def _attr(span: dict[str, Any], *keys: str) -> Any:
    """Fetch first matching key from span attributes."""
    attrs = span.get("attributes", {})
    for k in keys:
        if k in attrs:
            return attrs[k]
    return None


def _parse_span(
    span: dict[str, Any],
    session_id: str,
    seq: int,
) -> list[Event]:
    """Convert a single span to one or more Events."""
    name: str = span.get("name", "")
    kind = _classify_span(name)
    start_ns: int = span.get("startTimeUnixNano", 0)
    timestamp = str(start_ns) if start_ns else None
    span_id = span.get("spanId", str(uuid.uuid4()))

    metadata: dict[str, Any] = {
        "span_id": span_id,
        "span_name": name,
    }

    events: list[Event] = []

    if kind == "llm":
        inp = _attr(span, "input", "llm.input", "prompt", "messages")
        out = _attr(span, "output", "llm.output", "completion", "response")

        if inp:
            if isinstance(inp, (dict, list)):
                inp_content = json.dumps(inp)
            else:
                inp_content = str(inp)
            events.append(
                Event.make(
                    session_id=session_id,
                    event_type="user_turn",
                    content=inp_content,
                    seq=seq,
                    timestamp=timestamp,
                    metadata={**metadata, "role_in_span": "input"},
                )
            )
            seq += 1

        if out:
            if isinstance(out, (dict, list)):
                out_content = json.dumps(out)
            else:
                out_content = str(out)
            events.append(
                Event.make(
                    session_id=session_id,
                    event_type="assistant_turn",
                    content=out_content,
                    seq=seq,
                    timestamp=timestamp,
                    metadata={**metadata, "role_in_span": "output"},
                )
            )
            seq += 1

    elif kind == "tool":
        tool_name = str(
            _attr(span, "tool.name", "function.name", "tool_name", "name") or name
        )
        tool_input = _attr(span, "tool.input", "function.arguments", "input", "args")
        tool_output = _attr(span, "tool.output", "function.output", "output", "result")
        tc_id = str(span_id)

        if isinstance(tool_input, str):
            try:
                tool_input = json.loads(tool_input)
            except json.JSONDecodeError:
                tool_input = {"raw": tool_input}

        events.append(
            Event.make(
                session_id=session_id,
                event_type="tool_call",
                content=tool_input or {},
                tool_name=tool_name,
                tool_call_id=tc_id,
                seq=seq,
                timestamp=timestamp,
                metadata=metadata,
            )
        )
        seq += 1

        if tool_output is not None:
            events.append(
                Event.make(
                    session_id=session_id,
                    event_type="tool_result",
                    content=tool_output if isinstance(tool_output, str) else json.dumps(tool_output),
                    tool_name=tool_name,
                    tool_call_id=tc_id,
                    seq=seq,
                    timestamp=timestamp,
                    metadata=metadata,
                )
            )
            seq += 1

    elif kind == "error":
        msg = _attr(span, "error.message", "exception.message", "message") or name
        events.append(
            Event.make(
                session_id=session_id,
                event_type="error",
                content=str(msg),
                seq=seq,
                timestamp=timestamp,
                metadata=metadata,
            )
        )

    return events


# ---------------------------------------------------------------------------
# Public entry-point
# ---------------------------------------------------------------------------

def parse_spans(path: str | Path) -> list[Session]:
    """
    Parse an OTel JSONL span file into a list of Sessions.

    Each unique traceId becomes one Session.  Spans are sorted by
    startTimeUnixNano before being converted to Events.
    """
    path = Path(path)
    spans_by_trace: dict[str, list[dict[str, Any]]] = defaultdict(list)

    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                span = json.loads(line)
            except json.JSONDecodeError:
                continue
            trace_id = span.get("traceId") or span.get("trace_id") or "default"
            spans_by_trace[trace_id].append(span)

    sessions: list[Session] = []
    for trace_id, spans in spans_by_trace.items():
        # Sort by start time
        spans.sort(key=lambda s: s.get("startTimeUnixNano", 0))

        events: list[Event] = []
        seq = 0
        for span in spans:
            new_events = _parse_span(span, trace_id, seq)
            seq += len(new_events)
            events.extend(new_events)

        # Re-number seq
        for i, ev in enumerate(events):
            ev.seq = i

        sessions.append(
            Session(
                session_id=trace_id,
                events=events,
                metadata={"source": "otel_spans", "trace_id": trace_id},
            )
        )

    return sessions
