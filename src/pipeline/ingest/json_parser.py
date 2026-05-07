"""
JSONL log parser – handles multiple input formats.
"""
from __future__ import annotations

import json
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

from pipeline.schema import Event, EventType, Session

# ---------------------------------------------------------------------------
# Role normalisation
# ---------------------------------------------------------------------------

_ROLE_MAP: dict[str, EventType] = {
    "user": "user_turn",
    "human": "user_turn",
    "assistant": "assistant_turn",
    "ai": "assistant_turn",
    "model": "assistant_turn",
    "system": "system",
    "error": "error",
    "tool": "tool_result",
    "function": "tool_result",
}


def _normalise_role(role: str) -> EventType:
    return _ROLE_MAP.get(role.lower(), "assistant_turn")


def _session_key(obj: dict[str, Any]) -> str:
    for key in ("session_id", "conversation_id", "thread_id", "trace_id"):
        if key in obj:
            return str(obj[key])
    return "default"


# ---------------------------------------------------------------------------
# Message-level helpers
# ---------------------------------------------------------------------------

def _events_from_message(msg: dict[str, Any], session_id: str, seq: int) -> list[Event]:
    """
    Convert a single message dict to one or more Events.

    Handles:
    - Plain content messages
    - OpenAI-style tool_calls in assistant messages
    - tool / function role messages (tool results)
    """
    role = msg.get("role", "assistant")
    event_type = _normalise_role(role)
    content = msg.get("content")
    tool_call_id = msg.get("tool_call_id")
    tool_name = msg.get("name")  # function-call legacy style
    metadata: dict[str, Any] = {
        k: v
        for k, v in msg.items()
        if k not in {"role", "content", "tool_calls", "tool_call_id", "name"}
    }

    events: list[Event] = []

    # OpenAI-style tool_calls array inside an assistant message
    tool_calls = msg.get("tool_calls")
    if tool_calls and isinstance(tool_calls, list):
        # The assistant might have a content part too (e.g. chain-of-thought)
        if content:
            events.append(
                Event.make(
                    session_id=session_id,
                    event_type="assistant_turn",
                    content=content,
                    seq=seq,
                    metadata=metadata,
                )
            )
            seq += 1

        for tc in tool_calls:
            tc_id = tc.get("id") or str(uuid.uuid4())
            fn = tc.get("function", {})
            name = fn.get("name") or tc.get("name", "unknown_tool")
            arguments = fn.get("arguments", "{}")
            # Parse arguments if string
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {"raw": arguments}

            events.append(
                Event.make(
                    session_id=session_id,
                    event_type="tool_call",
                    content=arguments,
                    tool_name=name,
                    tool_call_id=tc_id,
                    seq=seq,
                    metadata={},
                )
            )
            seq += 1
        return events

    # Tool result
    if event_type == "tool_result" or role in ("tool", "function"):
        events.append(
            Event.make(
                session_id=session_id,
                event_type="tool_result",
                content=content,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                seq=seq,
                metadata=metadata,
            )
        )
        return events

    # Standard message
    events.append(
        Event.make(
            session_id=session_id,
            event_type=event_type,
            content=content,
            seq=seq,
            timestamp=msg.get("timestamp"),
            metadata=metadata,
        )
    )
    return events


# ---------------------------------------------------------------------------
# Format detectors / parsers
# ---------------------------------------------------------------------------

def _parse_messages_list(session_id: str, messages: list[dict]) -> list[Event]:
    events: list[Event] = []
    seq = 0
    for msg in messages:
        new_events = _events_from_message(msg, session_id, seq)
        seq += len(new_events)
        events.extend(new_events)
    return events


def _parse_events_list(session_id: str, raw_events: list[dict]) -> list[Event]:
    """Handle flat event list format."""
    events: list[Event] = []
    for idx, ev in enumerate(raw_events):
        # Try to detect event_type field directly
        etype_raw = ev.get("event_type") or ev.get("type") or ev.get("role", "assistant_turn")
        if etype_raw in ("user_turn", "assistant_turn", "tool_call", "tool_result", "system", "error"):
            etype: EventType = etype_raw  # type: ignore[assignment]
        else:
            etype = _normalise_role(str(etype_raw))

        events.append(
            Event.make(
                session_id=session_id,
                event_type=etype,
                content=ev.get("content"),
                tool_name=ev.get("tool_name"),
                tool_call_id=ev.get("tool_call_id"),
                seq=idx,
                timestamp=ev.get("timestamp"),
                metadata={
                    k: v
                    for k, v in ev.items()
                    if k
                    not in {
                        "event_type",
                        "type",
                        "role",
                        "content",
                        "tool_name",
                        "tool_call_id",
                        "timestamp",
                    }
                },
            )
        )
    return events


def _resequence(events: list[Event]) -> list[Event]:
    """Reassign seq numbers 0..N-1 preserving order."""
    for i, ev in enumerate(events):
        ev.seq = i
    return events


# ---------------------------------------------------------------------------
# Public entry-point
# ---------------------------------------------------------------------------

def parse_jsonl(path: str | Path) -> list[Session]:
    """
    Parse a JSONL file into a list of Sessions.

    Supported formats:
    1. One event per line with session_id field
    2. Wrapped sessions: {"session_id": ..., "messages": [...]}
    3. OpenAI-style tool_calls in messages
    4. Flat event lists: {"session_id": ..., "events": [...]}
    """
    path = Path(path)
    raw_lines: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                raw_lines.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    # Bucket raw lines by session
    # Two passes: first check if lines are already wrapped sessions
    sessions: dict[str, Session] = {}
    per_session_events: dict[str, list[Event]] = defaultdict(list)

    for obj in raw_lines:
        sid = _session_key(obj)

        if "messages" in obj and isinstance(obj["messages"], list):
            # Wrapped session format
            evs = _parse_messages_list(sid, obj["messages"])
            if sid not in sessions:
                sessions[sid] = Session(
                    session_id=sid,
                    metadata={
                        k: v
                        for k, v in obj.items()
                        if k not in {"session_id", "messages", "conversation_id", "thread_id", "trace_id"}
                    },
                )
            sessions[sid].events.extend(evs)

        elif "events" in obj and isinstance(obj["events"], list):
            # Flat event list format
            evs = _parse_events_list(sid, obj["events"])
            if sid not in sessions:
                sessions[sid] = Session(
                    session_id=sid,
                    metadata={
                        k: v
                        for k, v in obj.items()
                        if k not in {"session_id", "events", "conversation_id", "thread_id", "trace_id"}
                    },
                )
            sessions[sid].events.extend(evs)

        elif "role" in obj or "event_type" in obj:
            # Single-event-per-line format
            role = obj.get("role") or obj.get("event_type", "assistant_turn")
            evs = _events_from_message(obj, sid, seq=len(per_session_events[sid]))
            per_session_events[sid].extend(evs)
        else:
            # Unknown: store as metadata blob in a default session
            if sid not in sessions:
                sessions[sid] = Session(session_id=sid)
            sessions[sid].metadata.update(obj)

    # Merge per_session_events into sessions
    for sid, evs in per_session_events.items():
        if sid not in sessions:
            sessions[sid] = Session(session_id=sid)
        sessions[sid].events.extend(evs)

    # Re-sequence all sessions
    result: list[Session] = []
    for session in sessions.values():
        session.events.sort(key=lambda e: (e.timestamp or "", e.seq))
        _resequence(session.events)
        result.append(session)

    return result
