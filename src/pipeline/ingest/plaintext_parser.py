"""
Plaintext log parser.

Handles:
- [timestamp] PREFIX: text
- PREFIX: text (no timestamp)
- TOOL_CALL: tool_name(args)
- TOOL_RESULT: {...}
- Blank-line session boundaries
"""
from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any

from pipeline.schema import Event, EventType, Session

# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------

_TIMESTAMP_PREFIX = re.compile(
    r"^\[(\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\]\s+(.*)",
    re.IGNORECASE,
)

_ROLE_PREFIX = re.compile(
    r"^(USER|HUMAN|ASSISTANT|AI|MODEL|SYSTEM|ERROR|TOOL_CALL|TOOL_RESULT)\s*:\s*(.*)",
    re.IGNORECASE | re.DOTALL,
)

_TOOL_CALL_PATTERN = re.compile(r"^(\w+)\s*\((.*)?\)\s*$", re.DOTALL)

_ROLE_TO_EVENT: dict[str, EventType] = {
    "user": "user_turn",
    "human": "user_turn",
    "assistant": "assistant_turn",
    "ai": "assistant_turn",
    "model": "assistant_turn",
    "system": "system",
    "error": "error",
    "tool_call": "tool_call",
    "tool_result": "tool_result",
}


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def _parse_line(line: str) -> tuple[str | None, str | None, str]:
    """
    Return (timestamp_or_None, role_or_None, text_content).
    """
    timestamp: str | None = None
    role: str | None = None

    m_ts = _TIMESTAMP_PREFIX.match(line)
    if m_ts:
        timestamp = m_ts.group(1)
        rest = m_ts.group(2)
    else:
        rest = line

    m_role = _ROLE_PREFIX.match(rest)
    if m_role:
        role = m_role.group(1).lower()
        content = m_role.group(2).strip()
    else:
        content = rest

    return timestamp, role, content


def _make_event(
    session_id: str,
    role: str,
    content: str,
    seq: int,
    timestamp: str | None,
) -> Event:
    event_type: EventType = _ROLE_TO_EVENT.get(role, "assistant_turn")
    tool_name: str | None = None
    tool_call_id: str | None = None
    parsed_content: str | dict = content

    if event_type == "tool_call":
        m_tc = _TOOL_CALL_PATTERN.match(content)
        if m_tc:
            tool_name = m_tc.group(1)
            args_str = m_tc.group(2) or ""
            try:
                parsed_content = json.loads(args_str) if args_str.strip() else {}
            except json.JSONDecodeError:
                parsed_content = {"raw": args_str}
        tool_call_id = str(uuid.uuid4())

    elif event_type == "tool_result":
        try:
            parsed_content = json.loads(content)
        except json.JSONDecodeError:
            parsed_content = content

    return Event.make(
        session_id=session_id,
        event_type=event_type,
        content=parsed_content,
        seq=seq,
        tool_name=tool_name,
        tool_call_id=tool_call_id,
        timestamp=timestamp,
    )


# ---------------------------------------------------------------------------
# Public entry-point
# ---------------------------------------------------------------------------

def parse_plaintext(path: str | Path) -> list[Session]:
    """
    Parse a plaintext log file into a list of Sessions.

    Session boundaries are detected by blank lines.  If no blank lines are
    found the whole file is treated as a single session.
    """
    path = Path(path)
    lines: list[str] = path.read_text(encoding="utf-8").splitlines()

    # Split into raw session blocks on blank lines
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.strip() == "":
            if current:
                blocks.append(current)
                current = []
        else:
            current.append(line)
    if current:
        blocks.append(current)

    # If no blank-line boundaries found, treat as one block
    if not blocks:
        return []

    sessions: list[Session] = []
    session_counter = 0

    for block in blocks:
        session_id = f"plaintext-{session_counter:04d}"
        session_counter += 1

        events: list[Event] = []
        seq = 0
        pending_text: list[str] = []
        pending_role: str | None = None
        pending_ts: str | None = None

        def _flush_pending() -> None:
            nonlocal seq, pending_text, pending_role, pending_ts
            if pending_role is not None and pending_text:
                ev = _make_event(
                    session_id=session_id,
                    role=pending_role,
                    content=" ".join(pending_text).strip(),
                    seq=seq,
                    timestamp=pending_ts,
                )
                events.append(ev)
                seq += 1
            pending_text = []
            pending_role = None
            pending_ts = None

        for line in block:
            ts, role, content = _parse_line(line)
            if role is not None:
                _flush_pending()
                pending_role = role
                pending_ts = ts
                if content:
                    pending_text.append(content)
            else:
                # Continuation line
                if pending_role is not None:
                    pending_text.append(content)
                else:
                    # No role context yet – treat as assistant text
                    pending_role = "assistant"
                    pending_ts = ts
                    pending_text.append(content)

        _flush_pending()

        if events:
            sessions.append(Session(session_id=session_id, events=events))

    return sessions
