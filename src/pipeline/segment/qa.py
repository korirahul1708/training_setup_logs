"""
Q&A session segmenter.

Filters sessions that are pure Q&A (no tool calls) and optionally
splits multi-turn sessions into single-turn sub-sessions.
"""
from __future__ import annotations

import uuid
from typing import Any

from pipeline.schema import Event, EventType, Session

_QA_EVENT_TYPES: frozenset[EventType] = frozenset(
    {"user_turn", "assistant_turn", "system"}
)


def _is_qa_session(session: Session) -> bool:
    """Return True if the session has only Q&A-type events."""
    return all(e.event_type in _QA_EVENT_TYPES for e in session.events)


def _extract_single_turn_groups(session: Session) -> list[Session]:
    """
    Split a multi-turn Q&A session into (system?, user, assistant) groups.

    Each group becomes a sub-session.
    """
    system_events = [e for e in session.events if e.event_type == "system"]
    non_system = [e for e in session.events if e.event_type != "system"]

    groups: list[list[Event]] = []
    current: list[Event] = []

    for ev in non_system:
        if ev.event_type == "user_turn":
            if current:
                # New user turn – flush current group
                groups.append(current)
                current = []
            current.append(ev)
        elif ev.event_type == "assistant_turn":
            current.append(ev)

    if current:
        groups.append(current)

    sub_sessions: list[Session] = []
    for idx, group in enumerate(groups):
        events = list(system_events) + group
        # Re-sequence
        for i, e in enumerate(events):
            e = e.copy(seq=i, session_id=f"{session.session_id}-sub{idx:03d}")
            events[i] = e
        sub_sessions.append(
            Session(
                session_id=f"{session.session_id}-sub{idx:03d}",
                events=events,
                metadata={**session.metadata, "parent_session_id": session.session_id},
            )
        )

    return sub_sessions


def segment_qa(sessions: list[Session]) -> list[Session]:
    """
    Filter and segment pure Q&A sessions.

    - Removes sessions that have any tool_call / tool_result / error events.
    - For sessions with exactly one user+assistant turn, returns as-is.
    - For multi-turn Q&A sessions, returns the full session (one training unit).

    Returns a list of Q&A sessions ready for SFT export.
    """
    qa_sessions: list[Session] = []

    for session in sessions:
        if not _is_qa_session(session):
            continue  # Skip agentic sessions

        # Check if it's a single-turn (system?, user, assistant)
        non_system = [e for e in session.events if e.event_type != "system"]
        is_single_turn = (
            len(non_system) == 2
            and non_system[0].event_type == "user_turn"
            and non_system[1].event_type == "assistant_turn"
        )

        if is_single_turn:
            # Already a minimal unit
            qa_sessions.append(session)
        else:
            # Multi-turn: keep as one training unit
            qa_sessions.append(session)

    return qa_sessions
