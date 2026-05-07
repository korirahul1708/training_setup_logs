"""
Agentic trajectory segmenter.

Filters sessions containing tool calls and validates tool_call/tool_result
pairing.  Unmatched tool calls are tagged in event metadata.
"""
from __future__ import annotations

from pipeline.schema import Event, Session


def is_agentic(session: Session) -> bool:
    """Return True if the session contains at least one tool_call event."""
    return any(e.event_type == "tool_call" for e in session.events)


def _match_tool_calls(session: Session) -> Session:
    """
    Validate tool_call → tool_result pairing.

    Matching strategy:
    1. Match by tool_call_id if present on both sides.
    2. Fall back to sequential proximity: the first unmatched tool_result
       after a tool_call is considered its result.

    Unmatched tool_calls get metadata["unmatched"] = True.

    Returns a new Session with potentially mutated event metadata.
    """
    events = [e.copy() for e in session.events]

    # Index tool_results by tool_call_id
    result_by_id: dict[str, Event] = {}
    for ev in events:
        if ev.event_type == "tool_result" and ev.tool_call_id:
            result_by_id[ev.tool_call_id] = ev

    # Sequential matching state
    unmatched_calls: list[Event] = []
    available_results: list[Event] = []

    for ev in events:
        if ev.event_type == "tool_result" and not ev.tool_call_id:
            available_results.append(ev)

    # First pass: match by id
    id_matched_call_ids: set[str] = set()
    id_matched_result_ids: set[str] = set()

    for ev in events:
        if ev.event_type == "tool_call":
            if ev.tool_call_id and ev.tool_call_id in result_by_id:
                id_matched_call_ids.add(ev.tool_call_id)
                id_matched_result_ids.add(result_by_id[ev.tool_call_id].event_id)

    # Second pass: sequential matching for unmatched calls
    unmatched_result_queue: list[Event] = [
        ev
        for ev in events
        if ev.event_type == "tool_result"
        and ev.event_id not in id_matched_result_ids
    ]
    matched_call_ids: set[str] = set(id_matched_call_ids)

    # Walk through events in order; for each unmatched tool_call, look ahead
    # for the next available tool_result
    for ev in events:
        if ev.event_type != "tool_call":
            continue
        if ev.tool_call_id and ev.tool_call_id in matched_call_ids:
            continue  # Already matched by id
        # Try to grab the next available result
        if unmatched_result_queue:
            result = unmatched_result_queue.pop(0)
            matched_call_ids.add(ev.event_id)
        else:
            # No result found → unmatched
            ev.metadata["unmatched"] = True

    return Session(
        session_id=session.session_id,
        events=events,
        metadata=dict(session.metadata),
    )


def build_trajectories(sessions: list[Session]) -> list[Session]:
    """
    Filter sessions that contain at least one tool_call event.

    For each such session:
    - Validates tool_call ↔ tool_result pairing.
    - Tags unmatched tool_calls with metadata["unmatched"] = True.
    - Excludes sessions with zero tool_calls.

    Returns a list of validated agentic sessions.
    """
    trajectory_sessions: list[Session] = []

    for session in sessions:
        if not is_agentic(session):
            continue
        matched_session = _match_tool_calls(session)
        trajectory_sessions.append(matched_session)

    return trajectory_sessions
