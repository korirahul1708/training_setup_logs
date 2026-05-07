"""
Session complexity tagger.

Computes ComplexityTag from a Session's event structure.
"""
from __future__ import annotations

from typing import Any

from pipeline.schema import ComplexityTag, Session


def tag_complexity(session: Session, cfg: dict | None = None) -> ComplexityTag:
    """
    Compute ComplexityTag from a session.

    Fields:
    - steps: total (user_turn + assistant_turn + tool_call) event count
    - tools: unique tool names used
    - recovery_steps: assistant_turn events that immediately follow an error
                      or an unmatched tool_call event
    - ambiguous: True if any user_turn ends with "?" and has no directly
                 following assistant_turn, OR if any user_turn is < 10 chars
    - outcome:
        "failure"  – last event is error OR any tool_call is unmatched
        "success"  – last event is assistant_turn and no errors
        "partial"  – some tool_calls succeeded and some are unmatched
        "unknown"  – otherwise
    - hardness: None unless cfg provides a reference model loss
    """
    cfg = cfg or {}

    events = session.events
    if not events:
        return ComplexityTag()

    # -- steps --
    step_types = {"user_turn", "assistant_turn", "tool_call"}
    steps = sum(1 for e in events if e.event_type in step_types)

    # -- tools --
    tool_names: list[str] = []
    for e in events:
        if e.event_type == "tool_call" and e.tool_name:
            if e.tool_name not in tool_names:
                tool_names.append(e.tool_name)

    # -- recovery_steps --
    recovery_steps = 0
    for i, ev in enumerate(events):
        if ev.event_type == "assistant_turn" and i > 0:
            prev = events[i - 1]
            if prev.event_type == "error":
                recovery_steps += 1
            elif prev.event_type == "tool_call" and prev.metadata.get("unmatched"):
                recovery_steps += 1

    # -- ambiguous --
    ambiguous = False
    for i, ev in enumerate(events):
        if ev.event_type == "user_turn":
            content = ev.content or ""
            if isinstance(content, str):
                if len(content.strip()) < 10:
                    ambiguous = True
                    break
                # Check if question mark and no immediate assistant response
                if content.strip().endswith("?"):
                    has_answer = (
                        i + 1 < len(events)
                        and events[i + 1].event_type == "assistant_turn"
                    )
                    if not has_answer:
                        ambiguous = True
                        break

    # -- outcome --
    has_error = any(e.event_type == "error" for e in events)
    tool_calls = [e for e in events if e.event_type == "tool_call"]
    unmatched_calls = [tc for tc in tool_calls if tc.metadata.get("unmatched")]
    matched_calls = [tc for tc in tool_calls if not tc.metadata.get("unmatched")]

    last_event = events[-1]

    if last_event.event_type == "error" or (unmatched_calls and not matched_calls):
        outcome = "failure"
    elif last_event.event_type == "assistant_turn" and not has_error and not unmatched_calls:
        outcome = "success"
    elif matched_calls and unmatched_calls:
        outcome = "partial"
    elif has_error and last_event.event_type == "assistant_turn":
        outcome = "partial"
    else:
        outcome = "unknown"

    # -- hardness --
    hardness: float | None = None
    hardness_model = cfg.get("hardness_model")
    # Reserved for future integration with a reference model loss scorer.
    # If hardness_model is set, this would call into that model.
    _ = hardness_model

    return ComplexityTag(
        steps=steps,
        tools=tool_names,
        recovery_steps=recovery_steps,
        ambiguous=ambiguous,
        outcome=outcome,
        hardness=hardness,
    )
