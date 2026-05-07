"""
DPO Exporter.

Builds DPOExample objects from trajectory pairs or feedback flags and writes
dpo.jsonl files.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from pipeline.schema import ComplexityTag, DPOExample, Event, Session


def _session_to_messages(session: Session, system_prompt: str) -> list[dict[str, Any]]:
    """Build an OpenAI-compatible messages list for use in DPO prompt/chosen/rejected."""
    messages: list[dict[str, Any]] = []

    has_system = any(e.event_type == "system" for e in session.events)
    if not has_system:
        messages.append({"role": "system", "content": system_prompt})

    pending_tool_calls: list[dict[str, Any]] = []

    def _flush_tc() -> None:
        if pending_tool_calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": list(pending_tool_calls),
                }
            )
            pending_tool_calls.clear()

    for ev in session.events:
        if ev.event_type == "system":
            messages.append({"role": "system", "content": ev.content or system_prompt})
        elif ev.event_type == "user_turn":
            _flush_tc()
            messages.append({"role": "user", "content": ev.content or ""})
        elif ev.event_type == "assistant_turn":
            _flush_tc()
            messages.append({"role": "assistant", "content": ev.content or ""})
        elif ev.event_type == "tool_call":
            args = ev.content
            if isinstance(args, dict):
                args_str = json.dumps(args, ensure_ascii=False)
            else:
                args_str = str(args or "{}")
            tc_id = ev.tool_call_id or str(uuid.uuid4())
            pending_tool_calls.append(
                {
                    "id": tc_id,
                    "type": "function",
                    "function": {
                        "name": ev.tool_name or "unknown_tool",
                        "arguments": args_str,
                    },
                }
            )
        elif ev.event_type == "tool_result":
            _flush_tc()
            content = ev.content
            if isinstance(content, dict):
                content = json.dumps(content, ensure_ascii=False)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": ev.tool_call_id or "",
                    "content": str(content or ""),
                }
            )
        elif ev.event_type == "error":
            _flush_tc()
            messages.append({"role": "assistant", "content": f"[ERROR] {ev.content or ''}"})

    _flush_tc()
    return messages


def _extract_shared_prefix(
    chosen_session: Session,
    rejected_session: Session,
) -> tuple[list[dict[str, Any]], list[Event], list[Event]]:
    """
    Find the shared user-turn prefix between two sessions.

    Returns (prompt_messages, chosen_remainder_events, rejected_remainder_events).
    The prompt is up to and including the last shared user_turn.
    """
    chosen_events = chosen_session.events
    rejected_events = rejected_session.events

    # Find common prefix by user_turn content
    chosen_user = [
        (i, e) for i, e in enumerate(chosen_events) if e.event_type == "user_turn"
    ]
    rejected_user = [
        (i, e) for i, e in enumerate(rejected_events) if e.event_type == "user_turn"
    ]

    shared_up_to_chosen = 0
    shared_up_to_rejected = 0

    for (ci, ce), (ri, re_) in zip(chosen_user, rejected_user):
        if (ce.content or "") == (re_.content or ""):
            shared_up_to_chosen = ci + 1
            shared_up_to_rejected = ri + 1
        else:
            break

    # Prompt events = everything up to and including last shared user_turn
    prompt_events = chosen_events[:shared_up_to_chosen]
    chosen_remainder = chosen_events[shared_up_to_chosen:]
    rejected_remainder = rejected_events[shared_up_to_rejected:]

    # Build prompt messages
    prompt_msgs: list[dict[str, Any]] = []
    for ev in prompt_events:
        if ev.event_type == "system":
            prompt_msgs.append({"role": "system", "content": ev.content or ""})
        elif ev.event_type == "user_turn":
            prompt_msgs.append({"role": "user", "content": ev.content or ""})
        elif ev.event_type == "assistant_turn":
            prompt_msgs.append({"role": "assistant", "content": ev.content or ""})

    return prompt_msgs, chosen_remainder, rejected_remainder


def _events_to_completion(events: list[Event]) -> list[dict[str, Any]]:
    """Convert remainder events to a completion message list."""
    msgs: list[dict[str, Any]] = []
    pending_tc: list[dict[str, Any]] = []

    def _flush() -> None:
        if pending_tc:
            msgs.append({"role": "assistant", "content": None, "tool_calls": list(pending_tc)})
            pending_tc.clear()

    for ev in events:
        if ev.event_type == "assistant_turn":
            _flush()
            msgs.append({"role": "assistant", "content": ev.content or ""})
        elif ev.event_type == "tool_call":
            args = ev.content
            args_str = json.dumps(args, ensure_ascii=False) if isinstance(args, dict) else str(args or "{}")
            tc_id = ev.tool_call_id or str(uuid.uuid4())
            pending_tc.append(
                {
                    "id": tc_id,
                    "type": "function",
                    "function": {
                        "name": ev.tool_name or "unknown_tool",
                        "arguments": args_str,
                    },
                }
            )
        elif ev.event_type == "tool_result":
            _flush()
            content = ev.content
            if isinstance(content, dict):
                content = json.dumps(content, ensure_ascii=False)
            msgs.append({"role": "tool", "tool_call_id": ev.tool_call_id or "", "content": str(content or "")})
        elif ev.event_type == "user_turn":
            _flush()
            msgs.append({"role": "user", "content": ev.content or ""})
        elif ev.event_type == "error":
            _flush()
            msgs.append({"role": "assistant", "content": f"[ERROR] {ev.content or ''}"})

    _flush()
    return msgs


class DPOExporter:
    """Export DPO preference pair datasets."""

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self._system_prompt: str = cfg.get("system_prompt", "You are a helpful assistant.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def from_trajectory_pairs(
        self,
        chosen_session: Session,
        rejected_session: Session,
        chosen_complexity: ComplexityTag,
        source: str = "trajectory_pair",
    ) -> DPOExample:
        """
        Build a DPO pair from two sessions with the same user intent.

        - prompt = shared prefix up to and including last shared user_turn
        - chosen = chosen_session's assistant completion (with tool sequence if agentic)
        - rejected = rejected_session's assistant completion
        """
        prompt_msgs, chosen_remainder, rejected_remainder = _extract_shared_prefix(
            chosen_session, rejected_session
        )

        # If no shared prefix found, use full first user turn as prompt
        if not prompt_msgs:
            first_user = next(
                (e for e in chosen_session.events if e.event_type == "user_turn"),
                None,
            )
            if first_user:
                prompt_msgs = [{"role": "user", "content": first_user.content or ""}]
            chosen_remainder = chosen_session.events
            rejected_remainder = rejected_session.events

        chosen_msgs = _events_to_completion(chosen_remainder)
        rejected_msgs = _events_to_completion(rejected_remainder)

        return DPOExample(
            example_id=str(uuid.uuid4()),
            prompt=prompt_msgs,
            chosen=chosen_msgs,
            rejected=rejected_msgs,
            source=source,
            metadata={
                "chosen_session_id": chosen_session.session_id,
                "rejected_session_id": rejected_session.session_id,
                "complexity": chosen_complexity.to_dict(),
            },
        )

    def from_feedback_flags(
        self,
        session: Session,
        complexity: ComplexityTag,
        feedback: dict,
    ) -> "DPOExample | None":
        """
        Build a DPO example from explicit feedback on a session turn.

        feedback = {
            "turn_idx": int,          # index into session.events
            "signal": "positive" | "negative",
            "edit": str | None        # corrected text for the turn (if any)
        }

        Returns None if the feedback cannot be converted to a DPO pair.
        """
        turn_idx: int = feedback.get("turn_idx", -1)
        signal: str = feedback.get("signal", "positive")
        edit: str | None = feedback.get("edit")

        events = session.events
        if turn_idx < 0 or turn_idx >= len(events):
            return None

        target_event = events[turn_idx]
        if target_event.event_type not in ("assistant_turn", "tool_call"):
            return None

        # Prompt = all events before the target
        prompt_events = events[:turn_idx]
        prompt_msgs: list[dict[str, Any]] = []
        for ev in prompt_events:
            if ev.event_type == "system":
                prompt_msgs.append({"role": "system", "content": ev.content or ""})
            elif ev.event_type == "user_turn":
                prompt_msgs.append({"role": "user", "content": ev.content or ""})
            elif ev.event_type == "assistant_turn":
                prompt_msgs.append({"role": "assistant", "content": ev.content or ""})

        original_content = str(target_event.content or "")
        edited_content = edit or original_content

        if signal == "positive":
            chosen_msgs = [{"role": "assistant", "content": original_content}]
            if edit:
                rejected_msgs = [{"role": "assistant", "content": edited_content}]
            else:
                return None  # No rejected available
        else:
            # Negative: the original is rejected, edited is chosen
            if not edit:
                return None
            chosen_msgs = [{"role": "assistant", "content": edited_content}]
            rejected_msgs = [{"role": "assistant", "content": original_content}]

        return DPOExample(
            example_id=str(uuid.uuid4()),
            prompt=prompt_msgs,
            chosen=chosen_msgs,
            rejected=rejected_msgs,
            source="feedback_flag",
            metadata={
                "session_id": session.session_id,
                "turn_idx": turn_idx,
                "signal": signal,
                "complexity": complexity.to_dict(),
            },
        )

    def export(
        self,
        examples: list[DPOExample],
        output_dir: str | Path,
    ) -> Path:
        """
        Write dpo.jsonl to output_dir.

        Each row: {"prompt": [...], "chosen": [...], "rejected": [...], "metadata": {...}}

        Returns the output directory Path.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / "dpo.jsonl"
        with out_path.open("w", encoding="utf-8") as fh:
            for ex in examples:
                fh.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")
        return output_dir
