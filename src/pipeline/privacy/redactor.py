"""
PII Redactor.

Wraps PIIDetector and replaces detected spans with deterministic or
placeholder tokens.  Counter resets per session.
"""
from __future__ import annotations

import copy
import dataclasses
import json
from collections import defaultdict
from typing import Any

from pipeline.privacy.detector import PIIDetector, PIIMatch
from pipeline.schema import Event, Session


class PIIRedactor:
    """Apply PII redaction to text, events, and sessions."""

    def __init__(self, detector: PIIDetector, deterministic: bool = True) -> None:
        self.detector = detector
        self.deterministic = deterministic

    # ------------------------------------------------------------------
    # Text redaction
    # ------------------------------------------------------------------

    def redact(
        self,
        text: str,
        _value_map: dict[str, str] | None = None,
        _counters: dict[str, int] | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """
        Redact PII from text.

        Returns:
            (redacted_text, list_of_replacement_dicts)

        _value_map / _counters: shared state for deterministic mode across a session.
        """
        if not text:
            return text, []

        matches: list[PIIMatch] = self.detector.detect(text)
        if not matches:
            return text, []

        replacements: list[dict[str, Any]] = []

        if self.deterministic:
            if _value_map is None:
                _value_map = {}
            if _counters is None:
                _counters = defaultdict(int)

            def _placeholder_for(match: PIIMatch) -> str:
                value = match["value"]
                key = f"{match['type']}:{value}"
                if key not in _value_map:
                    _counters[match["type"]] += 1
                    _value_map[key] = f"{match['placeholder'].rstrip(']')}_{_counters[match['type']]}]"
                return _value_map[key]

        else:
            def _placeholder_for(match: PIIMatch) -> str:
                return match["placeholder"]

        # Replace from right to left to preserve indices
        chars = list(text)
        for m in sorted(matches, key=lambda x: x["start"], reverse=True):
            ph = _placeholder_for(m)
            chars[m["start"]: m["end"]] = list(ph)
            replacements.append(
                {
                    "type": m["type"],
                    "original": m["value"],
                    "placeholder": ph,
                    "start": m["start"],
                    "end": m["end"],
                }
            )

        return "".join(chars), list(reversed(replacements))

    def _redact_content(
        self,
        content: str | dict | list | None,
        value_map: dict[str, str],
        counters: dict[str, int],
    ) -> tuple[str | dict | list | None, list[dict[str, Any]]]:
        """Redact content that may be a string, dict, or list."""
        if content is None:
            return None, []

        if isinstance(content, str):
            redacted, reps = self.redact(content, value_map, counters)
            return redacted, reps

        if isinstance(content, (dict, list)):
            # Serialise → redact → deserialise
            raw = json.dumps(content, ensure_ascii=False)
            redacted_raw, reps = self.redact(raw, value_map, counters)
            try:
                parsed = json.loads(redacted_raw)
            except json.JSONDecodeError:
                parsed = redacted_raw
            return parsed, reps

        return content, []

    # ------------------------------------------------------------------
    # Event / Session redaction
    # ------------------------------------------------------------------

    def redact_event(self, event: Event) -> Event:
        """Return a new Event with PII redacted. Does not mutate the input."""
        value_map: dict[str, str] = {}
        counters: dict[str, int] = defaultdict(int)

        new_content, reps = self._redact_content(event.content, value_map, counters)
        new_metadata = {**event.metadata}
        if reps:
            new_metadata["pii_redactions"] = reps

        return dataclasses.replace(
            event,
            content=new_content,
            metadata=new_metadata,
        )

    def redact_session(self, session: Session) -> Session:
        """Return a new Session with all events redacted. Counters reset per session."""
        value_map: dict[str, str] = {}
        counters: dict[str, int] = defaultdict(int)

        new_events: list[Event] = []
        for event in session.events:
            new_content, reps = self._redact_content(event.content, value_map, counters)
            new_meta = {**event.metadata}
            if reps:
                new_meta["pii_redactions"] = reps

            new_event = dataclasses.replace(
                event,
                content=new_content,
                metadata=new_meta,
            )
            new_events.append(new_event)

        return Session(
            session_id=session.session_id,
            events=new_events,
            metadata={**session.metadata, "pii_redacted": True},
        )
