"""
Canonical data classes for the log-to-training pipeline.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

EventType = Literal[
    "user_turn",
    "assistant_turn",
    "tool_call",
    "tool_result",
    "system",
    "error",
]


@dataclass
class Event:
    """A single event within a session."""

    event_id: str
    session_id: str
    event_type: EventType
    content: str | dict | None = None
    # For tool_call / tool_result events
    tool_name: str | None = None
    tool_call_id: str | None = None
    # Ordering
    seq: int = 0
    timestamp: str | None = None
    # Extra data preserved from source
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def make(
        cls,
        session_id: str,
        event_type: EventType,
        content: str | dict | None = None,
        seq: int = 0,
        tool_name: str | None = None,
        tool_call_id: str | None = None,
        timestamp: str | None = None,
        metadata: dict[str, Any] | None = None,
        event_id: str | None = None,
    ) -> "Event":
        return cls(
            event_id=event_id or str(uuid.uuid4()),
            session_id=session_id,
            event_type=event_type,
            content=content,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            seq=seq,
            timestamp=timestamp,
            metadata=metadata or {},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "session_id": self.session_id,
            "event_type": self.event_type,
            "content": self.content,
            "tool_name": self.tool_name,
            "tool_call_id": self.tool_call_id,
            "seq": self.seq,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }

    def copy(self, **overrides: Any) -> "Event":
        """Return a shallow copy with optional field overrides."""
        d = self.to_dict()
        d.update(overrides)
        return Event(**d)


@dataclass
class Session:
    """An ordered list of events sharing a session_id."""

    session_id: str
    events: list[Event] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "events": [e.to_dict() for e in self.events],
            "metadata": self.metadata,
        }

    def copy(self, events: list[Event] | None = None, **overrides: Any) -> "Session":
        """Return a shallow copy with optional event list override."""
        return Session(
            session_id=overrides.get("session_id", self.session_id),
            events=events if events is not None else list(self.events),
            metadata={**self.metadata, **overrides.get("metadata", {})},
        )


@dataclass
class ComplexityTag:
    """Computed complexity metadata for a session."""

    steps: int = 0
    tools: list[str] = field(default_factory=list)
    recovery_steps: int = 0
    ambiguous: bool = False
    outcome: Literal["success", "failure", "partial", "unknown"] = "unknown"
    hardness: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "tools": self.tools,
            "recovery_steps": self.recovery_steps,
            "ambiguous": self.ambiguous,
            "outcome": self.outcome,
            "hardness": self.hardness,
        }


@dataclass
class TrainingExample:
    """A single SFT training example."""

    example_id: str
    session_id: str
    messages: list[dict[str, Any]]
    split: str
    task_type: str  # "qa" | "agentic"
    domain: str
    complexity: ComplexityTag
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "messages": self.messages,
            "metadata": {
                "example_id": self.example_id,
                "session_id": self.session_id,
                "split": self.split,
                "task_type": self.task_type,
                "domain": self.domain,
                "complexity": self.complexity.to_dict(),
                **self.metadata,
            },
        }

    def to_sft_dict(self) -> dict[str, Any]:
        """Alias for to_dict — used in export contexts."""
        return self.to_dict()


@dataclass
class DPOExample:
    """A DPO preference pair."""

    example_id: str
    prompt: list[dict[str, Any]]
    chosen: list[dict[str, Any]]
    rejected: list[dict[str, Any]]
    source: str = "trajectory_pair"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "chosen": self.chosen,
            "rejected": self.rejected,
            "metadata": {
                "example_id": self.example_id,
                "source": self.source,
                **self.metadata,
            },
        }
