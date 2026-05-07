"""
Integrity Checker.

Checks for split leakage, trajectory consistency, and PII residuals.
"""
from __future__ import annotations

import json
import re
from typing import Any

from pipeline.schema import DPOExample, Session, TrainingExample


def _tokenize(text: str) -> set[str]:
    """Simple whitespace + punctuation tokenizer for Jaccard similarity."""
    return set(re.findall(r"\w+", text.lower()))


def _jaccard(set_a: set[str], set_b: set[str]) -> float:
    if not set_a and not set_b:
        return 1.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0


def _messages_to_text(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for m in messages:
        content = m.get("content") or ""
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, (dict, list)):
            parts.append(json.dumps(content))
    return " ".join(parts)


class IntegrityChecker:
    """Post-export integrity checks."""

    # ------------------------------------------------------------------
    # Split leakage
    # ------------------------------------------------------------------

    def check_split_leakage(
        self,
        sft_examples: list[TrainingExample],
        dpo_examples: list[DPOExample],
        similarity_threshold: float = 0.9,
    ) -> list[str]:
        """
        Check that no SFT train prompt is near-identical to a DPO prompt.

        Uses token-level Jaccard similarity. Returns a list of warning strings
        for any pair above the threshold.
        """
        warnings: list[str] = []

        train_sft = [ex for ex in sft_examples if ex.split == "train"]
        if not train_sft or not dpo_examples:
            return warnings

        # Precompute token sets
        sft_token_sets = [
            (ex.example_id, _tokenize(_messages_to_text(ex.messages)))
            for ex in train_sft
        ]
        dpo_token_sets = [
            (ex.example_id, _tokenize(_messages_to_text(ex.prompt)))
            for ex in dpo_examples
        ]

        for sft_id, sft_tokens in sft_token_sets:
            for dpo_id, dpo_tokens in dpo_token_sets:
                sim = _jaccard(sft_tokens, dpo_tokens)
                if sim >= similarity_threshold:
                    warnings.append(
                        f"Potential leakage: SFT train example {sft_id} and "
                        f"DPO example {dpo_id} have Jaccard similarity {sim:.3f} "
                        f">= threshold {similarity_threshold}."
                    )

        return warnings

    # ------------------------------------------------------------------
    # Trajectory consistency
    # ------------------------------------------------------------------

    def check_trajectory_consistency(self, session: Session) -> list[str]:
        """
        Check trajectory event ordering and completeness.

        Violations checked:
        - tool_call without a matching tool_result
        - tool_result with empty content
        - consecutive user_turn events (no interleaving assistant response)
        """
        violations: list[str] = []
        events = session.events
        sid = session.session_id

        # Check tool_call ↔ tool_result matching
        call_ids: set[str] = set()
        result_ids: set[str] = set()

        for ev in events:
            if ev.event_type == "tool_call" and ev.tool_call_id:
                call_ids.add(ev.tool_call_id)
            elif ev.event_type == "tool_result" and ev.tool_call_id:
                result_ids.add(ev.tool_call_id)

        for ev in events:
            if ev.event_type == "tool_call":
                if ev.metadata.get("unmatched"):
                    violations.append(
                        f"Session {sid}: tool_call (seq={ev.seq}, "
                        f"tool={ev.tool_name}) has no matching tool_result."
                    )

        # Check tool_result empty content
        for ev in events:
            if ev.event_type == "tool_result":
                content = ev.content
                if content is None or (isinstance(content, str) and not content.strip()):
                    violations.append(
                        f"Session {sid}: tool_result (seq={ev.seq}) has empty content."
                    )

        # Check consecutive user_turns
        for i in range(1, len(events)):
            if (
                events[i].event_type == "user_turn"
                and events[i - 1].event_type == "user_turn"
            ):
                violations.append(
                    f"Session {sid}: consecutive user_turn events at "
                    f"seq={events[i-1].seq} and seq={events[i].seq}."
                )

        return violations

    # ------------------------------------------------------------------
    # PII residual check
    # ------------------------------------------------------------------

    def check_no_pii_leaked(
        self,
        examples: list[TrainingExample],
        detector: Any,
    ) -> list[str]:
        """
        Sample check: run PII detector on exported message content.

        Returns a list of "(example_id, field, pii_type)" strings for any
        detected PII.
        """
        findings: list[str] = []

        for ex in examples:
            for msg_idx, msg in enumerate(ex.messages):
                content = msg.get("content") or ""
                if isinstance(content, (dict, list)):
                    content = json.dumps(content)
                if not isinstance(content, str):
                    content = str(content)

                detected = detector.detect(content)
                for det in detected:
                    findings.append(
                        f"example_id={ex.example_id}, "
                        f"msg_idx={msg_idx}, "
                        f"role={msg.get('role', '?')}, "
                        f"pii_type={det['type']}"
                    )

        return findings
