"""
Audit Sampler.

Provides stratified sampling of sessions for human review and generates
comparison reports between original and redacted sessions.
"""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from pipeline.schema import Session


class AuditSampler:
    """Sample sessions for human review and generate PII audit reports."""

    def __init__(
        self,
        sample_rate: float = 0.05,
        min_sample: int = 20,
        seed: int = 42,
    ) -> None:
        self.sample_rate = sample_rate
        self.min_sample = min_sample
        self.seed = seed
        self._rng = random.Random(seed)

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def sample(self, sessions: list[Session]) -> list[Session]:
        """
        Return a stratified random sample of sessions for human review.

        Stratification is by session length bucket (short / medium / long).
        """
        if not sessions:
            return []

        n_total = len(sessions)
        n_sample = max(self.min_sample, math.ceil(n_total * self.sample_rate))
        n_sample = min(n_sample, n_total)

        # Bucket by length
        buckets: dict[str, list[Session]] = defaultdict(list)
        for s in sessions:
            n_events = len(s.events)
            if n_events <= 3:
                bucket = "short"
            elif n_events <= 10:
                bucket = "medium"
            else:
                bucket = "long"
            buckets[bucket].append(s)

        sampled: list[Session] = []
        n_buckets = len(buckets)
        per_bucket = n_sample // max(n_buckets, 1)

        for bucket_sessions in buckets.values():
            shuffled = list(bucket_sessions)
            self._rng.shuffle(shuffled)
            sampled.extend(shuffled[:per_bucket])

        # Top up from remaining if needed
        already_sampled_ids = {s.session_id for s in sampled}
        remaining = [s for s in sessions if s.session_id not in already_sampled_ids]
        self._rng.shuffle(remaining)
        shortfall = n_sample - len(sampled)
        sampled.extend(remaining[:shortfall])

        return sampled[: n_sample]

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def report(
        self,
        sessions: list[Session],
        redacted_sessions: list[Session],
    ) -> dict[str, Any]:
        """
        Compare original vs redacted sessions.

        Returns a dict with:
        - total_sessions
        - total_events
        - redacted_events
        - pii_instances_found
        - by_type: {type: count}
        - residual_risk_estimate
        """
        total_sessions = len(sessions)
        total_events = sum(len(s.events) for s in sessions)
        redacted_events = 0
        pii_instances_found = 0
        by_type: dict[str, int] = defaultdict(int)

        for session in redacted_sessions:
            for event in session.events:
                recs = event.metadata.get("pii_redactions", [])
                if recs:
                    redacted_events += 1
                    for rec in recs:
                        pii_type = rec.get("type", "UNKNOWN")
                        by_type[pii_type] += 1
                        pii_instances_found += 1

        # Residual risk: fraction of sessions with no redactions that had
        # content ≥ some length threshold (rough heuristic)
        unredacted_long_sessions = sum(
            1
            for s in redacted_sessions
            if not any(e.metadata.get("pii_redactions") for e in s.events)
            and sum(len(str(e.content or "")) for e in s.events) > 200
        )
        residual_risk_estimate = (
            round(unredacted_long_sessions / total_sessions, 4) if total_sessions > 0 else 0.0
        )

        return {
            "total_sessions": total_sessions,
            "total_events": total_events,
            "redacted_events": redacted_events,
            "pii_instances_found": pii_instances_found,
            "by_type": dict(by_type),
            "residual_risk_estimate": residual_risk_estimate,
        }

    def write_report(self, report: dict[str, Any], path: str | Path) -> None:
        """Write the audit report as a JSON file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
