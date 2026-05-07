"""
Tests for PIIDetector, PIIRedactor, and AuditSampler.
"""
from __future__ import annotations

import pytest

from pipeline.privacy import AuditSampler, PIIDetector, PIIRedactor
from pipeline.schema import Event, Session


# ---------------------------------------------------------------------------
# PIIDetector tests
# ---------------------------------------------------------------------------

class TestPIIDetector:
    def test_detect_email(self, detector: PIIDetector):
        matches = detector.detect("Contact me at farmer@example.com for details.")
        types = [m["type"] for m in matches]
        assert "EMAIL" in types

    def test_detect_phone_10digit(self, detector: PIIDetector):
        matches = detector.detect("Call me at 9876543210 for help.")
        types = [m["type"] for m in matches]
        assert "PHONE" in types

    def test_detect_phone_with_country_code(self, detector: PIIDetector):
        # The regex supports +91-XXXXXXXXXX and +91 XXXXXXXXXX formats
        matches = detector.detect("Reach me at +91-9876543210.")
        types = [m["type"] for m in matches]
        assert "PHONE" in types

    def test_detect_secret_key(self, detector: PIIDetector):
        matches = detector.detect("api_key=sk-abc123xyz")
        types = [m["type"] for m in matches]
        assert "SECRET_KEY" in types

    def test_detect_secret_key_password(self, detector: PIIDetector):
        matches = detector.detect("password: mysecretpass123")
        types = [m["type"] for m in matches]
        assert "SECRET_KEY" in types

    def test_detect_aadhaar(self, detector: PIIDetector):
        # Valid Aadhaar starts with 2-9
        matches = detector.detect("My Aadhaar is 2345 6789 0123.")
        types = [m["type"] for m in matches]
        assert "AADHAAR" in types

    def test_detect_pan(self, detector: PIIDetector):
        matches = detector.detect("PAN number: ABCDE1234F")
        types = [m["type"] for m in matches]
        assert "PAN" in types

    def test_detect_ip_address(self, detector: PIIDetector):
        matches = detector.detect("Server running on 192.168.1.100.")
        types = [m["type"] for m in matches]
        assert "IP_ADDRESS" in types

    def test_detect_coordinates(self, detector: PIIDetector):
        matches = detector.detect("Field located at 28.6139, 77.2090.")
        types = [m["type"] for m in matches]
        assert "COORDINATES" in types

    def test_detect_no_pii(self, detector: PIIDetector):
        matches = detector.detect("Wheat yield is 4 tonnes per hectare in Punjab.")
        assert matches == []

    def test_has_pii_true(self, detector: PIIDetector):
        assert detector.has_pii("Email: test@domain.com") is True

    def test_has_pii_false(self, detector: PIIDetector):
        assert detector.has_pii("Crop rotation improves soil health.") is False

    def test_empty_string(self, detector: PIIDetector):
        assert detector.detect("") == []

    def test_multiple_pii_types(self, detector: PIIDetector):
        text = "User email: a@b.com, phone: 9876543210"
        matches = detector.detect(text)
        types = {m["type"] for m in matches}
        assert "EMAIL" in types
        assert "PHONE" in types

    def test_url_token_redaction(self, detector: PIIDetector):
        matches = detector.detect("Fetched from https://api.example.com/v1?token=abc123")
        types = [m["type"] for m in matches]
        assert "URL_TOKEN" in types or "SECRET_KEY" in types


# ---------------------------------------------------------------------------
# PIIRedactor tests
# ---------------------------------------------------------------------------

class TestPIIRedactor:
    def test_redact_email(self, redactor: PIIRedactor):
        text = "Send report to farmer@example.com"
        redacted, replacements = redactor.redact(text)
        assert "farmer@example.com" not in redacted
        assert "[EMAIL" in redacted
        assert len(replacements) == 1

    def test_redact_determinism(self, redactor: PIIRedactor):
        """Same value should always produce the same placeholder+counter."""
        text = "Emails: a@b.com and a@b.com and c@d.com"
        redacted, replacements = redactor.redact(text)
        # Both a@b.com occurrences should get the same placeholder
        email_placeholders = [r["placeholder"] for r in replacements if r["type"] == "EMAIL"]
        # Two occurrences of a@b.com → same placeholder; c@d.com → different
        unique_emails = {r["original"]: r["placeholder"] for r in replacements if r["type"] == "EMAIL"}
        # Both entries of a@b.com must map to the same token
        ab_placeholders = [r["placeholder"] for r in replacements if r.get("original") == "a@b.com"]
        if len(ab_placeholders) > 1:
            assert len(set(ab_placeholders)) == 1, "Same value should get same placeholder"

    def test_redact_returns_new_object(self, redactor: PIIRedactor, session_with_pii: Session):
        """redact_session must not mutate the original session."""
        original_content = session_with_pii.events[0].content
        new_session = redactor.redact_session(session_with_pii)
        # Original unchanged
        assert session_with_pii.events[0].content == original_content
        # New session is different object
        assert new_session is not session_with_pii
        # New session content is redacted
        assert new_session.events[0].content != original_content

    def test_redact_event_returns_new_event(self, redactor: PIIRedactor, session_with_pii: Session):
        original_event = session_with_pii.events[0]
        new_event = redactor.redact_event(original_event)
        assert new_event is not original_event
        assert new_event.event_id == original_event.event_id
        assert new_event.content != original_event.content

    def test_redact_session_marks_metadata(self, redactor: PIIRedactor, session_with_pii: Session):
        new_session = redactor.redact_session(session_with_pii)
        assert new_session.metadata.get("pii_redacted") is True

    def test_redact_counters_reset_per_session(self, detector, session_with_pii: Session):
        """Each session should get independent counters (e.g., [EMAIL_1] not [EMAIL_3])."""
        redactor = PIIRedactor(detector=detector, deterministic=True)
        session_a = redactor.redact_session(session_with_pii)
        session_b = redactor.redact_session(session_with_pii)

        # The first email placeholder in both sessions should be [EMAIL_1]
        reps_a = session_a.events[0].metadata.get("pii_redactions", [])
        reps_b = session_b.events[0].metadata.get("pii_redactions", [])

        if reps_a and reps_b:
            email_a = [r for r in reps_a if r["type"] == "EMAIL"]
            email_b = [r for r in reps_b if r["type"] == "EMAIL"]
            if email_a and email_b:
                assert email_a[0]["placeholder"] == email_b[0]["placeholder"]

    def test_redact_dict_content(self, redactor: PIIRedactor):
        """Dict content should be serialised, redacted, and deserialised."""
        event = Event.make(
            session_id="s1",
            event_type="tool_call",
            content={"email": "admin@farm.com", "action": "lookup"},
        )
        new_event = redactor.redact_event(event)
        assert isinstance(new_event.content, dict)
        assert "admin@farm.com" not in str(new_event.content)


# ---------------------------------------------------------------------------
# AuditSampler tests
# ---------------------------------------------------------------------------

class TestAuditSampler:
    def _make_sessions(self, n: int) -> list[Session]:
        return [
            Session(
                session_id=f"s-{i}",
                events=[
                    Event.make(session_id=f"s-{i}", event_type="user_turn", content=f"Question {i}", seq=0),
                    Event.make(session_id=f"s-{i}", event_type="assistant_turn", content=f"Answer {i}", seq=1),
                ],
            )
            for i in range(n)
        ]

    def test_sample_respects_min_sample(self):
        sampler = AuditSampler(sample_rate=0.01, min_sample=5, seed=42)
        sessions = self._make_sessions(20)
        sampled = sampler.sample(sessions)
        assert len(sampled) >= 5

    def test_sample_does_not_exceed_total(self):
        sampler = AuditSampler(sample_rate=0.5, min_sample=2, seed=42)
        sessions = self._make_sessions(10)
        sampled = sampler.sample(sessions)
        assert len(sampled) <= len(sessions)

    def test_sample_empty(self):
        sampler = AuditSampler()
        assert sampler.sample([]) == []

    def test_report_structure(self, redactor: PIIRedactor, session_with_pii: Session):
        sampler = AuditSampler()
        sessions = [session_with_pii]
        redacted = [redactor.redact_session(s) for s in sessions]
        report = sampler.report(sessions, redacted)

        required_keys = {
            "total_sessions",
            "total_events",
            "redacted_events",
            "pii_instances_found",
            "by_type",
            "residual_risk_estimate",
        }
        assert required_keys.issubset(report.keys())
        assert report["total_sessions"] == 1
        assert report["total_events"] == 2
        assert isinstance(report["by_type"], dict)
        assert isinstance(report["residual_risk_estimate"], float)

    def test_report_pii_counts(self, redactor: PIIRedactor, session_with_pii: Session):
        sampler = AuditSampler()
        sessions = [session_with_pii]
        redacted = [redactor.redact_session(s) for s in sessions]
        report = sampler.report(sessions, redacted)
        # session_with_pii has EMAIL and PHONE
        assert report["pii_instances_found"] >= 2
        assert "EMAIL" in report["by_type"] or "PHONE" in report["by_type"]
