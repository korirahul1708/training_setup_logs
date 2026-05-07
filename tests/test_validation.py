"""
Tests for SchemaValidator and IntegrityChecker.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from pipeline.schema import ComplexityTag, DPOExample, Event, Session, TrainingExample
from pipeline.validate import IntegrityChecker, SchemaValidator


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_valid_sft_row() -> dict:
    return {
        "messages": [
            {"role": "system", "content": "You are an agricultural assistant."},
            {"role": "user", "content": "What fertilizer for wheat?"},
            {"role": "assistant", "content": "NPK 20-20-0 is recommended."},
        ],
        "metadata": {"example_id": "ex-001", "task_type": "qa"},
    }


def _make_valid_dpo_row() -> dict:
    return {
        "prompt": [{"role": "user", "content": "How to treat wheat rust?"}],
        "chosen": [{"role": "assistant", "content": "Use propiconazole fungicide."}],
        "rejected": [{"role": "assistant", "content": "I don't know."}],
        "metadata": {},
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


# ---------------------------------------------------------------------------
# SchemaValidator tests
# ---------------------------------------------------------------------------

class TestSchemaValidator:
    def test_valid_sft_file(self):
        validator = SchemaValidator()
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "train.jsonl"
            _write_jsonl(p, [_make_valid_sft_row(), _make_valid_sft_row()])
            result = validator.validate_sft_file(p)
            assert result["valid"] == 2
            assert result["invalid"] == 0
            assert result["errors"] == []

    def test_invalid_sft_missing_messages(self):
        validator = SchemaValidator()
        bad_row = {"metadata": {"task_type": "qa"}}  # missing "messages"
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "train.jsonl"
            _write_jsonl(p, [bad_row])
            result = validator.validate_sft_file(p)
            assert result["invalid"] >= 1
            assert len(result["errors"]) >= 1

    def test_invalid_sft_wrong_role(self):
        validator = SchemaValidator()
        bad_row = {
            "messages": [
                {"role": "unknown_role", "content": "hi"},
                {"role": "user", "content": "hello"},
            ],
            "metadata": {},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "train.jsonl"
            _write_jsonl(p, [bad_row])
            result = validator.validate_sft_file(p)
            assert result["invalid"] >= 1

    def test_invalid_sft_too_few_messages(self):
        validator = SchemaValidator()
        bad_row = {
            "messages": [{"role": "user", "content": "hello"}],  # only 1 message
            "metadata": {},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "train.jsonl"
            _write_jsonl(p, [bad_row])
            result = validator.validate_sft_file(p)
            assert result["invalid"] >= 1

    def test_valid_dpo_file(self):
        validator = SchemaValidator()
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "dpo.jsonl"
            _write_jsonl(p, [_make_valid_dpo_row()])
            result = validator.validate_dpo_file(p)
            assert result["valid"] == 1
            assert result["invalid"] == 0

    def test_invalid_dpo_missing_chosen(self):
        validator = SchemaValidator()
        bad_row = {
            "prompt": [{"role": "user", "content": "question"}],
            "rejected": [{"role": "assistant", "content": "bad answer"}],
            # missing "chosen"
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "dpo.jsonl"
            _write_jsonl(p, [bad_row])
            result = validator.validate_dpo_file(p)
            assert result["invalid"] >= 1

    def test_file_not_found(self):
        validator = SchemaValidator()
        result = validator.validate_sft_file("/nonexistent/path/file.jsonl")
        assert result["invalid"] == 0
        assert any("not found" in e.lower() for e in result["errors"])

    def test_validate_tool_names(self, pipeline_config: dict):
        from pipeline.export import SFTExporter
        from pipeline.tag import tag_complexity

        # Build an example from the agentic_session fixture inline
        from pipeline.schema import Session, Event

        session = Session(
            session_id="tv-001",
            events=[
                Event.make(session_id="tv-001", event_type="user_turn", content="question", seq=0),
                Event.make(session_id="tv-001", event_type="tool_call", content={},
                           tool_name="unknown_tool_xyz", tool_call_id="tc-1", seq=1),
                Event.make(session_id="tv-001", event_type="tool_result", content="result",
                           tool_call_id="tc-1", seq=2),
                Event.make(session_id="tv-001", event_type="assistant_turn", content="ans", seq=3),
            ],
        )
        exporter = SFTExporter(cfg=pipeline_config)
        complexity = tag_complexity(session)
        example = exporter.session_to_example(session, complexity, split="train")

        validator = SchemaValidator()
        allowed = ["search", "weather_api", "soil_database"]
        warnings = validator.validate_tool_names([example], allowed)
        assert any("unknown_tool_xyz" in w for w in warnings)


# ---------------------------------------------------------------------------
# IntegrityChecker tests
# ---------------------------------------------------------------------------

class TestIntegrityChecker:
    def test_trajectory_consistency_matched_tools(self, agentic_session: Session):
        checker = IntegrityChecker()
        violations = checker.check_trajectory_consistency(agentic_session)
        # agentic_session has matched tool_calls
        assert all("no matching tool_result" not in v for v in violations)

    def test_trajectory_consistency_unmatched_tool(self, unmatched_tool_session: Session):
        checker = IntegrityChecker()
        violations = checker.check_trajectory_consistency(unmatched_tool_session)
        assert any("no matching tool_result" in v for v in violations)

    def test_trajectory_consistency_consecutive_user_turns(self):
        checker = IntegrityChecker()
        session = Session(
            session_id="bad-seq",
            events=[
                Event.make(session_id="bad-seq", event_type="user_turn", content="q1", seq=0),
                Event.make(session_id="bad-seq", event_type="user_turn", content="q2", seq=1),
                Event.make(session_id="bad-seq", event_type="assistant_turn", content="ans", seq=2),
            ],
        )
        violations = checker.check_trajectory_consistency(session)
        assert any("consecutive user_turn" in v for v in violations)

    def test_trajectory_consistency_empty_tool_result(self):
        checker = IntegrityChecker()
        session = Session(
            session_id="empty-result",
            events=[
                Event.make(session_id="empty-result", event_type="user_turn", content="q", seq=0),
                Event.make(session_id="empty-result", event_type="tool_call", content={},
                           tool_name="search", tool_call_id="tc-e", seq=1),
                Event.make(session_id="empty-result", event_type="tool_result", content="",
                           tool_call_id="tc-e", seq=2),
                Event.make(session_id="empty-result", event_type="assistant_turn", content="ans", seq=3),
            ],
        )
        violations = checker.check_trajectory_consistency(session)
        assert any("empty content" in v for v in violations)

    def test_check_split_leakage_near_identical(self, pipeline_config: dict):
        from pipeline.export import SFTExporter
        from pipeline.tag import tag_complexity

        checker = IntegrityChecker()
        # Create an SFT example and a DPO example with the same prompt text
        common_user_text = "What is the best time to sow wheat in Punjab for maximum yield"

        sft_example = TrainingExample(
            example_id="sft-1",
            session_id="s1",
            messages=[
                {"role": "system", "content": "You are an agricultural assistant."},
                {"role": "user", "content": common_user_text},
                {"role": "assistant", "content": "Mid-October to mid-November."},
            ],
            split="train",
            task_type="qa",
            domain="agriculture",
            complexity=ComplexityTag(),
        )

        dpo_example = DPOExample(
            example_id="dpo-1",
            prompt=[{"role": "user", "content": common_user_text}],
            chosen=[{"role": "assistant", "content": "Mid-October."}],
            rejected=[{"role": "assistant", "content": "Any time is fine."}],
        )

        warnings = checker.check_split_leakage([sft_example], [dpo_example], similarity_threshold=0.5)
        assert len(warnings) > 0, "Should warn about near-identical prompts"

    def test_check_split_leakage_different_prompts(self, pipeline_config: dict):
        checker = IntegrityChecker()

        sft_example = TrainingExample(
            example_id="sft-2",
            session_id="s2",
            messages=[
                {"role": "user", "content": "How to treat wheat rust fungus disease"},
                {"role": "assistant", "content": "Use propiconazole fungicide."},
            ],
            split="train",
            task_type="qa",
            domain="agriculture",
            complexity=ComplexityTag(),
        )

        dpo_example = DPOExample(
            example_id="dpo-2",
            prompt=[{"role": "user", "content": "Best irrigation method for rice paddy fields"}],
            chosen=[{"role": "assistant", "content": "Flood irrigation is traditional."}],
            rejected=[{"role": "assistant", "content": "No irrigation needed."}],
        )

        warnings = checker.check_split_leakage([sft_example], [dpo_example], similarity_threshold=0.9)
        assert len(warnings) == 0

    def test_check_no_pii_leaked_clean(self, detector, pipeline_config: dict):
        checker = IntegrityChecker()
        example = TrainingExample(
            example_id="clean-1",
            session_id="s1",
            messages=[
                {"role": "user", "content": "What fertilizer for wheat?"},
                {"role": "assistant", "content": "NPK 20-20-0 is recommended."},
            ],
            split="train",
            task_type="qa",
            domain="agriculture",
            complexity=ComplexityTag(),
        )
        findings = checker.check_no_pii_leaked([example], detector)
        assert findings == []

    def test_check_no_pii_leaked_detects_pii(self, detector, pipeline_config: dict):
        checker = IntegrityChecker()
        example = TrainingExample(
            example_id="dirty-1",
            session_id="s2",
            messages=[
                {"role": "user", "content": "My email is farmer@example.com, help me."},
                {"role": "assistant", "content": "Sure."},
            ],
            split="train",
            task_type="qa",
            domain="agriculture",
            complexity=ComplexityTag(),
        )
        findings = checker.check_no_pii_leaked([example], detector)
        assert len(findings) > 0
        assert any("EMAIL" in f for f in findings)
