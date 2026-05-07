"""
Tests for SFTExporter and DPOExporter.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import jsonschema
import pytest

from pipeline.export import DPOExporter, SFTExporter
from pipeline.schema import ComplexityTag, DPOExample, Session, TrainingExample
from pipeline.tag import tag_complexity
from pipeline.validate.schema_check import DPO_SCHEMA, SFT_SCHEMA


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def simple_complexity() -> ComplexityTag:
    return ComplexityTag(steps=2, tools=[], outcome="success")


@pytest.fixture()
def agentic_complexity() -> ComplexityTag:
    return ComplexityTag(steps=4, tools=["soil_database"], outcome="success")


# ---------------------------------------------------------------------------
# SFTExporter tests
# ---------------------------------------------------------------------------

class TestSFTExporter:
    def test_qa_session_produces_valid_messages(
        self, pipeline_config: dict, qa_session: Session, simple_complexity: ComplexityTag
    ):
        exporter = SFTExporter(cfg=pipeline_config)
        example = exporter.session_to_example(qa_session, simple_complexity, split="train")
        assert isinstance(example.messages, list)
        assert len(example.messages) >= 2

        roles = [m["role"] for m in example.messages]
        assert "user" in roles
        assert "assistant" in roles

    def test_qa_session_task_type(
        self, pipeline_config: dict, qa_session: Session, simple_complexity: ComplexityTag
    ):
        exporter = SFTExporter(cfg=pipeline_config)
        example = exporter.session_to_example(qa_session, simple_complexity, split="train")
        assert example.task_type == "qa"

    def test_agentic_session_task_type(
        self,
        pipeline_config: dict,
        agentic_session: Session,
        agentic_complexity: ComplexityTag,
    ):
        exporter = SFTExporter(cfg=pipeline_config)
        example = exporter.session_to_example(agentic_session, agentic_complexity, split="train")
        assert example.task_type == "agentic"

    def test_agentic_session_has_tool_calls_in_messages(
        self,
        pipeline_config: dict,
        agentic_session: Session,
        agentic_complexity: ComplexityTag,
    ):
        exporter = SFTExporter(cfg=pipeline_config)
        example = exporter.session_to_example(agentic_session, agentic_complexity, split="train")

        # Find assistant message with tool_calls
        tool_call_messages = [
            m for m in example.messages if m.get("role") == "assistant" and m.get("tool_calls")
        ]
        assert len(tool_call_messages) >= 1, "Agentic session should produce tool_calls in assistant message"

        tc = tool_call_messages[0]["tool_calls"][0]
        assert tc["type"] == "function"
        assert "name" in tc["function"]
        assert "arguments" in tc["function"]

    def test_agentic_session_has_tool_role_messages(
        self,
        pipeline_config: dict,
        agentic_session: Session,
        agentic_complexity: ComplexityTag,
    ):
        exporter = SFTExporter(cfg=pipeline_config)
        example = exporter.session_to_example(agentic_session, agentic_complexity, split="train")
        tool_roles = [m for m in example.messages if m.get("role") == "tool"]
        assert len(tool_roles) >= 1

    def test_system_message_added_when_missing(
        self, pipeline_config: dict, qa_session: Session, simple_complexity: ComplexityTag
    ):
        # Remove system event
        non_system_events = [e for e in qa_session.events if e.event_type != "system"]
        session_no_system = qa_session.copy(events=non_system_events)

        exporter = SFTExporter(cfg=pipeline_config)
        example = exporter.session_to_example(session_no_system, simple_complexity, split="train")
        roles = [m["role"] for m in example.messages]
        assert roles[0] == "system"

    def test_export_writes_jsonl_files(
        self,
        pipeline_config: dict,
        qa_session: Session,
        agentic_session: Session,
        simple_complexity: ComplexityTag,
        agentic_complexity: ComplexityTag,
    ):
        exporter = SFTExporter(cfg=pipeline_config)
        examples = [
            exporter.session_to_example(qa_session, simple_complexity, split="train"),
            exporter.session_to_example(agentic_session, agentic_complexity, split="train"),
        ]
        exporter.assign_splits(examples)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            exporter.export(examples, out_dir)
            jsonl_files = list(out_dir.glob("*.jsonl"))
            assert len(jsonl_files) > 0

    def test_exported_rows_pass_sft_schema(
        self,
        pipeline_config: dict,
        qa_session: Session,
        simple_complexity: ComplexityTag,
    ):
        exporter = SFTExporter(cfg=pipeline_config)
        example = exporter.session_to_example(qa_session, simple_complexity, split="train")
        row = example.to_dict()
        # Should not raise
        jsonschema.validate(instance=row, schema=SFT_SCHEMA)

    def test_exported_agentic_rows_pass_sft_schema(
        self,
        pipeline_config: dict,
        agentic_session: Session,
        agentic_complexity: ComplexityTag,
    ):
        exporter = SFTExporter(cfg=pipeline_config)
        example = exporter.session_to_example(agentic_session, agentic_complexity, split="train")
        row = example.to_dict()
        jsonschema.validate(instance=row, schema=SFT_SCHEMA)

    def test_metadata_contains_required_fields(
        self, pipeline_config: dict, qa_session: Session, simple_complexity: ComplexityTag
    ):
        exporter = SFTExporter(cfg=pipeline_config)
        example = exporter.session_to_example(qa_session, simple_complexity, split="train")
        meta = example.to_dict()["metadata"]
        assert "example_id" in meta
        assert "session_id" in meta
        assert "task_type" in meta
        assert "domain" in meta
        assert "complexity" in meta


# ---------------------------------------------------------------------------
# DPOExporter tests
# ---------------------------------------------------------------------------

class TestDPOExporter:
    def test_from_trajectory_pairs_structure(
        self,
        pipeline_config: dict,
        agentic_session: Session,
        multi_turn_qa_session: Session,
        agentic_complexity: ComplexityTag,
    ):
        exporter = DPOExporter(cfg=pipeline_config)
        example = exporter.from_trajectory_pairs(
            chosen_session=agentic_session,
            rejected_session=multi_turn_qa_session,
            chosen_complexity=agentic_complexity,
        )
        assert isinstance(example, DPOExample)
        assert isinstance(example.prompt, list)
        assert isinstance(example.chosen, list)
        assert isinstance(example.rejected, list)

    def test_from_trajectory_pairs_prompt_contains_user_turn(
        self,
        pipeline_config: dict,
        agentic_session: Session,
        multi_turn_qa_session: Session,
        agentic_complexity: ComplexityTag,
    ):
        exporter = DPOExporter(cfg=pipeline_config)
        example = exporter.from_trajectory_pairs(
            chosen_session=agentic_session,
            rejected_session=multi_turn_qa_session,
            chosen_complexity=agentic_complexity,
        )
        # Prompt should contain at least a user message
        assert any(m.get("role") == "user" for m in example.prompt)

    def test_from_trajectory_pairs_passes_dpo_schema(
        self,
        pipeline_config: dict,
        agentic_session: Session,
        multi_turn_qa_session: Session,
        agentic_complexity: ComplexityTag,
    ):
        exporter = DPOExporter(cfg=pipeline_config)
        example = exporter.from_trajectory_pairs(
            chosen_session=agentic_session,
            rejected_session=multi_turn_qa_session,
            chosen_complexity=agentic_complexity,
        )
        row = example.to_dict()
        jsonschema.validate(instance=row, schema=DPO_SCHEMA)

    def test_from_feedback_flags_positive(
        self,
        pipeline_config: dict,
        qa_session: Session,
        simple_complexity: ComplexityTag,
    ):
        exporter = DPOExporter(cfg=pipeline_config)
        feedback = {
            "turn_idx": 2,  # assistant_turn
            "signal": "positive",
            "edit": "A different but inferior response.",
        }
        example = exporter.from_feedback_flags(qa_session, simple_complexity, feedback)
        assert example is not None
        assert isinstance(example.chosen, list)
        assert isinstance(example.rejected, list)

    def test_from_feedback_flags_negative(
        self,
        pipeline_config: dict,
        qa_session: Session,
        simple_complexity: ComplexityTag,
    ):
        exporter = DPOExporter(cfg=pipeline_config)
        feedback = {
            "turn_idx": 2,
            "signal": "negative",
            "edit": "A better corrected response about NPK fertilizers.",
        }
        example = exporter.from_feedback_flags(qa_session, simple_complexity, feedback)
        assert example is not None
        # For negative signal, chosen = edit, rejected = original
        assert example.chosen[0]["content"] == "A better corrected response about NPK fertilizers."

    def test_from_feedback_flags_invalid_idx(
        self,
        pipeline_config: dict,
        qa_session: Session,
        simple_complexity: ComplexityTag,
    ):
        exporter = DPOExporter(cfg=pipeline_config)
        feedback = {"turn_idx": 99, "signal": "positive", "edit": None}
        result = exporter.from_feedback_flags(qa_session, simple_complexity, feedback)
        assert result is None

    def test_export_writes_dpo_jsonl(
        self,
        pipeline_config: dict,
        agentic_session: Session,
        multi_turn_qa_session: Session,
        agentic_complexity: ComplexityTag,
    ):
        exporter = DPOExporter(cfg=pipeline_config)
        example = exporter.from_trajectory_pairs(
            chosen_session=agentic_session,
            rejected_session=multi_turn_qa_session,
            chosen_complexity=agentic_complexity,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            exporter.export([example], out_dir)
            dpo_file = out_dir / "dpo.jsonl"
            assert dpo_file.exists()

            with dpo_file.open() as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
            assert len(rows) == 1
            jsonschema.validate(instance=rows[0], schema=DPO_SCHEMA)
