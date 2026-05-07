"""
Pytest fixtures for the pipeline test suite.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# Ensure the src directory is on the Python path when running tests directly
_SRC = Path(__file__).parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# Point to the config directory relative to the project root
_PROJECT_ROOT = Path(__file__).parent.parent
_CONFIG_DIR = _PROJECT_ROOT / "config"

from pipeline.schema import ComplexityTag, Event, Session


# ---------------------------------------------------------------------------
# Session fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def qa_session() -> Session:
    """A simple single-turn Q&A session."""
    return Session(
        session_id="test-qa-001",
        events=[
            Event.make(
                session_id="test-qa-001",
                event_type="system",
                content="You are an agricultural assistant.",
                seq=0,
            ),
            Event.make(
                session_id="test-qa-001",
                event_type="user_turn",
                content="What is the best fertilizer for wheat?",
                seq=1,
            ),
            Event.make(
                session_id="test-qa-001",
                event_type="assistant_turn",
                content="For wheat, NPK 20-20-0 is commonly recommended at sowing time.",
                seq=2,
            ),
        ],
    )


@pytest.fixture()
def multi_turn_qa_session() -> Session:
    """A multi-turn Q&A session (no tool calls)."""
    return Session(
        session_id="test-qa-002",
        events=[
            Event.make(
                session_id="test-qa-002",
                event_type="system",
                content="You are an agricultural assistant.",
                seq=0,
            ),
            Event.make(
                session_id="test-qa-002",
                event_type="user_turn",
                content="When should I sow wheat in Punjab?",
                seq=1,
            ),
            Event.make(
                session_id="test-qa-002",
                event_type="assistant_turn",
                content="Wheat sowing in Punjab is best done between mid-October and mid-November.",
                seq=2,
            ),
            Event.make(
                session_id="test-qa-002",
                event_type="user_turn",
                content="What variety should I use?",
                seq=3,
            ),
            Event.make(
                session_id="test-qa-002",
                event_type="assistant_turn",
                content="HD-2967 and PBW-343 are popular high-yielding varieties in Punjab.",
                seq=4,
            ),
        ],
    )


@pytest.fixture()
def agentic_session() -> Session:
    """A session with tool calls (soil_database lookup)."""
    return Session(
        session_id="test-ag-001",
        events=[
            Event.make(
                session_id="test-ag-001",
                event_type="system",
                content="You are an agricultural assistant.",
                seq=0,
            ),
            Event.make(
                session_id="test-ag-001",
                event_type="user_turn",
                content="What fertilizer should I use for paddy in Karnataka?",
                seq=1,
            ),
            Event.make(
                session_id="test-ag-001",
                event_type="tool_call",
                content={"region": "Karnataka", "crop": "paddy"},
                tool_name="soil_database",
                tool_call_id="tc-001",
                seq=2,
            ),
            Event.make(
                session_id="test-ag-001",
                event_type="tool_result",
                content='{"soil_type": "red laterite", "pH": 5.8, "N": "low", "P": "medium", "K": "high"}',
                tool_name="soil_database",
                tool_call_id="tc-001",
                seq=3,
            ),
            Event.make(
                session_id="test-ag-001",
                event_type="assistant_turn",
                content=(
                    "Based on the soil analysis, your paddy field has red laterite soil with "
                    "pH 5.8 and low nitrogen. I recommend applying urea at 100 kg/ha at transplanting."
                ),
                seq=4,
            ),
        ],
    )


@pytest.fixture()
def agentic_session_with_error() -> Session:
    """A session with a tool call, an error, and recovery."""
    return Session(
        session_id="test-ag-002",
        events=[
            Event.make(
                session_id="test-ag-002",
                event_type="user_turn",
                content="Check weather forecast for Pune tomorrow.",
                seq=0,
            ),
            Event.make(
                session_id="test-ag-002",
                event_type="tool_call",
                content={"location": "Pune", "days": 1},
                tool_name="weather_api",
                tool_call_id="tc-002",
                seq=1,
            ),
            Event.make(
                session_id="test-ag-002",
                event_type="error",
                content="weather_api: connection timeout",
                seq=2,
            ),
            Event.make(
                session_id="test-ag-002",
                event_type="assistant_turn",
                content="I could not retrieve the weather forecast due to a connection error. Please try again later.",
                seq=3,
            ),
        ],
    )


@pytest.fixture()
def session_with_pii() -> Session:
    """A session containing fake PII for redaction testing."""
    return Session(
        session_id="test-pii-001",
        events=[
            Event.make(
                session_id="test-pii-001",
                event_type="user_turn",
                content="My email is farmer@example.com and my phone is 9876543210. I need crop advice.",
                seq=0,
            ),
            Event.make(
                session_id="test-pii-001",
                event_type="assistant_turn",
                content="Thank you. For your crop query, I recommend consulting local Krishi Vigyan Kendra.",
                seq=1,
            ),
        ],
    )


@pytest.fixture()
def unmatched_tool_session() -> Session:
    """A session where a tool_call has no matching tool_result."""
    return Session(
        session_id="test-unmatched-001",
        events=[
            Event.make(
                session_id="test-unmatched-001",
                event_type="user_turn",
                content="What is the market price for tomatoes?",
                seq=0,
            ),
            Event.make(
                session_id="test-unmatched-001",
                event_type="tool_call",
                content={"crop": "tomato", "market": "APMC"},
                tool_name="market_prices",
                tool_call_id="tc-orphan",
                seq=1,
                metadata={"unmatched": True},  # pre-tagged
            ),
            Event.make(
                session_id="test-unmatched-001",
                event_type="assistant_turn",
                content="I could not retrieve the current market price. Please check your local APMC.",
                seq=2,
            ),
        ],
    )


# ---------------------------------------------------------------------------
# Config fixture
# ---------------------------------------------------------------------------

@pytest.fixture()
def pipeline_config() -> dict:
    """Loaded pipeline configuration dict."""
    import yaml

    config_path = _CONFIG_DIR / "pipeline.yaml"
    if config_path.exists():
        with config_path.open(encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    return {
        "system_prompt": "You are an agricultural assistant.",
        "tools": {"allowed": ["search", "weather_api", "soil_database", "market_prices"]},
        "splits": {"train": 0.8, "eval": 0.1, "test": 0.1, "seed": 42},
    }


@pytest.fixture()
def pii_config_path() -> Path:
    """Path to the PII rules YAML."""
    return _CONFIG_DIR / "pii_rules.yaml"


@pytest.fixture()
def detector(pii_config_path: Path):
    """A PIIDetector instance (no NER)."""
    from pipeline.privacy import PIIDetector

    return PIIDetector(config_path=pii_config_path, use_ner=False)


@pytest.fixture()
def redactor(detector):
    """A PIIRedactor instance (deterministic mode)."""
    from pipeline.privacy import PIIRedactor

    return PIIRedactor(detector=detector, deterministic=True)
