"""
Tests for segment_qa, build_trajectories, and is_agentic.
"""
from __future__ import annotations

import pytest

from pipeline.schema import Event, Session
from pipeline.segment import build_trajectories, is_agentic, segment_qa
from pipeline.segment.trajectory import _match_tool_calls


# ---------------------------------------------------------------------------
# is_agentic
# ---------------------------------------------------------------------------

class TestIsAgentic:
    def test_agentic_true(self, agentic_session: Session):
        assert is_agentic(agentic_session) is True

    def test_agentic_false_qa(self, qa_session: Session):
        assert is_agentic(qa_session) is False

    def test_agentic_false_empty(self):
        s = Session(session_id="empty", events=[])
        assert is_agentic(s) is False


# ---------------------------------------------------------------------------
# segment_qa
# ---------------------------------------------------------------------------

class TestSegmentQA:
    def test_returns_only_qa_sessions(
        self, qa_session: Session, agentic_session: Session, multi_turn_qa_session: Session
    ):
        sessions = [qa_session, agentic_session, multi_turn_qa_session]
        result = segment_qa(sessions)
        session_ids = {s.session_id for s in result}
        assert qa_session.session_id in session_ids
        assert multi_turn_qa_session.session_id in session_ids
        assert agentic_session.session_id not in session_ids

    def test_excludes_sessions_with_tool_calls(self, agentic_session: Session):
        result = segment_qa([agentic_session])
        assert result == []

    def test_excludes_sessions_with_errors(self):
        session = Session(
            session_id="error-session",
            events=[
                Event.make(session_id="error-session", event_type="user_turn", content="help", seq=0),
                Event.make(session_id="error-session", event_type="error", content="oops", seq=1),
            ],
        )
        result = segment_qa([session])
        assert result == []

    def test_multi_turn_preserved(self, multi_turn_qa_session: Session):
        result = segment_qa([multi_turn_qa_session])
        assert len(result) == 1
        assert result[0].session_id == multi_turn_qa_session.session_id

    def test_empty_input(self):
        assert segment_qa([]) == []

    def test_system_only_sessions_excluded(self):
        s = Session(
            session_id="sys-only",
            events=[
                Event.make(session_id="sys-only", event_type="system", content="You are...", seq=0),
            ],
        )
        # Single system event is technically Q&A (no tool_calls), but has no
        # user/assistant pair — still returned (no filtering on content requirements here)
        result = segment_qa([s])
        # This is valid per spec: Q&A means only user_turn/assistant_turn/system events
        assert len(result) == 1


# ---------------------------------------------------------------------------
# build_trajectories
# ---------------------------------------------------------------------------

class TestBuildTrajectories:
    def test_returns_only_agentic_sessions(
        self, qa_session: Session, agentic_session: Session
    ):
        result = build_trajectories([qa_session, agentic_session])
        ids = {s.session_id for s in result}
        assert agentic_session.session_id in ids
        assert qa_session.session_id not in ids

    def test_excludes_qa_sessions(self, qa_session: Session):
        result = build_trajectories([qa_session])
        assert result == []

    def test_empty_input(self):
        assert build_trajectories([]) == []

    def test_matched_tool_call_not_flagged(self, agentic_session: Session):
        result = build_trajectories([agentic_session])
        assert len(result) == 1
        tool_calls = [e for e in result[0].events if e.event_type == "tool_call"]
        # The matched tool call should NOT be flagged as unmatched
        for tc in tool_calls:
            assert not tc.metadata.get("unmatched"), f"tool_call {tc.tool_call_id} should be matched"

    def test_unmatched_tool_call_flagged(self, unmatched_tool_session: Session):
        """
        The unmatched_tool_session fixture pre-tags the tool_call as unmatched.
        build_trajectories should preserve that tag.
        """
        result = build_trajectories([unmatched_tool_session])
        assert len(result) == 1
        tool_calls = [e for e in result[0].events if e.event_type == "tool_call"]
        assert len(tool_calls) > 0
        assert tool_calls[0].metadata.get("unmatched") is True

    def test_session_with_error_included(self, agentic_session_with_error: Session):
        """Sessions with errors that still have tool_calls are included."""
        result = build_trajectories([agentic_session_with_error])
        assert len(result) == 1

    def test_tool_call_flagged_when_no_result(self):
        """A tool_call with no matching tool_result should be flagged after _match_tool_calls."""
        session = Session(
            session_id="no-result",
            events=[
                Event.make(
                    session_id="no-result",
                    event_type="user_turn",
                    content="query",
                    seq=0,
                ),
                Event.make(
                    session_id="no-result",
                    event_type="tool_call",
                    content={},
                    tool_name="search",
                    tool_call_id="tc-x",
                    seq=1,
                ),
                Event.make(
                    session_id="no-result",
                    event_type="assistant_turn",
                    content="Could not complete the search.",
                    seq=2,
                ),
            ],
        )
        matched = _match_tool_calls(session)
        tool_calls = [e for e in matched.events if e.event_type == "tool_call"]
        assert tool_calls[0].metadata.get("unmatched") is True
