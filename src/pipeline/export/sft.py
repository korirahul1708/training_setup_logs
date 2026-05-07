"""
SFT Exporter.

Converts sessions + complexity tags to TrainingExample objects and writes
train/eval/test JSONL files.
"""
from __future__ import annotations

import json
import random
import uuid
from pathlib import Path
from typing import Any

from pipeline.schema import ComplexityTag, Session, TrainingExample


class SFTExporter:
    """Export sessions as SFT (LoRA-ready) JSONL datasets."""

    def __init__(self, cfg: dict, domain: str = "agriculture") -> None:
        self.cfg = cfg
        self.domain = domain
        self._system_prompt: str = cfg.get(
            "system_prompt",
            "You are a helpful assistant.",
        )
        splits_cfg = cfg.get("splits", {})
        self._train_frac: float = splits_cfg.get("train", 0.80)
        self._eval_frac: float = splits_cfg.get("eval", 0.10)
        self._test_frac: float = splits_cfg.get("test", 0.10)
        self._seed: int = splits_cfg.get("seed", 42)
        self._rng = random.Random(self._seed)

    # ------------------------------------------------------------------
    # Message construction helpers
    # ------------------------------------------------------------------

    def _build_messages(self, session: Session) -> list[dict[str, Any]]:
        """Build an OpenAI-compatible messages array from a session."""
        messages: list[dict[str, Any]] = []

        # System message
        has_system = any(e.event_type == "system" for e in session.events)
        if not has_system:
            messages.append({"role": "system", "content": self._system_prompt})

        # Pending tool_calls for grouping into an assistant message
        pending_tool_calls: list[dict[str, Any]] = []

        def _flush_tool_calls() -> None:
            """Emit an assistant message with buffered tool_calls."""
            if pending_tool_calls:
                messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": list(pending_tool_calls),
                    }
                )
                pending_tool_calls.clear()

        for event in session.events:
            etype = event.event_type

            if etype == "system":
                messages.append({"role": "system", "content": event.content or self._system_prompt})

            elif etype == "user_turn":
                _flush_tool_calls()
                messages.append({"role": "user", "content": event.content or ""})

            elif etype == "assistant_turn":
                _flush_tool_calls()
                messages.append({"role": "assistant", "content": event.content or ""})

            elif etype == "tool_call":
                # Buffer tool_calls; they'll be emitted together
                args = event.content
                if isinstance(args, dict):
                    args_str = json.dumps(args, ensure_ascii=False)
                elif args is None:
                    args_str = "{}"
                else:
                    args_str = str(args)

                tc_id = event.tool_call_id or str(uuid.uuid4())
                pending_tool_calls.append(
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {
                            "name": event.tool_name or "unknown_tool",
                            "arguments": args_str,
                        },
                    }
                )

            elif etype == "tool_result":
                _flush_tool_calls()
                content = event.content
                if isinstance(content, dict):
                    content = json.dumps(content, ensure_ascii=False)
                elif content is None:
                    content = ""
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": event.tool_call_id or "",
                        "content": str(content),
                    }
                )

            elif etype == "error":
                _flush_tool_calls()
                messages.append(
                    {
                        "role": "assistant",
                        "content": f"[ERROR] {event.content or ''}",
                    }
                )

        _flush_tool_calls()
        return messages

    def _task_type(self, session: Session) -> str:
        has_tool = any(e.event_type == "tool_call" for e in session.events)
        return "agentic" if has_tool else "qa"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def session_to_example(
        self,
        session: Session,
        complexity: ComplexityTag,
        split: str,
    ) -> TrainingExample:
        """Convert a session to a TrainingExample."""
        messages = self._build_messages(session)
        task_type = self._task_type(session)
        example_id = str(uuid.uuid4())

        return TrainingExample(
            example_id=example_id,
            session_id=session.session_id,
            messages=messages,
            split=split,
            task_type=task_type,
            domain=self.domain,
            complexity=complexity,
        )

    def assign_splits(self, examples: list[TrainingExample]) -> list[TrainingExample]:
        """Assign train/eval/test splits to a list of examples (in-place)."""
        indices = list(range(len(examples)))
        self._rng.shuffle(indices)

        n = len(indices)
        n_train = int(n * self._train_frac)
        n_eval = int(n * self._eval_frac)

        for rank, idx in enumerate(indices):
            if rank < n_train:
                examples[idx].split = "train"
            elif rank < n_train + n_eval:
                examples[idx].split = "eval"
            else:
                examples[idx].split = "test"

        return examples

    def export(
        self,
        examples: list[TrainingExample],
        output_dir: str | Path,
    ) -> Path:
        """
        Write train/eval/test JSONL files to output_dir.

        Each row: {"messages": [...], "metadata": {...}}

        Returns the output directory Path.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Assign splits if all are 'train' (default)
        if all(e.split == "train" for e in examples):
            self.assign_splits(examples)

        split_examples: dict[str, list[TrainingExample]] = {
            "train": [],
            "eval": [],
            "test": [],
        }
        for ex in examples:
            split_examples.setdefault(ex.split, []).append(ex)

        for split_name, split_exs in split_examples.items():
            if not split_exs:
                continue
            out_path = output_dir / f"{split_name}.jsonl"
            with out_path.open("w", encoding="utf-8") as fh:
                for ex in split_exs:
                    fh.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")

        return output_dir
