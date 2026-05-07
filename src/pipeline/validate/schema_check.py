"""
Schema Validator.

Validates exported JSONL files against JSON Schema definitions.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema

from pipeline.schema import TrainingExample

# ---------------------------------------------------------------------------
# JSON Schemas
# ---------------------------------------------------------------------------

SFT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["messages", "metadata"],
    "properties": {
        "messages": {
            "type": "array",
            "minItems": 2,
            "items": {
                "type": "object",
                "required": ["role"],
                "properties": {
                    "role": {
                        "type": "string",
                        "enum": ["system", "user", "assistant", "tool"],
                    },
                    "content": {},
                },
            },
        },
        "metadata": {"type": "object"},
    },
}

DPO_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["prompt", "chosen", "rejected"],
    "properties": {
        "prompt": {"type": "array"},
        "chosen": {"type": "array"},
        "rejected": {"type": "array"},
    },
}


# ---------------------------------------------------------------------------
# SchemaValidator
# ---------------------------------------------------------------------------

class SchemaValidator:
    """Validate exported JSONL files against canonical JSON schemas."""

    def _validate_file(self, path: Path, schema: dict) -> dict[str, Any]:
        valid = 0
        invalid = 0
        errors: list[str] = []

        if not path.exists():
            return {"valid": 0, "invalid": 0, "errors": [f"File not found: {path}"]}

        with path.open(encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    invalid += 1
                    errors.append(f"Line {line_no}: JSON parse error: {exc}")
                    continue

                try:
                    jsonschema.validate(instance=obj, schema=schema)
                    valid += 1
                except jsonschema.ValidationError as exc:
                    invalid += 1
                    errors.append(f"Line {line_no}: {exc.message}")

        return {"valid": valid, "invalid": invalid, "errors": errors}

    def validate_sft_file(self, path: str | Path) -> dict[str, Any]:
        """Validate a SFT JSONL file. Returns {"valid", "invalid", "errors"}."""
        return self._validate_file(Path(path), SFT_SCHEMA)

    def validate_dpo_file(self, path: str | Path) -> dict[str, Any]:
        """Validate a DPO JSONL file. Returns {"valid", "invalid", "errors"}."""
        return self._validate_file(Path(path), DPO_SCHEMA)

    def validate_tool_names(
        self,
        examples: list[TrainingExample],
        allowed_tools: list[str],
    ) -> list[str]:
        """
        Return a list of warnings for tool names not in the allowed list.

        Inspects tool_calls in messages of each TrainingExample.
        """
        warnings: list[str] = []
        allowed_set = set(allowed_tools)

        for ex in examples:
            for msg in ex.messages:
                for tc in msg.get("tool_calls", []):
                    name = tc.get("function", {}).get("name", "")
                    if name and name not in allowed_set:
                        warnings.append(
                            f"Example {ex.example_id} (session {ex.session_id}): "
                            f"tool '{name}' not in allowed list."
                        )

        return warnings
