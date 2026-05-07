# Export Formats

This document describes the JSONL output formats produced by the SFT and DPO exporters.

---

## Chat Template

Both SFT and DPO exports use the **ChatML** format internally. Message arrays follow OpenAI's chat completion API structure and are compatible with most LoRA fine-tuning frameworks (LLaMA-Factory, Axolotl, TRL).

---

## SFT JSONL Format

### Schema

Each line in `train.jsonl`, `eval.jsonl`, and `test.jsonl` is a JSON object with this structure:

```json
{
  "messages": [ ... ],
  "metadata": { ... }
}
```

### `messages` Array

| Role | When Present | Special Fields |
|---|---|---|
| `"system"` | Always first (from config or source log) | `content`: string |
| `"user"` | Each user turn | `content`: string |
| `"assistant"` | Each assistant response; OR tool-call dispatch | For tool calls: `content: null`, `tool_calls: [...]` |
| `"tool"` | Each tool result | `tool_call_id`: matching ID, `content`: string |

### `metadata` Object

| Field | Type | Description |
|---|---|---|
| `example_id` | str (UUID) | Unique identifier for this training example |
| `session_id` | str | Source session identifier |
| `split` | str | `"train"`, `"eval"`, or `"test"` |
| `task_type` | str | `"qa"` for pure Q&A, `"agentic"` for sessions with tool calls |
| `domain` | str | `"agriculture"` |
| `complexity` | dict | ComplexityTag fields (see complexity_tags.md) |

---

### Annotated Example: Q&A Session

```json
{
  "messages": [
    {
      "role": "system",
      "content": "You are an agricultural assistant helping farmers with crop management, soil analysis, and market information."
    },
    {
      "role": "user",
      "content": "What is the best time to plant wheat in Punjab?"
    },
    {
      "role": "assistant",
      "content": "The best time to plant wheat in Punjab is from mid-October to mid-November."
    }
  ],
  "metadata": {
    "example_id": "f3a2b1c0-...",
    "session_id": "qa-001",
    "split": "train",
    "task_type": "qa",
    "domain": "agriculture",
    "complexity": {
      "steps": 2,
      "tools": [],
      "recovery_steps": 0,
      "ambiguous": false,
      "outcome": "success",
      "hardness": null
    }
  }
}
```

---

### Annotated Example: Agentic Session

```json
{
  "messages": [
    {
      "role": "system",
      "content": "You are an agricultural assistant helping farmers with crop management, soil analysis, and market information."
    },
    {
      "role": "user",
      "content": "What fertilizer should I use for my paddy field in Karnataka?"
    },
    {
      "role": "assistant",
      "content": null,
      "tool_calls": [
        {
          "id": "tc-1",
          "type": "function",
          "function": {
            "name": "soil_database",
            "arguments": "{\"region\": \"Karnataka\", \"crop\": \"paddy\"}"
          }
        }
      ]
    },
    {
      "role": "tool",
      "tool_call_id": "tc-1",
      "content": "{\"soil_type\": \"red laterite\", \"pH\": 5.8, \"N\": \"low\"}"
    },
    {
      "role": "assistant",
      "content": "Based on the soil analysis, your paddy field has red laterite soil with pH 5.8 and low nitrogen..."
    }
  ],
  "metadata": {
    "example_id": "a1b2c3d4-...",
    "session_id": "ag-001",
    "split": "train",
    "task_type": "agentic",
    "domain": "agriculture",
    "complexity": {
      "steps": 4,
      "tools": ["soil_database"],
      "recovery_steps": 0,
      "ambiguous": false,
      "outcome": "success",
      "hardness": null
    }
  }
}
```

---

## DPO JSONL Format

Each line in `dpo.jsonl` is a JSON object:

```json
{
  "prompt": [ ... ],
  "chosen": [ ... ],
  "rejected": [ ... ],
  "metadata": { ... }
}
```

### Fields

| Field | Type | Description |
|---|---|---|
| `prompt` | `list[dict]` | Messages up to and including the last shared user turn (the preference context) |
| `chosen` | `list[dict]` | The preferred assistant response sequence (may include tool calls + results for agentic pairs) |
| `rejected` | `list[dict]` | The less preferred assistant response sequence |
| `metadata.example_id` | str | UUID for this DPO example |
| `metadata.source` | str | `"trajectory_pair"` (from paired sessions) or `"feedback_flag"` (from explicit turn-level feedback) |
| `metadata.chosen_session_id` | str | Source session for the chosen completion |
| `metadata.rejected_session_id` | str | Source session for the rejected completion |
| `metadata.complexity` | dict | Complexity tag from the chosen session |

---

### Annotated DPO Example

```json
{
  "prompt": [
    {
      "role": "user",
      "content": "What fertilizer should I use for paddy in Karnataka?"
    }
  ],
  "chosen": [
    {
      "role": "assistant",
      "content": null,
      "tool_calls": [
        {
          "id": "tc-1",
          "type": "function",
          "function": {
            "name": "soil_database",
            "arguments": "{\"region\": \"Karnataka\", \"crop\": \"paddy\"}"
          }
        }
      ]
    },
    {
      "role": "tool",
      "tool_call_id": "tc-1",
      "content": "{\"soil_type\": \"red laterite\", \"pH\": 5.8}"
    },
    {
      "role": "assistant",
      "content": "Based on the soil analysis, your paddy field needs urea at 100 kg/ha..."
    }
  ],
  "rejected": [
    {
      "role": "assistant",
      "content": "Use NPK fertilizer. I cannot tell you the exact dose without soil data."
    }
  ],
  "metadata": {
    "example_id": "d1e2f3a4-...",
    "source": "trajectory_pair",
    "chosen_session_id": "ag-001",
    "rejected_session_id": "ag-003",
    "complexity": {
      "steps": 4,
      "tools": ["soil_database"],
      "recovery_steps": 0,
      "ambiguous": false,
      "outcome": "success",
      "hardness": null
    }
  }
}
```
