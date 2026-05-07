# Complexity Tags

The `ComplexityTag` dataclass captures structural and semantic complexity metrics for each training session. These tags guide curriculum learning and training schedule decisions.

---

## Field Definitions

| Field | Type | Description |
|---|---|---|
| `steps` | `int` | Total count of `user_turn + assistant_turn + tool_call` events in the session. Measures conversational length and depth. |
| `tools` | `list[str]` | Unique tool names invoked in the session (from `tool_call` events). Empty for pure Q&A sessions. |
| `recovery_steps` | `int` | Number of `assistant_turn` events that immediately follow an `error` event or an unmatched `tool_call`. Indicates error recovery capability. |
| `ambiguous` | `bool` | True if any `user_turn` is very short (< 10 chars) OR ends with "?" without a directly following `assistant_turn`. Indicates under-specified user intent. |
| `outcome` | `str` | One of: `"success"`, `"failure"`, `"partial"`, `"unknown"`. See outcome rules below. |
| `hardness` | `float \| None` | Reference model loss score (lower = easier). Populated by an external scorer; `null` if no scorer is configured. |

---

## Outcome Rules

| Outcome | Condition |
|---|---|
| `"failure"` | Last event is an `error` event, OR all `tool_call` events are unmatched (no results) |
| `"success"` | Last event is `assistant_turn`, no `error` events, no unmatched `tool_call` events |
| `"partial"` | Some `tool_call` events succeeded AND some are unmatched, OR there are errors but the session ends with an `assistant_turn` |
| `"unknown"` | None of the above conditions are met |

---

## Training Schedule Mapping

| Complexity Profile | Steps | Tools | Recovery | Ambiguous | Outcome | Recommended Phase |
|---|---|---|---|---|---|---|
| Simple Q&A | ≤ 2 | 0 | 0 | No | success | Phase 1: Warm-up (SFT basics) |
| Multi-turn Q&A | 3–6 | 0 | 0 | No | success | Phase 1–2: Core SFT |
| Single-tool agentic | 3–5 | 1 | 0 | No | success | Phase 2: Tool use introduction |
| Multi-tool agentic | 5–8 | 2–4 | 0 | No | success | Phase 3: Complex tool orchestration |
| Error recovery | any | any | ≥ 1 | any | partial | Phase 3: Robustness training |
| Ambiguous intent | any | any | any | Yes | any | Phase 4: DPO / preference tuning |
| Failed trajectory | any | any | any | any | failure | Phase 4: DPO negative examples |
| High hardness | any | any | any | any | any | Phase 5: Hard example mining |

---

## Examples

### Example 1: Simple Q&A (steps=2, tools=[], outcome=success)

```python
ComplexityTag(steps=2, tools=[], recovery_steps=0, ambiguous=False, outcome="success", hardness=None)
```

Session: `[user_turn, assistant_turn]`

Training use: Phase 1 warm-up; teach basic agricultural Q&A patterns.

---

### Example 2: Multi-tool Agentic (steps=6, tools=["soil_database", "weather_api"], outcome=success)

```python
ComplexityTag(steps=6, tools=["soil_database", "weather_api"], recovery_steps=0, ambiguous=False, outcome="success", hardness=None)
```

Session: `[system, user_turn, tool_call(soil_db), tool_result, tool_call(weather), tool_result, assistant_turn]`

Training use: Phase 3; teaches parallel tool orchestration and result synthesis.

---

### Example 3: Error Recovery (steps=4, tools=["weather_api"], recovery_steps=1, outcome=partial)

```python
ComplexityTag(steps=4, tools=["weather_api"], recovery_steps=1, ambiguous=False, outcome="partial", hardness=None)
```

Session: `[user_turn, tool_call(weather), error, assistant_turn(recovery)]`

Training use: Phase 3–4; teaches graceful degradation when tools fail.

---

### Example 4: Ambiguous Query with DPO Signal (ambiguous=True, outcome=unknown)

```python
ComplexityTag(steps=3, tools=[], recovery_steps=0, ambiguous=True, outcome="unknown", hardness=None)
```

Session: `[user_turn("?"), user_turn, assistant_turn]`

Training use: Phase 4 DPO; pair with a clarification-seeking response as the preferred completion.

---

## Hardness Score (Future)

When `hardness_model` is set in `config/pipeline.yaml`, a reference LLM computes per-token log-likelihood on the assistant completion. The normalised negative log-likelihood becomes the `hardness` score:

- `hardness < 0.3`: Easy (model already handles well)
- `hardness 0.3–0.7`: Medium (beneficial for standard fine-tuning)
- `hardness > 0.7`: Hard (valuable for late-stage training or curriculum emphasis)
