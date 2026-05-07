# PII Taxonomy

This document describes all PII categories detected and redacted by the pipeline, with specific notes on agriculture domain logs.

---

## PII Classes

| Name | Priority | Placeholder | Regex Description | When Seen in Agriculture Logs | Residual Risk Note |
|---|---|---|---|---|---|
| `SECRET_KEY` | 1 (highest) | `[SECRET_KEY]` | Matches key/token/secret/password assignments (e.g., `api_key=abc`) | API tokens in weather/market data integrations, database credentials | Low — regex is broad; some technical strings may match |
| `URL_TOKEN` | 1 | `[URL_REDACTED]` | HTTP(S) URLs containing auth/token/key/secret in path or query | Auth tokens in webhook URLs for IoT sensor feeds | Low — URL structure makes false positives rare |
| `AADHAAR` | 1 | `[ID]` | 12-digit number starting with 2-9 (with optional spaces) | Farmer registration data, PMFBY insurance submissions | Medium — numeric patterns can overlap with crop codes |
| `PAN` | 1 | `[ID]` | 10-char alphanumeric (ABCDE1234F pattern) | Land ownership records, payment processing | Low — highly specific pattern |
| `EMAIL` | 2 | `[EMAIL]` | Standard email address pattern | Farmer contact info, KVK registration, market alerts | Low — well-defined pattern |
| `PHONE` | 2 | `[PHONE]` | 10-digit Indian numbers, with optional +91 prefix | Farmer mobile numbers in advisory requests | Medium — 10-digit numbers overlap with crop codes and dates |
| `IP_ADDRESS` | 3 | `[IP_ADDRESS]` | IPv4 dotted-decimal notation | Server/IoT device addresses in span logs | Low — format is precise |
| `COORDINATES` | 3 | `[LOCATION]` | Latitude,Longitude decimal pair | GPS coordinates of farm fields, weather station locations | Medium — decimal numbers may appear in non-location contexts |
| `PERSON` (NER) | 50 | `[PERSON]` | spaCy NER entity label PERSON | Farmer names, agronomist names | High — NER has significant false negative rate |
| `ORG` (NER) | 50 | `[ORG]` | spaCy NER entity label ORG | Cooperative names, company names | Medium |
| `GPE` / `LOC` (NER) | 50 | `[LOCATION]` | spaCy NER labels for geopolitical entities and locations | Village names, district names | High — very common in agriculture queries; aggressive redaction may remove context |

---

## Deduplication

When two patterns match overlapping text spans, the **lower priority number wins** (higher priority). Ties are broken by longest match. This ensures, for example, that a URL containing an email address is redacted as `[URL_REDACTED]` rather than having the email portion separately replaced.

---

## Deterministic Replacement

In deterministic mode (default), each unique value within a session gets a numbered placeholder:
- First occurrence of `farmer@example.com` → `[EMAIL_1]`
- Second occurrence of the same value → `[EMAIL_1]` (same token)
- A different email → `[EMAIL_2]`

Counters reset at the start of each session.

---

## Audit Procedure

1. **Sampling:** The `AuditSampler` draws a stratified sample (by session length bucket: short / medium / long) at `sample_rate` (default 5%) with a minimum of `min_sample` (default 20) sessions.

2. **Comparison Report:** The report includes:
   - `total_sessions`, `total_events`
   - `redacted_events`: count of events with at least one PII replacement
   - `pii_instances_found`: total replacement count across all events
   - `by_type`: per-PII-type breakdown
   - `residual_risk_estimate`: fraction of unredacted sessions with substantial content (>200 chars), used as a heuristic for missed PII

3. **Human Review:** The sampled sessions (original + redacted) should be reviewed by a data annotator, who checks:
   - Were all PII instances replaced?
   - Were any non-PII strings incorrectly replaced (false positives)?
   - Do any `[PHONE]` replacements mask agronomic codes (e.g., NPK ratios like 20-20-0)?

4. **NER Augmentation:** Enable NER with `--use-ner` flag in the `redact` CLI command. Requires `en_core_web_sm` spaCy model. NER is disabled gracefully if the model is not installed.

---

## Agriculture Domain Notes

- **Phone-like strings:** NPK fertilizer ratios (e.g., `20-20-0`) and crop codes can resemble phone numbers. The PHONE regex is designed for Indian 10-digit numbers, but review borderline cases.
- **Coordinates:** Farm GPS coordinates are highly sensitive — exact field locations can reveal land ownership. However, district/state level location names (e.g., "Punjab", "Karnataka") are preserved for agricultural context.
- **Aadhaar:** Common in PM-KISAN, PMFBY, and cooperative loan records that may appear in session logs.
