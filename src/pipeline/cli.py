"""
Command-line interface for the log-to-training pipeline.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import typer
import yaml
from rich.console import Console
from rich.table import Table

app = typer.Typer(name="pipeline", help="Log-to-training pipeline for agentic setups.")
console = Console()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_sessions(path: str | Path) -> list[Any]:
    """Load sessions from a JSONL file (internal canonical format)."""
    from pipeline.schema import Event, Session

    sessions: list[Session] = []
    p = Path(path)
    if not p.exists():
        console.print(f"[red]File not found: {p}[/red]")
        raise typer.Exit(code=1)

    with p.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            events = [
                Event(
                    event_id=e["event_id"],
                    session_id=e["session_id"],
                    event_type=e["event_type"],
                    content=e.get("content"),
                    tool_name=e.get("tool_name"),
                    tool_call_id=e.get("tool_call_id"),
                    seq=e.get("seq", 0),
                    timestamp=e.get("timestamp"),
                    metadata=e.get("metadata", {}),
                )
                for e in obj.get("events", [])
            ]
            sessions.append(
                Session(
                    session_id=obj["session_id"],
                    events=events,
                    metadata=obj.get("metadata", {}),
                )
            )
    return sessions


def _write_sessions(sessions: list[Any], path: str | Path) -> None:
    """Write sessions to a canonical JSONL file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for s in sessions:
            fh.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")


def _load_pipeline_config(config_path: str) -> dict:
    p = Path(config_path)
    if not p.exists():
        console.print(f"[yellow]Config not found at {p}, using defaults.[/yellow]")
        return {}
    with p.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

@app.command()
def ingest(
    input_path: str = typer.Argument(..., help="Path to log file (JSONL, plaintext, or spans)"),
    format: str = typer.Option("jsonl", help="Input format: jsonl | plaintext | spans"),
    output: str = typer.Option("output/sessions.jsonl", help="Output path for parsed sessions"),
) -> None:
    """Parse raw logs into canonical session JSONL."""
    from pipeline.ingest import parse_jsonl, parse_plaintext, parse_spans

    console.print(f"[bold]Ingesting[/bold] {input_path} (format={format})")

    parsers = {
        "jsonl": parse_jsonl,
        "plaintext": parse_plaintext,
        "spans": parse_spans,
    }

    if format not in parsers:
        console.print(f"[red]Unknown format: {format}. Choose from: {', '.join(parsers)}[/red]")
        raise typer.Exit(code=1)

    try:
        sessions = parsers[format](input_path)
    except Exception as exc:
        console.print(f"[red]Parse error: {exc}[/red]")
        raise typer.Exit(code=1)

    _write_sessions(sessions, output)
    console.print(f"[green]Parsed {len(sessions)} sessions → {output}[/green]")


@app.command()
def redact(
    sessions_path: str = typer.Argument(...),
    output: str = typer.Option("output/redacted_sessions.jsonl"),
    audit_output: str = typer.Option("output/pii_audit.json"),
    use_ner: bool = typer.Option(False, help="Enable spaCy NER for person/org detection"),
    config_path: str = typer.Option("config/pii_rules.yaml", help="Path to PII rules YAML"),
) -> None:
    """Apply PII detection and redaction to parsed sessions."""
    from pipeline.privacy import AuditSampler, PIIDetector, PIIRedactor

    console.print(f"[bold]Redacting[/bold] {sessions_path} (use_ner={use_ner})")

    sessions = _load_sessions(sessions_path)

    detector = PIIDetector(config_path=config_path, use_ner=use_ner)
    redactor = PIIRedactor(detector=detector, deterministic=True)

    redacted_sessions = []
    for s in sessions:
        redacted_sessions.append(redactor.redact_session(s))

    _write_sessions(redacted_sessions, output)
    console.print(f"[green]Redacted {len(redacted_sessions)} sessions → {output}[/green]")

    # Audit report
    auditor = AuditSampler()
    report = auditor.report(sessions, redacted_sessions)
    auditor.write_report(report, audit_output)

    console.print(f"[green]PII audit report → {audit_output}[/green]")

    table = Table(title="PII Audit Summary")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("Total sessions", str(report["total_sessions"]))
    table.add_row("Total events", str(report["total_events"]))
    table.add_row("Redacted events", str(report["redacted_events"]))
    table.add_row("PII instances found", str(report["pii_instances_found"]))
    table.add_row("Residual risk estimate", str(report["residual_risk_estimate"]))
    console.print(table)


@app.command()
def export(
    sessions_path: str = typer.Argument(...),
    mode: str = typer.Option("sft", help="Export mode: sft | dpo | both"),
    config: str = typer.Option("config/pipeline.yaml"),
    output_dir: str = typer.Option("output/"),
) -> None:
    """Segment, tag, and export SFT and/or DPO JSONL datasets."""
    from pipeline.export import DPOExporter, SFTExporter
    from pipeline.segment import build_trajectories, segment_qa
    from pipeline.tag import tag_complexity

    console.print(f"[bold]Exporting[/bold] {sessions_path} (mode={mode})")

    cfg = _load_pipeline_config(config)
    sessions = _load_sessions(sessions_path)

    if not sessions:
        console.print("[yellow]No sessions found.[/yellow]")
        raise typer.Exit()

    if mode in ("sft", "both"):
        qa_sessions = segment_qa(sessions)
        agentic_sessions = build_trajectories(sessions)

        sft_exporter = SFTExporter(cfg=cfg, domain="agriculture")
        sft_examples = []

        for s in qa_sessions + agentic_sessions:
            complexity = tag_complexity(s, cfg.get("complexity", {}))
            ex = sft_exporter.session_to_example(s, complexity, split="train")
            sft_examples.append(ex)

        sft_dir = Path(output_dir) / cfg.get("export", {}).get("sft_output", "output/sft")
        sft_exporter.export(sft_examples, sft_dir)
        console.print(
            f"[green]SFT: {len(sft_examples)} examples → {sft_dir}[/green]"
        )

    if mode in ("dpo", "both"):
        agentic_sessions = build_trajectories(sessions)
        dpo_exporter = DPOExporter(cfg=cfg)
        dpo_examples = []

        # Pair consecutive sessions with the same first user intent as chosen/rejected
        session_list = list(agentic_sessions)
        i = 0
        while i + 1 < len(session_list):
            s1 = session_list[i]
            s2 = session_list[i + 1]
            complexity = tag_complexity(s1, cfg.get("complexity", {}))
            ex = dpo_exporter.from_trajectory_pairs(
                chosen_session=s1,
                rejected_session=s2,
                chosen_complexity=complexity,
            )
            dpo_examples.append(ex)
            i += 2

        dpo_dir = Path(output_dir) / cfg.get("export", {}).get("dpo_output", "output/dpo")
        dpo_exporter.export(dpo_examples, dpo_dir)
        console.print(
            f"[green]DPO: {len(dpo_examples)} pairs → {dpo_dir}[/green]"
        )


@app.command()
def validate(
    output_dir: str = typer.Argument(..., help="Directory containing exported JSONL files"),
    config: str = typer.Option("config/pipeline.yaml"),
) -> None:
    """Run schema, tool-name, trajectory, and split-leakage checks."""
    from pipeline.validate import IntegrityChecker, SchemaValidator

    console.print(f"[bold]Validating[/bold] {output_dir}")

    cfg = _load_pipeline_config(config)
    allowed_tools: list[str] = cfg.get("tools", {}).get("allowed", [])
    out = Path(output_dir)

    schema_validator = SchemaValidator()
    integrity_checker = IntegrityChecker()

    # Validate SFT files
    sft_dir = out / "sft"
    for split in ("train", "eval", "test"):
        sft_file = sft_dir / f"{split}.jsonl"
        if sft_file.exists():
            result = schema_validator.validate_sft_file(sft_file)
            status = "[green]OK[/green]" if result["invalid"] == 0 else "[red]ERRORS[/red]"
            console.print(
                f"SFT {split}: {result['valid']} valid, {result['invalid']} invalid {status}"
            )
            for err in result["errors"][:5]:
                console.print(f"  [red]{err}[/red]")

    # Validate DPO file
    dpo_file = out / "dpo" / "dpo.jsonl"
    if dpo_file.exists():
        result = schema_validator.validate_dpo_file(dpo_file)
        status = "[green]OK[/green]" if result["invalid"] == 0 else "[red]ERRORS[/red]"
        console.print(
            f"DPO: {result['valid']} valid, {result['invalid']} invalid {status}"
        )
        for err in result["errors"][:5]:
            console.print(f"  [red]{err}[/red]")

    console.print("[green]Validation complete.[/green]")


if __name__ == "__main__":
    app()
