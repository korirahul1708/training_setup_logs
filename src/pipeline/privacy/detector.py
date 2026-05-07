"""
PII Detector.

Loads regex patterns from pii_rules.yaml and optionally uses spaCy NER
for person / org / location detection.
"""
from __future__ import annotations

import logging
import re
import warnings
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Type alias
# ---------------------------------------------------------------------------

PIIMatch = dict[str, Any]  # {"type", "start", "end", "value", "placeholder"}


# ---------------------------------------------------------------------------
# Helper: deduplicate / remove overlapping spans
# ---------------------------------------------------------------------------

def _dedup_spans(matches: list[PIIMatch]) -> list[PIIMatch]:
    """
    Remove overlapping spans. When two spans overlap, keep the one with the
    lower priority number (higher priority).  Ties broken by span length
    (prefer longer match).
    """
    # Sort by priority asc, then length desc
    sorted_m = sorted(matches, key=lambda m: (m.get("priority", 99), -(m["end"] - m["start"])))
    kept: list[PIIMatch] = []
    for m in sorted_m:
        overlaps = any(
            not (m["end"] <= k["start"] or m["start"] >= k["end"]) for k in kept
        )
        if not overlaps:
            kept.append(m)
    return sorted(kept, key=lambda m: m["start"])


# ---------------------------------------------------------------------------
# PIIDetector
# ---------------------------------------------------------------------------

class PIIDetector:
    """Detect PII in text using regex patterns and optionally spaCy NER."""

    def __init__(
        self,
        config_path: str | Path = "config/pii_rules.yaml",
        use_ner: bool = False,
    ) -> None:
        self._patterns: list[dict[str, Any]] = []
        self._ner_labels: list[str] = []
        self._ner_placeholder_map: dict[str, str] = {}
        self._nlp: Any = None  # spaCy model

        self._load_config(Path(config_path))

        if use_ner:
            self._load_spacy()

    # ------------------------------------------------------------------
    # Config loading
    # ------------------------------------------------------------------

    def _load_config(self, config_path: Path) -> None:
        if not config_path.exists():
            warnings.warn(
                f"PII config not found at {config_path}; using empty pattern list.",
                stacklevel=2,
            )
            return

        with config_path.open(encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)

        for pat in cfg.get("patterns", []):
            try:
                compiled = re.compile(pat["regex"])
            except re.error as exc:
                logger.warning("Bad regex for pattern %s: %s", pat.get("name"), exc)
                continue
            self._patterns.append(
                {
                    "name": pat["name"],
                    "regex": compiled,
                    "placeholder": pat.get("placeholder", f"[{pat['name']}]"),
                    "priority": pat.get("priority", 99),
                }
            )

        # Sort patterns by priority (lower = higher priority)
        self._patterns.sort(key=lambda p: p["priority"])

        self._ner_labels = cfg.get("ner_labels", [])
        self._ner_placeholder_map = cfg.get("ner_placeholder_map", {})

    def _load_spacy(self) -> None:
        try:
            import spacy  # noqa: PLC0415

            try:
                self._nlp = spacy.load("en_core_web_sm")
                logger.info("Loaded spaCy model en_core_web_sm for NER.")
            except OSError:
                logger.warning(
                    "spaCy model 'en_core_web_sm' not found. "
                    "Run: python -m spacy download en_core_web_sm. "
                    "NER will be disabled."
                )
                self._nlp = None
        except ImportError:
            logger.warning("spaCy not installed. NER will be disabled.")
            self._nlp = None

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def detect(self, text: str) -> list[PIIMatch]:
        """
        Return a list of PII match dicts sorted by start position.

        Each dict: {"type", "start", "end", "value", "placeholder", "priority"}
        """
        if not text:
            return []

        matches: list[PIIMatch] = []

        # Regex patterns
        for pat in self._patterns:
            for m in pat["regex"].finditer(text):
                matches.append(
                    {
                        "type": pat["name"],
                        "start": m.start(),
                        "end": m.end(),
                        "value": m.group(),
                        "placeholder": pat["placeholder"],
                        "priority": pat["priority"],
                    }
                )

        # spaCy NER
        if self._nlp is not None:
            doc = self._nlp(text)
            for ent in doc.ents:
                if ent.label_ in self._ner_labels:
                    placeholder = self._ner_placeholder_map.get(ent.label_, f"[{ent.label_}]")
                    matches.append(
                        {
                            "type": ent.label_,
                            "start": ent.start_char,
                            "end": ent.end_char,
                            "value": ent.text,
                            "placeholder": placeholder,
                            "priority": 50,  # default NER priority
                        }
                    )

        return _dedup_spans(matches)

    def has_pii(self, text: str) -> bool:
        """Return True if any PII is detected in text."""
        return bool(self.detect(text))
