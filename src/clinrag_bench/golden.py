from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from clinrag_bench.ingest import ClinicalDocument

EvalCategory = Literal[
    "eligibility", "arms_dosing", "primary_outcomes", "table", "adversarial_trap", "cross_trial"
]
DEFAULT_GOLDEN_PATH = Path(__file__).resolve().parents[2] / "evals" / "golden_qa.jsonl"
VALID_CATEGORIES: frozenset[str] = frozenset(
    {"eligibility", "arms_dosing", "primary_outcomes", "table", "adversarial_trap", "cross_trial"}
)


@dataclass(frozen=True, slots=True)
class GoldenExample:
    query_id: str
    question: str
    expected_doc_id: str | None
    expected_section_path: str | None
    gold_span: str | None
    expected_answer: str | None
    unanswerable: bool
    category: EvalCategory


def _opt_str(row: dict[str, Any], key: str) -> str | None:
    if (val := row.get(key)) is not None and not isinstance(val, str):
        raise ValueError(f"Field {key!r} must be a string or null")
    return val


def load_golden_qa(path: Path = DEFAULT_GOLDEN_PATH) -> list[GoldenExample]:
    """Load and validate golden QA + adversarial trap records from JSONL."""
    out: list[GoldenExample] = []
    for ln, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        r = cast(dict[str, Any], json.loads(raw))
        cat = r.get("category")
        if not isinstance(cat, str) or cat not in VALID_CATEGORIES:
            raise ValueError(f"Line {ln}: invalid category {cat!r}")
        qid, q, unans = r.get("query_id"), r.get("question"), r.get("unanswerable")
        if not isinstance(qid, str) or not isinstance(q, str) or not isinstance(unans, bool):
            raise ValueError(f"Line {ln}: missing required query_id/question/unanswerable")
        doc_id, sec = _opt_str(r, "expected_doc_id"), _opt_str(r, "expected_section_path")
        span, ans = _opt_str(r, "gold_span"), _opt_str(r, "expected_answer")
        out.append(GoldenExample(qid, q, doc_id, sec, span, ans, unans, cast(EvalCategory, cat)))
    return out


def validate_golden_against_docs(
    examples: Sequence[GoldenExample], docs: Sequence[ClinicalDocument]
) -> list[str]:
    """Return integrity errors for golden examples checked against parsed documents."""
    errors: list[str] = []
    seen: set[str] = set()
    by_doc = {d.doc_id: {s.section_path: s.text for s in d.sections} for d in docs}
    for ex in examples:
        if ex.query_id in seen:
            errors.append(f"Duplicate query_id: {ex.query_id}")
        seen.add(ex.query_id)
        if ex.unanswerable:
            if ex.gold_span is not None or ex.expected_answer is not None:
                errors.append(f"{ex.query_id}: unanswerable item must not define gold_span/answer")
            continue
        sec_map = by_doc.get(ex.expected_doc_id or "")
        if sec_map is None:
            errors.append(f"{ex.query_id}: unknown expected_doc_id {ex.expected_doc_id!r}")
        elif not ex.expected_section_path or ex.expected_section_path not in sec_map:
            errors.append(f"{ex.query_id}: missing section {ex.expected_section_path!r}")
        elif not ex.gold_span or ex.gold_span not in sec_map[ex.expected_section_path]:
            errors.append(f"{ex.query_id}: gold_span not found in {ex.expected_section_path}")
    return errors
