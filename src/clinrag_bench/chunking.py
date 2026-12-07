from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from clinrag_bench.ingest import ClinicalDocument, Section

PipelineName = Literal["naive_fixed", "clinical_struct", "hybrid_verified"]
_TOKEN_RE = re.compile(r"\S+")
_HEADING_RE = re.compile(r"^(Inclusion Criteria|Exclusion Criteria)\s*:?", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Chunk:
    """Normalized chunk aligned with the `chunks` PostgreSQL schema."""

    chunk_id: str
    doc_id: str
    pipeline: PipelineName
    section_type: str
    section_path: str
    chunk_index: int
    content: str
    token_count: int
    nct_id: str | None
    pmcid: str | None


def count_tokens(text: str) -> int:
    """Count whitespace-delimited tokens deterministically."""
    return len(_TOKEN_RE.findall(text))


def _make_chunk(
    doc: ClinicalDocument,
    pipeline: PipelineName,
    section_type: str,
    section_path: str,
    idx: int,
    content: str,
) -> Chunk:
    clean = content.strip()
    return Chunk(
        chunk_id=f"{doc.doc_id}:{pipeline}:{idx}",
        doc_id=doc.doc_id,
        pipeline=pipeline,
        section_type=section_type,
        section_path=section_path,
        chunk_index=idx,
        content=clean,
        token_count=max(1, count_tokens(clean)),
        nct_id=doc.nct_id,
        pmcid=doc.pmcid,
    )


def chunk_naive_fixed(
    doc: ClinicalDocument,
    *,
    window_tokens: int = 512,
    overlap_tokens: int = 64,
    pipeline: PipelineName = "naive_fixed",
) -> list[Chunk]:
    """Pipeline A: sliding-window token chunking naive to section/table boundaries."""
    if window_tokens <= 0 or overlap_tokens < 0 or overlap_tokens >= window_tokens:
        raise ValueError("Require window_tokens > 0 and 0 <= overlap_tokens < window_tokens")
    full_text = "\n\n".join(f"{s.section_path}\n{s.text}" for s in doc.sections)
    tokens = _TOKEN_RE.findall(full_text)
    if not tokens:
        return []
    step = window_tokens - overlap_tokens
    chunks: list[Chunk] = []
    for idx, start in enumerate(range(0, len(tokens), step)):
        window = tokens[start : start + window_tokens]
        chunks.append(
            _make_chunk(doc, pipeline, "mixed", f"{doc.doc_id}/Chunk{idx}", idx, " ".join(window))
        )
        if start + window_tokens >= len(tokens):
            break
    return chunks


def _split_markdown_table(text: str, max_tokens: int) -> list[str]:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    sep_idx = next((i for i, ln in enumerate(lines) if ln.startswith("| ---")), -1)
    if sep_idx < 1:
        return [text]
    prefix = lines[: sep_idx + 1]
    prefix_tokens = count_tokens("\n".join(prefix))
    rows = lines[sep_idx + 1 :]
    if not rows:
        return [text]
    parts: list[str] = []
    cur: list[str] = list(prefix)
    cur_tokens = prefix_tokens
    for row in rows:
        row_tokens = count_tokens(row)
        if len(cur) > len(prefix) and cur_tokens + row_tokens > max_tokens:
            parts.append("\n".join(cur))
            cur, cur_tokens = list(prefix), prefix_tokens
        cur.append(row)
        cur_tokens += row_tokens
    if len(cur) > len(prefix):
        parts.append("\n".join(cur))
    return parts or [text]


def _split_structured_lines(text: str, max_tokens: int) -> list[str]:
    if count_tokens(text) <= max_tokens:
        return [text]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    parts: list[str] = []
    active_heading = ""
    cur: list[str] = []
    cur_tokens = 0
    for line in lines:
        if _HEADING_RE.match(line):
            active_heading = line
        line_tokens = count_tokens(line)
        if cur and cur_tokens + line_tokens > max_tokens:
            parts.append("\n".join(cur))
            cur = [active_heading] if active_heading and line != active_heading else []
            cur_tokens = count_tokens(cur[0]) if cur else 0
        cur.append(line)
        cur_tokens += line_tokens
    if cur:
        parts.append("\n".join(cur))
    return parts


def _split_section(section: Section, max_tokens: int) -> list[str]:
    if section.section_type in {"table", "arms_dosing"} or "| ---" in section.text:
        return _split_markdown_table(section.text, max_tokens)
    return _split_structured_lines(section.text, max_tokens)


def chunk_clinical_struct(
    doc: ClinicalDocument,
    *,
    max_tokens: int = 384,
    pipeline: PipelineName = "clinical_struct",
) -> list[Chunk]:
    """Pipeline B: section-aware, table-header- and criteria-preserving clinical chunker."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    chunks: list[Chunk] = []
    for section in doc.sections:
        header = section.section_path.strip()
        for piece in _split_section(section, max_tokens):
            body = f"{header}\n{piece}" if header and not piece.startswith(header) else piece
            chunks.append(
                _make_chunk(
                    doc, pipeline, section.section_type, section.section_path, len(chunks), body
                )
            )
    return chunks
