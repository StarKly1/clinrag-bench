from __future__ import annotations

import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, cast

SourceType = Literal["clinicaltrials", "pmc"]
DEFAULT_NCT_IDS: tuple[str, ...] = ("NCT04280705", "NCT04381936", "NCT03807765")
DEFAULT_PMCIDS: tuple[str, ...] = ("PMC7262788", "PMC7383595")
CTGOV_API_URL = "https://clinicaltrials.gov/api/v2/studies/{nct_id}"
PMC_EFETCH_URL = (
    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={pmcid}&retmode=xml"
)
_WS_RE = re.compile(r"\s+")


def _empty_meta() -> dict[str, str]:
    return {}


@dataclass(frozen=True, slots=True)
class Section:
    section_type: str
    section_path: str
    text: str


@dataclass(frozen=True, slots=True)
class ClinicalDocument:
    doc_id: str
    source: SourceType
    title: str
    nct_id: str | None
    pmcid: str | None
    sections: tuple[Section, ...]
    metadata: dict[str, str] = field(default_factory=_empty_meta)


def _as_dict(val: object) -> dict[str, Any]:
    return dict(cast(Mapping[str, Any], val)) if isinstance(val, Mapping) else {}


def _as_list(val: object) -> list[dict[str, Any]]:
    if not isinstance(val, list):
        return []
    return [
        dict(cast(Mapping[str, Any], x)) for x in cast(list[object], val) if isinstance(x, Mapping)
    ]


def _s(mapping: Mapping[str, Any], key: str) -> str:
    return val.strip() if isinstance((val := mapping.get(key)), str) else ""


def parse_ctgov_study(payload: Mapping[str, Any]) -> ClinicalDocument:
    """Parse a ClinicalTrials.gov API v2 study payload into structured sections."""
    proto = _as_dict(payload.get("protocolSection"))
    ident = _as_dict(proto.get("identificationModule"))
    nct_id = _s(ident, "nctId")
    if not nct_id.startswith("NCT"):
        raise ValueError("Payload missing valid protocolSection.identificationModule.nctId")
    title = _s(ident, "briefTitle") or _s(ident, "officialTitle") or nct_id
    sections: list[Section] = []
    if elig := _s(_as_dict(proto.get("eligibilityModule")), "eligibilityCriteria"):
        sections.append(Section("eligibility", f"{nct_id}/Eligibility", elig))
    arms = _as_dict(proto.get("armsInterventionsModule"))
    items = [(*_as_list(arms.get("armGroups")), *_as_list(arms.get("interventions")))]
    rows = [
        f"| {_s(x, 'label') or _s(x, 'name')} | {_s(x, 'type')} | {_s(x, 'description')} |"
        for x in items[0]
    ]
    if rows:
        hdr = ["| Arm / Intervention | Type | Description |", "| --- | --- | --- |", *rows]
        sections.append(Section("arms_dosing", f"{nct_id}/ArmsDosing", "\n".join(hdr)))
    outs = [
        f"- {_s(o, 'measure')} ({_s(o, 'timeFrame')}): {_s(o, 'description')}".strip()
        for o in _as_list(_as_dict(proto.get("outcomesModule")).get("primaryOutcomes"))
        if _s(o, "measure")
    ]
    if outs:
        sections.append(Section("primary_outcomes", f"{nct_id}/PrimaryOutcomes", "\n".join(outs)))
    if not sections:
        raise ValueError(f"No extractable clinical sections found for {nct_id}")
    status = _s(_as_dict(proto.get("statusModule")), "overallStatus")
    meta = {"overall_status": status} if status else {}
    return ClinicalDocument(nct_id, "clinicaltrials", title, nct_id, None, tuple(sections), meta)


def _fetch_text(url: str, *, accept: str | None = None, timeout: float = 20.0) -> str:
    req = urllib.request.Request(url, headers={"Accept": accept} if accept else {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return cast(bytes, resp.read()).decode("utf-8")


def fetch_ctgov_study(nct_id: str, *, timeout: float = 20.0) -> dict[str, Any]:
    """Fetch a public ClinicalTrials.gov v2 study JSON document."""
    if not nct_id.startswith("NCT"):
        raise ValueError(f"Invalid NCT identifier: {nct_id!r}")
    url = CTGOV_API_URL.format(nct_id=nct_id)
    data = json.loads(_fetch_text(url, accept="application/json", timeout=timeout))
    if not isinstance(data, dict):
        raise ValueError(f"Unexpected JSON root for {nct_id}")
    return cast(dict[str, Any], data)


def _clean(elem: ET.Element | None) -> str:
    return _WS_RE.sub(" ", "".join(elem.itertext())).strip() if elem is not None else ""


def _cells(tr: ET.Element) -> list[str]:
    return [_clean(c).replace("|", "/") for c in tr if c.tag in {"th", "td"}]


def _md_row(cells: list[str], width: int) -> str:
    return "| " + " | ".join(cells + [""] * (width - len(cells))) + " |"


def _table_to_markdown(tw: ET.Element) -> tuple[str, str]:
    label, caption = _clean(tw.find("label")) or "Table", _clean(tw.find("caption"))
    table = tw.find(".//table")
    if table is None:
        return label, caption
    head = [_cells(tr) for tr in table.findall("./thead/tr")]
    body = [_cells(tr) for tr in table.findall("./tbody/tr")]
    if not head:
        rows = body or [_cells(tr) for tr in table.findall(".//tr")]
        if not rows:
            return label, caption
        head, body = [rows[0]], rows[1:]
    hdr = head[-1]
    w = max([len(hdr), *(len(r) for r in body)], default=len(hdr))
    lines = [_md_row(hdr, w), _md_row(["---"] * w, w), *(_md_row(r, w) for r in body if any(r))]
    return label, (f"{caption}\n" + "\n".join(lines) if caption else "\n".join(lines)).strip()


def parse_pmc_xml(xml_text: str, pmcid: str) -> ClinicalDocument:
    """Parse an Open-Access PMC JATS XML article while preserving Markdown tables."""
    if not pmcid.startswith("PMC"):
        raise ValueError(f"Invalid PMCID: {pmcid!r}")
    root = ET.fromstring(xml_text)
    title = _clean(root.find(".//article-title")) or pmcid
    sections: list[Section] = []
    if abs_text := _clean(root.find(".//abstract")):
        sections.append(Section("body", f"{pmcid}/Abstract", abs_text))
    for sec in root.findall(".//body//sec"):
        sec_title = _clean(sec.find("title"))
        paras = [t for p in sec.findall("p") if (t := _clean(p))]
        if sec_title and paras:
            sections.append(Section("body", f"{pmcid}/{sec_title}", "\n".join(paras)))
    for idx, tw in enumerate(root.findall(".//table-wrap"), start=1):
        label, md = _table_to_markdown(tw)
        if md:
            sections.append(Section("table", f"{pmcid}/{label or f'Table {idx}'}", md))
    if not sections:
        raise ValueError(f"No extractable sections found in PMC XML for {pmcid}")
    return ClinicalDocument(pmcid, "pmc", title, None, pmcid, tuple(sections))


def fetch_pmc_xml(pmcid: str, *, timeout: float = 20.0) -> str:
    """Fetch Open-Access JATS XML for a PMCID via NCBI E-utilities."""
    if not pmcid.startswith("PMC"):
        raise ValueError(f"Invalid PMCID: {pmcid!r}")
    return _fetch_text(PMC_EFETCH_URL.format(pmcid=pmcid), timeout=timeout)
