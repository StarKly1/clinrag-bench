from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, cast

import pytest

from clinrag_bench.golden import load_golden_qa, validate_golden_against_docs
from clinrag_bench.ingest import parse_ctgov_study, parse_pmc_xml


def _j(raw: str) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(raw))


ACTT1_JSON = _j(
    '{"protocolSection":{"identificationModule":{"nctId":"NCT04280705","briefTitle":"ACTT-1"},'
    '"statusModule":{"overallStatus":"COMPLETED"},'
    '"eligibilityModule":{"eligibilityCriteria":"Inclusion: Adults >= 18. '
    'Exclusion: ALT or AST > 5 times the upper limit of normal; eGFR < 30 mL/min."},'
    '"armsInterventionsModule":{"armGroups":[{"label":"Remdesivir","type":"EXPERIMENTAL",'
    '"description":"200 mg IV loading dose on Day 1 followed by 100 mg IV daily."}]},'
    '"outcomesModule":{"primaryOutcomes":[{"measure":"Time to recovery through Day 29",'
    '"timeFrame":"Day 1 to Day 29","description":"Ordinal scale 1-3."}]}}}'
)
RECOVERY_JSON = _j(
    '{"protocolSection":{"identificationModule":{"nctId":"NCT04381936","briefTitle":"RECOVERY"},'
    '"armsInterventionsModule":{"interventions":[{"name":"Dexamethasone","type":"DRUG",'
    '"description":"Dexamethasone 6 mg once daily for up to 10 days."}]},'
    '"outcomesModule":{"primaryOutcomes":[{"measure":"All-cause mortality at 28 days",'
    '"timeFrame":"28 days"}]}}}'
)
PMC_XML = (
    "<article><front><article-meta><title-group><article-title>Remdesivir Report</article-title>"
    "</title-group><abstract><p>Randomized trial of IV remdesivir.</p></abstract></article-meta>"
    "</front><body><sec><title>Safety</title><p>Lower serious AEs.</p></sec>"
    "<table-wrap id='t1'><label>Table 1</label><caption><p>Adverse Events</p></caption><table>"
    "<thead><tr><th>Event</th><th>Remdesivir</th><th>Placebo</th></tr></thead><tbody>"
    "<tr><td>Grade 3 or 4 adverse events</td><td>273 (51.3%)</td><td>295 (57.2%)</td></tr>"
    "<tr><td>Serious adverse events</td><td>131 (24.6%)</td><td>163 (31.6%)</td></tr>"
    "</tbody></table></table-wrap></body></article>"
)


def test_parse_ctgov_study_and_errors() -> None:
    doc = parse_ctgov_study(ACTT1_JSON)
    assert doc.doc_id == "NCT04280705" and doc.metadata["overall_status"] == "COMPLETED"
    paths = [s.section_path for s in doc.sections]
    assert paths == [
        "NCT04280705/Eligibility",
        "NCT04280705/ArmsDosing",
        "NCT04280705/PrimaryOutcomes",
    ]
    assert "| Arm / Intervention | Type | Description |" in doc.sections[1].text
    with pytest.raises(ValueError, match="nctId"):
        parse_ctgov_study({"protocolSection": {}})
    with pytest.raises(ValueError, match="No extractable"):
        parse_ctgov_study({"protocolSection": {"identificationModule": {"nctId": "NCT99999999"}}})


def test_parse_pmc_xml_preserves_markdown_tables_and_errors() -> None:
    doc = parse_pmc_xml(PMC_XML, "PMC7262788")
    tbl = next(s for s in doc.sections if s.section_type == "table")
    assert (
        tbl.section_path == "PMC7262788/Table 1" and "| Event | Remdesivir | Placebo |" in tbl.text
    )
    assert "| Grade 3 or 4 adverse events | 273 (51.3%) | 295 (57.2%) |" in tbl.text
    with pytest.raises(ValueError, match="PMCID"):
        parse_pmc_xml(PMC_XML, "BAD123")
    with pytest.raises(ValueError, match="No extractable"):
        parse_pmc_xml("<article/>", "PMC1234567")


def test_golden_qa_integrity_against_parsed_fixtures() -> None:
    d1, d2 = parse_ctgov_study(ACTT1_JSON), parse_ctgov_study(RECOVERY_JSON)
    docs, examples = [d1, d2, parse_pmc_xml(PMC_XML, "PMC7262788")], load_golden_qa()
    cats = {
        "eligibility",
        "arms_dosing",
        "primary_outcomes",
        "table",
        "adversarial_trap",
        "cross_trial",
    }
    assert len(examples) == 20 and sum(1 for ex in examples if ex.unanswerable) == 4
    assert {ex.category for ex in examples} == cats
    fixture_examples = [ex for ex in examples if ex.category != "cross_trial"]
    assert len(fixture_examples) == 12
    assert validate_golden_against_docs(fixture_examples, docs) == []


def test_validate_golden_catches_bad_spans_and_duplicates() -> None:
    docs, first = [parse_ctgov_study(ACTT1_JSON)], load_golden_qa()[0]
    bad = replace(first, gold_span="nonexistent clinical span")
    assert any("gold_span not found" in e for e in validate_golden_against_docs([bad], docs))
    dups = validate_golden_against_docs([first, first], docs)
    assert any("Duplicate query_id" in e for e in dups)
