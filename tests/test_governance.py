"""Tests for regional residency, PII redaction, audit logging, and EU AI Act Omnibus checks."""

from __future__ import annotations

from datetime import date
import pytest
from pydantic import ValidationError

from fde_05_3.governance import (
    assess_eu_ai_act_milestones,
    evaluate_governance_gate,
    redact_pii,
)
from fde_05_3.schemas import DataResidencyPolicy, GovernanceRequest


def _eu_policy(**overrides) -> DataResidencyPolicy:
    data = dict(
        tenant_id="tenant-northwind-eu",
        allowed_regions=["eu-central", "eu-west"],
        max_provider_retention_days=0,
        require_pii_redaction=True,
        risk_category="transparency_art50",
        user_disclosure_enabled=True,
        synthetic_content_marking_enabled=True,
    )
    data.update(overrides)
    return DataResidencyPolicy(**data)


def _request(**overrides) -> GovernanceRequest:
    data = dict(
        request_id="gov-101",
        actor_subject="dispatcher.anna@northwind.eu",
        tenant_id="tenant-northwind-eu",
        target_region="eu-central",
        model_id="eu-hosted-triage-v1",
        provider_retention_days=0,
        prompt_text=(
            "Consignee Hans Muller (hans@example.de, +49 301 555 0199, EORI-DE99887766) "
            "requests customs clearance update."
        ),
        accessed_resource_ids=["doc-customs-441"],
        evaluation_date=date(2026, 12, 7),
    )
    data.update(overrides)
    return GovernanceRequest(**data)


def test_approves_eu_compliant_request_with_redacted_audit_log() -> None:
    result = evaluate_governance_gate(_request(), _eu_policy())
    assert result.approved is True
    assert result.violations == []
    assert "hans@example.de" not in result.sanitized_prompt
    assert "EORI-DE99887766" not in result.sanitized_prompt
    assert "[REDACTED_EMAIL]" in result.sanitized_prompt
    assert "[REDACTED_TAX_ID]" in result.sanitized_prompt
    assert result.audit_entry.decision == "approved"
    assert result.audit_entry.pii_redaction_count == 3


def test_blocks_cross_region_routing_and_excess_retention() -> None:
    result = evaluate_governance_gate(
        _request(target_region="us-east", provider_retention_days=30),
        _eu_policy(),
    )
    assert result.approved is False
    assert result.audit_entry.decision == "blocked"
    assert any("Target region 'us-east'" in item for item in result.violations)
    assert any("Provider retention (30 days)" in item for item in result.violations)


def test_eu_ai_act_omnibus_high_risk_dates_reflect_post_july_2026_schedule() -> None:
    annex_iii = assess_eu_ai_act_milestones(
        _eu_policy(risk_category="high_risk_annex_iii"),
        evaluation_date=date(2026, 12, 7),
    )
    assert annex_iii.applicable_deadline == date(2027, 12, 2)
    assert annex_iii.currently_enforceable is False

    annex_i = assess_eu_ai_act_milestones(
        _eu_policy(risk_category="high_risk_annex_i"),
        evaluation_date=date(2026, 12, 7),
    )
    assert annex_i.applicable_deadline == date(2028, 8, 2)
    assert annex_i.currently_enforceable is False


def test_blocks_missing_art50_marking_after_december_2_2026() -> None:
    result = evaluate_governance_gate(
        _request(evaluation_date=date(2026, 12, 7)),
        _eu_policy(synthetic_content_marking_enabled=False),
    )
    assert result.approved is False
    assert any("2026-12-02" in item for item in result.violations)


def test_redact_pii_counts_entities() -> None:
    cleaned, counts = redact_pii("Contact ops@northwind.example or VAT-NL12345678")
    assert counts["email"] == 1
    assert counts["tax_id"] == 1
    assert "[REDACTED_EMAIL]" in cleaned
    assert "[REDACTED_TAX_ID]" in cleaned


def test_rejects_boolean_retention_days() -> None:
    with pytest.raises(ValidationError):
        DataResidencyPolicy(
            tenant_id="t1",
            allowed_regions=["eu-central"],
            max_provider_retention_days=True,  # type: ignore[arg-type]
        )
