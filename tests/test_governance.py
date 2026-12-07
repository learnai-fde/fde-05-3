"""Regression tests for residency, PII handling, audit minimization, and milestone scope."""
from __future__ import annotations

from datetime import date, datetime, timezone
import json
import sqlite3
import pytest
from pydantic import ValidationError

from fde_05_3.governance import (
    GovernanceBlockedError,
    assess_eu_ai_act_milestones,
    dispatch_if_approved,
    evaluate_governance_gate,
    redact_pii,
)
from fde_05_3.runtime import (
    AuthenticatedPrincipal,
    GovernanceOrchestrator,
    HttpDlpService,
    LayeredDlpService,
    ProviderInventory,
    SqliteAuditSink,
)
from fde_05_3.schemas import (
    AiActMilestoneAssessment,
    AuditLogEntry,
    DataResidencyPolicy,
    GovernanceEvaluationResult,
    GovernanceRequest,
    RedactedEntityCounts,
)

AUDIT_KEY = b"test-only-audit-key-material-32-bytes-min"


def _policy(**overrides):
    data = dict(
        tenant_id="tenant-northwind-eu",
        allowed_regions=("eu-central", "eu-west"),
        max_provider_retention_days=0,
        require_pii_redaction=True,
        risk_category="transparency_art50",
        ai_system_intended_to_interact_with_natural_persons=True,
        generates_synthetic_content=True,
        placed_on_market_before_2026_08_02=True,
        user_disclosure_enabled=True,
        synthetic_content_marking_enabled=True,
    )
    data.update(overrides)
    return DataResidencyPolicy(**data)


def _request(**overrides):
    data = dict(
        request_id="gov-101",
        actor_subject="dispatcher.anna@northwind.eu",
        tenant_id="tenant-northwind-eu",
        target_region="eu-central",
        storage_region="eu-central",
        model_id="eu-hosted-triage-v1",
        provider_retention_days=0,
        prompt_text="Consignee Hans (hans@example.de, +49 301 555 0199, EORI-DE99887766) needs help.",
        accessed_resource_ids=("doc-customs-441",),
    )
    data.update(overrides)
    return GovernanceRequest(**data)


def _evaluate(request=None, policy=None, evaluation_date=date(2026, 12, 7), audit_key=AUDIT_KEY):
    """Test adapter supplies a trusted test date separately from client request data."""
    return evaluate_governance_gate(
        request or _request(),
        policy or _policy(),
        audit_key,
        evaluation_date=evaluation_date,
        event_timestamp=datetime(2026, 12, 7, 3, 30, tzinfo=timezone.utc),
        policy_version="northwind-policy-v3",
        evaluator_version="fde-05-3-v17",
        audit_key_id="audit-key-2026-02",
    )


def test_approves_and_audit_contains_no_raw_actor_or_prompt_pii():
    result = _evaluate()
    assert result.approved
    assert "hans@example.de" not in result.sanitized_prompt
    assert "EORI-DE99887766" not in result.sanitized_prompt
    assert result.audit_entry.actor_reference_hmac != "dispatcher.anna@northwind.eu"
    serialized = result.audit_entry.model_dump_json()
    assert "dispatcher.anna@northwind.eu" not in serialized
    assert "doc-customs-441" not in serialized
    assert "gov-101" not in serialized
    assert "tenant-northwind-eu" not in serialized
    assert result.audit_entry.request_reference_hmac != result.audit_entry.tenant_reference_hmac
    assert "hans@example.de" not in serialized
    assert result.audit_entry.accessed_resource_count == 1
    assert result.audit_entry.pii_redaction_count == 3


def test_rejects_short_audit_hmac_key():
    with pytest.raises(ValueError, match="at least 32 bytes"):
        evaluate_governance_gate(
            _request(),
            _policy(),
            b"too-short",
            evaluation_date=date(2026, 12, 7),
            event_timestamp=datetime(2026, 12, 7, tzinfo=timezone.utc),
            policy_version="p1",
            evaluator_version="e1",
            audit_key_id="k1",
        )


def test_rejects_cross_tenant_request_and_policy():
    with pytest.raises(ValueError, match="tenant does not match"):
        _evaluate(_request(tenant_id="tenant-attacker"))


def test_blocks_disallowed_storage_region():
    result = _evaluate(_request(storage_region="us-east"))
    assert not result.approved
    assert any("Storage region" in item for item in result.violations)


def test_blocks_disallowed_inference_region_and_retention():
    result = _evaluate(_request(target_region="us-east", provider_retention_days=7))
    assert not result.approved
    assert any("Target inference region" in item for item in result.violations)
    assert any("retention" in item.lower() for item in result.violations)


def test_audit_entry_is_immutable_and_hashes_are_validated():
    result = _evaluate()
    with pytest.raises(ValidationError):
        result.audit_entry.decision = "blocked"
    with pytest.raises(ValidationError):
        AuditLogEntry(
            event_timestamp=datetime(2026, 12, 7, tzinfo=timezone.utc),
            policy_version="p1",
            evaluator_version="e1",
            audit_key_id="k1",
            request_reference_hmac="x" * 64,
            tenant_reference_hmac="y" * 64,
            actor_reference_hmac="z" * 64,
            target_region="eu-central",
            storage_region="eu-central",
            model_id="m",
            accessed_resource_count=0,
            redacted_prompt_hmac="z" * 64,
            pii_redaction_count=0,
            decision="approved",
        )


def test_redact_pii_rejects_non_string_input():
    with pytest.raises(TypeError, match="text must be a string"):
        redact_pii(None)  # type: ignore[arg-type]


def test_redact_pii_rejects_blank_input():
    with pytest.raises(ValueError, match="must not be blank"):
        redact_pii("   ")


def test_redaction_counts_email_phone_and_tax_id():
    cleaned, counts = redact_pii("ops@example.com +49 301 555 0199 EORI-DE99887766")
    assert "[REDACTED_EMAIL]" in cleaned
    assert "[REDACTED_PHONE]" in cleaned
    assert "[REDACTED_TAX_ID]" in cleaned
    assert counts == {"email": 1, "phone": 1, "tax_id": 1}


def test_supported_pii_is_still_redacted_when_policy_does_not_mandate_it():
    result = _evaluate(_request(), _policy(require_pii_redaction=False))
    assert result.approved
    assert "hans@example.de" not in result.sanitized_prompt
    assert result.audit_entry.pii_redaction_count == 3


def test_dispatch_never_calls_inference_for_blocked_result():
    blocked = _evaluate(_request(storage_region="us-east"))
    called = []
    with pytest.raises(GovernanceBlockedError):
        dispatch_if_approved(blocked, lambda prompt: called.append(prompt))
    assert called == []


def test_dispatch_receives_only_sanitized_prompt_when_approved():
    approved = _evaluate()
    received = []
    dispatch_if_approved(approved, lambda prompt: received.append(prompt))
    assert len(received) == 1
    assert "hans@example.de" not in received[0]


def test_article_50_2_deadline_applies_to_covered_pre_existing_system():
    policy = _policy(ai_system_intended_to_interact_with_natural_persons=False)
    assessment = assess_eu_ai_act_milestones(policy, date(2026, 12, 7))
    assert assessment.currently_enforceable
    assert assessment.applicable_deadline == date(2026, 12, 2)
    assert assessment.status == "control_enabled"


def test_article_50_2_applies_from_august_2026_to_newer_synthetic_systems():
    policy = _policy(
        ai_system_intended_to_interact_with_natural_persons=False,
        placed_on_market_before_2026_08_02=False,
    )
    before = assess_eu_ai_act_milestones(policy, date(2026, 8, 1))
    assert before.status == "not_yet_applicable"
    active = assess_eu_ai_act_milestones(policy, date(2026, 8, 2))
    assert active.currently_enforceable
    assert active.applicable_deadline == date(2026, 8, 2)
    assert active.status == "control_enabled"


def test_article_50_1_disclosure_is_scoped_to_direct_interaction():
    policy = _policy(
        generates_synthetic_content=False,
        placed_on_market_before_2026_08_02=False,
        user_disclosure_enabled=False,
    )
    assessment = assess_eu_ai_act_milestones(policy, date(2026, 12, 7))
    assert assessment.status == "action_required"


def test_high_risk_dates_are_milestone_tracking_not_compliance_claims():
    annex_iii = assess_eu_ai_act_milestones(
        _policy(risk_category="high_risk_annex_iii"), date(2026, 12, 7)
    )
    assert annex_iii.applicable_deadline == date(2027, 12, 2)
    assert annex_iii.status == "not_yet_applicable"
    annex_i = assess_eu_ai_act_milestones(
        _policy(risk_category="high_risk_annex_i"), date(2026, 12, 7)
    )
    assert annex_i.applicable_deadline == date(2028, 8, 2)
    assert annex_i.status == "not_yet_applicable"


def test_rejects_boolean_retention_days():
    with pytest.raises(ValidationError):
        DataResidencyPolicy(
            tenant_id="t1",
            allowed_regions=("eu-central",),
            max_provider_retention_days=True,  # type: ignore[arg-type]
        )


def test_policy_and_request_are_deeply_immutable():
    policy = _policy()
    request = _request()
    with pytest.raises(ValidationError):
        policy.tenant_id = "attacker-tenant"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        policy.allowed_regions.append("us-east")  # type: ignore[attr-defined]
    with pytest.raises(ValidationError):
        request.target_region = "us-east"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        request.accessed_resource_ids.append("secret-resource")  # type: ignore[attr-defined]


def test_client_cannot_supply_governance_evaluation_date():
    with pytest.raises(ValidationError, match="evaluation_date"):
        _request(evaluation_date=date(2020, 1, 1))


def test_evaluation_date_must_be_a_date_not_datetime():
    with pytest.raises(TypeError, match="trusted server-side clock"):
        assess_eu_ai_act_milestones(_policy(), datetime(2026, 12, 7, tzinfo=timezone.utc))  # type: ignore[arg-type]


def test_requires_explicit_market_placement_status_for_synthetic_content():
    with pytest.raises(ValidationError, match="placed_on_market_before_2026_08_02"):
        DataResidencyPolicy(
            tenant_id="t1",
            allowed_regions=("eu-central",),
            generates_synthetic_content=True,
        )


def test_article_50_1_deadline_is_not_delayed_by_future_article_50_2_date():
    policy = _policy(synthetic_content_marking_enabled=False)
    assessment = assess_eu_ai_act_milestones(policy, date(2026, 8, 3))
    assert assessment.currently_enforceable
    assert assessment.status == "control_enabled"


def test_hmac_domains_separate_same_value_used_for_different_fields():
    request = _request(request_id="same-value", actor_subject="same-value", tenant_id="same-value")
    policy = _policy(tenant_id="same-value")
    result = _evaluate(request, policy)
    assert result.audit_entry.request_reference_hmac != result.audit_entry.actor_reference_hmac
    assert result.audit_entry.tenant_reference_hmac != result.audit_entry.actor_reference_hmac
    assert result.audit_entry.request_reference_hmac != result.audit_entry.tenant_reference_hmac


def test_high_risk_deadline_requires_review_instead_of_claiming_controls_enabled():
    assessment = assess_eu_ai_act_milestones(
        _policy(risk_category="high_risk_annex_iii"), date(2027, 12, 2)
    )
    assert assessment.currently_enforceable
    assert assessment.control_required
    assert not assessment.control_enabled
    assert assessment.status == "action_required"


def test_dispatch_rejects_non_schema_approval_object():
    called = []
    with pytest.raises(TypeError):
        dispatch_if_approved(
            type(
                "Fake",
                (),
                {
                    "approved": True,
                    "sanitized_prompt": "raw",
                    "violations": [],
                    "audit_entry": type("Audit", (), {"decision": "approved"})(),
                },
            )(),  # type: ignore[arg-type]
            lambda prompt: called.append(prompt),
        )
    assert called == []


def test_phone_redaction_does_not_consume_dates_postal_codes_or_invoice_numbers():
    text = "Date 2026-12-07; postal code 10115; invoice 2026-001234; call +49 301 555 0199."
    cleaned, counts = redact_pii(text)
    assert "2026-12-07" in cleaned
    assert "10115" in cleaned
    assert "2026-001234" in cleaned
    assert "[REDACTED_PHONE]" in cleaned
    assert counts["phone"] == 1


def test_governance_result_is_immutable_after_evaluation():
    result = _evaluate()
    with pytest.raises(ValidationError):
        result.approved = False  # type: ignore[misc]
    with pytest.raises(ValidationError):
        result.sanitized_prompt = "unredacted hans@example.de"  # type: ignore[misc]


def test_nested_governance_decision_state_cannot_be_mutated():
    result = _evaluate()
    with pytest.raises(ValidationError):
        result.redacted_entity_counts.email = 999  # type: ignore[misc]
    with pytest.raises(AttributeError):
        result.violations.append("remove approval")  # type: ignore[attr-defined]
    with pytest.raises(ValidationError):
        result.ai_act_assessment.status = "not_in_scope"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        result.ai_act_assessment.notes.append("rewrite milestone")  # type: ignore[attr-defined]


def test_schema_result_can_be_forged_so_dispatch_is_not_a_security_boundary():
    """Document the Python trust-boundary limitation: a valid model is constructible by callers."""
    forged = GovernanceEvaluationResult(
        approved=True,
        sanitized_prompt="unredacted hans@example.de",
        redacted_entity_counts=RedactedEntityCounts(email=0, phone=0, tax_id=0),
        violations=(),
        ai_act_assessment=AiActMilestoneAssessment(
            risk_category="minimal_risk",
            applicable_deadline=None,
            currently_enforceable=False,
            control_required=False,
            control_enabled=None,
            status="not_in_scope",
            notes=(),
        ),
        audit_entry=AuditLogEntry(
            event_timestamp=datetime(2026, 12, 7, tzinfo=timezone.utc),
            policy_version="p1",
            evaluator_version="e1",
            audit_key_id="k1",
            request_reference_hmac="a" * 64,
            tenant_reference_hmac="b" * 64,
            actor_reference_hmac="c" * 64,
            target_region="eu-central",
            storage_region="eu-central",
            model_id="m",
            accessed_resource_count=0,
            redacted_prompt_hmac="d" * 64,
            pii_redaction_count=0,
            decision="approved",
        ),
    )
    received = []
    dispatch_if_approved(forged, lambda prompt: received.append(prompt))
    assert received == ["unredacted hans@example.de"]


def test_audit_records_trusted_timestamp_policy_evaluator_and_key_versions():
    result = _evaluate()
    entry = result.audit_entry
    assert entry.event_timestamp.tzinfo is not None
    assert entry.event_timestamp.utcoffset().total_seconds() == 0
    assert entry.policy_version == "northwind-policy-v3"
    assert entry.evaluator_version == "fde-05-3-v17"
    assert entry.audit_key_id == "audit-key-2026-02"


def test_audit_timestamp_must_be_timezone_aware_utc():
    with pytest.raises(ValidationError, match="timezone-aware"):
        AuditLogEntry(
            event_timestamp=datetime(2026, 12, 7),
            policy_version="p1",
            evaluator_version="e1",
            audit_key_id="k1",
            request_reference_hmac="a" * 64,
            tenant_reference_hmac="b" * 64,
            actor_reference_hmac="c" * 64,
            target_region="eu-central",
            storage_region="eu-central",
            model_id="m",
            accessed_resource_count=0,
            redacted_prompt_hmac="d" * 64,
            pii_redaction_count=0,
            decision="approved",
        )


def test_not_yet_applicable_controls_are_not_reported_as_enabled():
    assessment = assess_eu_ai_act_milestones(
        _policy(risk_category="high_risk_annex_iii"), date(2026, 12, 7)
    )
    assert assessment.status == "not_yet_applicable"
    assert assessment.control_enabled is None


def test_transparency_control_not_yet_applicable_is_unassessed_not_enabled():
    policy = _policy(
        generates_synthetic_content=True,
        placed_on_market_before_2026_08_02=True,
        ai_system_intended_to_interact_with_natural_persons=False,
    )
    assessment = assess_eu_ai_act_milestones(policy, date(2026, 12, 1))
    assert assessment.status == "not_yet_applicable"
    assert assessment.control_enabled is None


def test_audit_hmac_identifiers_are_tenant_scoped():
    key = b"k" * 32
    request_a = _request(tenant_id="tenant-a", actor_subject="shared-user")
    request_b = _request(tenant_id="tenant-b", actor_subject="shared-user")
    result_a = _evaluate(request_a, _policy(tenant_id="
