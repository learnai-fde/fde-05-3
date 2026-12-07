"""Deterministic governance gate. Regex PII filters are a teaching baseline, not full DLP."""
from __future__ import annotations

from datetime import date, datetime
import hashlib
import hmac
import re
from collections.abc import Callable

from fde_05_3.schemas import (
    AiActMilestoneAssessment,
    AuditLogEntry,
    DataResidencyPolicy,
    GovernanceEvaluationResult,
    GovernanceRequest,
    RedactedEntityCounts,
)

EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[-.\s]?(?:\(?\d{2,4}\)?[-.\s]?){1,2}\d{3,4}[-.\s]?\d{3,4}|\(?0\d{2,4}\)?[-.\s]+\d{3,4}[-.\s]+\d{3,4})(?!\w)"
)
TAX_ID_PATTERN = re.compile(r"\b(?:VAT|EORI|TIN)-[A-Z0-9]{6,14}\b", re.IGNORECASE)

ART50_TRANSPARENCY_DATE = date(2026, 8, 2)
ART50_PREEXISTING_MARKING_DATE = date(2026, 12, 2)
ANNEX_III_HIGH_RISK_DATE = date(2027, 12, 2)
ANNEX_I_HIGH_RISK_DATE = date(2028, 8, 2)


def _counted_placeholder(counts: dict[str, int], key: str, value: str) -> str:
    counts[key] += 1
    return value


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    """Redact supported patterns; this does not detect all personal or sensitive data."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text.strip():
        raise ValueError("text must not be blank")
    counts = {"email": 0, "phone": 0, "tax_id": 0}

    redacted = EMAIL_PATTERN.sub(
        lambda m: _counted_placeholder(counts, "email", "[REDACTED_EMAIL]"), text
    )
    redacted = TAX_ID_PATTERN.sub(
        lambda m: _counted_placeholder(counts, "tax_id", "[REDACTED_TAX_ID]"), redacted
    )
    redacted = PHONE_PATTERN.sub(
        lambda m: _counted_placeholder(counts, "phone", "[REDACTED_PHONE]"), redacted
    )
    return redacted, counts


def assess_eu_ai_act_milestones(
    policy: DataResidencyPolicy, evaluation_date: date
) -> AiActMilestoneAssessment:
    """Track selected dates and controls; legal applicability requires case-specific review."""
    if type(evaluation_date) is not date:
        raise TypeError("evaluation_date must be a date from the trusted server-side clock")
    category = policy.risk_category
    notes: list[str] = []

    if category == "minimal_risk":
        return AiActMilestoneAssessment(
            risk_category=category,
            applicable_deadline=None,
            currently_enforceable=False,
            control_required=False,
            control_enabled=None,
            status="not_in_scope",
            notes=("This simplified tracker makes no legal risk classification; assess the actual use case.",),
        )

    if category == "transparency_art50":
        scopes: list[date] = []
        enforceable_controls: list[bool] = []
        if policy.ai_system_intended_to_interact_with_natural_persons:
            scopes.append(ART50_TRANSPARENCY_DATE)
            notes.append(
                "Article 50(1) direct-interaction disclosure is tracked from 2 August 2026, "
                "subject to the provision's terms and exceptions."
            )
            if evaluation_date >= ART50_TRANSPARENCY_DATE:
                enforceable_controls.append(policy.user_disclosure_enabled)
        if policy.generates_synthetic_content:
            marking_deadline = (
                ART50_PREEXISTING_MARKING_DATE
                if policy.placed_on_market_before_2026_08_02
                else ART50_TRANSPARENCY_DATE
            )
            scopes.append(marking_deadline)
            if policy.placed_on_market_before_2026_08_02:
                notes.append(
                    "Article 50(2) transitional marking is tracked from 2 December 2026 "
                    "for covered synthetic-content systems placed on the market before 2 August 2026."
                )
            else:
                notes.append(
                    "Article 50(2) marking is tracked from 2 August 2026 for synthetic-content "
                    "systems placed on the market on or after that date, subject to the provision's terms and exceptions."
                )
            if evaluation_date >= marking_deadline:
                enforceable_controls.append(policy.synthetic_content_marking_enabled)

        required = bool(scopes)
        enforceable = bool(enforceable_controls)
        enabled = all(enforceable_controls) if enforceable_controls else None
        if not required:
            status = "not_in_scope"
        elif not enforceable:
            status = "not_yet_applicable"
        else:
            status = "control_enabled" if enabled else "action_required"
        return AiActMilestoneAssessment(
            risk_category=category,
            applicable_deadline=min(scopes) if scopes else None,
            currently_enforceable=enforceable,
            control_required=required,
            control_enabled=enabled,
            status=status,
            notes=tuple(notes),
        )

    deadline = ANNEX_III_HIGH_RISK_DATE if category == "high_risk_annex_iii" else ANNEX_I_HIGH_RISK_DATE
    enforceable = evaluation_date >= deadline
    notes.append(
        "Selected high-risk category is an input assumption, not an automated legal classification. "
        "This lesson tracks the amended application date only; it does not assess conformity."
    )
    return AiActMilestoneAssessment(
        risk_category=category,
        applicable_deadline=deadline,
        currently_enforceable=enforceable,
        control_required=enforceable,
        control_enabled=False if enforceable else None,
        status="not_yet_applicable" if not enforceable else "action_required",
        notes=tuple(notes),
    )


def evaluate_governance_gate(
    request: GovernanceRequest,
    policy: DataResidencyPolicy,
    audit_hmac_key: bytes,
    *,
    evaluation_date: date,
    event_timestamp: datetime,
    policy_version: str,
    evaluator_version: str,
    audit_key_id: str,
) -> GovernanceEvaluationResult:
    """Evaluate both regions, retention, PII policy, and selected AI Act milestones."""
    if not isinstance(audit_hmac_key, bytes) or len(audit_hmac_key) < 32:
        raise ValueError(
            "audit_hmac_key must be at least 32 bytes and come from a managed secret in production"
        )
    if (
        not isinstance(event_timestamp, datetime)
        or event_timestamp.tzinfo is None
        or event_timestamp.utcoffset() is None
    ):
        raise ValueError("event_timestamp must be a timezone-aware UTC datetime")
    if event_timestamp.utcoffset().total_seconds() != 0:
        raise ValueError("event_timestamp must be normalized to UTC")
    for name, value in (
        ("policy_version", policy_version),
        ("evaluator_version", evaluator_version),
        ("audit_key_id", audit_key_id),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-blank trusted identifier")
    if request.tenant_id != policy.tenant_id:
        raise ValueError("Request tenant does not match policy tenant")

    violations: list[str] = []
    violation_codes: list[str] = []
    if request.target_region not in policy.allowed_regions:
        violations.append(f"Target inference region '{request.target_region}' is not allowed")
        violation_codes.append("target_region_not_allowed")
    if request.storage_region not in policy.allowed_regions:
        violations.append(f"Storage region '{request.storage_region}' is not allowed")
        violation_codes.append("storage_region_not_allowed")
    if request.provider_retention_days > policy.max_provider_retention_days:
        violations.append("Provider retention exceeds tenant maximum")
        violation_codes.append("provider_retention_exceeded")

    sanitized_prompt, counts = redact_pii(request.prompt_text)
    total_redacted = sum(counts.values())
    # This reference implementation always redacts supported patterns as defense-in-depth.
    # The policy flag records whether the tenant mandates the control; it must not invert
    # the behavior or cause an otherwise sanitized request to be blocked.

    assessment = assess_eu_ai_act_milestones(policy, evaluation_date)
    if assessment.status == "action_required":
        violations.append(
            "An applicable governance milestone requires action: " + "; ".join(assessment.notes)
        )
        violation_codes.append("ai_act_milestone_action_required")

    def token(purpose: str, value: str) -> str:
        # Domain and tenant separation prevent cross-field and cross-tenant
        # correlation when the same key is used by a multi-tenant service.
        message = (
            b"fde-05-3-audit-v1\x00"
            + purpose.encode("ascii")
            + b"\x00"
            + request.tenant_id.encode("utf-8")
            + b"\x00"
            + value.encode("utf-8")
        )
        return hmac.new(audit_hmac_key, message, hashlib.sha256).hexdigest()

    approved = not violations
    audit = AuditLogEntry(
        event_timestamp=event_timestamp,
        policy_version=policy_version,
        evaluator_version=evaluator_version,
        audit_key_id=audit_key_id,
        request_reference_hmac=token("request", request.request_id),
        tenant_reference_hmac=token("tenant", request.tenant_id),
        actor_reference_hmac=token("actor", request.actor_subject),
        target_region=request.target_region,
        storage_region=request.storage_region,
        model_id=request.model_id,
        accessed_resource_count=len(request.accessed_resource_ids),
        redacted_prompt_hmac=token("prompt", sanitized_prompt),
        pii_redaction_count=total_redacted,
        violation_codes=tuple(violation_codes),
        decision="approved" if approved else "blocked",
    )
    return GovernanceEvaluationResult(
        approved=approved,
        sanitized_prompt=sanitized_prompt,
        redacted_entity_counts=RedactedEntityCounts(**counts),
        violations=tuple(violations),
        ai_act_assessment=assessment,
        audit_entry=audit,
    )


class GovernanceBlockedError(RuntimeError):
    """Raised when a blocked result is passed to the dispatch boundary."""


def dispatch_if_approved(
    result: GovernanceEvaluationResult, inference_call: Callable[[str], object]
) -> object:
    """Illustrative convenience guard only; callers can construct valid-looking results."""
    if not isinstance(result, GovernanceEvaluationResult):
        raise TypeError("result must be a GovernanceEvaluationResult")
    if not result.approved or result.violations or result.audit_entry.decision != "approved":
        raise GovernanceBlockedError("Governance gate blocked this request")
    return inference_call(result.sanitized_prompt)
