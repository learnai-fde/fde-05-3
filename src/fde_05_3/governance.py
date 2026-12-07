"""Deterministic data residency, PII redaction, audit logging, and EU AI Act Omnibus checks."""

from __future__ import annotations

from datetime import date
import hashlib
import re

from fde_05_3.schemas import (
    AiActMilestoneAssessment,
    AuditLogEntry,
    DataResidencyPolicy,
    GovernanceEvaluationResult,
    GovernanceRequest,
)

EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_PATTERN = re.compile(r"(?<!\w)(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b")
TAX_ID_PATTERN = re.compile(r"\b(?:VAT|EORI|TIN)-[A-Z0-9]{6,14}\b")

# Regulation (EU) 2026/1744 (Digital Omnibus on AI, in force 27 July 2026) dates
ART50_TRANSPARENCY_DATE = date(2026, 8, 2)
ART50_PREEXISTING_MARKING_DATE = date(2026, 12, 2)
ANNEX_III_HIGH_RISK_DATE = date(2027, 12, 2)
ANNEX_I_HIGH_RISK_DATE = date(2028, 8, 2)


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    """Redact emails, phone numbers, and VAT/EORI/TIN identifiers deterministically."""
    if not text.strip():
        raise ValueError("text must not be blank")

    counts: dict[str, int] = {"email": 0, "phone": 0, "tax_id": 0}

    def _sub_email(match: re.Match[str]) -> str:
        counts["email"] += 1
        return "[REDACTED_EMAIL]"

    def _sub_phone(match: re.Match[str]) -> str:
        counts["phone"] += 1
        return "[REDACTED_PHONE]"

    def _sub_tax(match: re.Match[str]) -> str:
        counts["tax_id"] += 1
        return "[REDACTED_TAX_ID]"

    redacted = EMAIL_PATTERN.sub(_sub_email, text)
    redacted = TAX_ID_PATTERN.sub(_sub_tax, redacted)
    redacted = PHONE_PATTERN.sub(_sub_phone, redacted)
    return redacted, counts


def assess_eu_ai_act_milestones(
    policy: DataResidencyPolicy,
    evaluation_date: date,
) -> AiActMilestoneAssessment:
    """Evaluate EU AI Act obligations using post-July 2026 Digital Omnibus dates."""
    notes: list[str] = []
    violations: list[str] = []

    if policy.risk_category == "minimal_risk":
        return AiActMilestoneAssessment(
            risk_category=policy.risk_category,
            applicable_deadline=None,
            currently_enforceable=False,
            compliant=True,
            notes=["Minimal-risk internal system; maintain AI literacy and voluntary governance."],
        )

    if policy.risk_category == "transparency_art50":
        enforceable = evaluation_date >= ART50_TRANSPARENCY_DATE
        if enforceable and not policy.user_disclosure_enabled:
            violations.append(
                "Article 50 user AI interaction disclosure is enforceable since 2026-08-02"
            )
        if evaluation_date >= ART50_PREEXISTING_MARKING_DATE and not policy.synthetic_content_marking_enabled:
            violations.append(
                "Article 50(2) synthetic content marking deadline (2026-12-02) requires machine-readable marking"
            )
        notes.append(
            "Regulation (EU) 2026/1744: Article 50 transparency applies from 2026-08-02; "
            "pre-existing generative marking deadline is 2026-12-02."
        )
        return AiActMilestoneAssessment(
            risk_category=policy.risk_category,
            applicable_deadline=ART50_PREEXISTING_MARKING_DATE,
            currently_enforceable=enforceable,
            compliant=len(violations) == 0,
            notes=[*notes, *violations],
        )

    deadline = (
        ANNEX_III_HIGH_RISK_DATE
        if policy.risk_category == "high_risk_annex_iii"
        else ANNEX_I_HIGH_RISK_DATE
    )
    enforceable = evaluation_date >= deadline
    if not policy.user_disclosure_enabled:
        violations.append("User transparency disclosure must be enabled")
    notes.append(
        f"Regulation (EU) 2026/1744 (in force 2026-07-27) sets {policy.risk_category} "
        f"application date to {deadline.isoformat()}."
    )
    return AiActMilestoneAssessment(
        risk_category=policy.risk_category,
        applicable_deadline=deadline,
        currently_enforceable=enforceable,
        compliant=len(violations) == 0,
        notes=[*notes, *violations],
    )


def evaluate_governance_gate(
    request: GovernanceRequest,
    policy: DataResidencyPolicy,
) -> GovernanceEvaluationResult:
    """Enforce residency, retention, PII redaction, EU AI Act checks, and audit logging."""
    if request.tenant_id != policy.tenant_id:
        raise ValueError(
            f"Request tenant '{request.tenant_id}' does not match policy tenant '{policy.tenant_id}'"
        )

    violations: list[str] = []

    if request.target_region not in policy.allowed_regions:
        violations.append(
            f"Target region '{request.target_region}' violates tenant residency policy "
            f"(allowed: {', '.join(policy.allowed_regions)})"
        )

    if request.provider_retention_days > policy.max_provider_retention_days:
        violations.append(
            f"Provider retention ({request.provider_retention_days} days) exceeds tenant max "
            f"({policy.max_provider_retention_days} days)"
        )

    sanitized_prompt, counts = redact_pii(request.prompt_text)
    total_redacted = sum(counts.values())

    if not policy.require_pii_redaction and total_redacted > 0:
        violations.append("PII detected in prompt while tenant PII redaction is disabled")

    ai_act_assessment = assess_eu_ai_act_milestones(policy, request.evaluation_date)
    if not ai_act_assessment.compliant:
        violations.extend(
            note for note in ai_act_assessment.notes if "requires" in note or "enforceable" in note or "must" in note
        )

    approved = len(violations) == 0
    prompt_hash = hashlib.sha256(sanitized_prompt.encode("utf-8")).hexdigest()

    audit_entry = AuditLogEntry(
        request_id=request.request_id,
        tenant_id=request.tenant_id,
        actor_subject=request.actor_subject,
        target_region=request.target_region,
        model_id=request.model_id,
        accessed_resource_ids=request.accessed_resource_ids,
        redacted_prompt_sha256=prompt_hash,
        pii_redaction_count=total_redacted,
        decision="approved" if approved else "blocked",
    )

    return GovernanceEvaluationResult(
        approved=approved,
        sanitized_prompt=sanitized_prompt,
        redacted_entity_counts=counts,
        violations=violations,
        ai_act_assessment=ai_act_assessment,
        audit_entry=audit_entry,
    )
