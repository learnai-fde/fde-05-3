"""Strict Pydantic v2 schemas for data residency, PII redaction, audit logs, and EU AI Act checks."""

from __future__ import annotations

from datetime import date
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

AiActRiskCategory = Literal[
    "minimal_risk",
    "transparency_art50",
    "high_risk_annex_iii",
    "high_risk_annex_i",
]


def _require_non_blank(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be blank")
    return cleaned


def _require_non_negative_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return value


class DataResidencyPolicy(BaseModel):
    """Tenant residency, retention, and governance policy."""

    model_config = ConfigDict(extra="forbid", strict=True)

    tenant_id: str = Field(min_length=1)
    allowed_regions: list[str] = Field(min_length=1)
    max_provider_retention_days: int = Field(default=0)
    require_pii_redaction: bool = True
    risk_category: AiActRiskCategory = "transparency_art50"
    user_disclosure_enabled: bool = True
    synthetic_content_marking_enabled: bool = True

    @field_validator("tenant_id")
    @classmethod
    def _validate_tenant(cls, value: str) -> str:
        return _require_non_blank(value, "tenant_id")

    @field_validator("allowed_regions")
    @classmethod
    def _validate_regions(cls, values: list[str]) -> list[str]:
        cleaned = [_require_non_blank(item, "allowed_regions") for item in values]
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("allowed_regions must not contain duplicates")
        return cleaned

    @field_validator("max_provider_retention_days")
    @classmethod
    def _validate_retention(cls, value: int) -> int:
        return _require_non_negative_int(value, "max_provider_retention_days")


class GovernanceRequest(BaseModel):
    """Incoming inference request evaluated against residency, PII, and retention rules."""

    model_config = ConfigDict(extra="forbid", strict=True)

    request_id: str = Field(min_length=1)
    actor_subject: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    target_region: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    provider_retention_days: int
    prompt_text: str = Field(min_length=1)
    accessed_resource_ids: list[str] = Field(default_factory=list)
    evaluation_date: date

    @field_validator("request_id", "actor_subject", "tenant_id", "target_region", "model_id", "prompt_text")
    @classmethod
    def _validate_strings(cls, value: str, info) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("provider_retention_days")
    @classmethod
    def _validate_provider_retention(cls, value: int) -> int:
        return _require_non_negative_int(value, "provider_retention_days")

    @field_validator("accessed_resource_ids")
    @classmethod
    def _validate_resources(cls, values: list[str]) -> list[str]:
        return [_require_non_blank(item, "accessed_resource_ids") for item in values]


class AuditLogEntry(BaseModel):
    """Immutable audit record capturing access metadata and redacted prompt fingerprint."""

    model_config = ConfigDict(extra="forbid", strict=True)

    request_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    actor_subject: str = Field(min_length=1)
    target_region: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    accessed_resource_ids: list[str] = Field(default_factory=list)
    redacted_prompt_sha256: str = Field(min_length=64, max_length=64)
    pii_redaction_count: int = Field(ge=0)
    decision: Literal["approved", "blocked"]


class AiActMilestoneAssessment(BaseModel):
    """Post-July 2026 EU AI Act Omnibus (Regulation (EU) 2026/1744) compliance status."""

    model_config = ConfigDict(extra="forbid", strict=True)

    risk_category: AiActRiskCategory
    applicable_deadline: date | None = None
    currently_enforceable: bool
    compliant: bool
    notes: list[str] = Field(default_factory=list)


class GovernanceEvaluationResult(BaseModel):
    """Combined governance decision, sanitized prompt, audit log, and AI Act assessment."""

    model_config = ConfigDict(extra="forbid", strict=True)

    approved: bool
    sanitized_prompt: str = Field(min_length=1)
    redacted_entity_counts: dict[str, int] = Field(default_factory=dict)
    violations: list[str] = Field(default_factory=list)
    ai_act_assessment: AiActMilestoneAssessment
    audit_entry: AuditLogEntry

    @model_validator(mode="after")
    def _validate_consistency(self):
        if self.approved and self.violations:
            raise ValueError("approved result must not have violations")
        if not self.approved and not self.violations:
            raise ValueError("blocked result must list at least one violation")
        expected_decision = "approved" if self.approved else "blocked"
        if self.audit_entry.decision != expected_decision:
            raise ValueError("audit_entry.decision must match approved status")
        return self
