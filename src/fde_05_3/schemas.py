"""Strict schemas for residency, privacy controls, audit metadata, and AI Act milestones."""
from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

AiActRiskCategory = Literal[
    "minimal_risk", "transparency_art50", "high_risk_annex_iii", "high_risk_annex_i"
]


def _non_blank(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be blank")
    return cleaned


def _non_negative_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return value


class DataResidencyPolicy(BaseModel):
    """Tenant policy. Region identifiers must match the provider's deployment inventory."""
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    tenant_id: str = Field(min_length=1)
    allowed_regions: tuple[str, ...] = Field(min_length=1)
    max_provider_retention_days: int = 0
    require_pii_redaction: bool = True
    risk_category: AiActRiskCategory = "minimal_risk"
    ai_system_intended_to_interact_with_natural_persons: bool = False
    generates_synthetic_content: bool = False
    placed_on_market_before_2026_08_02: bool | None = None
    user_disclosure_enabled: bool = True
    synthetic_content_marking_enabled: bool = True

    @field_validator("tenant_id")
    @classmethod
    def validate_tenant(cls, value: str) -> str:
        return _non_blank(value, "tenant_id")

    @field_validator("allowed_regions")
    @classmethod
    def validate_regions(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(_non_blank(item, "allowed_regions") for item in values)
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("allowed_regions must not contain duplicates")
        return cleaned

    @field_validator("max_provider_retention_days")
    @classmethod
    def validate_retention(cls, value: int) -> int:
        return _non_negative_int(value, "max_provider_retention_days")

    @model_validator(mode="after")
    def validate_synthetic_content_market_date(self):
        if (
            self.generates_synthetic_content
            and self.placed_on_market_before_2026_08_02 is None
        ):
            raise ValueError(
                "placed_on_market_before_2026_08_02 must be explicit when "
                "generates_synthetic_content is true"
            )
        return self


class GovernanceRequest(BaseModel):
    """A request includes both inference and storage destinations."""
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    request_id: str = Field(min_length=1)
    actor_subject: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    target_region: str = Field(min_length=1)
    storage_region: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    provider_retention_days: int
    prompt_text: str = Field(min_length=1)
    accessed_resource_ids: tuple[str, ...] = ()

    @field_validator(
        "request_id", "actor_subject", "tenant_id", "target_region",
        "storage_region", "model_id", "prompt_text"
    )
    @classmethod
    def validate_strings(cls, value: str, info) -> str:
        return _non_blank(value, info.field_name)

    @field_validator("provider_retention_days")
    @classmethod
    def validate_provider_retention(cls, value: int) -> int:
        return _non_negative_int(value, "provider_retention_days")

    @field_validator("accessed_resource_ids")
    @classmethod
    def validate_resources(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(_non_blank(item, "accessed_resource_ids") for item in values)


class AuditLogEntry(BaseModel):
    """Immutable, minimized audit metadata. Persist to append-only storage in production."""
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    event_timestamp: datetime
    policy_version: str = Field(min_length=1)
    evaluator_version: str = Field(min_length=1)
    audit_key_id: str = Field(min_length=1)
    request_reference_hmac: str = Field(pattern=r"^[0-9a-f]{64}$")
    tenant_reference_hmac: str = Field(pattern=r"^[0-9a-f]{64}$")
    actor_reference_hmac: str = Field(pattern=r"^[0-9a-f]{64}$")
    target_region: str = Field(min_length=1)
    storage_region: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    accessed_resource_count: int = Field(ge=0)
    redacted_prompt_hmac: str = Field(pattern=r"^[0-9a-f]{64}$")
    pii_redaction_count: int = Field(ge=0)
    violation_codes: tuple[str, ...] = ()
    decision: Literal["approved", "blocked"]

    @field_validator("event_timestamp")
    @classmethod
    def validate_event_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("event_timestamp must be timezone-aware")
        if value.utcoffset().total_seconds() != 0:
            raise ValueError("event_timestamp must be normalized to UTC")
        return value

    @field_validator("policy_version", "evaluator_version", "audit_key_id")
    @classmethod
    def validate_audit_versions(cls, value: str, info) -> str:
        return _non_blank(value, info.field_name)


class RedactedEntityCounts(BaseModel):
    """Immutable counts of the supported PII patterns redacted from a prompt."""
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    email: int = Field(ge=0)
    phone: int = Field(ge=0)
    tax_id: int = Field(ge=0)


class AiActMilestoneAssessment(BaseModel):
    """Immutable engineering milestone tracker, not a legal classification or compliance opinion."""
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    risk_category: AiActRiskCategory
    applicable_deadline: date | None = Field(
        default=None,
        description="Earliest applicable date among the selected milestones; individual dates are listed in notes.",
    )
    currently_enforceable: bool
    control_required: bool
    control_enabled: bool | None
    status: Literal["not_in_scope", "not_yet_applicable", "control_enabled", "action_required"]
    notes: tuple[str, ...] = ()


class GovernanceEvaluationResult(BaseModel):
    """Immutable gate result. Only an approved result may be passed to dispatch_if_approved."""
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    approved: bool
    sanitized_prompt: str = Field(min_length=1)
    redacted_entity_counts: RedactedEntityCounts
    violations: tuple[str, ...] = ()
    ai_act_assessment: AiActMilestoneAssessment
    audit_entry: AuditLogEntry

    @model_validator(mode="after")
    def validate_consistency(self):
        if self.approved and self.violations:
            raise ValueError("approved result must not have violations")
        if not self.approved and not self.violations:
            raise ValueError("blocked result must list at least one violation")
        expected = "approved" if self.approved else "blocked"
        if self.audit_entry.decision != expected:
            raise ValueError("audit decision must match approved status")
        return self
