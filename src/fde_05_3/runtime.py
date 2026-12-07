"""Runnable orchestration adapters: authorization, provider inventory, DLP, audit, inference."""
from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import date, datetime, timezone
import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from fde_05_3.governance import evaluate_governance_gate
from fde_05_3.schemas import DataResidencyPolicy, GovernanceRequest


@dataclass(frozen=True)
class AuthenticatedPrincipal:
    subject: str
    tenant_id: str


@dataclass(frozen=True)
class ProviderDeployment:
    model_id: str
    endpoint: str
    inference_region: str
    storage_region: str
    retention_days: int
    api_key_env: str


class AuthorizationService(Protocol):
    def authorize(
        self, principal: AuthenticatedPrincipal, tenant_id: str, resource_ids: tuple[str, ...]
    ) -> None: ...


class HttpAuthorizationService:
    """Calls an external authorization service; any timeout/error/deny fails closed."""

    def __init__(
        self,
        endpoint: str,
        service_token_env: str = "AUTHZ_SERVICE_TOKEN",
        timeout: float = 5.0,
    ):
        if not endpoint.startswith("https://"):
            raise ValueError("authorization endpoint must use HTTPS")
        self.endpoint, self.service_token_env, self.timeout = (
            endpoint,
            service_token_env,
            timeout,
        )

    def authorize(
        self, principal: AuthenticatedPrincipal, tenant_id: str, resource_ids: tuple[str, ...]
    ) -> None:
        token = os.environ.get(self.service_token_env)
        if not token:
            raise RuntimeError("authorization service credential is not configured")
        body = json.dumps(
            {
                "subject": principal.subject,
                "tenant_id": tenant_id,
                "resource_ids": list(resource_ids),
            }
        ).encode()
        req = Request(
            self.endpoint,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urlopen(req, timeout=self.timeout) as response:
                decision = json.loads(response.read())
                status = response.status
        except (HTTPError, URLError, TimeoutError, ValueError) as exc:
            raise PermissionError("authorization service unavailable; request denied") from exc
        if status != 200 or decision.get("authorized") is not True:
            raise PermissionError("resource authorization denied")


class ProviderInventory:
    """Loads trusted deployment metadata from an operator-controlled JSON file."""

    def __init__(self, path: str | Path):
        raw = json.loads(Path(path).read_text())
        self.deployments = {
            item["model_id"]: ProviderDeployment(**item) for item in raw["deployments"]
        }
        if not self.deployments:
            raise ValueError("provider inventory must contain deployments")
        for deployment in self.deployments.values():
            if not deployment.endpoint.startswith("https://"):
                raise ValueError("provider endpoint must use HTTPS")
            if deployment.retention_days < 0:
                raise ValueError("provider retention cannot be negative")

    def get(self, model_id: str) -> ProviderDeployment:
        try:
            return self.deployments[model_id]
        except KeyError as exc:
            raise PermissionError("model is absent from trusted provider inventory") from exc


class DlpService(Protocol):
    def inspect_and_redact(self, text: str) -> tuple[str, dict[str, int]]: ...


class LayeredDlpService:
    """Local service adapter with multiple detectors; replace/augment with managed DLP."""

    PATTERNS = {
        "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "phone": re.compile(
            r"(?<!\w)(?:\+\d{1,3}[-.\s]?(?:\(?\d{2,4}\)?[-.\s]?){1,2}\d{3,4}[-.\s]?\d{3,4}|\(?0\d{2,4}\)?[-.\s]+\d{3,4}[-.\s]+\d{3,4})(?!\w)"
        ),
        "tax_id": re.compile(r"\b(?:VAT|EORI|TIN)-[A-Z0-9]{6,14}\b", re.I),
        "api_key": re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16})\b"),
    }

    def inspect_and_redact(self, text: str) -> tuple[str, dict[str, int]]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("DLP input must be a non-blank string")
        counts = {name: 0 for name in self.PATTERNS}
        result = text
        for name, pattern in self.PATTERNS.items():
            def replace(match, label=name):
                counts[label] += 1
                return f"[REDACTED_{label.upper()}]"
            result = pattern.sub(replace, result)
        return result, counts


class HttpDlpService:
    """Calls a managed DLP API; transport, auth, or schema errors fail closed."""

    def __init__(
        self, endpoint: str, token_env: str = "DLP_SERVICE_TOKEN", timeout: float = 10.0
    ):
        if not endpoint.startswith("https://"):
            raise ValueError("DLP endpoint must use HTTPS")
        self.endpoint, self.token_env, self.timeout = endpoint, token_env, timeout

    def inspect_and_redact(self, text: str) -> tuple[str, dict[str, int]]:
        token = os.environ.get(self.token_env)
        if not token:
            raise RuntimeError("DLP service credential is not configured")
        body = json.dumps({"text": text, "action": "redact"}).encode()
        req = Request(
            self.endpoint,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urlopen(req, timeout=self.timeout) as response:
                payload = json.loads(response.read())
            sanitized = payload["sanitized_text"]
            raw_counts = payload["redaction_counts"]
            counts = {str(key): int(value) for key, value in raw_counts.items()}
            if (
                not isinstance(sanitized, str)
                or not sanitized.strip()
                or any(v < 0 for v in counts.values())
            ):
                raise ValueError("invalid DLP response")
            return sanitized, counts
        except (HTTPError, URLError, TimeoutError, ValueError, KeyError, TypeError) as exc:
            raise RuntimeError(
                "DLP service failed or returned an invalid response; request denied"
            ) from exc


class SqliteAuditSink:
    """Durable local audit sink; append-only triggers reject updates and deletes."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        with sqlite3.connect(self.path) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS audit_events (id INTEGER PRIMARY KEY, event_json TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit_events BEGIN SELECT RAISE(ABORT, 'append-only'); END"
            )
            db.execute(
                "CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit_events BEGIN SELECT RAISE(ABORT, 'append-only'); END"
            )

    def append(self, audit_entry) -> None:
        payload = audit_entry.model_dump_json()
        with sqlite3.connect(self.path) as db:
            db.execute("INSERT INTO audit_events(event_json) VALUES (?)", (payload,))
            db.commit()


class InferenceProvider(Protocol):
    def generate(self, deployment: ProviderDeployment, prompt: str) -> str: ...


class OpenAICompatibleInferenceProvider:
    """Calls a configured OpenAI-compatible chat-completions endpoint over HTTPS."""

    def __init__(self, timeout: float = 30.0):
        self.timeout = timeout

    def generate(self, deployment: ProviderDeployment, prompt: str) -> str:
        api_key = os.environ.get(deployment.api_key_env)
        if not api_key:
            raise RuntimeError(f"missing provider credential: {deployment.api_key_env}")
        body = json.dumps(
            {"model": deployment.model_id, "messages": [{"role": "user", "content": prompt}]}
        ).encode()
        req = Request(
            deployment.endpoint.rstrip("/") + "/chat/completions",
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urlopen(req, timeout=self.timeout) as response:
                data = json.loads(response.read())
        except (HTTPError, URLError, TimeoutError, ValueError) as exc:
            raise RuntimeError("inference provider request failed") from exc
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("inference provider returned an unexpected response") from exc


class GovernanceOrchestrator:
    """Enforces auth -> trusted inventory -> DLP -> gate -> durable audit -> inference."""

    def __init__(
        self,
        authorization: AuthorizationService,
        inventory: ProviderInventory,
        dlp: DlpService,
        audit_sink: SqliteAuditSink,
        inference: InferenceProvider,
        audit_key: bytes,
        audit_key_id: str,
        policy_version: str,
        evaluator_version: str,
    ):
        self.authorization, self.inventory, self.dlp = authorization, inventory, dlp
        self.audit_sink, self.inference = audit_sink, inference
        self.audit_key, self.audit_key_id = audit_key, audit_key_id
        self.policy_version, self.evaluator_version = policy_version, evaluator_version

    def run(
        self,
        principal: AuthenticatedPrincipal,
        request: GovernanceRequest,
        policy: DataResidencyPolicy,
        evaluation_date: date,
    ) -> str:
        if principal.tenant_id != request.tenant_id or policy.tenant_id != principal.tenant_id:
            raise PermissionError("authenticated principal, request, and policy tenant must match")
        # Authorize before resource retrieval, prompt assembly, or inference.
        self.authorization.authorize(principal, policy.tenant_id, request.accessed_resource_ids)
        deployment = self.inventory.get(request.model_id)
        sanitized, _dlp_counts = self.dlp.inspect_and_redact(request.prompt_text)
        trusted_request = request.model_copy(
            update={
                "actor_subject": principal.subject,
                "target_region": deployment.inference_region,
                "storage_region": deployment.storage_region,
                "provider_retention_days": deployment.retention_days,
                "prompt_text": sanitized,
            }
        )
        result = evaluate_governance_gate(
            trusted_request,
            policy,
            self.audit_key,
            evaluation_date=evaluation_date,
            event_timestamp=datetime.now(timezone.utc),
            policy_version=self.policy_version,
            evaluator_version=self.evaluator_version,
            audit_key_id=self.audit_key_id,
        )
        # Include every DLP detector's count, including classes beyond the baseline schema.
        audit_entry = result.audit_entry.model_copy(
            update={"pii_redaction_count": sum(_dlp_counts.values())}
        )
        # Persist both approved and blocked decisions; persistence failure prevents inference.
        self.audit_sink.append(audit_entry)
        if not result.approved:
            raise PermissionError(
                "governance policy blocked inference: "
                + ", ".join(result.audit_entry.violation_codes)
            )
        return self.inference.generate(deployment, result.sanitized_prompt)


def build_orchestrator_from_env() -> GovernanceOrchestrator:
    """Build the live HTTP adapters from deployment environment configuration."""
    required = (
        "AUTHZ_SERVICE_URL",
        "DLP_SERVICE_URL",
        "AUDIT_HMAC_KEY_B64",
        "AUDIT_KEY_ID",
        "POLICY_VERSION",
        "EVALUATOR_VERSION",
    )
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise RuntimeError("missing required runtime configuration: " + ", ".join(missing))
    try:
        key = base64.b64decode(os.environ["AUDIT_HMAC_KEY_B64"], validate=True)
    except ValueError as exc:
        raise RuntimeError("AUDIT_HMAC_KEY_B64 must be valid base64") from exc
    if len(key) < 32:
        raise RuntimeError("decoded audit HMAC key must contain at least 32 bytes")
    inventory = ProviderInventory(
        os.environ.get("PROVIDER_INVENTORY_PATH", "provider-inventory.json")
    )
    audit_path = os.environ.get("AUDIT_DB_PATH", "audit-events.sqlite3")
    return GovernanceOrchestrator(
        authorization=HttpAuthorizationService(os.environ["AUTHZ_SERVICE_URL"]),
        inventory=inventory,
        dlp=HttpDlpService(os.environ["DLP_SERVICE_URL"]),
        audit_sink=SqliteAuditSink(audit_path),
        inference=OpenAICompatibleInferenceProvider(),
        audit_key=key,
        audit_key_id=os.environ["AUDIT_KEY_ID"],
        policy_version=os.environ["POLICY_VERSION"],
        evaluator_version=os.environ["EVALUATOR_VERSION"],
    )
