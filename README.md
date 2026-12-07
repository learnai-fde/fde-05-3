# fde-05-3: Data Residency, PII, Auditability & AI Governance

Reference implementation for **FDE Module 05.3 (Data Residency, PII, Auditability & AI Governance)**.

## What This Covers

- **Regional data residency & retention enforcement:** Blocks requests targeting unapproved regions or providers exceeding tenant data retention windows.
- **Deterministic PII redaction & audit trail:** Scrubs emails, phone numbers, and VAT/EORI/TIN identifiers prior to logging and emits `AuditLogEntry` records with SHA-256 prompt fingerprints.
- **EU AI Act Omnibus (`Regulation (EU) 2026/1744`) milestone checks:** Evaluates Article 50 transparency/marking obligations and post-July 2026 high-risk dates (2 December 2027 for Annex III; 2 August 2028 for Annex I).

## Setup & Running Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
cp .env.example .env
python -m pytest -v
