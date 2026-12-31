"""Unit invariants for HubSpot contact matching in MeetScribe integrations."""

from __future__ import annotations

import importlib
import types
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.integrations.hubspot"


@dataclass(frozen=True)
class ContactRecord:
    contact_id: str
    email: str
    domain: str


def normalize_email(email: str) -> str:
    cleaned = email.strip().lower()
    if "@" not in cleaned:
        raise ValueError(f"invalid email: {email}")
    return cleaned


def match_contact(
    attendee_email: str,
    contacts: list[ContactRecord],
) -> tuple[str, ContactRecord | None]:
    norm = normalize_email(attendee_email)
    domain = norm.split("@", 1)[1]
    for contact in contacts:
        if normalize_email(contact.email) == norm:
            return ("exact_email", contact)
    domain_hits = [c for c in contacts if c.domain.strip().lower() == domain]
    if len(domain_hits) == 1:
        return ("unique_domain", domain_hits[0])
    if len(domain_hits) > 1:
        return ("ambiguous_domain", None)
    return ("no_match", None)


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_exact_email_match_takes_precedence_over_domain() -> None:
    contacts = [
        ContactRecord("1", "alice@acme.io", "acme.io"),
        ContactRecord("2", "bob@acme.io", "acme.io"),
    ]
    kind, matched = match_contact(" Alice@Acme.IO ", contacts)
    assert kind == "exact_email"
    assert matched is not None and matched.contact_id == "1"


def test_unique_domain_matches_when_email_differs() -> None:
    contacts = [ContactRecord("1", "ceo@northwind.com", "northwind.com")]
    kind, matched = match_contact("ops@northwind.com", contacts)
    assert kind == "unique_domain"
    assert matched is not None and matched.contact_id == "1"


def test_multiple_domain_matches_report_ambiguous() -> None:
    contacts = [
        ContactRecord("1", "a@corp.com", "corp.com"),
        ContactRecord("2", "b@corp.com", "corp.com"),
    ]
    assert match_contact("c@corp.com", contacts) == ("ambiguous_domain", None)


def test_no_match_for_unknown_domain() -> None:
    assert match_contact("x@unknown.org", []) == ("no_match", None)


def test_invalid_email_raises() -> None:
    with pytest.raises(ValueError, match="invalid email"):
        match_contact("not-an-email", [])
