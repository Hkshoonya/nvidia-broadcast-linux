#!/usr/bin/env python3
"""Tightly scoped, expiring dependency advisory exceptions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import re


@dataclass(frozen=True)
class AdvisoryException:
    package: str
    version: str
    identifiers: frozenset[str]
    pip_audit_id: str
    expires_at: datetime
    reason: str
    upstream_url: str
    tracking_url: str

    def applies_to(self, package: str, version: str, now: datetime) -> bool:
        return (
            canonicalize_name(package) == canonicalize_name(self.package)
            and version == self.version
            and normalize_time(now) < self.expires_at
        )

    def evidence(self) -> dict:
        return {
            "package": self.package,
            "version": self.version,
            "identifiers": sorted(self.identifiers),
            "expires_at": self.expires_at.isoformat(),
            "reason": self.reason,
            "upstream_url": self.upstream_url,
            "tracking_url": self.tracking_url,
        }


ADVISORY_EXCEPTIONS = (
    AdvisoryException(
        package="pillow",
        version="13.0.0",
        identifiers=frozenset({"GHSA-rr9w-vmjp-9cg9", "CVE-2026-137940"}),
        pip_audit_id="CVE-2026-137940",
        expires_at=datetime(2027, 1, 9, tzinfo=timezone.utc),
        reason=(
            "No patched Pillow release exists before the scheduled 13.1.0 "
            "release; NV Broadcast does not call the affected PIL.ImageMath API"
        ),
        upstream_url=(
            "https://github.com/python-pillow/Pillow/security/advisories/"
            "GHSA-rr9w-vmjp-9cg9"
        ),
        tracking_url=(
            "https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/266"
        ),
    ),
)


def canonicalize_name(name: str) -> str:
    if not isinstance(name, str) or not name:
        raise ValueError("Advisory package name must be a non-empty string")
    return re.sub(r"[-_.]+", "-", name).lower()


def normalize_time(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError("Advisory policy time must include a timezone")
    return value.astimezone(timezone.utc)


def matching_exception(
    package: str,
    version: str,
    identifiers: set[str],
    now: datetime,
) -> AdvisoryException | None:
    for exception in ADVISORY_EXCEPTIONS:
        if (
            exception.applies_to(package, version, now)
            and exception.identifiers.issubset(identifiers)
        ):
            return exception
    return None
