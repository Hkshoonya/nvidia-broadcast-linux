#!/usr/bin/env python3
"""Run pip-audit with only active, exact-version advisory exceptions."""

from __future__ import annotations

from datetime import datetime, timezone
from importlib import metadata
import subprocess
import sys

try:
    from scripts.advisory_exceptions import ADVISORY_EXCEPTIONS
except ModuleNotFoundError:
    from advisory_exceptions import ADVISORY_EXCEPTIONS


def build_command(arguments, *, now=None, version_lookup=metadata.version):
    checked_at = now or datetime.now(timezone.utc)
    command = [sys.executable, "-m", "pip_audit"]
    accepted = []
    for exception in ADVISORY_EXCEPTIONS:
        try:
            installed = version_lookup(exception.package)
        except metadata.PackageNotFoundError:
            continue
        if exception.applies_to(exception.package, installed, checked_at):
            command.extend(("--ignore-vuln", exception.pip_audit_id))
            accepted.append(exception)
    command.extend(arguments)
    return command, accepted


def main(arguments=None) -> int:
    command, accepted = build_command(
        list(sys.argv[1:] if arguments is None else arguments)
    )
    for exception in accepted:
        print(
            "Temporary dependency advisory exception: "
            f"{exception.package} {exception.version} "
            f"{exception.pip_audit_id} until {exception.expires_at.isoformat()} "
            f"({exception.tracking_url})",
            file=sys.stderr,
        )
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
