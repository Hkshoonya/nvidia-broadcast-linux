"""Tests for narrow, expiring pip-audit advisory exceptions."""

from datetime import datetime, timezone
from importlib import metadata
import subprocess
import unittest
from unittest import mock

from scripts import run_pip_audit


BEFORE_EXPIRY = datetime(2026, 12, 26, tzinfo=timezone.utc)
AFTER_EXPIRY = datetime(2027, 1, 9, tzinfo=timezone.utc)


class PipAuditWrapperTests(unittest.TestCase):
    def test_exact_vulnerable_version_receives_the_active_exception(self):
        command, accepted = run_pip_audit.build_command(
            [".", "--skip-editable"],
            now=BEFORE_EXPIRY,
            version_lookup=lambda name: "13.0.0",
        )
        self.assertEqual(
            command[3:5], ["--ignore-vuln", "CVE-2026-137940"]
        )
        self.assertEqual(command[-2:], [".", "--skip-editable"])
        self.assertEqual(len(accepted), 1)

    def test_fixed_or_missing_package_does_not_receive_the_exception(self):
        for lookup in (
            lambda name: "13.1.0",
            mock.Mock(side_effect=metadata.PackageNotFoundError("pillow")),
        ):
            with self.subTest(lookup=lookup):
                command, accepted = run_pip_audit.build_command(
                    ["--skip-editable"],
                    now=BEFORE_EXPIRY,
                    version_lookup=lookup,
                )
                self.assertNotIn("--ignore-vuln", command)
                self.assertEqual(accepted, [])

    def test_exception_stops_applying_at_its_expiry(self):
        command, accepted = run_pip_audit.build_command(
            [], now=AFTER_EXPIRY, version_lookup=lambda name: "13.0.0"
        )
        self.assertNotIn("--ignore-vuln", command)
        self.assertEqual(accepted, [])

    def test_main_returns_the_underlying_audit_status(self):
        completed = subprocess.CompletedProcess([], 7)
        with mock.patch.object(
            run_pip_audit, "build_command", return_value=(["audit"], [])
        ), mock.patch.object(
            run_pip_audit.subprocess, "run", return_value=completed
        ) as run:
            self.assertEqual(run_pip_audit.main([]), 7)
        run.assert_called_once_with(["audit"], check=False)


if __name__ == "__main__":
    unittest.main()
