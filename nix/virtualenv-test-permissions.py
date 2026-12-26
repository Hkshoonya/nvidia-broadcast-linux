"""Split only upstream virtualenv cases requiring syscalls Nix blocks."""

import errno
import os
from pathlib import Path
import stat
import sys
import tempfile

import pytest


UTIL_TESTS = "tests/unit/test_util.py::"
SETGID_CASES = {UTIL_TESTS + name for name in (
    "test_app_data_default_existing_parent_keeps_mode[shared-setgid]",
    "test_app_data_default_reset_group_restore_failure_keeps_private_root",
    "test_app_data_default_reset_preserves_setgid_group",
    "test_app_data_setgid_keeps_group_write[group-read]",
    "test_app_data_setgid_keeps_group_write[group-write]",
    "test_app_data_setgid_keeps_group_write[other-write]",
    "test_cache_migration_shared_parent_preserves_group[0]",
    "test_cache_migration_shared_parent_preserves_group[2]",
    "test_cache_nested_migration_missing_parent_permissions[shared-setgid]",
    "test_config_migration_closes_cache_before_move[1533-1528]",
    "test_cross_device_shared_cache_keeps_group_during_copy",
    "test_legacy_cache_migration_moves_link_and_closes_target",
    "test_legacy_cache_migration_preserves_setgid_group",
    "test_linked_cache_migration_keeps_safe_shared_target",
    "test_linked_config_retry_closes_cache_before_copy[1533-1528]",
    "test_linked_migration_closes_target_before_move[False-1533-1528]",
    "test_linked_migration_closes_target_before_move[True-1533-1528]",
    "test_nested_migration_retry_closes_cache_before_move[False-1533-1528]",
    "test_nested_migration_retry_closes_cache_before_move[True-1533-1528]",
    "test_shared_migration_keeps_concurrently_created_parent",
    "test_sibling_cache_migration_preserves_shared_group",
)}
ACL_CASES = {UTIL_TESTS + "test_owner_executable_mode_reports_acl_read_error"}


def blocked_cases():
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        blocked = set()
        try:
            directory.chmod(0o2700)
        except OSError as error:
            if error.errno != errno.EPERM:
                raise
            blocked.update(SETGID_CASES)
        else:
            if not directory.stat().st_mode & stat.S_ISGID:
                raise RuntimeError("Test filesystem silently dropped setgid")

        try:
            os.getxattr(directory / "missing", "system.posix_acl_default")
        except FileNotFoundError:
            pass
        except OSError as error:
            if error.errno != errno.ENOTSUP:
                raise
            blocked.update(ACL_CASES)
        else:
            raise RuntimeError("ACL probe unexpectedly found a missing file")
        return blocked


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    if not os.environ.get("NIX_BUILD_TOP"):
        raise pytest.UsageError("Virtualenv's permission-case plugin is for the Nix build check")
    missing = (SETGID_CASES | ACL_CASES) - {item.nodeid for item in items}
    if missing:
        raise pytest.UsageError(f"Pinned upstream virtualenv cases changed: {sorted(missing)}")

    blocked = blocked_cases()
    if blocked:
        deselected = [item for item in items if item.nodeid in blocked]
        items[:] = [item for item in items if item.nodeid not in blocked]
        config.hook.pytest_deselected(items=deselected)


def verify_companion(installed_wheel):
    import virtualenv

    if not Path(virtualenv.__file__).resolve().is_relative_to(Path(installed_wheel)):
        raise RuntimeError("The upstream tests must import the exact installed Nix wheel")
    if os.getuid() == 0 or not (set(os.getgroups()) - {os.getgid()}) or blocked_cases():
        raise RuntimeError("Companion needs an unprivileged user, a second group, setgid and ACL lookups")

    expected = SETGID_CASES | ACL_CASES
    passed = set()
    incomplete = set()

    class Results:
        def pytest_runtest_logreport(self, report):
            if not report.passed or hasattr(report, "wasxfail"):
                incomplete.add(report.nodeid)
            elif report.when == "call":
                passed.add(report.nodeid)

    status = pytest.main(["-q", "-o", "addopts=", *sorted(expected)], plugins=[Results()])
    if status or incomplete or passed != expected:
        failures = sorted(incomplete | (expected - passed))
        raise RuntimeError(f"Virtualenv permission-case coverage changed. Incomplete passes: {failures}")
    print(f"Verified all {len(passed)} pinned upstream virtualenv permission cases")


if __name__ == "__main__":
    verify_companion(sys.argv[1])
