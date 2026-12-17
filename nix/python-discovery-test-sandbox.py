# NVIDIA Broadcast for Linux
# Copyright (c) 2026 doczeus (https://github.com/Hkshoonya)
# Licensed under GPL-3.0-or-later - see LICENSE file
# Original author: doczeus | AI Powered
#
"""Test fixture appended to python-discovery's unpacked pytest conftest."""

import os
from pathlib import Path
import stat

import pytest
from python_discovery import _cache


@pytest.fixture(scope="session", autouse=True)
def _nix_cache_test_root():
    if "NIX_BUILD_TOP" not in os.environ:
        yield
        return

    root = os.lstat("/")
    if root.st_uid in {0, os.geteuid()}:
        yield
        return

    mappings = Path("/proc/self/uid_map").read_text().splitlines()
    overflow_uid = int(Path("/proc/sys/kernel/overflowuid").read_text())
    if (
        len(mappings) != 1
        or root.st_uid != overflow_uid
        or root.st_mode & 0o022
    ):
        yield
        return
    inside, outside, count = map(int, mappings[0].split())
    if (inside, count) != (os.geteuid(), 1) or outside == 0:
        yield
        return

    # The ordinary Nix sandbox's root is owned by host root, which is absent
    # from its single-UID namespace. Only treat that inode as root-owned while
    # the upstream cache tests run. All nested-directory checks remain real.
    original_check = _cache._trusted_directory
    root_identity = (root.st_dev, root.st_ino, root.st_uid)

    def check_directory(status, *, writable_ok):
        if (status.st_dev, status.st_ino, status.st_uid) == root_identity:
            fields = list(status)
            fields[stat.ST_UID] = 0
            status = os.stat_result(fields)
        return original_check(status, writable_ok=writable_ok)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_cache, "_trusted_directory", check_directory)
        yield
