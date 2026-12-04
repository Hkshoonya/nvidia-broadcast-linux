#!/usr/bin/env python3
# NVIDIA Broadcast for Linux
# Copyright (c) 2026 doczeus (https://github.com/Hkshoonya)
# Licensed under GPL-3.0 - see LICENSE file
# Original author: doczeus | AI Powered
#
"""Provision or restore the stock DEB/RPM runtime at its canonical venv path."""

import argparse
import errno
import fcntl
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys


_BOOTSTRAP_PIP = (
    "pip @ https://files.pythonhosted.org/packages/3f/06/"
    "3e4420302363fbb71be3c7f35ce042f54bfca330e3e66b3a2e3c4cca579f/"
    "pip-26.2.2-py3-none-any.whl#sha256=fd7f4dfa8190e014013b9f08f3e973f4e4c26ffd179a204895533a7254813a70"
)


def is_directory(path):
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(mode):
        raise RuntimeError(f"Expected a directory at {path}")
    return True


def remove_directory(path):
    if is_directory(path):
        shutil.rmtree(path)


def restore_runtime(runtime, pending):
    if not is_directory(pending):
        return
    previous = pending / "previous"
    building = pending / "building"
    if is_directory(previous):
        remove_directory(runtime)
        # Once the old path is restored, another retry must keep it even if
        # the process stopped before removing the empty transaction directory.
        building.unlink(missing_ok=True)
        previous.rename(runtime)
        print("NV Broadcast: Restored the previous Python runtime.", flush=True)
    elif building.exists():
        remove_directory(runtime)
        building.unlink()
    remove_directory(pending / "copying")
    pending.rmdir()


def preserve_runtime(runtime, pending):
    previous = pending / "previous"
    try:
        runtime.rename(previous)
    except OSError as error:
        if error.errno != errno.EXDEV or runtime.stat().st_dev != pending.stat().st_dev:
            raise
        # OverlayFS can refuse to rename a lower-layer directory on the same
        # mount. Keep the original in place until a complete copy is ready.
        copying = pending / "copying"
        shutil.copytree(runtime, copying, symlinks=True)
        copying.rename(previous)


def install_runtime(project, runtime, variant, lock_fd):
    remove_directory(runtime)
    # If an installer invocation dies, its active child must finish writing
    # before a retry can enter the transaction and restore the old files.
    options = {"check": True, "pass_fds": (lock_fd,)}
    subprocess.run(["python3", "-m", "venv", runtime, "--system-site-packages"], **options)
    pip = runtime / "bin" / "pip"
    # Install the pinned trust-store fix before resolving application packages.
    subprocess.run([pip, "install", "--upgrade", "--no-deps", _BOOTSTRAP_PIP, "-q"], **options)
    subprocess.run(
        [pip, "install", "--upgrade", "pip>=26.2.2", "setuptools>=84.1.0", "certifi>=2026.10.19", "wheel", "-q"],
        **options,
    )
    subprocess.run(
        [runtime / "bin" / "python", project / "scripts" / "install_runtime_variant.py",
         "--project", project, "--variant", variant, "--meeting-backends", "faster"],
        **options,
    )


def setup(project):
    project = project.absolute()
    if project != project.resolve(strict=True) or not is_directory(project):
        raise RuntimeError(f"Invalid native package directory: {project}")
    runtime = project / ".venv"
    pending = project / ".native-runtime-pending"
    discarded = project / ".native-runtime-discarded"
    descriptor = os.open(project / ".native-runtime-lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "rb") as lock:
        if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode):
            raise RuntimeError("The native runtime lock must be a regular file.")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        restore_runtime(runtime, pending)
        remove_directory(discarded)

        arch = subprocess.check_output(["uname", "-m"], text=True).strip()
        variant = "cuda" if arch in {"x86_64", "amd64"} and shutil.which("nvidia-smi") else "cpu"
        pending.mkdir(mode=0o700)
        try:
            if is_directory(runtime):
                preserve_runtime(runtime, pending)
            (pending / "building").touch(exist_ok=False)
            print(f"NV Broadcast: Installing {variant} runtime variant...", flush=True)
            try:
                install_runtime(project, runtime, variant, lock.fileno())
            except subprocess.CalledProcessError:
                if variant == "cpu":
                    raise
                print("NV Broadcast: CUDA runtime failed; recreating clean CPU environment.", flush=True)
                variant = "cpu"
                install_runtime(project, runtime, variant, lock.fileno())
            # Renaming the transaction marks the point after which a retry
            # must keep the new runtime, even if old-runtime cleanup stops.
            pending.rename(discarded)
        except BaseException:
            restore_runtime(runtime, pending)
            raise
        remove_directory(discarded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    os.environ["PYTHONNOUSERSITE"] = "1"
    try:
        setup(args.project)
    except subprocess.CalledProcessError as error:
        print(f"NV Broadcast: CPU runtime setup failed; installation cannot complete (exit {error.returncode}).",
              file=sys.stderr)
        return 1
    except (OSError, RuntimeError) as error:
        print(f"NV Broadcast: Native runtime setup failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
