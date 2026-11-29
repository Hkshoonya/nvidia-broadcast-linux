#!/usr/bin/env python3
"""Install one source runtime variant, then validate its ownership."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile
from typing import Mapping


def prepare_virtualenv_namespaces() -> None:
    """Keep wheel namespaces visible before legacy distro .pth files run.

    Fedora's protobuf 3.x namespace hook initializes ``google`` using only
    its system directory, hiding a newer protobuf wheel in the virtualenv.
    Importing the namespace while the virtualenv sites are first preserves
    Python's normal namespace lookup, including other system google modules.
    Do not change the system Python or remove its GTK/GStreamer packages.
    """
    if sys.prefix == sys.base_prefix:
        return
    site = Path(sysconfig.get_path("purelib"))
    site.resolve().relative_to(Path(sys.prefix).resolve())
    content = (
        "# Keep virtualenv google modules visible with legacy distro namespace hooks.\n"
        'import importlib.util; importlib.util.find_spec("google") is not None '
        'and __import__("google")\n'
    )
    descriptor, name = tempfile.mkstemp(
        dir=site, prefix=".nvbroadcast-google-namespace-", suffix=".tmp"
    )
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            os.fchmod(stream.fileno(), 0o644)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, site / "00-nvbroadcast-google-namespace.pth")
    finally:
        temporary.unlink(missing_ok=True)


CUDNN_DISTRIBUTIONS = ("nvidia-cudnn-cu12", "nvidia-cudnn-cu13")


def link_cudnn_versioned_sonames(site: Path | None = None) -> list[Path]:
    """Keep cuDNN's sub-library dlopen() calls inside the runtime's wheel.

    cuDNN 9 loads its engines by full version (``libcudnn_ops.so.9.28.1``),
    but the wheels only ship ``.so.9`` files. The lookup then falls through
    to the dynamic linker cache, so a distro cuDNN (e.g. Arch ``cudnn`` built
    for another CUDA major) is mixed into the process and the CUDA provider
    fails with CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED. Relative symlinks next
    to the wheel files resolve those names to the already-loaded libraries.
    """
    from importlib import metadata

    site = site or Path(sysconfig.get_path("purelib"))
    created: list[Path] = []
    for distribution in CUDNN_DISTRIBUTIONS:
        try:
            version = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            continue
        release = ".".join(version.split(".")[:3])
        lib_dir = site / "nvidia" / "cudnn" / "lib"
        if not lib_dir.is_dir():
            continue
        major = release.split(".")[0]
        for library in sorted(lib_dir.glob(f"libcudnn*.so.{major}")):
            if library.is_symlink() or not library.is_file():
                continue
            versioned = library.with_name(
                library.name[: -len(major)] + release
            )
            if versioned.exists() or versioned.is_symlink():
                continue
            versioned.symlink_to(library.name)
            created.append(versioned)
    return created


def run_pip(*arguments: str) -> None:
    subprocess.run(
        [sys.executable, "-m", "pip", *arguments],
        check=True,
    )


def runtime_owner_inventory(project: Path) -> dict[str, tuple[str, ...]]:
    source_root = str(project / "src")
    added_source_root = source_root not in sys.path
    if added_source_root:
        sys.path.insert(0, source_root)

    try:
        from nvbroadcast.runtime.variants import current_distribution_inventory
    finally:
        if added_source_root:
            sys.path.remove(source_root)

    return current_distribution_inventory()


def selected_runtime_owner(project: Path, variant: str) -> str:
    source_root = str(project / "src")
    added_source_root = source_root not in sys.path
    if added_source_root:
        sys.path.insert(0, source_root)

    try:
        from nvbroadcast.runtime.variants import RUNTIME_CONTRACTS, RuntimeVariant
    finally:
        if added_source_root:
            sys.path.remove(source_root)

    return RUNTIME_CONTRACTS[RuntimeVariant(variant)].distribution


def transition_problem(
    inventory: Mapping[str, tuple[str, ...]], selected_owner: str
) -> str | None:
    if not inventory:
        return None
    if set(inventory) == {selected_owner} and len(inventory[selected_owner]) == 1:
        return None

    found = ", ".join(
        f"{name} ({', '.join(versions)})"
        for name, versions in sorted(inventory.items())
    )
    return (
        f"selected owner is {selected_owner}, but environment contains {found}"
    )


def recovery_guidance(source_venv: Path | None) -> str:
    if source_venv is not None:
        return (
            "Stop NVBroadcast and any audio or virtual-camera service, remove "
            f"{source_venv}, then recreate it with the requested setup target."
        )
    return (
        "Stop NVBroadcast and any audio or virtual-camera service, recreate the target "
        "virtual environment, then rerun the installer."
    )


def preflight_runtime_owner(
    project: Path, variant: str, source_venv: Path | None
) -> None:
    selected_owner = selected_runtime_owner(project, variant)
    problem = transition_problem(runtime_owner_inventory(project), selected_owner)
    if problem is not None:
        raise RuntimeError(
            "Refusing runtime-owner transition before modifying the environment: "
            f"{problem}. {recovery_guidance(source_venv)}"
        )


def guard_source_environment(project: Path, source_venv: Path) -> None:
    guard = project / "scripts" / "check_source_venv_processes.py"
    if not guard.is_file():
        raise RuntimeError(
            f"Cannot guard source environment: missing process guard {guard}."
        )

    result = subprocess.run(
        [sys.executable, str(guard), "--venv", str(source_venv)],
        check=False,
    )
    if result.returncode == 1:
        raise RuntimeError(
            "Source environment is in use. Stop NVBroadcast and any audio or "
            "virtual-camera service, then rerun the setup target."
        )
    if result.returncode != 0:
        raise RuntimeError(
            "Cannot verify that the source environment is idle. Resolve the "
            "process-inspection error above, then rerun the setup target."
        )


def preflight_runtime_install(
    project: Path, variant: str, source_venv: Path | None
) -> None:
    preflight_runtime_owner(project, variant, source_venv)
    if source_venv is not None:
        guard_source_environment(project, source_venv)


def validate_selected_owner(project: Path, variant: str) -> None:
    selected_owner = selected_runtime_owner(project, variant)
    inventory = runtime_owner_inventory(project)
    if set(inventory) != {selected_owner} or len(inventory[selected_owner]) != 1:
        found = ", ".join(
            f"{name} ({', '.join(versions)})"
            for name, versions in sorted(inventory.items())
        ) or "none"
        raise RuntimeError(
            "Runtime ownership validation failed after installation: expected "
            f"exactly one {selected_owner} distribution, found {found}. "
            f"{recovery_guidance(None)}"
        )


def validate_meeting_dependencies(
    variant: str, meeting_backends: str, *, development: bool = False
) -> None:
    """Validate the selected project extras and optional meeting backends."""
    from nvbroadcast.runtime.artifact import ArtifactEnvironment
    from nvbroadcast.runtime.variants import FASTER_WHISPER_VERSION

    environment = ArtifactEnvironment.current()
    roots = {"nvbroadcast"}
    extras = {variant}
    if development:
        extras.add("dev")
    if meeting_backends != "none":
        roots.add("faster-whisper")
        extras.add("meeting-support")
    if meeting_backends == "all":
        extras.add("meeting")
    if meeting_backends == "all" and sys.version_info < (3, 14):
        roots.add("openai-whisper")
    problems = environment.dependency_closure_problems(
        {"onnxruntime": "onnxruntime-gpu"} if variant == "cuda" else None,
        roots=roots,
        root_extras={"nvbroadcast": extras},
    )
    backend_versions = environment.installed.get("faster-whisper", ())
    if meeting_backends != "none" and backend_versions != (FASTER_WHISPER_VERSION,):
        found = ", ".join(backend_versions) if backend_versions else "none"
        problems.append(
            f"faster-whisper must be {FASTER_WHISPER_VERSION}, found {found}"
        )
    if problems:
        details = "\n".join(f"- {problem}" for problem in sorted(set(problems)))
        raise RuntimeError(f"Runtime dependency check failed:\n{details}")


def install(
    project: Path,
    variant: str,
    meeting_backends: str,
    *,
    development: bool = False,
    editable: bool = False,
    source_venv: Path | None = None,
    python315_wheelhouse: Path | None = None,
) -> None:
    runtime_wheels: list[Path] = []
    if sys.version_info[:2] == (3, 15):
        if __package__:
            from .python315_runtime import (
                check_wheelhouse, clean_native_environment, require_python315,
                verify_native_runtime,
            )
        else:
            from python315_runtime import (
                check_wheelhouse, clean_native_environment, require_python315,
                verify_native_runtime,
            )

        require_python315()
        if variant != "cpu" or python315_wheelhouse is None:
            raise RuntimeError("Python 3.15 requires the experimental CPU wheelhouse; see docs/PYTHON315.md.")
        runtime_wheels = check_wheelhouse(python315_wheelhouse)
    elif python315_wheelhouse is not None:
        raise RuntimeError("--python315-wheelhouse requires CPython 3.15.")
    preflight_runtime_install(project, variant, source_venv)
    prepare_virtualenv_namespaces()

    extras = ["dev"] if development else []
    extras.append(variant)
    if meeting_backends != "none":
        extras.append("meeting-support")
    if meeting_backends == "all":
        extras.append("meeting")

    selected_extras = ",".join(extras)
    install_arguments = ["install", "--upgrade"]
    if runtime_wheels:
        install_arguments.extend(["--only-binary=av,onnxruntime", *(str(path) for path in runtime_wheels)])
    if editable:
        install_arguments.append("--editable")
    install_arguments.append(f"{project}[{selected_extras}]")
    run_pip(*install_arguments)
    if meeting_backends != "none":
        from nvbroadcast.runtime.variants import FASTER_WHISPER_REQUIREMENT

        # Keep backend installation outside dependency resolution so its
        # onnxruntime requirement cannot replace the selected runtime owner.
        run_pip("install", "--no-deps", FASTER_WHISPER_REQUIREMENT)
    validate_selected_owner(project, variant)
    if variant == "cuda":
        link_cudnn_versioned_sonames()
    validate_meeting_dependencies(variant, meeting_backends, development=development)
    probe_options = {}
    if runtime_wheels:
        verify_native_runtime(sys.executable, meeting_backends)
        probe_options["env"] = clean_native_environment()
    subprocess.run(
        [sys.executable, "-m", "nvbroadcast.runtime", "--variant", variant],
        check=True,
        **probe_options,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--variant", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--editable", action="store_true")
    parser.add_argument("--source-venv", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--python315-wheelhouse", type=Path)
    parser.add_argument(
        "--meeting-backends",
        choices=("none", "faster", "all"),
        default="none",
        help="install no backend, faster-whisper only, or both supported backends",
    )
    arguments = parser.parse_args()
    project = arguments.project.resolve()
    source_venv = (
        arguments.source_venv.resolve() if arguments.source_venv else None
    )
    try:
        if arguments.preflight_only:
            preflight_runtime_install(project, arguments.variant, source_venv)
        else:
            install(
                project,
                arguments.variant,
                arguments.meeting_backends,
                development=arguments.development,
                editable=arguments.editable,
                source_venv=source_venv,
                python315_wheelhouse=arguments.python315_wheelhouse,
            )
    except RuntimeError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
