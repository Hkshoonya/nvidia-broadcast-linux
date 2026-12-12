#!/usr/bin/env python3
"""Install one source runtime variant, then validate its ownership."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
from importlib import metadata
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


CUDNN_DISTRIBUTION = "nvidia-cudnn-cu12"


def recorded_cudnn_libraries(distribution: metadata.Distribution) -> dict[Path, tuple[str, str]]:
    """Read major-version libraries even when an installed file is missing."""
    major = distribution.version.partition(".")[0]
    files = {}
    for row in csv.reader((distribution.read_text("RECORD") or "").splitlines()):
        if not row:
            continue
        path = Path(row[0])
        if (path.parent.as_posix() != "nvidia/cudnn/lib" or not path.name.startswith("libcudnn")
                or not path.name.endswith(f".so.{major}")):
            continue
        if len(row) != 3 or path in files:
            raise RuntimeError(f"Invalid wheel RECORD for cuDNN library {path.name}.")
        files[path] = (row[1], row[2])
    return files


def require_exclusive_cudnn_files(libraries: set[Path], sites: set[Path]) -> None:
    """Reject cuDNN wheels that record the same files in the private runtime."""
    for other in metadata.distributions(path=[str(site) for site in sorted(sites)]):
        name = other.metadata.get("Name", "").lower().replace("_", "-")
        if name == CUDNN_DISTRIBUTION or not name.startswith("nvidia-cudnn-cu"):
            continue
        if libraries.intersection(recorded_cudnn_libraries(other)):
            raise RuntimeError(
                f"{CUDNN_DISTRIBUTION} and {name} record the same cuDNN libraries "
                "in the virtual environment. Recreate the environment and use "
                "--meeting-backends faster with CUDA, or use the CPU runtime "
                "with both meeting backends."
            )


def verify_cudnn_library_files(site: Path, libraries: Mapping[Path, tuple[str, str]]) -> None:
    """Check that the aliases will point to the installed wheel's own bytes."""
    if not libraries:
        raise RuntimeError("The selected cuDNN wheel has no recorded libraries.")
    for path, (recorded_hash, recorded_size) in libraries.items():
        library = site / path
        error = f"The cuDNN library {path.name} does not match its wheel RECORD. Recreate the CUDA environment."
        algorithm, _, expected = recorded_hash.partition("=")
        if algorithm not in {"sha256", "sha384", "sha512"} or not expected:
            raise RuntimeError(error)
        try:
            if (library.is_symlink() or not library.is_file()
                    or not library.resolve().is_relative_to(site)
                    or str(library.stat().st_size) != recorded_size):
                raise RuntimeError(error)
            with library.open("rb") as stream:
                digest = hashlib.file_digest(stream, algorithm).digest()
        except OSError as exc:
            raise RuntimeError(error) from exc
        actual = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
        if actual != expected:
            raise RuntimeError(error)


def prepare_cudnn_wheel() -> None:
    """Make the wheel chosen by the resolver private to this virtualenv."""
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("The CUDA runtime requires a virtual environment.")
    prefix = Path(sys.prefix).resolve()
    sites = {Path(sysconfig.get_path(key)).resolve() for key in ("purelib", "platlib")}
    if any(not site.is_relative_to(prefix) for site in sites):
        raise RuntimeError("Cannot prepare cuDNN outside the virtual environment.")

    try:
        distribution = metadata.distribution(CUDNN_DISTRIBUTION)
    except metadata.PackageNotFoundError as error:
        raise RuntimeError("The CUDA runtime is missing its selected cuDNN wheel.") from error
    if Path(distribution.locate_file("")).resolve() not in sites:
        require_exclusive_cudnn_files(set(recorded_cudnn_libraries(distribution)), sites)
        # A normal pip install may reuse a wheel inherited from system site-packages.
        # Reinstall only that exact version, leaving the inherited installation alone.
        run_pip(
            "install", "--force-reinstall", "--no-deps", "--only-binary=:all:",
            f"{CUDNN_DISTRIBUTION}=={distribution.version}",
        )
        distribution = metadata.distribution(CUDNN_DISTRIBUTION)

    site = Path(distribution.locate_file("")).resolve()
    if site not in sites:
        raise RuntimeError("The selected cuDNN wheel was not installed privately.")
    libraries = recorded_cudnn_libraries(distribution)
    require_exclusive_cudnn_files(set(libraries), {site})
    verify_cudnn_library_files(site, libraries)
    link_cudnn_versioned_sonames(distribution, site)


def link_cudnn_versioned_sonames(
    distribution: metadata.Distribution, site: Path
) -> list[Path]:
    """Keep cuDNN's full-version dlopen() calls inside the selected wheel."""
    release = distribution.version.split(".")[:3]
    if len(release) != 3 or not all(part.isascii() and part.isdecimal() for part in release):
        raise RuntimeError(f"Unexpected cuDNN wheel version: {distribution.version}")
    major = release[0]
    full_version = ".".join(release)
    files = distribution.files or ()
    records = [file for file in files
               if file.name == "RECORD" and file.parent.name.endswith(".dist-info")]
    if len(records) != 1:
        raise RuntimeError("The selected cuDNN wheel must have one installed RECORD.")
    record = Path(distribution.locate_file(records[0]))
    if record.is_symlink() or not record.resolve().is_relative_to(site):
        raise RuntimeError("The cuDNN wheel RECORD is outside the private runtime.")

    lib_dir = site / "nvidia" / "cudnn" / "lib"
    if not lib_dir.resolve().is_relative_to(site):
        raise RuntimeError("The cuDNN wheel library directory is outside the private runtime.")
    aliases = []
    for file in files:
        if file.parent.as_posix() != "nvidia/cudnn/lib":
            continue
        if not file.name.startswith("libcudnn") or not file.name.endswith(f".so.{major}"):
            continue
        library = lib_dir / file.name
        if library.is_symlink() or not library.is_file():
            continue
        alias = library.with_name(f"{library.name[: -len(major)]}{full_version}")
        if alias == library or alias.exists() or alias.is_symlink():
            continue
        aliases.append((alias, library.name))

    if not aliases:
        return []

    # Record new links before creating them so pip removes them during upgrade.
    # This never claims ownership of a file already supplied by the wheel or user.
    with record.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    recorded = {row[0] for row in rows if row}
    rows.extend((alias.relative_to(site).as_posix(), "", "") for alias, _ in aliases
                if alias.relative_to(site).as_posix() not in recorded)
    descriptor, name = tempfile.mkstemp(dir=record.parent, prefix=".nvbroadcast-record-")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as stream:
            os.fchmod(stream.fileno(), record.stat().st_mode & 0o777)
            csv.writer(stream).writerows(rows)
        os.replace(temporary, record)
    finally:
        temporary.unlink(missing_ok=True)

    for alias, library_name in aliases:
        alias.symlink_to(library_name)
    return [alias for alias, _ in aliases]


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
        prepare_cudnn_wheel()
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
