# NVIDIA Broadcast for Linux
# Copyright (c) 2026 doczeus (https://github.com/Hkshoonya)
# Licensed under GPL-3.0-or-later - see LICENSE file
# Original author: doczeus | AI Powered
#
"""Platform detection — abstracts OS differences for cross-platform support."""

import os
import platform
import shutil
import stat
import sys
import ctypes
import hashlib
import importlib.metadata
import tempfile
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote, unquote

IS_LINUX = platform.system() == "Linux"
IS_MACOS = platform.system() == "Darwin"
MACHINE = platform.machine().lower()
IS_ARM64 = MACHINE in ("arm64", "aarch64")
IS_X86_64 = MACHINE in ("x86_64", "amd64")
TENSORRT_LIB_MODULES = (
    "tensorrt_libs",
    "tensorrt_cu12_libs",
    "tensorrt_cu13_libs",
)
_MACOS_AVF_DEVICE_PREFIX = "avf:"
# NOTE: nvidia.cuda_nvrtc is intentionally NOT preloaded. Loading the CUDA 12
# nvrtc wheel RTLD_GLOBAL poisons CuPy's kernel compiler when a CUDA 13 stack
# (e.g. torch cu13 wheels) coexists in the same environment: CuPy resolves
# nvrtc 13 + CUDA 13 headers but compiles through the preloaded 12.9 library,
# and every jitify/CUB kernel build fails. ORT's CUDA EP and cuDNN do not
# require this preload (cuDNN falls back to precompiled engines).
NVIDIA_RUNTIME_LIB_MODULES = (
    "nvidia.cuda_runtime",
    "nvidia.cublas",
    "nvidia.cudnn",
    "nvidia.curand",
    "nvidia.cufft",
    "nvidia.nvjitlink",
)


def running_in_flatpak() -> bool:
    """Return whether the current process is running inside Flatpak."""
    return bool(os.environ.get("FLATPAK_ID")) or Path("/.flatpak-info").is_file()


def _coerce_version_info(
    version_info: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Normalize version_info-like values to a major/minor tuple."""
    if version_info is None:
        current = sys.version_info
        if hasattr(current, "major") and hasattr(current, "minor"):
            return (current.major, current.minor)
        return tuple(current[:2])
    if hasattr(version_info, "major") and hasattr(version_info, "minor"):
        return (version_info.major, version_info.minor)
    return tuple(version_info[:2])


def legacy_tray_enabled() -> bool:
    """Return whether the legacy GTK3 AppIndicator tray path is allowed.

    NV Broadcast is a GTK4/libadwaita application. The current tray code still
    uses a GTK3 AppIndicator bridge, which can terminate startup without a
    Python traceback on some Linux desktops. Keep it opt-in until it is
    replaced with a native GTK4/KStatusNotifier-safe path.

    Behavior:
    - explicit env override always wins
    - KDE/Plasma sessions default to disabled for safety
    - other Linux desktops keep the previous default-enabled behavior to avoid
      silently removing tray/minimize behavior for working installs
    """
    value = os.getenv("NVBROADCAST_ENABLE_LEGACY_TRAY", "").strip().lower()
    if value:
        return value in {"1", "true", "yes", "on"}

    desktop = " ".join(
        filter(
            None,
            (
                os.getenv("XDG_CURRENT_DESKTOP", ""),
                os.getenv("DESKTOP_SESSION", ""),
                "KDE" if os.getenv("KDE_FULL_SESSION") else "",
            ),
        )
    ).lower()
    if "kde" in desktop or "plasma" in desktop:
        return False
    return True


def linux_multiarch_triplet() -> str:
    """Return the Debian-style multiarch triplet for this machine."""
    if IS_ARM64:
        return "aarch64-linux-gnu"
    return "x86_64-linux-gnu"


def supports_linux_gpu_stack() -> bool:
    """Return whether the Linux CUDA/TensorRT optional stack is supported."""
    return IS_LINUX and IS_X86_64


def supports_tensorrt_python(version_info: tuple[int, int] | None = None) -> bool:
    """Return whether the pinned TensorRT 10 libraries support this runtime."""
    major, minor = _coerce_version_info(version_info)
    return major == 3 and 11 <= minor <= 14


def tensorrt_python_unsupported_reason(version_info: tuple[int, int] | None = None) -> str:
    """Human-readable reason when this Python runtime is not validated."""
    major, minor = _coerce_version_info(version_info)
    return (
        "The TensorRT 10 library runtime is validated for Python 3.11-3.14 "
        f"on Linux x86_64. This system is running Python {major}.{minor}."
    )


def supports_openai_whisper_python(version_info: tuple[int, int] | None = None) -> bool:
    """Return whether openai-whisper is safe to auto-probe in the GUI process."""
    if _coerce_version_info(version_info) < (3, 14):
        return True

    try:
        from packaging.version import InvalidVersion, Version
    except Exception:
        return False

    try:
        numba_version = Version(importlib.metadata.version("numba"))
        llvmlite_version = Version(importlib.metadata.version("llvmlite"))
    except (importlib.metadata.PackageNotFoundError, InvalidVersion, Exception):
        return False

    # Numba announced Python 3.14 support in the 0.63 / 0.46 line. Until that
    # compatible pair is actually present, keep the GUI-startup auto-probe on
    # the safer faster-whisper path.
    return numba_version >= Version("0.63.0b1") and llvmlite_version >= Version("0.46.0b1")


def python_runtime_advisory(
    version_info: tuple[int, int] | None = None,
    has_trt_runtime: bool | None = None,
) -> tuple[str, str, str] | None:
    """Return a one-time advisory for Python runtimes with reduced feature paths.

    The goal is not to say the interpreter is unsupported. The goal is to tell
    users which optional premium paths are reduced today and what the app will
    do instead.
    """
    major, minor = _coerce_version_info(version_info)
    if (major, minor) < (3, 14):
        return None

    if has_trt_runtime is None:
        try:
            has_trt_runtime = has_tensorrt_runtime()
        except Exception:
            has_trt_runtime = False

    title = (
        f"Python {major}.{minor} detected: some optional runtimes use safer defaults"
    )
    lines = []
    if has_trt_runtime:
        lines.append(
            "TensorRT runtime is already installed, so Zeus and Killer can stay available."
        )
    else:
        lines.append(
            "Zeus and Killer need the optional TensorRT 10 libraries and a successful provider probe."
        )
    if supports_openai_whisper_python((major, minor)):
        lines.append(
            "Meeting transcription still works locally, and a compatible openai-whisper stack is allowed if installed."
        )
    else:
        lines.append(
            "Meeting transcription still works locally, but the app defaults to faster-whisper until a compatible numba/llvmlite stack is present."
        )
    lines.append(
        "DocZeus, CUDA modes, CPU modes, and local meeting transcription remain available."
    )
    lines.append(
        "Recommendation: Python 3.12 or 3.13 currently gives the broadest premium-feature compatibility."
    )
    lines.append(
        "As vendor libraries catch up, compatible installed runtimes will be picked up automatically."
    )
    return (f"python-runtime-{major}.{minor}", title, "\n".join(lines))


def has_nvidia_gpu() -> bool:
    """Check if an NVIDIA GPU is available."""
    if IS_MACOS:
        return False  # No NVIDIA on modern Macs
    if IS_LINUX and not supports_linux_gpu_stack():
        return False
    from nvbroadcast.core.gpu import detect_gpus

    return bool(detect_gpus())


def has_v4l2() -> bool:
    """Check if v4l2 tools are available (Linux only)."""
    if not IS_LINUX:
        return False
    return shutil.which("v4l2-ctl") is not None


def has_pyvirtualcam() -> bool:
    """Check if pyvirtualcam is available (cross-platform virtual camera)."""
    try:
        import pyvirtualcam  # noqa: F401
        return True
    except ImportError:
        return False


def get_tensorrt_lib_dirs() -> list:
    """Return candidate package directories that may contain TensorRT libs."""
    try:
        import importlib.util
        from pathlib import Path
    except Exception:
        return []

    dirs = []
    seen: set[str] = set()
    for module_name in TENSORRT_LIB_MODULES:
        spec = importlib.util.find_spec(module_name)
        if not spec or not spec.submodule_search_locations:
            continue
        root = Path(spec.submodule_search_locations[0])
        for candidate in (root, root / "lib"):
            if not candidate.is_dir():
                continue
            key = str(candidate)
            if key in seen:
                continue
            seen.add(key)
            dirs.append(candidate)
    return dirs


def preload_tensorrt_runtime_libs() -> list[str]:
    """Preload packaged TensorRT libraries and return any loader errors."""
    errors: list[str] = []
    seen: set[str] = set()
    for lib_dir in get_tensorrt_lib_dirs():
        for pattern in (
            "libnvinfer.so*",
            "libnvinfer_plugin.so*",
            "libnvonnxparser.so*",
            "libnvinfer_builder*.so*",
        ):
            for shared_object in sorted(lib_dir.glob(pattern)):
                key = str(shared_object.resolve())
                if key in seen:
                    continue
                seen.add(key)
                try:
                    ctypes.CDLL(str(shared_object), mode=ctypes.RTLD_GLOBAL)
                except OSError as error:
                    errors.append(f"{shared_object}: {error}")
    return errors


def get_trt_cache_dir(gpu_index: int) -> Path:
    """Return a per-GPU TensorRT cache directory under user config."""
    from nvbroadcast.core.constants import CONFIG_DIR

    cache_dir = CONFIG_DIR / "trt_cache" / f"gpu{gpu_index}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def tensorrt_inference_probe_result(device_id: int = 0):
    """Return fresh-process TensorRT execution evidence for one GPU."""
    from nvbroadcast.runtime.probe import (
        ProbeProvider,
        RuntimeProbeResult,
        probe_execution_provider,
    )

    if not supports_linux_gpu_stack():
        return RuntimeProbeResult.failure(
            ProbeProvider.TENSORRT,
            "TensorRT execution is supported only on Linux x86_64.",
        )
    return probe_execution_provider(ProbeProvider.TENSORRT, device_id=device_id)


def has_tensorrt_runtime(device_id: int = 0) -> bool:
    """Return whether a fresh process executed the model on one GPU via TensorRT."""
    return tensorrt_inference_probe_result(device_id).success


def preload_nvidia_runtime_libs() -> None:
    """Preload pip-installed NVIDIA runtime libraries from nested wheel paths."""
    if not IS_LINUX:
        return
    try:
        import importlib.util

        # CuPy 14 uses CUDA_PATH to find the runtime headers required by
        # NVRTC. Component wheels keep those headers in a nested package
        # rather than a conventional /usr/local/cuda tree.
        if not os.environ.get("CUDA_PATH"):
            runtime_spec = importlib.util.find_spec("nvidia.cuda_runtime")
            if runtime_spec and runtime_spec.submodule_search_locations:
                runtime_root = Path(runtime_spec.submodule_search_locations[0])
                if (runtime_root / "include" / "cuda_runtime.h").is_file():
                    os.environ["CUDA_PATH"] = str(runtime_root)

        pending: list[Path] = []
        for pkg in NVIDIA_RUNTIME_LIB_MODULES:
            spec = importlib.util.find_spec(pkg)
            if spec and spec.submodule_search_locations:
                lib_dir = Path(spec.submodule_search_locations[0]) / "lib"
                if not lib_dir.is_dir():
                    continue
                libs = [
                    so for so in sorted(lib_dir.glob("*.so*"))
                    if so.name.split(".so")[0] not in _NVIDIA_PRELOAD_SKIP
                ]
                if pkg == "nvidia.cudnn":
                    alias_dir = load_cudnn_through_aliases(lib_dir)
                    if alias_dir is not None:
                        # Load every cuDNN library through the alias
                        # directory so each one's $ORIGIN sees the aliases.
                        libs = [
                            alias_dir / so.name
                            if (alias_dir / so.name).exists() else so
                            for so in libs
                        ]
                pending.extend(libs)
        _load_in_dependency_order(pending)
    except Exception:
        pass


def _cudnn_alias_root() -> Path:
    """Return a per-user writable directory for cuDNN loader aliases."""
    snap_user_common = os.getenv("SNAP_USER_COMMON", "").strip()
    if snap_user_common:
        return Path(snap_user_common) / "cudnn-aliases"
    cache_home = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
    return cache_home / "nvbroadcast" / "cudnn-aliases"


def _ensure_symlink(link: Path, target: Path) -> None:
    """Point link at target, replacing any stale entry atomically."""
    try:
        if link.is_symlink() and os.readlink(link) == str(target):
            return
    except OSError:
        pass
    tmp = link.with_name(f".{link.name}.{os.getpid()}.tmp")
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(target)
    os.replace(tmp, link)


def _cudnn_wheel_version(lib_dir: Path) -> tuple[int, int, int] | None:
    """Return the cuDNN version of the wheel that owns lib_dir, from metadata."""
    for dist in importlib.metadata.distributions():
        name = (dist.metadata["Name"] or "").lower().replace("_", "-")
        if not name.startswith("nvidia-cudnn"):
            continue
        try:
            if Path(dist.locate_file("nvidia/cudnn/lib")).resolve() != lib_dir:
                continue
            major, minor, patch = (int(part) for part in dist.version.split(".")[:3])
        except (OSError, TypeError, ValueError):
            continue
        return major, minor, patch
    return None


def _trusted_ancestors(real: Path) -> bool:
    """Whether ``real`` and its ancestors can only be changed by us or root.

    Each must be owned by this user or root, and either not writable by
    group or others, or sticky like /tmp (others cannot replace our entries).
    """
    uid = os.geteuid()
    for directory in (real, *real.parents):
        try:
            info = os.stat(directory)
        except OSError:
            return False
        if info.st_uid not in (uid, 0):
            return False
        if (info.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
                and not info.st_mode & stat.S_ISVTX):
            return False
    return True


def _private_directory(path: Path) -> Path | None:
    """Return the real path of ``path`` if no other user can change it.

    The alias directory decides which files the loader maps, so it is used
    only if the directory it resolves to, after following every symlink in
    the configured cache path, is owned by this user and not writable by
    group or others, and its ancestors pass ``_trusted_ancestors``. A cache
    path that resolves into another user's or a shared directory returns None.
    """
    try:
        real = path.resolve(strict=True)
        info = os.lstat(real)
    except (OSError, RuntimeError):
        return None
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid()
            or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH)):
        return None
    return real if _trusted_ancestors(real.parent) else None


def _make_private_directory(path: Path) -> Path | None:
    """Create ``path`` privately and return its verified real path.

    Nothing is created unless the deepest existing part of the path resolves
    to a trusted location, so a cache path that points into a shared
    directory leaves no trace there. New parts are created with mode 0700.
    """
    existing = path
    while not existing.exists():
        if existing.parent == existing:
            return None
        existing = existing.parent
    try:
        real_existing = existing.resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    if existing != path and not _trusted_ancestors(real_existing):
        return None
    try:
        current = real_existing
        for part in path.relative_to(existing).parts:
            current = current / part
            current.mkdir(mode=0o700, exist_ok=True)
    except (OSError, ValueError):
        return None
    return _private_directory(path)


def _cudnn_alias_names(
    libs: list[Path], version: tuple[int, int, int] | None,
) -> dict[str, Path]:
    suffixes = ["9"]
    if version is not None and version[0] == 9:
        major, minor, patch = version
        suffixes += [f"{major}.{minor}.{patch}", f"{major}.{minor}"]
    return {
        f"{so.name[: -len('.so.9')]}.so.{suffix}": so
        for so in libs for suffix in suffixes
    }


def _write_cudnn_aliases(
    alias_dir: Path, libs: list[Path], version: tuple[int, int, int] | None,
) -> None:
    """Make ``alias_dir`` hold exactly the aliases for this wheel version.

    After an in-place wheel upgrade, links for the previous version would
    otherwise remain and answer that version's lookups with the new wheel's
    files, so cuDNN aliases that are not expected for the current version
    are removed.
    """
    expected = _cudnn_alias_names(libs, version)
    for entry in alias_dir.iterdir():
        name = entry.name
        if name.startswith("libcudnn") and ".so" in name and name not in expected:
            entry.unlink(missing_ok=True)
    for name, so in expected.items():
        _ensure_symlink(alias_dir / name, so)


_CUDNN_ALIAS_DIRS: dict[Path, Path] = {}


def load_cudnn_through_aliases(
    lib_dir: Path, alias_root: Path | None = None,
) -> Path | None:
    """Load the wheel cuDNN so its versioned sub-library lookups stay inside it.

    cuDNN 9 dlopen()s its sub-libraries by full version first
    (libcudnn_graph.so.9.28.1, then .so.9.28, then .so.9), searching its
    $ORIGIN RUNPATH and then the system library path. Wheels ship only
    .so.9, so a distribution cuDNN of the same version (Arch/CachyOS
    ``cudnn``, pulled in by ``onnxruntime-cuda``) answered the versioned
    lookup. Two cuDNN builds then shared the process, every convolution
    failed, and ONNX Runtime silently retried on CPU.

    The wheel directory may be read-only (system or Snap installs), so the
    aliases live in a private per-user directory instead: symlinks named
    like the wheel files plus their versioned names, all pointing at the
    wheel files. libcudnn.so.9 is loaded through that directory, so its
    $ORIGIN is the alias directory and every versioned lookup resolves to
    a wheel file. libcudnn.so.9 opens libcudnn_graph while it is being
    loaded, so the versioned names must exist first; the version comes from
    the wheel metadata. Returns the alias directory, or None if cuDNN could
    not be loaded through one (the caller then preloads the wheel as before).
    """
    try:
        lib_dir = lib_dir.resolve()
        libs = sorted(
            so for so in lib_dir.glob("libcudnn*.so.9")
            if so.is_file() and not so.is_symlink()
        )
    except OSError:
        return None
    if lib_dir / "libcudnn.so.9" not in libs:
        return None
    if lib_dir in _CUDNN_ALIAS_DIRS:
        return _CUDNN_ALIAS_DIRS[lib_dir]
    version = _cudnn_wheel_version(lib_dir)
    key = hashlib.sha256(str(lib_dir).encode()).hexdigest()[:16]
    # Loaded through its verified real path, so $ORIGIN cannot change with a
    # symlink in the configured cache path after the check.
    alias_dir = _make_private_directory((alias_root or _cudnn_alias_root()) / key)
    try:
        if alias_dir is None:
            raise OSError("alias cache is not private")
        _write_cudnn_aliases(alias_dir, libs, version)
    except OSError:
        try:
            # No private writable cache: use a private directory for this
            # process. It must outlive cuDNN's lazy sub-library loads, so it
            # is left for the OS to clean with the rest of the temp directory.
            alias_dir = _private_directory(
                Path(tempfile.mkdtemp(prefix="nvbroadcast-cudnn-")))
            if alias_dir is None:
                return None
            _write_cudnn_aliases(alias_dir, libs, version)
        except OSError:
            return None
    try:
        ctypes.CDLL(str(alias_dir / "libcudnn.so.9"), mode=ctypes.RTLD_GLOBAL)
    except OSError:
        return None
    foreign = foreign_cudnn_libraries()
    if foreign:
        print("[NV Broadcast] WARNING: cuDNN sub-libraries were loaded from "
              "outside the runtime: " + ", ".join(foreign), flush=True)
    _CUDNN_ALIAS_DIRS[lib_dir] = alias_dir
    return alias_dir


def foreign_cudnn_libraries() -> list[str]:
    """Return mapped cuDNN files outside the directory libcudnn.so.9 came from.

    A non-empty result means two cuDNN builds share the process, which makes
    every cuDNN convolution fail.
    """
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as maps:
            paths = {
                line.split(None, 5)[5].strip()
                for line in maps
                if "libcudnn" in line and len(line.split(None, 5)) == 6
            }
    except OSError:
        return []
    primary = {Path(p).parent for p in paths if Path(p).name == "libcudnn.so.9"}
    if not primary:
        return []
    return sorted(p for p in paths if Path(p).parent not in primary)


# Drop-in interposers for host BLAS/FFTW. Nothing in the inference stack
# links them, and loading them RTLD_GLOBAL can hijack those symbols process-wide.
_NVIDIA_PRELOAD_SKIP = frozenset({"libnvblas", "libcufftw"})


def _load_in_dependency_order(libs: list[Path]) -> None:
    """dlopen every library, retrying until no further progress is made.

    Alphabetical order is not dependency order: libcublas.so.12 sorts before
    libcublasLt.so.12 and fails with an undefined cublasLt symbol. Swallowing
    that left the wheel's cuBLAS unloaded, so a later dlopen("libcublas.so.12")
    resolved to whatever the library path offered -- on Ubuntu hosts with the
    distro libcublas12 package, an older cuBLAS paired with the wheel's newer
    cuBLASLt, which corrupts the heap when the CUDA EP session is destroyed.
    """
    remaining = list(libs)
    while remaining:
        failed: list[Path] = []
        for so in remaining:
            try:
                ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                failed.append(so)
        if len(failed) == len(remaining):
            for so in failed:
                print(f"[NV Broadcast] could not preload {so.name}", flush=True)
            return
        remaining = failed


def cuda_inference_probe_result(device_id: int = 0):
    """Return fresh-process CUDA execution evidence for one GPU."""
    from nvbroadcast.runtime.probe import (
        ProbeProvider,
        RuntimeProbeResult,
        probe_execution_provider,
    )

    if not supports_linux_gpu_stack():
        return RuntimeProbeResult.failure(
            ProbeProvider.CUDA,
            "CUDA execution is supported only on Linux x86_64.",
        )
    return probe_execution_provider(ProbeProvider.CUDA, device_id=device_id)


def has_cuda_inference_runtime(device_id: int = 0) -> bool:
    """Return whether a fresh process executed the model on one GPU via CUDA."""
    return cuda_inference_probe_result(device_id).success


def get_default_camera_device() -> str:
    """Return the default camera device path/identifier for this OS."""
    if IS_LINUX:
        return "/dev/video0"
    if IS_MACOS:
        return ""  # macOS resolves an AVFoundation selector during discovery
    return ""


def _encode_macos_camera_device(unique_id: str) -> str:
    """Return a config-safe camera identifier from an AVFoundation unique ID."""
    return f"{_MACOS_AVF_DEVICE_PREFIX}{quote(unique_id, safe='')}"


def _decode_macos_camera_device(device: str) -> str | None:
    if not device.startswith(_MACOS_AVF_DEVICE_PREFIX):
        return None
    unique_id = unquote(device.removeprefix(_MACOS_AVF_DEVICE_PREFIX))
    return unique_id or None


def _gst_structure_value(structure, field: str, default=None):
    """Read a GStreamer structure field without depending on GI tuple quirks."""
    try:
        if structure is None or not structure.has_field(field):
            return default
        return structure.get_value(field)
    except Exception:
        return default


def _avf_camera_details(gst_devices) -> list[dict[str, object]]:
    cameras: list[dict[str, object]] = []
    for fallback_index, gst_device in enumerate(gst_devices):
        properties = gst_device.get_properties()
        if _gst_structure_value(properties, "device.api") != "avf":
            continue
        if bool(_gst_structure_value(properties, "avf.capture_screen", False)):
            continue

        unique_id = str(
            _gst_structure_value(properties, "avf.unique_id", "") or ""
        )
        try:
            device_index = int(gst_device.get_property("device-index"))
        except Exception:
            device_index = fallback_index

        cameras.append({
            "name": gst_device.get_display_name() or "Camera",
            "unique_id": unique_id,
            "index": device_index,
        })
    return cameras


def _probe_avf_cameras() -> list[dict[str, object]]:
    """Probe the same AVFoundation device provider used by avfvideosrc."""
    if not IS_MACOS:
        return []

    try:
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        Gst.init([])
        monitor = Gst.DeviceMonitor.new()
        if not monitor.add_filter("Video/Source", None):
            return []
        return _avf_camera_details(monitor.get_devices())
    except Exception:
        return []


@lru_cache(maxsize=1)
def _avfvideosrc_supports_unique_id() -> bool:
    """Return whether this GStreamer version can select AVF by stable ID."""
    if not IS_MACOS:
        return False
    try:
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        Gst.init([])
        source = Gst.ElementFactory.make("avfvideosrc")
        return source is not None and source.find_property("unique-id") is not None
    except Exception:
        return False


def _quote_gst_string(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _macos_camera_source_property(device: str) -> str:
    """Build the avfvideosrc selector for current and future GStreamer."""
    unique_id = _decode_macos_camera_device(device)
    if unique_id is not None:
        if _avfvideosrc_supports_unique_id():
            return f"unique-id={_quote_gst_string(unique_id)}"

        for camera in _probe_avf_cameras():
            if camera["unique_id"] == unique_id and int(camera["index"]) >= 0:
                return f"device-index={int(camera['index'])}"
        raise ValueError("The selected macOS camera is no longer available")

    if device.isdigit():
        return f"device-index={int(device)}"
    if not device:
        raise ValueError("No physical macOS camera is available")
    raise ValueError("The configured macOS camera identifier is invalid")


def get_gst_camera_source() -> str:
    """Return the GStreamer camera source element for this OS."""
    if IS_MACOS:
        return "avfvideosrc"
    return "v4l2src"


def get_gst_camera_caps(
    device: str,
    width: int,
    height: int,
    fps: int,
    capture_format: str = "mjpeg",
) -> str:
    """Return the GStreamer camera source + caps string for this OS."""
    if IS_MACOS:
        # Select the physical source first, then adapt its native mode to the
        # requested output. Fixed caps directly on avfvideosrc can fail when a
        # camera advertises only a nearby size or frame rate.
        dev_prop = _macos_camera_source_property(device)
        return (
            f"avfvideosrc {dev_prop} ! "
            "videoconvert ! videoscale ! videorate ! "
            f"video/x-raw,width={width},height={height},"
            f"framerate={fps}/1"
        )
    # Linux: use MMAP + fresh timestamps so the live path favors newest frames.
    if capture_format == "raw":
        return (
            f"v4l2src name=camera_source device={device} "
            "io-mode=2 do-timestamp=true ! "
            f"video/x-raw,width={width},height={height},"
            f"framerate={fps}/1"
        )
    return (
        f"v4l2src name=camera_source device={device} "
        "io-mode=2 do-timestamp=true ! "
        f"image/jpeg,width={width},height={height},"
        f"framerate={fps}/1"
    )


def get_onnx_providers(gpu_index: int = 0,
                       use_tensorrt: bool = False,
                       trt_cache_path: str | None = None) -> list:
    """Return the ONNX Runtime execution providers for this platform."""
    import onnxruntime as ort
    available = ort.get_available_providers()
    providers = []

    if supports_linux_gpu_stack() and use_tensorrt and 'TensorrtExecutionProvider' in available:
        cache_dir = trt_cache_path or str(get_trt_cache_dir(gpu_index))
        providers.append(('TensorrtExecutionProvider', {
            'device_id': gpu_index,
            'trt_max_workspace_size': 2 * 1024 * 1024 * 1024,
            'trt_fp16_enable': True,
            'trt_engine_cache_enable': True,
            'trt_engine_cache_path': cache_dir,
            'trt_builder_optimization_level': 3,
        }))

    if supports_linux_gpu_stack() and 'CUDAExecutionProvider' in available:
        providers.append(('CUDAExecutionProvider', {
            'device_id': gpu_index,
            'arena_extend_strategy': 'kSameAsRequested',
            'gpu_mem_limit': 2 * 1024 * 1024 * 1024,
            'cudnn_conv_algo_search': 'HEURISTIC',
            'do_copy_in_default_stream': True,
            # GStreamer/GTK live pipelines can call inference from different
            # worker threads over time. Use one EP-level CUDA stream so ORT
            # does not keep per-thread stream/event state that can go stale.
            'use_ep_level_unified_stream': True,
        }))

    if IS_MACOS and 'CoreMLExecutionProvider' in available:
        providers.append('CoreMLExecutionProvider')

    providers.append('CPUExecutionProvider')
    return providers


def list_cameras_macos() -> list[dict[str, str]]:
    """List cameras using GStreamer's AVFoundation device provider."""
    cameras: list[dict[str, str]] = []
    for camera in _probe_avf_cameras():
        unique_id = str(camera["unique_id"])
        device_index = int(camera["index"])
        if unique_id:
            device = _encode_macos_camera_device(unique_id)
        elif device_index >= 0:
            device = str(device_index)
        else:
            continue

        entry = {
            "name": str(camera["name"]),
            "device": device,
        }
        if device_index >= 0:
            # Allows configurations from v1.2.3 and older to migrate without
            # assuming that AVFoundation index 0 is a physical camera.
            entry["legacy_device"] = str(device_index)
        cameras.append(entry)
    return cameras


def get_firefox_profile_dirs() -> list[str]:
    """Return Firefox profile search dirs for this OS."""
    from pathlib import Path
    home = Path.home()
    if IS_MACOS:
        return [home / "Library" / "Application Support" / "Firefox" / "Profiles"]
    # Linux: regular, snap, flatpak
    return [
        home / ".mozilla" / "firefox",
        home / "snap" / "firefox" / "common" / ".mozilla" / "firefox",
        home / ".var" / "app" / "org.mozilla.firefox" / ".mozilla" / "firefox",
    ]
