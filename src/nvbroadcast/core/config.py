# NVIDIA Broadcast for Linux
# Copyright (c) 2026 doczeus (https://github.com/Hkshoonya)
# Licensed under GPL-3.0-or-later - see LICENSE file
# Original author: doczeus | AI Powered
#
"""User configuration management - persists all settings across sessions."""

import json
import os
import tempfile
import threading
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from nvbroadcast.core.constants import CONFIG_DIR, CONFIG_FILE, VIRTUAL_CAM_DEVICE


@dataclass
class EdgeConfig:
    """Advanced edge refinement parameters - tunable per system."""
    dilate_size: int = 3          # Expand person mask (pixels, odd — smaller = less lag)
    blur_size: int = 5            # Edge softness (pixels, odd — smaller = crisper in motion)
    sigmoid_strength: float = 14.0  # Edge sharpness (higher = crisper boundary)
    sigmoid_midpoint: float = 0.45  # Edge transition center (lower = keeps more of person)


@dataclass
class BeautyConfig:
    """Video enhancement / beautification settings."""
    enabled: bool = False
    preset: str = "natural"
    skin_smooth: float = 0.5
    denoise: float = 0.3
    enhance: float = 0.4
    sharpen: float = 0.3
    edge_darken: float = 0.2


@dataclass
class VideoConfig:
    camera_device: str = "/dev/video0"
    vcam_device: str = VIRTUAL_CAM_DEVICE
    width: int = 1280
    height: int = 720
    fps: int = 30
    output_format: str = "YUY2"
    model: str = "rvm"
    quality_preset: str = "quality"
    background_removal: bool = False
    background_mode: str = "blur"
    background_image: str = ""
    blur_intensity: float = 0.7
    blur_dim: float = 0.0          # Darken the blurred background (0..1)
    blur_desaturate: float = 0.0   # Desaturate the blurred background (0..1)
    auto_frame: bool = False
    auto_frame_zoom: float = 1.5
    auto_frame_mode: str = "center"
    mirror: bool = True
    eye_contact: bool = False
    eye_contact_intensity: float = 0.35
    eye_contact_mode: str = "natural"
    relighting: bool = False
    relighting_intensity: float = 0.6
    edge: EdgeConfig = field(default_factory=EdgeConfig)
    beauty: BeautyConfig = field(default_factory=BeautyConfig)


@dataclass
class AudioConfig:
    mic_device: str = ""
    speaker_device: str = ""
    noise_removal: bool = False
    noise_intensity: float = 1.0
    # "auto" = DeepFilterNet3 neural denoiser when available, else RNNoise
    noise_engine: str = "auto"
    speaker_denoise: bool = False
    voice_fx_enabled: bool = False
    voice_fx_use_gpu: bool = True
    voice_fx_preset: str = "Studio"
    voice_fx_bass_boost: float = 0.15
    voice_fx_treble: float = 0.15
    voice_fx_warmth: float = 0.25
    voice_fx_compression: float = 0.7
    voice_fx_gate_threshold: float = 0.0
    voice_fx_gain: float = 0.05


@dataclass
class HotkeyConfig:
    """Application-wide effect shortcuts."""
    enabled: bool = False
    toggle_background: str = ""
    toggle_auto_frame: str = ""
    toggle_eye_contact: str = ""
    toggle_mirror: str = ""
    toggle_mic_noise: str = ""


_HOTKEY_BINDING_FIELDS = (
    "toggle_background",
    "toggle_auto_frame",
    "toggle_eye_contact",
    "toggle_mirror",
    "toggle_mic_noise",
)


# Performance profiles: control where the workload runs (CPU vs GPU)
# effects_ratio: fraction of camera fps used for alpha inference.
# With split architecture (background inference + inline compositing),
# all profiles can run alpha updates at full rate — compositing is
# always inline on every frame regardless of this setting.
PERFORMANCE_PROFILES = {
    "max_quality": {
        "label": "Max Quality",
        "description": "Process every frame at full resolution",
        "effects_ratio": 1.0,
        "skip_interval": 1,
        "process_scale": 1.0,
        "edge_dilate": 3,
        "edge_blur": 5,
        "edge_sigmoid": 14.0,
    },
    "balanced": {
        "label": "Balanced",
        "description": "Full-rate alpha, balanced inference",
        "effects_ratio": 1.0,
        "skip_interval": 1,
        "process_scale": 1.0,
        "edge_dilate": 3,
        "edge_blur": 5,
        "edge_sigmoid": 12.0,
    },
    "performance": {
        "label": "Performance",
        "description": "Full-rate alpha, fast inference",
        "effects_ratio": 1.0,
        "skip_interval": 1,
        "process_scale": 0.5,
        "edge_dilate": 3,
        "edge_blur": 5,
        "edge_sigmoid": 10.0,
    },
    "potato": {
        "label": "Low-End",
        "description": "Full-rate alpha, minimal resources",
        "effects_ratio": 1.0,
        "skip_interval": 1,
        "process_scale": 0.5,
        "edge_dilate": 3,
        "edge_blur": 5,
        "edge_sigmoid": 8.0,
    },
}


# Compositing backends
COMPOSITING_BACKENDS = {
    "cpu": {
        "label": "CPU (works everywhere)",
        "description": "NumPy/OpenCV compositing — compatible with all systems",
        "requires": [],
    },
    "gstreamer_gl": {
        "label": "GPU (auto)",
        "description": "CuPy CUDA compositing when available, otherwise CPU",
        "requires": [],
    },
    "cupy": {
        "label": "CuPy CUDA (GPU — maximum performance)",
        "description": "CUDA compositing plus ONNX GPU inference — requires the CUDA mode runtime (~2GB)",
        "requires": ["cupy"],
    },
}


@dataclass
class AppConfig:
    compute_gpu: int = 0
    compute_focus: str = "auto"  # auto, gpu, cpu
    performance_profile: str = "balanced"  # max_quality, balanced, performance, potato
    compositing: str = "cpu"  # cpu, gstreamer_gl, cupy
    mode_key: str = ""  # killer, zeus, doczeus, cuda_max, etc.
    auto_mode: bool = False
    # Explicit per-profile opt-in: start the broadcast when this profile is
    # selected. Default off; never inferred from transient runtime state.
    auto_start_on_select: bool = False
    premium_edge_refine: bool = True
    use_tensorrt: bool = False
    use_fused_kernel: bool = False
    use_nvdec: bool = False
    auto_start: bool = True
    # Pause the camera when the window is hidden and no app reads the vcam
    auto_idle: bool = True
    minimize_on_close: bool = True
    check_for_updates: bool = True
    last_update_check: int = 0
    last_notified_version: str = ""
    last_python_runtime_notice: str = ""
    first_run: bool = True  # Show setup wizard on first launch
    current_profile: str = "Default"
    ui_card_expanded: dict[str, bool] = field(default_factory=dict)
    video: VideoConfig = field(default_factory=VideoConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    hotkeys: HotkeyConfig = field(default_factory=HotkeyConfig)


def build_default_config(existing: AppConfig | None = None) -> AppConfig:
    """Return a fresh default config while preserving app/runtime selections."""
    default = AppConfig()
    if existing is None:
        default.first_run = False
        return default
    default.first_run = existing.first_run
    default.auto_start = existing.auto_start
    default.minimize_on_close = existing.minimize_on_close
    default.check_for_updates = existing.check_for_updates
    default.last_update_check = existing.last_update_check
    default.last_notified_version = existing.last_notified_version
    default.last_python_runtime_notice = existing.last_python_runtime_notice
    default.compute_gpu = existing.compute_gpu
    default.compute_focus = existing.compute_focus
    default.auto_mode = existing.auto_mode
    default.ui_card_expanded = dict(existing.ui_card_expanded)
    default.video.vcam_device = existing.video.vcam_device
    default.hotkeys = HotkeyConfig(
        **{
            key: getattr(existing.hotkeys, key)
            for key in ("enabled", *_HOTKEY_BINDING_FIELDS)
        }
    )
    return default


def _load_from_toml(filepath: Path) -> AppConfig:
    """Load an AppConfig from a TOML file."""
    with open(filepath, "rb") as f:
        return _config_from_toml(tomllib.load(f))


def _config_from_toml(data: dict) -> AppConfig:
    config = AppConfig()
    for k in ("compute_gpu", "compute_focus", "performance_profile", "compositing",
              "mode_key", "premium_edge_refine",
              "auto_mode", "auto_start_on_select",
              "use_tensorrt", "use_fused_kernel", "use_nvdec",
              "auto_start", "auto_idle", "minimize_on_close", "check_for_updates",
              "last_update_check", "last_notified_version",
              "last_python_runtime_notice", "first_run",
              "current_profile"):
        if k in data:
            setattr(config, k, data[k])
    if config.compute_focus not in ("auto", "gpu", "cpu"):
        config.compute_focus = "auto"
    if "video" in data:
        for k, v in data["video"].items():
            if k in ("edge", "beauty"):
                continue
            if hasattr(config.video, k):
                setattr(config.video, k, v)
        if config.video.auto_frame_mode not in ("center", "stable"):
            config.video.auto_frame_mode = "center"
        if config.video.eye_contact_mode not in ("natural", "gaze_lock"):
            config.video.eye_contact_mode = "natural"
        if "edge" in data["video"]:
            for k, v in data["video"]["edge"].items():
                if hasattr(config.video.edge, k):
                    setattr(config.video.edge, k, v)
        if "beauty" in data["video"]:
            for k, v in data["video"]["beauty"].items():
                if hasattr(config.video.beauty, k):
                    setattr(config.video.beauty, k, v)
    if "audio" in data:
        raw_voice_fx_preset = data["audio"].get("voice_fx_preset", config.audio.voice_fx_preset)
        for k, v in data["audio"].items():
            if hasattr(config.audio, k):
                setattr(config.audio, k, v)
        from nvbroadcast.audio.voice_fx import (
            DEFAULT_VOICE_FX_PRESET,
            get_voice_fx_preset,
            normalize_voice_fx_preset_name,
        )

        if raw_voice_fx_preset == "Natural":
            legacy_values = (
                config.audio.voice_fx_bass_boost,
                config.audio.voice_fx_treble,
                config.audio.voice_fx_warmth,
                config.audio.voice_fx_compression,
                config.audio.voice_fx_gate_threshold,
                config.audio.voice_fx_gain,
            )
            if all(abs(value) <= 1e-6 for value in legacy_values):
                migrated = get_voice_fx_preset(DEFAULT_VOICE_FX_PRESET)
                if migrated is not None:
                    config.audio.voice_fx_preset = DEFAULT_VOICE_FX_PRESET
                    config.audio.voice_fx_bass_boost = migrated.bass_boost
                    config.audio.voice_fx_treble = migrated.treble
                    config.audio.voice_fx_warmth = migrated.warmth
                    config.audio.voice_fx_compression = migrated.compression
                    config.audio.voice_fx_gate_threshold = migrated.gate_threshold
                    config.audio.voice_fx_gain = migrated.gain
            else:
                config.audio.voice_fx_preset = "Flat"
        else:
            config.audio.voice_fx_preset = normalize_voice_fx_preset_name(
                config.audio.voice_fx_preset
            )
            # Migrate untouched legacy Studio defaults that gated too aggressively
            # for typical meeting microphones.
            if (
                config.audio.voice_fx_preset == "Studio"
                and abs(config.audio.voice_fx_bass_boost - 0.15) <= 1e-6
                and abs(config.audio.voice_fx_treble - 0.15) <= 1e-6
                and abs(config.audio.voice_fx_warmth - 0.25) <= 1e-6
                and abs(config.audio.voice_fx_compression - 0.7) <= 1e-6
                and abs(config.audio.voice_fx_gate_threshold - 0.25) <= 1e-6
                and abs(config.audio.voice_fx_gain - 0.05) <= 1e-6
            ):
                migrated = get_voice_fx_preset("Studio")
                if migrated is not None:
                    config.audio.voice_fx_gate_threshold = migrated.gate_threshold
    hotkeys = data.get("hotkeys", {})
    if isinstance(hotkeys, dict):
        enabled = hotkeys.get("enabled")
        if isinstance(enabled, bool):
            config.hotkeys.enabled = enabled
        for key in _HOTKEY_BINDING_FIELDS:
            value = hotkeys.get(key)
            if (
                isinstance(value, str)
                and len(value) <= 128
                and all(char.isprintable() for char in value)
            ):
                setattr(config.hotkeys, key, value)
    ui_cards = data.get("ui", {}).get("cards", {})
    if isinstance(ui_cards, dict):
        config.ui_card_expanded = {
            str(key): bool(value)
            for key, value in ui_cards.items()
        }
    return config


def load_config() -> AppConfig:
    """Load the config, falling back to the last-good backup on corruption.

    Silently defaulting on a parse error loses every user setting the
    moment anything re-saves — a truncated write (crash mid-save) used to
    wipe the config invisibly.
    """
    backup = CONFIG_FILE.with_suffix(".toml.bak")
    if not CONFIG_FILE.exists():
        # Older builds moved config.toml aside before writing its
        # replacement, so a kill in between left only the backup. Treating
        # that as a first run reset every setting and then overwrote the
        # backup on the following saves.
        if not backup.exists():
            return AppConfig()
        print("[NV Broadcast] Config file missing; trying backup", flush=True)
    else:
        try:
            return _load_from_toml(CONFIG_FILE)
        except Exception as e:
            print(f"[NV Broadcast] Config file unreadable ({e}); "
                  f"trying backup", flush=True)
    try:
        if backup.exists():
            config = _load_from_toml(backup)
            print("[NV Broadcast] Restored settings from config backup", flush=True)
            return config
    except Exception as e:
        print(f"[NV Broadcast] Config backup also unreadable ({e})", flush=True)
    return AppConfig()


def _bool(val: bool) -> str:
    return "true" if val else "false"


def _toml_string(value: str) -> str:
    """Quote a TOML basic string while keeping literal Unicode characters."""
    return json.dumps(str(value), ensure_ascii=False).replace("\x7f", "\\u007f")


def _config_to_toml(config: AppConfig) -> str:
    """Serialize AppConfig to TOML string (complete — all fields)."""
    v = config.video
    a = config.audio
    h = config.hotkeys
    b = v.beauty
    e = v.edge
    lines = [
        f"compute_gpu = {config.compute_gpu}",
        f'compute_focus = "{config.compute_focus}"',
        f'performance_profile = "{config.performance_profile}"',
        f'compositing = "{config.compositing}"',
        f'mode_key = "{config.mode_key}"',
        f"auto_mode = {_bool(config.auto_mode)}",
        f"auto_start_on_select = {_bool(config.auto_start_on_select)}",
        f"premium_edge_refine = {_bool(config.premium_edge_refine)}",
        f"use_tensorrt = {_bool(config.use_tensorrt)}",
        f"use_fused_kernel = {_bool(config.use_fused_kernel)}",
        f"use_nvdec = {_bool(config.use_nvdec)}",
        f"auto_start = {_bool(config.auto_start)}",
        f"auto_idle = {_bool(config.auto_idle)}",
        f"minimize_on_close = {_bool(config.minimize_on_close)}",
        f"check_for_updates = {_bool(config.check_for_updates)}",
        f"last_update_check = {config.last_update_check}",
        f'last_notified_version = "{config.last_notified_version}"',
        f'last_python_runtime_notice = "{config.last_python_runtime_notice}"',
        f"first_run = {_bool(config.first_run)}",
        f"current_profile = {_toml_string(config.current_profile)}",
    ]
    lines.extend([
        "",
        "[video]",
        f'camera_device = "{v.camera_device}"',
        f'vcam_device = "{v.vcam_device}"',
        f"width = {v.width}",
        f"height = {v.height}",
        f"fps = {v.fps}",
        f'output_format = "{v.output_format}"',
        f'model = "{v.model}"',
        f'quality_preset = "{v.quality_preset}"',
        f"background_removal = {_bool(v.background_removal)}",
        f'background_mode = "{v.background_mode}"',
        f"background_image = {_toml_string(v.background_image)}",
        f"blur_intensity = {v.blur_intensity}",
        f"blur_dim = {v.blur_dim}",
        f"blur_desaturate = {v.blur_desaturate}",
        f"auto_frame = {_bool(v.auto_frame)}",
        f"auto_frame_zoom = {v.auto_frame_zoom}",
        f'auto_frame_mode = "{v.auto_frame_mode}"',
        f"mirror = {_bool(v.mirror)}",
        f"eye_contact = {_bool(v.eye_contact)}",
        f"eye_contact_intensity = {v.eye_contact_intensity}",
        f'eye_contact_mode = "{v.eye_contact_mode}"',
        f"relighting = {_bool(v.relighting)}",
        f"relighting_intensity = {v.relighting_intensity}",
        "",
        "[video.edge]",
        f"dilate_size = {e.dilate_size}",
        f"blur_size = {e.blur_size}",
        f"sigmoid_strength = {e.sigmoid_strength}",
        f"sigmoid_midpoint = {e.sigmoid_midpoint}",
        "",
        "[video.beauty]",
        f"enabled = {_bool(b.enabled)}",
        f'preset = "{b.preset}"',
        f"skin_smooth = {b.skin_smooth}",
        f"denoise = {b.denoise}",
        f"enhance = {b.enhance}",
        f"sharpen = {b.sharpen}",
        f"edge_darken = {b.edge_darken}",
        "",
        "[audio]",
        f'mic_device = "{a.mic_device}"',
        f'speaker_device = "{a.speaker_device}"',
        f"noise_removal = {_bool(a.noise_removal)}",
        f"noise_intensity = {a.noise_intensity}",
        f'noise_engine = "{a.noise_engine}"',
        f"speaker_denoise = {_bool(a.speaker_denoise)}",
        f"voice_fx_enabled = {_bool(a.voice_fx_enabled)}",
        f"voice_fx_use_gpu = {_bool(a.voice_fx_use_gpu)}",
        f'voice_fx_preset = "{a.voice_fx_preset}"',
        f"voice_fx_bass_boost = {a.voice_fx_bass_boost}",
        f"voice_fx_treble = {a.voice_fx_treble}",
        f"voice_fx_warmth = {a.voice_fx_warmth}",
        f"voice_fx_compression = {a.voice_fx_compression}",
        f"voice_fx_gate_threshold = {a.voice_fx_gate_threshold}",
        f"voice_fx_gain = {a.voice_fx_gain}",
        "",
        "[hotkeys]",
        f"enabled = {_bool(h.enabled)}",
        *(
            f"{key} = {json.dumps(getattr(h, key), ensure_ascii=True)}"
            for key in _HOTKEY_BINDING_FIELDS
        ),
    ])
    if config.ui_card_expanded:
        lines.extend(["", "[ui.cards]"])
        for key in sorted(config.ui_card_expanded):
            lines.append(f"{key} = {_bool(config.ui_card_expanded[key])}")
    return "\n".join(lines) + "\n"


_SAVE_LOCK = threading.Lock()


def _write_synced(directory: Path, prefix: str, data: bytes) -> Path:
    """Write data to a new file in directory and flush it to disk."""
    fd, name = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
    return Path(name)


def _fsync_directory(directory: Path) -> None:
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _backup_current_config() -> None:
    """Copy the current settings only when the loader can use them."""
    try:
        previous = CONFIG_FILE.read_bytes()
        _config_from_toml(tomllib.loads(previous.decode("utf-8")))
    except Exception:
        # A failed load may already be relying on the existing backup.
        return
    try:
        backup_tmp = _write_synced(
            CONFIG_DIR, f".{CONFIG_FILE.name}.bak.", previous)
    except OSError:
        return
    try:
        os.replace(backup_tmp, CONFIG_FILE.with_suffix(".toml.bak"))
    except OSError:
        backup_tmp.unlink(missing_ok=True)


def save_config(config: AppConfig) -> None:
    """Atomically persist the config and keep the previous file as backup.

    Sync the new content to a unique temporary file before replacing
    the primary. A readable primary can become the backup. If the
    primary is unreadable, preserve the existing backup for recovery.
    """
    with _SAVE_LOCK:
        data = _config_to_toml(config).encode("utf-8")
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        tmp = _write_synced(CONFIG_DIR, f".{CONFIG_FILE.name}.", data)
        try:
            _backup_current_config()
            os.replace(tmp, CONFIG_FILE)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        _fsync_directory(CONFIG_DIR)


# ─── User Profiles ───────────────────────────────────────────────────────────

from nvbroadcast.core.constants import PROFILES_DIR


def list_profiles() -> list[str]:
    """List available user profile names."""
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(
        p.stem for p in PROFILES_DIR.glob("*.toml")
    )


def save_profile(name: str, config: AppConfig) -> Path:
    """Save current config as a named profile."""
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(c for c in name if c.isalnum() or c in " _-").strip()
    filepath = PROFILES_DIR / f"{safe_name}.toml"
    filepath.write_text(_config_to_toml(config))
    return filepath


def load_profile(name: str) -> AppConfig | None:
    """Load a named profile. Returns None if not found."""
    filepath = PROFILES_DIR / f"{name}.toml"
    if not filepath.exists():
        return None
    try:
        return _load_from_toml(filepath)
    except Exception:
        return None


def delete_profile(name: str) -> bool:
    """Delete a named profile."""
    filepath = PROFILES_DIR / f"{name}.toml"
    if filepath.exists():
        filepath.unlink()
        return True
    return False


def get_builtin_profiles() -> dict[str, dict]:
    """Built-in preset profiles for common use cases."""
    return {
        "Meeting": {
            "description": "Clean look for video calls",
            "background_removal": True,
            "background_mode": "blur",
            "blur_intensity": 0.6,
            "eye_contact": True,
            "eye_contact_intensity": 0.35,
            "relighting": True,
            "relighting_intensity": 0.6,
            "beauty_enabled": True,
            "beauty_preset": "natural",
        },
        "Streaming": {
            "description": "Professional broadcast look",
            "background_removal": True,
            "background_mode": "blur",
            "blur_intensity": 0.8,
            "eye_contact": False,
            "relighting": True,
            "relighting_intensity": 0.7,
            "beauty_enabled": True,
            "beauty_preset": "broadcast",
        },
        "Presentation": {
            "description": "Minimal processing, max performance",
            "background_removal": True,
            "background_mode": "blur",
            "blur_intensity": 0.5,
            "eye_contact": True,
            "eye_contact_intensity": 0.3,
            "relighting": False,
            "beauty_enabled": False,
        },
        "Gaming": {
            "description": "Low overhead, background only",
            "background_removal": True,
            "background_mode": "replace",
            "eye_contact": False,
            "relighting": False,
            "beauty_enabled": False,
        },
        "Clean": {
            "description": "Everything off — passthrough",
            "background_removal": False,
            "eye_contact": False,
            "relighting": False,
            "beauty_enabled": False,
        },
    }


def apply_builtin_profile(config: AppConfig, name: str) -> bool:
    """Apply a built-in profile to the config."""
    profiles = get_builtin_profiles()
    if name not in profiles:
        return False
    p = profiles[name]
    config.video.background_removal = p.get("background_removal", False)
    config.video.background_mode = p.get("background_mode", "blur")
    config.video.blur_intensity = p.get("blur_intensity", 0.7)
    config.video.eye_contact = p.get("eye_contact", False)
    config.video.eye_contact_intensity = p.get("eye_contact_intensity", 0.7)
    config.video.relighting = p.get("relighting", False)
    config.video.relighting_intensity = p.get("relighting_intensity", 0.5)
    config.video.beauty.enabled = p.get("beauty_enabled", False)
    if "beauty_preset" in p:
        config.video.beauty.preset = p["beauty_preset"]
    return True


def detect_system_capabilities(device_id: int = 0, *, probe_cuda: bool = True) -> dict:
    """Detect system hardware and recommend the best configuration."""
    import os
    from nvbroadcast.core.gpu import detect_gpus
    from nvbroadcast.core.platform import (
        IS_ARM64,
        IS_LINUX,
        IS_MACOS,
        has_cuda_inference_runtime,
        supports_linux_gpu_stack,
    )

    caps = {
        "cpu_cores": os.cpu_count() or 4,
        "gpu_name": "Unknown",
        "gpu_vram_mb": 0,
        "has_nvidia": False,
        "has_apple_silicon": False,
        "has_linux_arm64": False,
        "has_gl_compositor": False,
        "has_cupy": False,
        "recommended_mode": "auto",
        "recommended_resolved_mode": "cpu_quality",
    }

    if IS_MACOS:
        # Detect Apple Silicon
        import platform as _pf
        caps["gpu_name"] = f"Apple {_pf.processor() or 'Silicon'}"
        caps["has_apple_silicon"] = _pf.machine() == "arm64"
        caps["recommended_resolved_mode"] = "cpu_quality"
        return caps

    if IS_LINUX and IS_ARM64:
        caps["has_linux_arm64"] = True
        caps["gpu_name"] = "Linux ARM64"
        caps["recommended_resolved_mode"] = "cpu_quality"

    # GPU detection uses nvidia-smi when available and the CUDA driver API in
    # sandboxes where the host executable is intentionally not exposed.
    if supports_linux_gpu_stack():
        gpus = detect_gpus()
        if gpus:
            gpu = next(
                (candidate for candidate in gpus if candidate.index == device_id),
                gpus[0],
            )
            caps["gpu_name"] = gpu.name
            caps["gpu_vram_mb"] = gpu.memory_total_mb
            caps["has_nvidia"] = True

    # GStreamer GL
    try:
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        Gst.init([])
        caps["has_gl_compositor"] = all(
            Gst.ElementFactory.find(e) is not None
            for e in ["glvideomixer", "glupload", "gldownload"]
        )
    except Exception:
        pass

    # Complete CUDA mode runtime: CuPy compositing plus ONNX CUDA inference.
    if probe_cuda and supports_linux_gpu_stack():
        try:
            import cupy  # noqa: F401
            caps["has_cupy"] = has_cuda_inference_runtime(device_id)
        except ImportError:
            pass

    # Auto-recommend based on hardware
    if caps["has_nvidia"]:
        if caps["has_cupy"]:
            caps["recommended_resolved_mode"] = "gpu_cuda_best"
        elif caps["has_gl_compositor"]:
            caps["recommended_resolved_mode"] = "gpu_balanced"
        elif caps["gpu_vram_mb"] >= 4096:
            caps["recommended_resolved_mode"] = "gpu_balanced"  # Can install GL
        else:
            caps["recommended_resolved_mode"] = "cpu_quality"
    elif caps["cpu_cores"] >= 8:
        caps["recommended_resolved_mode"] = "cpu_quality"
    elif caps["cpu_cores"] >= 4:
        caps["recommended_resolved_mode"] = "cpu_light"
    else:
        caps["recommended_resolved_mode"] = "low_end"

    return caps


def detect_compositing_backends(device_id: int = 0) -> dict[str, bool]:
    """Detect which compositing backends are available on this system."""
    available = {"cpu": True}

    # Check complete CUDA mode runtime: CuPy compositing plus ONNX CUDA inference.
    from nvbroadcast.core.platform import has_cuda_inference_runtime, supports_linux_gpu_stack
    if supports_linux_gpu_stack():
        try:
            import cupy  # noqa: F401
            available["cupy"] = has_cuda_inference_runtime(device_id)
        except ImportError:
            available["cupy"] = False
    else:
        available["cupy"] = False

    # "gstreamer_gl" is a legacy config value that never built a GL pipeline;
    # it resolves to CuPy compositing when available, else CPU — so it is
    # always usable.
    available["gstreamer_gl"] = True

    return available


def apply_performance_profile(config: AppConfig, profile_name: str) -> None:
    """Apply a performance profile to the config."""
    if profile_name not in PERFORMANCE_PROFILES:
        return
    p = PERFORMANCE_PROFILES[profile_name]
    config.performance_profile = profile_name
    config.video.edge.dilate_size = p["edge_dilate"]
    config.video.edge.blur_size = p["edge_blur"]
    config.video.edge.sigmoid_strength = p["edge_sigmoid"]
