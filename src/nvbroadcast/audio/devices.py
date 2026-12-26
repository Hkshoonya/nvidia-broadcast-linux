# NVIDIA Broadcast for Linux
# Copyright (c) 2026 doczeus (https://github.com/Hkshoonya)
# Licensed under GPL-3.0-or-later - see LICENSE file
# Original author: doczeus | AI Powered
#
"""Audio device enumeration — list available microphones and speakers."""

import subprocess
import json
from urllib.parse import quote, unquote

from nvbroadcast.audio.virtual_mic import VIRTUAL_MIC_SINK_NAME
from nvbroadcast.core.platform import IS_MACOS


def _coreaudio_devices(device_class: str) -> list[dict]:
    """Read only the CoreAudio provider, preserving its persistent IDs."""
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init([])
    entries = []
    try:
        provider = Gst.DeviceProviderFactory.get_by_name("osxaudiodeviceprovider")
        if provider is None:
            return []
        # get_devices probes a stopped provider without starting a stream or
        # installing a device-change watcher that needs later teardown.
        for device in provider.get_devices() or []:
            if device.get_device_class() != device_class:
                continue
            device_id = device.get_property("device-id")
            if not isinstance(device_id, int) or not 0 < device_id <= 2147483647:
                continue
            props = device.get_properties()
            unique_id = props.get_string("unique-id") if props is not None else None
            token = (f"coreaudio:uid:{quote(unique_id, safe='')}" if unique_id
                     else f"coreaudio:id:{device_id}")
            entries.append({
                "name": device.get_display_name(), "device": token,
                "device_id": device_id,
            })
    except Exception:
        # A denied microphone permission or missing plugin leaves the native
        # default choice available; starting capture reports the actual error.
        return []
    return entries


def resolve_coreaudio_device(device: str, device_class: str = "Audio/Source") -> int:
    """Resolve a saved selection to CoreAudio's current integer device ID.

    Zero selects the OS default only when no explicit selection was saved.
    Persistent IDs survive reconnects; stale IDs never substitute a default.
    """
    if not device:
        return 0
    numeric_id = device.removeprefix("coreaudio:id:")
    for entry in _coreaudio_devices(device_class):
        token = entry["device"]
        if device == token:
            return entry["device_id"]
        if device.startswith("coreaudio:uid:") and token.startswith("coreaudio:uid:"):
            if unquote(device[14:]) == unquote(token[14:]):
                return entry["device_id"]
        if numeric_id.isascii() and numeric_id.isdigit() and int(numeric_id) == entry["device_id"]:
            return entry["device_id"]
    label = "microphone" if device_class == "Audio/Source" else "speaker"
    raise ValueError(f"Selected {label} is unavailable")


def _dedupe_devices(entries: list[dict[str, str]]) -> list[dict[str, str]]:
    """Preserve order while removing duplicate device/name pairs."""
    seen: set[tuple[str, str]] = set()
    deduped: list[dict[str, str]] = []
    for entry in entries:
        key = (entry.get("device", ""), entry.get("name", ""))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(entry)
    return deduped


def _pw_nodes() -> list[dict]:
    try:
        result = subprocess.run(
            ["pw-dump"], capture_output=True, text=True, timeout=5
        )
        return json.loads(result.stdout)
    except Exception:
        return []


def _pactl_short(kind: str) -> list[tuple[str, str]]:
    """Return `(index, name)` pairs from `pactl list <kind> short`."""
    try:
        result = subprocess.run(
            ["pactl", "list", kind, "short"],
            capture_output=True, text=True, timeout=5,
        )
    except Exception:
        return []

    entries: list[tuple[str, str]] = []
    for line in result.stdout.strip().splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            entries.append((parts[0], parts[1]))
    return entries


def _pulse_source_labels() -> list[tuple[str, str]]:
    """Return stable Pulse source names and their user-facing descriptions."""
    try:
        result = subprocess.run(
            ["pactl", "--format=json", "list", "sources"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        sources = json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        sources = None
    if not isinstance(sources, list):
        return [(name, "") for _, name in _pactl_short("sources")]

    entries = []
    for source in sources:
        if not isinstance(source, dict):
            continue
        name = source.get("name")
        if isinstance(name, str) and name:
            description = source.get("description")
            entries.append((name, description.strip() if isinstance(description, str) else ""))
    return entries


def source_plug_state(source: str = "") -> str:
    """Report whether a Pulse/PipeWire source's jack has something plugged in.

    Returns "unplugged" when the source's active port reports "not
    available" (an empty jack), "plugged" when it reports "available", and
    "" when this cannot be known (macOS, a source without jack detection,
    pactl missing). An empty `source` means the default source.
    """
    if IS_MACOS:
        return ""
    try:
        if not source:
            result = subprocess.run(
                ["pactl", "get-default-source"],
                capture_output=True, text=True, timeout=2,
            )
            source = result.stdout.strip()
        if not source:
            return ""
        result = subprocess.run(
            ["pactl", "--format=json", "list", "sources"],
            capture_output=True, text=True, timeout=2, check=True,
        )
        sources = json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return ""
    if not isinstance(sources, list):
        return ""
    for entry in sources:
        if not isinstance(entry, dict) or entry.get("name") != source:
            continue
        active = entry.get("active_port")
        for port in entry.get("ports") or []:
            if isinstance(port, dict) and port.get("name") == active:
                availability = port.get("availability")
                if availability == "not available":
                    return "unplugged"
                if availability == "available":
                    return "plugged"
        return ""
    return ""


def default_speaker_device() -> str:
    """Return the current default speaker sink identifier, if available."""
    if IS_MACOS:
        return ""  # osxaudiosink device=0 follows the actual OS default.
    try:
        result = subprocess.run(
            ["pactl", "info"],
            capture_output=True, text=True, timeout=5,
        )
        for line in result.stdout.splitlines():
            if line.startswith("Default Sink:"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass

    speakers = list_speakers()
    if speakers:
        return speakers[0].get("device", "")
    return ""


def list_microphones() -> list[dict[str, str]]:
    """List available microphone devices via the native audio backend.

    Returns list of {"name": "Display Name", "device": "device_id"}.
    """
    if IS_MACOS:
        mics = _dedupe_devices([
            {"name": entry["name"], "device": entry["device"]}
            for entry in _coreaudio_devices("Audio/Source")
        ])
        return mics or [{"name": "Default Microphone", "device": ""}]
    mics = []

    # Try PipeWire first (pw-dump)
    try:
        for node in _pw_nodes():
            if node.get("type") != "PipeWire:Interface:Node":
                continue
            props = node.get("info", {}).get("props", {})
            media_class = props.get("media.class", "")
            if media_class in ("Audio/Source", "Audio/Source/Virtual"):
                name = props.get("node.description", props.get("node.name", "Unknown"))
                device_id = props.get("node.name", str(node.get("id", "")))
                # Skip our own virtual mic
                if "nvbroadcast" in name.lower() or device_id == "nvbroadcast_mic":
                    continue
                mics.append({"name": name, "device": device_id})
    except Exception:
        pass

    if not mics:
        for device_id, description in _pulse_source_labels():
            if "monitor" not in device_id.lower() and device_id != "nvbroadcast_mic":
                name = description or device_id.replace(".", " ").replace("_", " ")
                mics.append({"name": name, "device": device_id})

    mics = _dedupe_devices(mics)
    if not mics:
        mics.append({"name": "Default Microphone", "device": ""})

    return mics


def list_speakers() -> list[dict[str, str]]:
    """List available speaker/output devices via the native audio backend."""
    if IS_MACOS:
        speakers = _dedupe_devices([
            {"name": entry["name"], "device": entry["device"]}
            for entry in _coreaudio_devices("Audio/Sink")
        ])
        return speakers or [{"name": "Default Speaker", "device": ""}]
    speakers = []

    # Try PipeWire first
    try:
        for node in _pw_nodes():
            if node.get("type") != "PipeWire:Interface:Node":
                continue
            props = node.get("info", {}).get("props", {})
            media_class = props.get("media.class", "")
            if media_class in ("Audio/Sink", "Audio/Sink/Virtual"):
                name = props.get("node.description", props.get("node.name", "Unknown"))
                device_id = props.get("node.name", str(node.get("id", "")))
                if device_id == VIRTUAL_MIC_SINK_NAME or "nvbroadcast" in name.lower():
                    continue
                speakers.append({"name": name, "device": device_id})
    except Exception:
        pass

    # Fallback: pactl
    if not speakers:
        try:
            result = subprocess.run(
                ["pactl", "list", "sinks", "short"],
                capture_output=True, text=True, timeout=5
            )
            for line in result.stdout.strip().split("\n"):
                parts = line.split("\t")
                if len(parts) >= 2:
                    device_id = parts[1]
                    if device_id == VIRTUAL_MIC_SINK_NAME or "nvbroadcast" in device_id.lower():
                        continue
                    name = device_id.replace(".", " ").replace("_", " ")
                    speakers.append({"name": name, "device": device_id})
        except Exception:
            pass

    speakers = _dedupe_devices(speakers)
    if not speakers:
        speakers.append({"name": "Default Speaker", "device": ""})

    return speakers


def resolve_pipewire_target(device: str) -> str:
    """Resolve a saved audio device selection to a PipeWire target-object."""
    if not device:
        return ""
    for node in _pw_nodes():
        if node.get("type") != "PipeWire:Interface:Node":
            continue
        props = node.get("info", {}).get("props", {})
        if str(node.get("id", "")) == device:
            return props.get("node.name", device)
        if props.get("node.name") == device:
            return device
    return device


def resolve_pulse_source_name(device: str) -> str:
    """Map a saved Pulse source ID, using the probed default if it is stale."""
    if device.isdigit():
        for source_id, source_name in _pactl_short("sources"):
            if source_id == device:
                return source_name
        return ""
    return device


def resolve_pulse_sink_name(device: str) -> str:
    """Map a saved Pulse sink ID, omitting a stale selection."""
    if device.isdigit():
        for sink_id, sink_name in _pactl_short("sinks"):
            if sink_id == device:
                return sink_name
        return ""
    return device


def resolve_speaker_sink(device: str) -> str:
    """Resolve a speaker selection to a concrete sink target."""
    resolved = device or default_speaker_device()
    return resolve_pipewire_target(resolved)


def resolve_speaker_monitor_name(device: str) -> str:
    """Resolve a speaker sink selection to its monitor source name."""
    target = resolve_pulse_sink_name(resolve_speaker_sink(device))
    if not target:
        return ""

    monitor_name = f"{target}.monitor"
    for _source_id, source_name in _pactl_short("sources"):
        if source_name == monitor_name:
            return source_name
    return monitor_name


def resolve_speaker_monitor(device: str) -> str:
    """Resolve a speaker sink selection to its monitor source name."""
    monitor_name = resolve_speaker_monitor_name(device)
    if not monitor_name:
        return ""

    for source_id, source_name in _pactl_short("sources"):
        if source_name == monitor_name:
            return source_id
    return monitor_name
