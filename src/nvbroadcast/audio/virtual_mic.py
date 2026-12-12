# NVIDIA Broadcast for Linux
# Copyright (c) 2026 doczeus (https://github.com/Hkshoonya)
# Licensed under GPL-3.0-or-later - see LICENSE file
# Original author: doczeus | AI Powered
#
"""Virtual microphone management.

Prefers PipeWire's Pulse-compatible virtual sink/source modules because they
behave more reliably with browsers and meeting apps on mainstream Linux
desktops. Falls back to pw-loopback when pactl is not available.
"""

from collections.abc import Callable
import errno
import os
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import time

from nvbroadcast.core.platform import running_in_flatpak


_pw_loopback_process = None
_pulse_sink_module_id: int | None = None
_pulse_source_module_id: int | None = None

VIRTUAL_MIC_SINK_NAME = "nvbroadcast_sink"
VIRTUAL_MIC_SOURCE_NAME = "nvbroadcast_mic"
VIRTUAL_MIC_DESCRIPTION = "nvbroadcast"
VIRTUAL_MIC_INPUT_DESCRIPTION = "nvbroadcast input"
_FLATPAK_PULSE_SOCKET = "/run/flatpak/pulse/native"


def flatpak_pulse_socket_requires_reopen() -> bool:
    """Detect an unlinked, unreachable Pulse socket held by the sandbox mount."""
    if (os.environ.get("PULSE_SERVER") != f"unix:{_FLATPAK_PULSE_SOCKET}"
            or not running_in_flatpak()):
        return False
    try:
        bound_socket = os.stat(_FLATPAK_PULSE_SOCKET)
        # The read-only bind keeps the old inode visible after the host unlinks
        # it. A linked socket can recover during a normal service restart.
        if not stat.S_ISSOCK(bound_socket.st_mode) or bound_socket.st_nlink != 0:
            return False
        # An unlinked socket can still serve clients until its listener exits.
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.setblocking(False)
            return client.connect_ex(_FLATPAK_PULSE_SOCKET) == errno.ECONNREFUSED
    except OSError:
        return False


def _run_pactl(args: list[str]) -> subprocess.CompletedProcess[str]:
    command = ["pactl", *args]
    try:
        return subprocess.run(command, capture_output=True, text=True, check=False, timeout=2)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return subprocess.CompletedProcess(command, 1, "", str(exc))


def _pulse_short(kind: str) -> list[str]:
    result = _run_pactl(["list", kind, "short"])
    if result.returncode != 0:
        return []
    return [line for line in result.stdout.strip().splitlines() if line.strip()]


def pulse_capture_source_available(device: str) -> bool:
    """Wait for an explicit source name, or a server default when requested."""
    if not device:
        result = _run_pactl(["get-default-source"])
        return result.returncode == 0 and bool(result.stdout.strip())
    return any(line.split("\t")[1:2] == [device] for line in _pulse_short("sources"))


def _list_pulse_virtual_modules() -> tuple[list[int], list[int]]:
    """Return Pulse module ids for any existing nvbroadcast sink/source pair."""
    result = _run_pactl(["list", "short", "modules"])
    if result.returncode != 0:
        return [], []

    sink_ids: list[int] = []
    source_ids: list[int] = []
    for line in result.stdout.strip().splitlines():
        parts = line.split("\t", 2)
        if len(parts) < 3:
            continue
        module_id, module_name, args = parts
        try:
            parsed_id = int(module_id)
            options = shlex.split(args)
        except ValueError:
            continue
        if module_name == "module-null-sink" and f"sink_name={VIRTUAL_MIC_SINK_NAME}" in options:
            sink_ids.append(parsed_id)
        elif (module_name == "module-remap-source"
              and f"source_name={VIRTUAL_MIC_SOURCE_NAME}" in options
              and f"master={VIRTUAL_MIC_SINK_NAME}.monitor" in options):
            source_ids.append(parsed_id)
    return sink_ids, source_ids


def _pulse_named_nodes() -> tuple[list[str], list[str]]:
    """Return Pulse source/sink names currently present for the virtual mic."""
    source_names = []
    sink_names = []
    for line in _pulse_short("sources"):
        parts = line.split("\t")
        if len(parts) >= 2 and parts[1] == VIRTUAL_MIC_SOURCE_NAME:
            source_names.append(parts[1])
        elif len(parts) >= 2 and parts[1] == f"{VIRTUAL_MIC_SINK_NAME}.monitor":
            sink_names.append(parts[1])
    for line in _pulse_short("sinks"):
        parts = line.split("\t")
        if len(parts) >= 2 and parts[1] == VIRTUAL_MIC_SINK_NAME:
            sink_names.append(parts[1])
    return source_names, sink_names


def _sync_pulse_virtual_ids() -> bool:
    """Adopt an already-existing single Pulse virtual mic pair."""
    global _pulse_sink_module_id, _pulse_source_module_id

    sink_ids, source_ids = _list_pulse_virtual_modules()
    source_names, sink_names = _pulse_named_nodes()
    if len(sink_ids) == 1 and len(source_ids) == 1 and source_names and sink_names:
        _pulse_sink_module_id = sink_ids[0]
        _pulse_source_module_id = source_ids[0]
        return True
    return False


def _destroy_pulse_virtual_modules(module_ids: list[int]) -> None:
    for module_id in module_ids:
        _run_pactl(["unload-module", str(module_id)])


def virtual_mic_backend() -> str:
    """Return the preferred virtual mic backend available on this system."""
    if shutil.which("pactl") is not None:
        return "pulse"
    if shutil.which("pw-loopback") is not None:
        return "pw-loopback"
    return ""


def has_virtual_mic_backend() -> bool:
    """Return whether any supported virtual mic backend is available."""
    return bool(virtual_mic_backend())


def virtual_mic_sink_name() -> str:
    """Return the sink node name that receives processed audio."""
    return VIRTUAL_MIC_SINK_NAME


def _pulse_virtual_mic_active() -> bool:
    source_names, sink_names = _pulse_named_nodes()
    return bool(source_names and sink_names)


def _create_pulse_virtual_mic(should_continue: Callable[[], bool]) -> bool:
    global _pulse_sink_module_id, _pulse_source_module_id

    if _sync_pulse_virtual_ids():
        return True
    sink_ids, source_ids = _list_pulse_virtual_modules()
    for module_id in dict.fromkeys(source_ids + sink_ids):
        if not should_continue():
            return False
        _run_pactl(["unload-module", str(module_id)])

    _pulse_sink_module_id = None
    _pulse_source_module_id = None

    if not should_continue():
        return False
    sink = _run_pactl(
        [
            "load-module",
            "module-null-sink",
            f"sink_name={VIRTUAL_MIC_SINK_NAME}",
            # pactl joins arguments before Pulse parses the module options,
            # then Pulse parses this value again as a property list. Preserve
            # both layers of quotes so the space is part of the description.
            f"sink_properties='device.description=\"{VIRTUAL_MIC_INPUT_DESCRIPTION}\"'",
            "rate=48000",
            "channels=2",
            "channel_map=front-left,front-right",
        ]
    )
    if sink.returncode != 0:
        print(f"[NV Broadcast] Failed to create Pulse virtual sink: {sink.stderr.strip()}")
        return False

    try:
        _pulse_sink_module_id = int(sink.stdout.strip())
    except ValueError:
        print("[NV Broadcast] Pulse sink module returned an invalid id")
        return False

    if not should_continue():
        return False
    source = _run_pactl(
        [
            "load-module",
            "module-remap-source",
            f"master={VIRTUAL_MIC_SINK_NAME}.monitor",
            f"source_name={VIRTUAL_MIC_SOURCE_NAME}",
            f"source_properties=device.description={VIRTUAL_MIC_DESCRIPTION}",
            "channels=2",
            "master_channel_map=front-left,front-right",
            "channel_map=front-left,front-right",
        ]
    )
    if source.returncode != 0:
        print(f"[NV Broadcast] Failed to create Pulse virtual source: {source.stderr.strip()}")
        if should_continue():
            _destroy_pulse_virtual_mic()
        return False

    try:
        _pulse_source_module_id = int(source.stdout.strip())
    except ValueError:
        print("[NV Broadcast] Pulse source module returned an invalid id")
        if should_continue():
            _destroy_pulse_virtual_mic()
        return False

    time.sleep(0.1)
    print("[NV Broadcast] Virtual microphone created (pulse)")
    return True


def _destroy_pulse_virtual_mic():
    global _pulse_sink_module_id, _pulse_source_module_id

    sink_ids, source_ids = _list_pulse_virtual_modules()
    # Use the current inventory because the server can recycle cached IDs.
    # It can still restart between the list and the separate unload commands.
    module_ids = list(dict.fromkeys(source_ids + sink_ids))
    _destroy_pulse_virtual_modules(module_ids)
    _pulse_source_module_id = None
    _pulse_sink_module_id = None


def _create_pw_loopback_virtual_mic() -> bool:
    global _pw_loopback_process

    if _pw_loopback_process is not None and _pw_loopback_process.poll() is None:
        return True
    _pw_loopback_process = None

    try:
        _pw_loopback_process = subprocess.Popen(
            [
                "pw-loopback",
                "-c",
                "2",
                "-m",
                "[ FL, FR ]",
                "--capture-props",
                'media.class=Audio/Sink/Virtual '
                f'node.name={VIRTUAL_MIC_SINK_NAME} '
                f'node.description="{VIRTUAL_MIC_INPUT_DESCRIPTION}"',
                "--playback-props",
                'media.class=Audio/Source '
                f'node.name={VIRTUAL_MIC_SOURCE_NAME} '
                f'node.description="{VIRTUAL_MIC_DESCRIPTION}"',
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.1)
        if _pw_loopback_process.poll() is not None:
            _pw_loopback_process = None
            print("[NV Broadcast] Failed to create pw-loopback virtual microphone")
            return False
        print("[NV Broadcast] Virtual microphone created (pw-loopback)")
        return True
    except FileNotFoundError:
        print("[NV Broadcast] pw-loopback not found. Install pipewire.")
        return False
    except Exception as e:
        print(f"[NV Broadcast] Failed to create pw-loopback virtual mic: {e}")
        return False


def create_virtual_mic(*, should_continue: Callable[[], bool] = lambda: True) -> bool:
    """Create the virtual microphone source/sink pair."""
    backend = virtual_mic_backend()
    if backend == "pulse":
        return _create_pulse_virtual_mic(should_continue)
    if backend == "pw-loopback":
        return _create_pw_loopback_virtual_mic()
    print("[NV Broadcast] No supported virtual mic backend found")
    return False


def destroy_virtual_mic():
    """Remove the virtual microphone."""
    global _pw_loopback_process

    if virtual_mic_backend() == "pulse":
        sink_ids, source_ids = _list_pulse_virtual_modules()
        if _pulse_sink_module_id is not None or _pulse_source_module_id is not None or sink_ids or source_ids:
            _destroy_pulse_virtual_mic()
            print("[NV Broadcast] Virtual microphone removed")
            return

    # If we created Pulse modules in this process, unload them directly.
    # Avoid probing pactl first here; teardown should be deterministic and
    # should not depend on a live source query succeeding.
    if _pw_loopback_process is not None:
        if _pw_loopback_process.poll() is None:
            _pw_loopback_process.send_signal(signal.SIGTERM)
            _pw_loopback_process.wait(timeout=5)
        _pw_loopback_process = None
        print("[NV Broadcast] Virtual microphone removed")


def is_virtual_mic_active() -> bool:
    """Check if the virtual microphone is running."""
    return _pulse_virtual_mic_active() or (
        _pw_loopback_process is not None and _pw_loopback_process.poll() is None
    )


def list_audio_devices() -> list[dict[str, str]]:
    """List available audio input devices via PipeWire."""
    devices = []
    try:
        result = subprocess.run(
            ["pw-cli", "list-objects", "Node"],
            capture_output=True,
            text=True,
        )
        current = {}
        for line in result.stdout.split("\n"):
            line = line.strip()
            if "id " in line and "type PipeWire:Interface:Node" in line:
                if current.get("name") and current.get("class") == "Audio/Source":
                    devices.append(current)
                current = {}
            elif "node.name" in line:
                parts = line.split("=", 1)
                if len(parts) == 2:
                    current["device"] = parts[1].strip().strip('"')
            elif "node.description" in line:
                parts = line.split("=", 1)
                if len(parts) == 2:
                    current["name"] = parts[1].strip().strip('"')
            elif "media.class" in line:
                parts = line.split("=", 1)
                if len(parts) == 2:
                    current["class"] = parts[1].strip().strip('"')

        if current.get("name") and current.get("class") == "Audio/Source":
            devices.append(current)
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass

    return devices
