# NVIDIA Broadcast for Linux
# Copyright (c) 2026 doczeus (https://github.com/Hkshoonya)
# Licensed under GPL-3.0-or-later - see LICENSE file
# Original author: doczeus | AI Powered
#
"""Isolated Linux audio service for the processed virtual microphone."""

import argparse
import base64
import json
import os
import signal
import socket
import sys
import threading
import time

from nvbroadcast.audio.pipeline import AudioPipeline, _INTENSITY_PACKET
from nvbroadcast.audio.virtual_mic import create_virtual_mic, pulse_capture_source_available
from nvbroadcast.audio.voice_fx import VoiceFXSettings


def _decode_state(payload: str) -> dict:
    raw = base64.urlsafe_b64decode(payload.encode("ascii"))
    return json.loads(raw.decode("utf-8"))


def _build_pipeline(state: dict) -> AudioPipeline:
    pipeline = AudioPipeline(manage_virtual_mic=False, use_helper_process=False, poll_pulse_bus=True)
    pipeline.configure(
        mic_device=state.get("mic_device", ""),
        sample_rate=int(state.get("sample_rate", 48000)),
    )
    # Power Save is camera-only. A dormant virtual microphone can make some
    # Pulse/PipeWire clients retain a multi-second capture buffer after resume.
    pipeline.auto_idle = False
    # Engine preference must be set before `enabled` — enabling triggers
    # initialization, which chooses the engine.
    pipeline.effects.engine = str(state.get("noise_engine", "auto"))
    pipeline.effects.enabled = bool(state.get("noise_removal", False))
    pipeline.effects.intensity = float(state.get("noise_intensity", 1.0))
    pipeline.voice_fx.enabled = bool(state.get("voice_fx_enabled", False))
    pipeline.voice_fx.use_gpu = bool(state.get("voice_fx_use_gpu", True))

    settings = state.get("voice_fx_settings", {})
    pipeline.voice_fx.settings = VoiceFXSettings(
        bass_boost=float(settings.get("bass_boost", 0.0)),
        treble=float(settings.get("treble", 0.0)),
        warmth=float(settings.get("warmth", 0.0)),
        compression=float(settings.get("compression", 0.0)),
        gate_threshold=float(settings.get("gate_threshold", 0.0)),
        gain=float(settings.get("gain", 0.0)),
    )
    pipeline.build()
    return pipeline


def _start_ready(pipeline, stop_event, requested):
    if not requested():
        return False
    pipeline.start()
    if not pipeline._running or not pipeline.uses_pulse_transport:
        return pipeline._running

    deadline = time.monotonic() + 4.0
    while requested() and not pipeline.pulse_transport_failed():
        if pipeline.pulse_transport_ready():
            return True
        if time.monotonic() >= deadline or stop_event.wait(0.2):
            break
    return False


def _read_intensity(control: socket.socket) -> float | None:
    """Return the latest valid update without delaying the recovery loop."""
    intensity = None
    for _ in range(16):
        try:
            update = control.recv(_INTENSITY_PACKET.size + 1, socket.MSG_DONTWAIT)
        except OSError:
            break
        if len(update) == _INTENSITY_PACKET.size:
            (value,) = _INTENSITY_PACKET.unpack(update)
            if 0 <= value <= 1:
                intensity = value
    return intensity


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the isolated nvbroadcast audio worker")
    parser.add_argument("--state-b64", required=True, help="Base64-encoded JSON pipeline state")
    parser.add_argument("--intensity-fd", type=int, help=argparse.SUPPRESS)
    parser.add_argument(
        "--parent-pid",
        type=int,
        default=0,
        help="PID of the parent NV Broadcast app process",
    )
    args = parser.parse_args(argv)

    stop_event = threading.Event()

    def _handle_signal(_signum, _frame):
        stop_event.set()

    def requested():
        return not stop_event.is_set() and (not args.parent_pid or os.getppid() == args.parent_pid)

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    state = _decode_state(args.state_b64)
    selected_source = state.get("mic_device", "")
    retry_delay = 0.5

    control = None
    pipeline = None
    try:
        if args.intensity_fd is not None:
            try:
                control = socket.socket(fileno=args.intensity_fd)
                control.set_inheritable(False)
            except OSError:
                if control is not None:
                    control.close()
                    control = None
        try:
            pipeline = _build_pipeline(state)
        except Exception as exc:
            print(f"[NV Broadcast] Audio helper could not build capture: {exc}", file=sys.stderr, flush=True)
            return 1
        if pipeline.uses_pulse_transport and selected_source.isdigit():
            print("[NV Broadcast] Select the microphone again to replace its saved Pulse ID", file=sys.stderr, flush=True)
            return 1
        ready = _start_ready(pipeline, stop_event, requested)
        if not requested():
            return 0
        if not ready:
            if not pipeline.uses_pulse_transport:
                return 1
            print("[NV Broadcast] Pulse audio unavailable at startup; waiting to recover", flush=True)
            pipeline.stop()
        retry_at = time.monotonic() + retry_delay

        while not stop_event.wait(0.2) and requested():
            if control is not None:
                intensity = _read_intensity(control)
                if intensity is not None:
                    pipeline.effects.intensity = intensity
            if ready:
                if pipeline.pulse_transport_failed():
                    print("[NV Broadcast] Pulse audio disconnected; waiting to recover", flush=True)
                    pipeline.stop()
                    ready = False
                    retry_at = time.monotonic() + retry_delay
                continue

            if time.monotonic() < retry_at:
                continue
            # A reconnected server can precede the selected device. Wait for
            # that device so a rebuild cannot use an unrelated default mic.
            if (pulse_capture_source_available(selected_source) and requested()
                    and create_virtual_mic(should_continue=requested) and requested()):
                try:
                    pipeline.build()
                except Exception as exc:
                    print(f"[NV Broadcast] Audio helper could not rebuild capture: {exc}", file=sys.stderr, flush=True)
                    return 1
                ready = _start_ready(pipeline, stop_event, requested)
                if not ready:
                    pipeline.stop()
            if not requested():
                break
            if ready:
                print("[NV Broadcast] Pulse audio recovered", flush=True)
                retry_delay = 0.5
            else:
                retry_delay = min(retry_delay * 2, 4.0)
                retry_at = time.monotonic() + retry_delay
    finally:
        if control is not None:
            control.close()
        if pipeline is not None:
            pipeline.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
