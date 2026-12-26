# NVIDIA Broadcast for Linux
# Copyright (c) 2026 doczeus (https://github.com/Hkshoonya)
# Licensed under GPL-3.0-or-later - see LICENSE file
# Original author: doczeus | AI Powered
#
"""Audio pipeline: mic capture -> denoise -> browser-safe virtual mic output."""

import base64
from contextlib import suppress
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import queue
import signal
import socket
from struct import Struct
import subprocess
import sys
import threading
import time

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst

import numpy as np

from nvbroadcast.audio.effects import AudioEffects
from nvbroadcast.audio.devices import resolve_coreaudio_device, resolve_pulse_source_name
from nvbroadcast.audio.virtual_mic import (
    VIRTUAL_MIC_SOURCE_NAME,
    create_virtual_mic,
    destroy_virtual_mic,
    has_virtual_mic_backend,
    virtual_mic_backend,
    virtual_mic_sink_name,
)
from nvbroadcast.core.platform import IS_LINUX, IS_MACOS

_MAX_CAPTURE_BLOCK_MS = 40
_INTENSITY_PACKET = Struct("!d")


@dataclass(frozen=True)
class _OutputChunk:
    audio: np.ndarray
    queued_ns: int


class AudioPipeline:
    """Real-time microphone denoise pipeline.

    The Linux processed-mic path runs inside a helper process for isolation.
    It still feeds the virtual sink through a dedicated playback client because
    browsers and meeting apps only need the exported source to be conventional
    and stable; the helper process keeps the main UI/video runtime from
    starving the audio transport.
    """

    def __init__(
        self,
        manage_virtual_mic: bool = True,
        use_helper_process: bool | None = None,
        poll_pulse_bus: bool = False,
    ):
        Gst.init([])
        self._pipeline: Gst.Pipeline | None = None
        self._capture_pipeline: Gst.Pipeline | None = None
        self._output_pipeline: Gst.Pipeline | None = None
        self._output_process: subprocess.Popen[bytes] | None = None
        self._helper_process: subprocess.Popen[bytes] | None = None
        self._helper_intensity: socket.socket | None = None
        self._appsrc = None
        self._effects = AudioEffects()
        self._sample_rate = 48000
        self._channels = 1
        self._running = False
        self._mic_device = ""
        self.microphone_reselection_required = False
        self._legacy_pulse_source_names: dict[str, str] = {}
        self._level_monitor = None
        self._voice_fx = None
        self._transcriber_feed = None
        self._uses_loopback_virtual_mic = False
        self._virtual_mic_backend = ""
        self._manage_virtual_mic = manage_virtual_mic
        self._poll_pulse_bus = poll_pulse_bus
        if use_helper_process is None:
            disable_helper = os.getenv("NVBROADCAST_AUDIO_DISABLE_HELPER", "").strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
            use_helper_process = IS_LINUX and has_virtual_mic_backend() and not disable_helper
        self._use_helper_process = bool(use_helper_process)
        self._output_frames_pushed = 0
        self._stereo_scratch: np.ndarray | None = None
        self._output_buffer_queue: queue.Queue[_OutputChunk | None] = queue.Queue(maxsize=64)
        self._output_queue_lock = threading.Lock()
        # Loopback playback already buffers in a pipe and the sound server.
        # Allow brief scheduling jitter without retaining a second long FIFO.
        self._output_queue_max_age_ns = 60_000_000
        self._output_worker: threading.Thread | None = None
        self._stop_output_worker = threading.Event()
        # Keep mic capture active by default. Some Pulse/PipeWire clients lock
        # in a multi-second capture buffer when they open a dormant virtual
        # source and do not renegotiate after the physical mic resumes.
        self.auto_idle = False
        self._audio_idle = False
        self._idle_monitor: threading.Thread | None = None
        self._idle_monitor_stop = threading.Event()
        # Poll cadences; instance attributes so tests can shrink them.
        self._idle_poll_interval_s = 5.0
        self._idle_wake_interval_s = 0.5
        self._debug_audio = os.getenv("NVBROADCAST_AUDIO_DEBUG", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        self._debug_audio_buffers = 0
        self._debug_output_pushes = 0

    @property
    def effects(self) -> AudioEffects:
        return self._effects

    @property
    def level_monitor(self):
        if self._level_monitor is None:
            from nvbroadcast.audio.level_monitor import AudioLevelMonitor

            self._level_monitor = AudioLevelMonitor()
        return self._level_monitor

    @property
    def voice_fx(self):
        if self._voice_fx is None:
            from nvbroadcast.audio.voice_fx import VoiceFX

            self._voice_fx = VoiceFX()
        return self._voice_fx

    @property
    def uses_helper_process(self) -> bool:
        return self._use_helper_process and self._uses_loopback_virtual_mic

    @property
    def uses_pulse_transport(self) -> bool:
        return self._virtual_mic_backend == "pulse"

    def configure(self, mic_device: str = "", sample_rate: int = 48000):
        self._mic_device = mic_device
        self._sample_rate = sample_rate

    def build(self) -> None:
        """Build the audio capture pipeline and output transport."""
        self._uses_loopback_virtual_mic = IS_LINUX and has_virtual_mic_backend()
        self._virtual_mic_backend = virtual_mic_backend() if self._uses_loopback_virtual_mic else ""
        if self.uses_pulse_transport and self._manage_virtual_mic and self._mic_device.isdigit():
            # Cache the first lookup while configuring the parent pipeline.
            # Never translate a recycled source index during a later rebuild.
            numeric_id = self._mic_device
            if numeric_id not in self._legacy_pulse_source_names:
                self._legacy_pulse_source_names[numeric_id] = resolve_pulse_source_name(numeric_id)
            self._mic_device = self._legacy_pulse_source_names[numeric_id] or numeric_id
        self.stop()

        if self.uses_helper_process:
            self._pipeline = None
            self._capture_pipeline = None
            self._output_pipeline = None
            return

        self._capture_pipeline = self._build_capture_pipeline()
        if not self._uses_loopback_virtual_mic:
            self._output_pipeline = self._build_output_pipeline()

        # Preserve the legacy attribute for callers/tests that still expect it.
        self._pipeline = self._capture_pipeline

    def _build_capture_pipeline(self) -> Gst.Pipeline:
        pipeline = Gst.Pipeline.new("nvbroadcast-audio-input")

        # Bigger capture blocks halve per-block Python/queue/pipe overhead
        # (the denoiser still runs its fixed 10ms hops internally). 20ms
        # stays inside the pacat --latency-msec 40 output budget.
        try:
            block_ms = max(5, min(_MAX_CAPTURE_BLOCK_MS, int(
                os.getenv("NVBROADCAST_AUDIO_BLOCK_MS", "20"))))
        except ValueError:
            block_ms = 20

        if IS_MACOS:
            source = Gst.ElementFactory.make("osxaudiosrc", "mic-source")
            if source is None:
                raise RuntimeError("CoreAudio microphone capture is not installed")
            source.set_property("device", resolve_coreaudio_device(self._mic_device))
            source.set_property("latency-time", block_ms * 1000)
            source.set_property("buffer-time", block_ms * 4000)
        elif IS_LINUX and self._virtual_mic_backend == "pulse":
            source = Gst.ElementFactory.make("pulsesrc", "mic-source")
            if self._mic_device:
                source.set_property("device", self._mic_device)
            source.set_property("latency-time", block_ms * 1000)
            source.set_property("buffer-time", block_ms * 4000)
        else:
            source = Gst.ElementFactory.make("pipewiresrc", "mic-source")
            if self._mic_device:
                source.set_property("target-object", self._mic_device)
            source.set_property("do-timestamp", True)
            source.set_property("min-buffers", 2)
            source.set_property("max-buffers", 4)
            block_frames = (self._sample_rate * block_ms) // 1000
            source.set_property(
                "stream-properties",
                Gst.Structure.new_from_string(
                    f"properties,node.latency={block_frames}/{self._sample_rate}"),
            )

        convert_in = Gst.ElementFactory.make("audioconvert", "convert-in")
        resample_in = Gst.ElementFactory.make("audioresample", "resample-in")

        in_caps = Gst.ElementFactory.make("capsfilter", "in-caps")
        in_caps.set_property(
            "caps",
            Gst.Caps.from_string(
                f"audio/x-raw,format=F32LE,rate={self._sample_rate},"
                f"channels={self._channels},layout=interleaved"
            ),
        )

        appsink = Gst.ElementFactory.make("appsink", "audio-sink")
        appsink.set_property("emit-signals", True)
        appsink.set_property("max-buffers", 8)
        appsink.set_property("drop", False)
        appsink.connect("new-sample", self._on_new_sample)

        for el in [source, convert_in, resample_in, in_caps, appsink]:
            pipeline.add(el)

        source.link(convert_in)
        convert_in.link(resample_in)
        resample_in.link(in_caps)
        in_caps.link(appsink)

        if not (self._poll_pulse_bus and self.uses_pulse_transport):
            bus = pipeline.get_bus()
            bus.add_signal_watch()
            bus.connect("message::error", self._on_error)
        return pipeline

    def _build_output_pipeline(self) -> Gst.Pipeline:
        """Output transport; macOS processes without exporting a virtual mic."""
        pipeline = Gst.Pipeline.new("nvbroadcast-audio-output")

        self._appsrc = Gst.ElementFactory.make("appsrc", "audio-src")
        self._appsrc.set_property("is-live", True)
        self._appsrc.set_property("format", Gst.Format.TIME)
        self._appsrc.set_property("do-timestamp", False)
        self._appsrc.set_property("max-buffers", 8)
        self._appsrc.set_property("max-time", 200 * Gst.MSECOND)
        self._appsrc.set_property("block", True)
        self._appsrc.set_property(
            "caps",
            Gst.Caps.from_string(
                f"audio/x-raw,format=F32LE,rate={self._sample_rate},"
                f"channels={self._channels},layout=interleaved"
            ),
        )

        convert_out = Gst.ElementFactory.make("audioconvert", "convert-out")
        out_caps = Gst.ElementFactory.make("capsfilter", "out-caps")
        out_caps.set_property(
            "caps",
            Gst.Caps.from_string(
                f"audio/x-raw,format=F32LE,rate={self._sample_rate},"
                f"channels={self._channels},layout=interleaved"
            ),
        )

        # macOS has no managed virtual microphone backend. Keep processing and
        # levels usable without sending the live microphone to speakers, which
        # would cause feedback. Explicit Mic Test playback uses CoreAudio.
        sink = Gst.ElementFactory.make("fakesink" if IS_MACOS else "pipewiresink", "mic-output")
        if not IS_MACOS:
            sink.set_property("mode", 2)  # provide
        sink.set_property("sync", False)
        sink.set_property("async", False)
        if not IS_MACOS:
            sink.set_property(
                "stream-properties",
                Gst.Structure.new_from_string(
                    "properties,media.class=Audio/Source/Virtual,"
                    "node.name=nvbroadcast_mic,"
                    'node.description="nvbroadcast"'
                ),
            )

        for el in [self._appsrc, convert_out, out_caps, sink]:
            pipeline.add(el)

        self._appsrc.link(convert_out)
        convert_out.link(out_caps)
        out_caps.link(sink)

        bus = pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message::error", self._on_error)
        return pipeline

    def _on_new_sample(self, appsink):
        """Process one captured chunk through denoise and output transport."""
        sample = appsink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.OK

        buf = sample.get_buffer()
        success, map_info = buf.map(Gst.MapFlags.READ)
        if not success:
            return Gst.FlowReturn.OK

        # Read-only view into the mapped buffer — the map is held for the
        # whole (synchronous) processing chain, so the hot path pays no
        # full-block copy. Only the transcriber retains audio past this
        # callback and gets an owned copy.
        audio = np.frombuffer(map_info.data, dtype=np.float32)
        try:
            if self._transcriber_feed is not None:
                audio = audio.copy()

            if self._level_monitor:
                self._level_monitor.update(audio)

            if self._transcriber_feed:
                try:
                    self._transcriber_feed.feed_audio(audio, self._sample_rate)
                except Exception:
                    pass

            processed = self._effects.process_chunk(audio, self._sample_rate)
            if self._voice_fx and self._voice_fx.enabled:
                processed = self._voice_fx.process_chunk(
                    processed,
                    self._sample_rate,
                    gate_reference=audio,
                )

            if self._uses_loopback_virtual_mic:
                output_state = self._enqueue_output_audio(processed)
            else:
                output_state = self._push_buffer_direct(processed)

            if self._debug_audio and self._debug_audio_buffers < 40:
                self._debug_audio_buffers += 1
                in_rms = float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0
                out_rms = float(np.sqrt(np.mean(np.square(processed)))) if len(processed) else 0.0
                in_peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
                out_peak = float(np.max(np.abs(processed))) if len(processed) else 0.0
                print(
                    "[NVIDIA Broadcast Audio Debug] "
                    f"in_frames={len(audio)} out_frames={len(processed)} "
                    f"in_rms={in_rms:.6f} out_rms={out_rms:.6f} "
                    f"in_peak={in_peak:.6f} out_peak={out_peak:.6f} "
                    f"buf_duration_ms="
                    f"{(buf.duration / Gst.MSECOND) if buf.duration not in (None, Gst.CLOCK_TIME_NONE) else None} "
                    f"output_state={output_state}",
                    flush=True,
                )
        finally:
            buf.unmap(map_info)
        return Gst.FlowReturn.OK

    def _push_buffer_direct(self, processed: np.ndarray):
        """Push one processed chunk to the active output backend."""
        process = self._output_process
        if process is not None:
            returncode = process.poll()
            if returncode is not None:
                return f"process-exited={returncode}"
            stdin = process.stdin
            if stdin is None:
                return "no-process-stdin"
            mono = processed.astype(np.float32, copy=False)
            n = len(mono)
            stereo = self._stereo_scratch
            if stereo is None or len(stereo) < 2 * n:
                stereo = np.empty(max(2 * n, 4096), dtype=np.float32)
                self._stereo_scratch = stereo
            stereo[0:2 * n:2] = mono
            stereo[1:2 * n:2] = mono
            payload = memoryview(stereo)[:2 * n].cast("B")
            remaining = payload
            try:
                while remaining:
                    written = stdin.write(remaining)
                    if not written:
                        raise BrokenPipeError("playback pipe made no progress")
                    remaining = remaining[written:]
                return f"wrote={payload.nbytes}"
            except (OSError, ValueError) as exc:
                if remaining.nbytes % (2 * mono.itemsize):
                    # Retire a pipe containing an unfinished stereo frame
                    # before a following block can write to it.
                    process.stdin = None
                    try:
                        stdin.close()
                    except OSError:
                        pass
                return f"write-failed={exc.__class__.__name__}"

        if self._appsrc is None:
            return "no-output"

        payload = processed.astype(np.float32, copy=False).tobytes()
        new_buf = Gst.Buffer.new_allocate(None, len(payload), None)
        new_buf.fill(0, payload)
        frame_count = len(processed)
        duration = Gst.util_uint64_scale(frame_count, Gst.SECOND, self._sample_rate)
        new_buf.pts = Gst.util_uint64_scale(self._output_frames_pushed, Gst.SECOND, self._sample_rate)
        new_buf.dts = new_buf.pts
        new_buf.duration = duration
        self._output_frames_pushed += frame_count
        return self._appsrc.emit("push-buffer", new_buf)

    def _enqueue_output_audio(self, processed: np.ndarray) -> str:
        """Queue processed audio for the dedicated output worker.

        The worker consumes asynchronously, so the queued chunk must own its
        data — a view into GStreamer-mapped memory would dangle after unmap.
        The denoiser already returns owned copies; only pass-through views
        (effects off) and voice-FX scratch outputs still need the copy.
        """
        if (processed.dtype == np.float32 and processed.flags.owndata
                and not (self._voice_fx and self._voice_fx.enabled)):
            audio = processed
        else:
            audio = np.array(processed, dtype=np.float32)
        # A stalled playback client must not make capture wait for room or
        # reject the newest output while preserving a delayed FIFO forever.
        with self._output_queue_lock:
            if self._stop_output_worker.is_set():
                return "stopped"
            chunk = _OutputChunk(audio, time.monotonic_ns())
            try:
                self._output_buffer_queue.put_nowait(chunk)
            except queue.Full:
                try:
                    self._output_buffer_queue.get_nowait()
                except queue.Empty:
                    pass  # The worker consumed the oldest chunk meanwhile.
                self._output_buffer_queue.put_nowait(chunk)
        return f"queued={self._output_buffer_queue.qsize()}"

    def _fresh_output_audio(self, chunk: _OutputChunk) -> np.ndarray:
        """Discard a block after its residence in the live output FIFO expires."""
        if time.monotonic_ns() - chunk.queued_ns > self._output_queue_max_age_ns:
            return chunk.audio[:0]
        return chunk.audio

    def _start_output_worker(self):
        if self._output_worker is not None and self._output_worker.is_alive():
            return
        self._stop_output_worker.clear()
        self._output_worker = threading.Thread(
            target=self._output_worker_main,
            name="nvbroadcast-audio-output",
            daemon=True,
        )
        self._output_worker.start()

    def _stop_output_worker_sync(self):
        """Stop playback and retire its writer before allowing a restart."""
        self._stop_output_worker.set()
        worker = self._output_worker
        if worker is not None:
            with self._output_queue_lock:
                try:
                    self._output_buffer_queue.put_nowait(None)
                except queue.Full:
                    try:
                        self._output_buffer_queue.get_nowait()
                    except queue.Empty:
                        pass
                    self._output_buffer_queue.put_nowait(None)
        # A writer can be blocked in a full pipe. Terminating the reader
        # releases that write so the worker can observe the stop signal.
        self._stop_output_process()
        if worker is not None:
            worker.join(timeout=2.0)
            if not worker.is_alive():
                self._output_worker = None
        self._clear_output_queue()

    def _clear_output_queue(self):
        with self._output_queue_lock:
            while True:
                try:
                    self._output_buffer_queue.get_nowait()
                except queue.Empty:
                    break

    def _output_worker_main(self):
        while not self._stop_output_worker.is_set():
            try:
                chunk = self._output_buffer_queue.get(timeout=0.1)
            except queue.Empty:
                if self._stop_output_worker.is_set():
                    break
                continue

            if chunk is None or self._stop_output_worker.is_set():
                break

            audio = self._fresh_output_audio(chunk)
            if not len(audio):
                continue
            flow = self._push_buffer_direct(audio)
            if self._debug_audio and self._debug_output_pushes < 40:
                self._debug_output_pushes += 1
                chunk_rms = float(np.sqrt(np.mean(np.square(audio))))
                chunk_peak = float(np.max(np.abs(audio)))
                print(
                    "[NVIDIA Broadcast Audio Debug] "
                    f"worker_push_flow={flow} chunk_rms={chunk_rms:.6f} chunk_peak={chunk_peak:.6f}",
                    flush=True,
                )

    def _start_output_process(self) -> bool:
        # A worker that outlived the stop timeout must finish with its stop
        # event set before another start can create a replacement transport.
        if (self._stop_output_worker.is_set()
                and self._output_worker is not None and self._output_worker.is_alive()):
            return False
        if self._output_process is not None and self._output_process.poll() is None:
            return True

        self._stop_output_process()
        sink_name = virtual_mic_sink_name()
        if self._virtual_mic_backend == "pulse":
            cmd = [
                "pacat",
                "--playback",
                "--raw",
                f"--device={sink_name}",
                "--rate",
                str(self._sample_rate),
                "--format",
                "float32le",
                "--channels",
                "2",
                "--channel-map",
                "front-left,front-right",
                "--process-time-msec",
                "10",
                "--latency-msec",
                "40",
                "--client-name",
                "nvbroadcast",
                "--stream-name",
                "nvbroadcast mic output",
            ]
        elif self._virtual_mic_backend == "pw-loopback":
            cmd = [
                "pw-cat",
                "--playback",
                "--target",
                sink_name,
                "--rate",
                str(self._sample_rate),
                "--channels",
                "2",
                "--channel-map",
                "FL,FR",
                "--format",
                "f32",
                "--latency",
                "40ms",
                "-",
            ]
        else:
            return False

        try:
            self._output_process = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
        except Exception:
            self._output_process = None
            return False

        if IS_LINUX and self._output_process.stdin is not None:
            # Linux may give the playback pipe tens of kilobytes of buffering.
            # One maximum-sized capture block is sufficient for this handoff.
            import fcntl

            fd = self._output_process.stdin.fileno()
            max_frames = (self._sample_rate * _MAX_CAPTURE_BLOCK_MS + 999) // 1000
            max_bytes = max_frames * 2 * np.dtype(np.float32).itemsize
            try:
                if fcntl.fcntl(fd, fcntl.F_GETPIPE_SZ) > max_bytes:
                    fcntl.fcntl(fd, fcntl.F_SETPIPE_SZ, max_bytes)
            except (AttributeError, OSError):
                pass  # Older kernels and confined packages may deny resizing.

        time.sleep(0.1)
        if self._output_process.poll() is not None:
            self._output_process = None
            return False
        return True

    def pulse_transport_failed(self) -> bool:
        """Check the running helper without waiting on the audio server."""
        if not self.uses_pulse_transport:
            return False
        process = self._output_process
        if process is None or process.poll() is not None or process.stdin is None:
            return True
        capture = self._capture_pipeline
        if capture is None:
            return True
        # The helper has no GLib main loop to dispatch the bus signal watch.
        bus = capture.get_bus()
        return bus is not None and bus.pop_filtered(Gst.MessageType.ERROR) is not None

    def pulse_transport_ready(self) -> bool:
        """Require a playing graph connected to the requested capture source."""
        capture = self._capture_pipeline
        if capture is None:
            return False
        result, current, _ = capture.get_state(0)
        if result == Gst.StateChangeReturn.FAILURE or current != Gst.State.PLAYING:
            return False
        source = capture.get_by_name("mic-source")
        connected = source.get_property("current-device") if source is not None else ""
        return bool(connected) and (not self._mic_device or connected == self._mic_device)

    def _iter_helper_pids(self) -> list[int]:
        try:
            result = subprocess.run(
                ["pgrep", "-f", "nvbroadcast.audio.service"],
                capture_output=True,
                text=True,
                check=False,
            )
        except Exception:
            return []

        pids: list[int] = []
        for line in result.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                pid = int(line)
            except ValueError:
                continue
            argv = self._read_process_argv(pid)
            if any(
                argv[index] == "-m"
                and argv[index + 1] == "nvbroadcast.audio.service"
                for index in range(len(argv) - 1)
            ):
                pids.append(pid)
        return pids

    def _read_process_argv(self, pid: int) -> list[str]:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as fh:
                return [
                    arg.decode("utf-8", errors="ignore")
                    for arg in fh.read().split(b"\0")
                    if arg
                ]
        except Exception:
            return []

    def _read_process_cmdline(self, pid: int) -> str:
        return " ".join(self._read_process_argv(pid))

    def _read_process_ppid(self, pid: int) -> int:
        try:
            with open(f"/proc/{pid}/status", "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if line.startswith("PPid:"):
                        return int(line.split(":", 1)[1].strip())
        except Exception:
            return 0
        return 0

    def _terminate_process(self, pid: int) -> None:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except Exception:
            return

    def _stop_stale_helper_processes(self) -> None:
        if not IS_LINUX:
            return

        current_pid = os.getpid()
        for pid in self._iter_helper_pids():
            if pid <= 0:
                continue
            ppid = self._read_process_ppid(pid)
            if ppid == current_pid:
                continue

            helper_cmd = self._read_process_cmdline(pid)
            parent_cmd = self._read_process_cmdline(ppid)

            # Older helper builds had no parent tracking at all. Also clean up
            # helpers that are no longer parented by a real NV Broadcast app.
            if "--parent-pid" not in helper_cmd or "nvbroadcast" not in parent_cmd:
                self._terminate_process(pid)

    def _helper_state(self) -> dict:
        settings = self.voice_fx.settings
        return {
            "mic_device": self._mic_device,
            "sample_rate": self._sample_rate,
            "noise_removal": self._effects.enabled,
            "noise_intensity": self._effects.intensity,
            "noise_engine": self._effects.engine,
            # Camera power save must not suspend the microphone helper. Keeping
            # this key makes the helper state compatible with older readers.
            "auto_idle": False,
            "voice_fx_enabled": self.voice_fx.enabled,
            "voice_fx_use_gpu": self.voice_fx.use_gpu,
            "voice_fx_settings": {
                "bass_boost": settings.bass_boost,
                "treble": settings.treble,
                "warmth": settings.warmth,
                "compression": settings.compression,
                "gate_threshold": settings.gate_threshold,
                "gain": settings.gain,
            },
        }

    def _start_helper_process(self) -> bool:
        if self._helper_process is not None and self._helper_process.poll() is None:
            return True

        self._stop_helper_process()
        self._stop_stale_helper_processes()
        state_json = json.dumps(self._helper_state(), separators=(",", ":")).encode("utf-8")
        state_b64 = base64.urlsafe_b64encode(state_json).decode("ascii")
        if self._debug_audio:
            stdio = None
        else:
            # Keep the helper's diagnostics inspectable — DEVNULL hid
            # "denoiser failed to initialize" style messages entirely.
            # Private permissions: the log names audio devices and settings.
            try:
                log_dir = Path(os.environ.get("XDG_CACHE_HOME",
                                              Path.home() / ".cache")) / "nvbroadcast"
                log_dir.mkdir(parents=True, exist_ok=True)
                fd = os.open(log_dir / "audio-helper.log",
                             os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                try:
                    # O_CREAT mode only applies to new files; fix up files
                    # created by earlier builds with wider permissions.
                    os.fchmod(fd, 0o600)
                except OSError:
                    pass
                stdio = os.fdopen(fd, "w")
            except Exception:
                stdio = subprocess.DEVNULL
        cmd = [
            sys.executable,
            "-m",
            "nvbroadcast.audio.service",
            "--state-b64",
            state_b64,
            "--parent-pid",
            str(os.getpid()),
        ]
        control = peer = None
        if self.uses_pulse_transport:
            # Keep the channel private to the parent and its child.
            with suppress(OSError):
                control, peer = socket.socketpair(type=socket.SOCK_DGRAM)
        pass_fds = ()
        if peer is not None:
            pass_fds = (peer.fileno(),)
            cmd.extend(["--intensity-fd", str(pass_fds[0])])

        try:
            self._helper_process = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=stdio,
                stderr=stdio,
                bufsize=0,
                pass_fds=pass_fds,
            )
        except Exception:
            self._helper_process = None
            if control is not None:
                control.close()
            return False
        finally:
            if peer is not None:
                peer.close()
            # Popen duplicated the fd; close ours so restarts don't leak.
            if hasattr(stdio, "close"):
                stdio.close()

        time.sleep(0.2)
        if self._helper_process.poll() is not None:
            self._helper_process = None
            if control is not None:
                control.close()
            return False
        self._helper_intensity = control
        return True

    def _stop_helper_process(self):
        if self._helper_intensity is not None:
            self._helper_intensity.close()
            self._helper_intensity = None
        if self._helper_process is None:
            return
        try:
            self._helper_process.terminate()
            self._helper_process.wait(timeout=3)
        except Exception:
            try:
                self._helper_process.kill()
                self._helper_process.wait(timeout=1)
            except Exception:
                pass
        self._helper_process = None

    def _stop_output_process(self):
        process = self._output_process
        if process is None:
            return
        try:
            process.terminate()
            process.wait(timeout=2)
        except Exception:
            try:
                process.kill()
                process.wait(timeout=1)
            except Exception:
                pass
        finally:
            stdin = process.stdin
            try:
                if stdin is not None:
                    stdin.close()
            except OSError:
                pass
            self._output_process = None

    # ─── Mic power save ─────────────────────────────────────────────────

    def _count_virtual_mic_consumers(self) -> int | None:
        """Count recording streams on the virtual mic source.

        Returns None when the answer is not trustworthy (pactl missing,
        error, no virtual mic found) — callers MUST treat None as "in use"
        so a detection failure can never silence someone's microphone.
        """
        import json
        try:
            srcs = subprocess.run(["pactl", "-f", "json", "list", "sources"],
                                  capture_output=True, text=True, timeout=2)
            outs = subprocess.run(["pactl", "-f", "json", "list", "source-outputs"],
                                  capture_output=True, text=True, timeout=2)
            if srcs.returncode != 0 or outs.returncode != 0:
                return None
            # Count only the remap source apps record from. Substring
            # matching would also catch nvbroadcast_sink.monitor, which the
            # remap module itself holds open forever — that made the count
            # permanently >=1 and power save could never engage.
            vm_ids = {s.get("index") for s in json.loads(srcs.stdout)
                      if s.get("name") == VIRTUAL_MIC_SOURCE_NAME}
            if not vm_ids:
                return None
            return sum(1 for o in json.loads(outs.stdout)
                       if o.get("source") in vm_ids)
        except Exception:
            return None

    def _start_idle_monitor(self):
        if not self.auto_idle or self.uses_helper_process:
            return
        if not self._uses_loopback_virtual_mic:
            return
        self._audio_idle = False
        # Each run owns its stop event. Reusing one shared event (clear on
        # start, set on stop) raced with a monitor blocked inside a pactl
        # probe: stop set the event, a quick restart cleared it again before
        # the old thread ever checked it, and both monitors stayed alive
        # toggling the same capture pipeline.
        stop_event = threading.Event()
        self._idle_monitor_stop = stop_event
        self._idle_monitor = threading.Thread(
            target=self._idle_monitor_main, args=(stop_event,), daemon=True,
            name="nvbroadcast-audio-idle")
        self._idle_monitor.start()

    def _stop_idle_monitor(self):
        self._idle_monitor_stop.set()
        self._idle_monitor = None
        self._audio_idle = False

    def _idle_monitor_main(self, stop_event: threading.Event):
        """Idle after 3 consecutive no-consumer checks; wake within 0.5s."""
        strikes = 0
        while not stop_event.wait(
                self._idle_wake_interval_s if self._audio_idle
                else self._idle_poll_interval_s):
            if not self._running:
                strikes = 0
                continue
            consumers = self._count_virtual_mic_consumers()
            if stop_event.is_set():
                # Stopped while the probe was in flight: a superseded run
                # must not touch pipeline state its replacement now owns.
                break
            if self._audio_idle:
                if consumers != 0:  # any consumer, or unknown -> resume
                    self._set_audio_idle(False)
                    strikes = 0
            elif consumers == 0:
                strikes += 1
                if strikes >= 3:
                    self._set_audio_idle(True)
                    strikes = 0
            else:
                strikes = 0

    def _set_audio_idle(self, idle: bool):
        """Pause/resume the mic capture pipeline; the virtual mic device
        and output transport stay alive so apps keep listing it."""
        pipeline = self._capture_pipeline or self._pipeline
        if pipeline is None:
            return
        try:
            target = Gst.State.PAUSED if idle else Gst.State.PLAYING
            if pipeline.set_state(target) == Gst.StateChangeReturn.FAILURE:
                return
            self._audio_idle = idle
            print(f"[NV Broadcast] Mic capture "
                  f"{'idled (power save)' if idle else 'resumed'}", flush=True)
        except Exception as e:
            print(f"[NV Broadcast] Mic power save toggle failed: {e}", flush=True)

    def start(self):
        self.microphone_reselection_required = self.uses_pulse_transport and self._mic_device.isdigit()
        if self.microphone_reselection_required:
            print("[NV Broadcast] Select the microphone again to replace its saved Pulse ID", flush=True)
            return
        if self.uses_helper_process:
            # The running helper owns Pulse recovery. Do not race it for
            # module creation if the application refreshes the audio state.
            helper = self._helper_process
            if self.uses_pulse_transport and helper is not None and helper.poll() is None:
                return
            if self._manage_virtual_mic and not create_virtual_mic():
                return
            if not self._start_helper_process():
                if self._manage_virtual_mic:
                    destroy_virtual_mic()
                return
            self._running = True
            return

        if self._capture_pipeline:
            if self._uses_loopback_virtual_mic:
                if self._manage_virtual_mic and not create_virtual_mic():
                    return
                if not self._start_output_process():
                    if self._manage_virtual_mic:
                        destroy_virtual_mic()
                    return
                self._start_output_worker()
            elif self._output_pipeline:
                self._output_pipeline.set_state(Gst.State.PLAYING)

            self._output_frames_pushed = 0
            self._debug_audio_buffers = 0
            self._debug_output_pushes = 0
            self._clear_output_queue()
            self._effects.initialize()
            if self._capture_pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
                self.stop()
                return
            self._running = True
            self._start_idle_monitor()
            return

        if self._pipeline:
            if self._uses_loopback_virtual_mic and not create_virtual_mic():
                return
            self._output_frames_pushed = 0
            self._debug_audio_buffers = 0
            self._debug_output_pushes = 0
            self._effects.initialize()
            self._pipeline.set_state(Gst.State.PLAYING)
            self._running = True
            self._start_idle_monitor()

    def apply_live_noise_intensity(self):
        """Set the denoiser mix without recreating a healthy Pulse helper."""
        if not self._running or not self.uses_helper_process:
            return
        intensity = self._effects.intensity
        if not math.isfinite(intensity):
            return
        helper = self._helper_process
        control = self._helper_intensity
        if control is not None and helper is not None and helper.poll() is None:
            with suppress(OSError):
                update = _INTENSITY_PACKET.pack(intensity)
                if control.send(update, socket.MSG_DONTWAIT) == len(update):
                    return
        self.restart_helper()

    def restart_helper(self):
        """Apply live settings while keeping the virtual microphone connected."""
        if not self._running or not self.uses_helper_process:
            return
        self._stop_helper_process()
        if self._virtual_mic_backend == "pw-loopback":
            # The Pulse helper can recover its own nodes. The parent still
            # owns pw-loopback and can reuse or recreate it through start().
            self._running = False
            self.start()
        elif not self._start_helper_process():
            self.stop()

    def stop(self):
        self.microphone_reselection_required = False
        self._stop_idle_monitor()
        capture_pipeline = self._capture_pipeline
        output_pipeline = self._output_pipeline
        legacy_pipeline = self._pipeline

        self._capture_pipeline = None
        self._output_pipeline = None
        self._pipeline = None

        self._stop_helper_process()

        if capture_pipeline is not None:
            capture_pipeline.set_state(Gst.State.NULL)
        elif legacy_pipeline is not None:
            legacy_pipeline.set_state(Gst.State.NULL)

        self._stop_output_worker_sync()

        if output_pipeline is not None:
            if self._appsrc is not None:
                try:
                    self._appsrc.emit("end-of-stream")
                except Exception:
                    pass
            output_pipeline.set_state(Gst.State.NULL)

        self._appsrc = None
        self._running = False
        self._output_frames_pushed = 0
        self._debug_audio_buffers = 0
        self._debug_output_pushes = 0

        if self._manage_virtual_mic and self._uses_loopback_virtual_mic:
            destroy_virtual_mic()

    def _on_error(self, bus, msg):
        err, debug = msg.parse_error()
        print(f"[NVIDIA Broadcast Audio] Error: {err.message}")
        if debug:
            print(f"[NVIDIA Broadcast Audio] Debug: {debug}")
