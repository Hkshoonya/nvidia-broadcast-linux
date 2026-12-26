# NVIDIA Broadcast for Linux
# Copyright (c) 2026 doczeus (https://github.com/Hkshoonya)
# Licensed under GPL-3.0-or-later - see LICENSE file
# Original author: doczeus | AI Powered
#
"""GStreamer video pipeline with two modes:

- Passthrough: Direct GStreamer pipeline, zero Python overhead, minimal CPU
- Effects: appsink/appsrc with Python processing

Switches between modes when effects are toggled.
"""

import errno
import json
from concurrent.futures import CancelledError
from dataclasses import dataclass
from typing import NamedTuple
import os
import subprocess
import sys
import threading
import time

import gi

gi.require_version("Gst", "1.0")
gi.require_version("GstVideo", "1.0")
gi.require_version("Gdk", "4.0")
from gi.repository import Gst, GstVideo, GLib, Gdk

from nvbroadcast.core.constants import (
    DEFAULT_WIDTH,
    DEFAULT_HEIGHT,
    DEFAULT_FPS,
    VIRTUAL_CAM_DEVICE,
)
from nvbroadcast.audio.source_probe import audio_source_target, probe_audio_source


# Formats cudaconvert handles reliably for the up/convert/download segment.
_CUDA_SAFE_FORMATS = {"YUY2", "UYVY", "NV12", "I420", "BGRA", "RGBA"}
_CURRENT_CAPTURE = object()
# Seconds to wait before each retry when another process still holds the
# camera. A different pixel format or frame path cannot free the device.
_CAMERA_BUSY_RETRY_DELAYS = (0.5, 1.0, 2.0, 4.0)
# Webcams can send a few unreadable MJPEG frames right after the stream
# starts. GPU decode failures in this window are skipped, not counted
# toward the three strikes that demote GPU JPEG decode.
_GPU_JPEG_STARTUP_GRACE_FRAMES = 10


@dataclass(frozen=True, slots=True)
class EffectFrame:
    data: bytes
    processed: bool


@dataclass(frozen=True)
class _RecordingFrameTime:
    session: int
    capture_generation: int
    capture_pipeline: object
    clock: object | None = None
    absolute_time: int | None = None


@dataclass(frozen=True)
class EffectFrameSource:
    """Identity of one captured frame, carried through delayed effects.

    A delayed effect callback returns an older frame's pixels; its output must
    keep that frame's buffer timing and recording event, and must be dropped
    when it comes from a capture generation that has since been replaced.
    """

    pts: int
    duration: int
    capture_time: _RecordingFrameTime | None
    capture_generation: int


class DelayedEffectOutput(NamedTuple):
    """Result of a delayed effect callback: pixels plus their own frame.

    ``output`` is None when no processed frame is ready for this capture slot.
    """

    output: bytes | EffectFrame | None
    source: EffectFrameSource | None


class _GpuPathFatal(RuntimeError):
    """A GPU frame path failure that cannot succeed on retry (for example a
    caps negotiation the processor does not support). Demotes immediately
    instead of burning the 3-strike transient budget on frozen frames."""


class _GpuJpegStartupFrame(RuntimeError):
    """A JPEG frame the GPU decoder rejected during stream start-up."""


class VideoPipeline:
    # Five possible video encoders plus three AAC encoders each receive a
    # four-second isolated-process deadline. Allow the serial worst case plus
    # process startup before a blocking CLI/test caller gives up.
    _RECORDING_CODEC_PROBE_TIMEOUT_SECONDS = 36.0
    # Effect failures are logged at most this often; the log line carries
    # the number of failures since the previous one.
    _EFFECT_ERROR_LOG_INTERVAL_SECONDS = 10.0
    # Consecutive good frames before a failing effect chain counts as
    # recovered.
    _EFFECT_RECOVERY_FRAMES = 30
    # One-time probe result shared across instances (None = not yet probed)
    _cuda_convert_probe_result: bool | None = None
    # Successful exact capture formats survive GUI pipeline replacement.
    _capture_success_cache: dict[tuple[str, int, int, int], str] = {}
    _capture_success_cache_lock = threading.Lock()
    _capture_success_cache_limit = 32

    def __init__(self):
        # An empty argv also works with the non-null array annotation in newer
        # GStreamer typelibs when using older compatible PyGObject bindings.
        Gst.init([])
        self._pipeline: Gst.Pipeline | None = None
        self._vcam_pipeline: Gst.Pipeline | None = None
        self._source_device: str = "/dev/video0"
        self._vcam_device: str = VIRTUAL_CAM_DEVICE
        self._width: int = DEFAULT_WIDTH
        self._height: int = DEFAULT_HEIGHT
        self._fps: int = DEFAULT_FPS
        self._output_format: str = "YUY2"
        self._capture_format: str = "mjpeg"
        self._capture_candidates: list[dict] = []
        self._capture_candidate_index = 0
        self._capture_retry_pending = False
        self._capture_started = False
        self._camera_busy_retries = 0
        self._camera_busy_retry_at = 0.0
        self._gpu_jpeg_startup_grace = _GPU_JPEG_STARTUP_GRACE_FRAMES
        self._capture_generation = 0
        self._capture_error_reported_generation = None
        self._capture_cache_key: tuple[str, int, int, int] | None = None
        self._prefer_hw_decode = False
        self._effects_fps: int = 30  # Can be reduced by performance profile
        self._effect_callback = None
        self._frame_tick_callback = None
        self._effect_callback_delayed = False
        # Nonblocking check whether inference may run on the capture thread
        # (False while a retired pipelined stage job is still running).
        self._inference_gate = None
        self._alpha_callback = None
        self._preview_callback = None
        self._capture_error_callback = None
        self._effect_error_callback = None
        self._effect_failing = False
        self._effect_ok_frames = 0
        self._effect_errors_unlogged = 0
        self._effect_error_logged_at: float | None = None
        self._preview_enabled = True
        self._preview_timer_id = 0
        self._vcam_appsrc = None
        self._pyvirtualcam = None
        self._vcam_enabled = True
        self._effects_active = False
        self._frame_count = 0
        self._lock = threading.Lock()
        self._latest_frame = None
        self._last_preview_frame = None
        self._running = False
        self._teardown_done = True
        self._throttle_acc = 0.0
        self._last_effect_output = None
        self._pending_frame = None       # Latest raw frame for effects thread
        self._effects_busy = False       # True while alpha worker is processing
        self._alpha_worker_enabled = True
        self._alpha_thread = None
        self._alpha_pending = None
        self._alpha_condition = threading.Condition()
        self._alpha_shutdown = False
        self._vcam_failed = False
        self._recording = False
        self._recording_lock = threading.RLock()
        self._recording_session = 0
        self._recording_last_pts = None
        self._recording_capture_clock = None
        self._recording_finalizing = False
        self._recording_pipeline = None
        self._rec_appsrc = None
        self._recording_has_audio = False
        self._recording_audio_error = ""
        self._recording_error_callback = None
        self._recording_finalize_callback = None
        self._recording_bus = None
        self._recording_bus_handler = 0
        self._recording_encoder = ""
        self._recording_encoder_name = ""
        self._recording_aac_encoder = ""
        self._recording_aac_candidates: list[tuple[str, str]] = []
        self._recording_aac_probe_errors: list[str] = []
        self._recording_encoder_probe_error = ""
        self._recording_encoder_probe_done = threading.Event()
        self._recording_encoder_probe_thread = None
        self._recording_codec_probe_lock = threading.Lock()
        self._recording_codec_probe_state = "idle"
        self._recording_codec_probe_started_at = 0.0
        self._recording_codec_probe_generation = 0
        self._recording_encoder_exclusions: set[str] = set()
        self._recording_finalize_done = threading.Event()
        self._recording_finalize_done.set()
        self._recording_finalize_success = False
        self._paused = False
        self._frozen_frame = None
        self._teardown_lock = threading.Lock()
        self._teardown_source_id = 0
        self._teardown_capture = None
        self._teardown_vcam = None
        self._rebuild_source_id = 0
        self._rebuild_pending = False
        self._callbacks_in_flight = 0
        self._callback_lock = threading.Lock()
        self._cuda_convert_demoted = False
        self._vcam_used_cuda = False
        # Always true until the preview-timer gating lands; the GPU path
        # checks it to skip BGRA downloads nothing will consume.
        self._preview_enabled = True
        # Device-resident frame path (GpuFramePath). The processor and the
        # per-frame plan callable come from the app; demotion is one-shot,
        # mirroring _cuda_convert_demoted.
        self._frame_processor = None
        self._frame_plan = None
        self._gpu_path_demoted = False
        self._gpu_path_errors = 0
        self._gpu_capture_active = False
        self._gpu_jpeg_active = False
        self._gpu_jpeg_demoted = False
        self._gpu_frame_size = (0, 0)
        self._frozen_yuy2 = None
        # Last successfully pushed vcam payload (payload, (w, h)) — replayed
        # on GPU path errors so consumers never see the stream stall.
        self._last_good_yuy2 = None
        self._capture_idle = False

    def _v4l2sink_segment(self) -> str:
        """Build a loopback sink path that avoids buggy allocation queries.

        On some newer kernels, v4l2loopback + GstV4l2Sink can trip over the
        default MMAP allocation path and fail immediately with
        "buffer 0 was not queued". Forcing allocation-drop before the sink
        keeps the loopback path stable while preserving the faster sink mode.
        """
        return (
            "identity drop-allocation=true ! "
            f"v4l2sink device={self._vcam_device} io-mode=2 sync=false async=false"
        )

    def _vcam_reports_output(self) -> bool:
        """Return whether the loopback device currently reports output caps."""
        if not self._vcam_device.startswith("/dev/video"):
            return True
        try:
            result = subprocess.run(
                ["v4l2-ctl", "-D", "-d", self._vcam_device],
                capture_output=True,
                text=True,
                timeout=1,
            )
        except Exception:
            return True
        return "Video Output" in result.stdout

    def _describe_vcam_state(self) -> str:
        """Summarize current loopback caps and openers for diagnostics."""
        caps = "unknown"
        holders = "unknown"

        if self._vcam_device.startswith("/dev/video"):
            try:
                result = subprocess.run(
                    ["v4l2-ctl", "-D", "-d", self._vcam_device],
                    capture_output=True,
                    text=True,
                    timeout=1,
                )
                if "Video Output" in result.stdout:
                    caps = "output"
                elif "Video Capture" in result.stdout:
                    caps = "capture"
                else:
                    caps = "unreported"
            except Exception:
                pass

            try:
                result = subprocess.run(
                    ["fuser", "-v", self._vcam_device],
                    capture_output=True,
                    text=True,
                    timeout=1,
                )
                merged = (result.stdout + " " + result.stderr).strip()
                holders = merged.replace("\n", " | ") if merged else "none"
            except Exception:
                pass

        return f"caps={caps}, holders={holders}"

    def _wait_for_vcam_output(self, timeout_seconds: float = 0.8) -> bool:
        """Wait briefly for v4l2loopback to return to output mode."""
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            if self._vcam_reports_output():
                return True
            time.sleep(0.05)
        return self._vcam_reports_output()

    def _start_vcam_with_retry(self, attempts: int = 3) -> bool:
        """Start the loopback sink with a short retry window.

        `exclusive_caps=1` can briefly leave the loopback node reporting capture
        caps after a previous writer or consumer disconnects. Retry a few times
        instead of disabling virtual camera output immediately.
        """
        if not self._vcam_pipeline:
            return True

        last_state = self._describe_vcam_state()
        for attempt in range(attempts):
            if attempt:
                try:
                    self._vcam_pipeline.set_state(Gst.State.NULL)
                except Exception:
                    pass
                self._wait_for_vcam_output()
                time.sleep(0.1 * attempt)

            ret = self._vcam_pipeline.set_state(Gst.State.PLAYING)
            if ret != Gst.StateChangeReturn.FAILURE:
                return True

            last_state = self._describe_vcam_state()

        try:
            self._vcam_pipeline.set_state(Gst.State.NULL)
        except Exception:
            pass
        self._vcam_pipeline = None
        self._vcam_appsrc = None

        # Before giving up, retry once on the CPU convert path in case the
        # CUDA segment is what failed to start.
        if self._vcam_used_cuda and not self._cuda_convert_demoted:
            self._cuda_convert_demoted = True
            print("[NV Broadcast] VCam start failed on CUDA path — retrying "
                  "with CPU videoconvert", flush=True)
            try:
                self._build_vcam_pipeline()
                return self._start_vcam_with_retry(attempts=attempts)
            except Exception as e:
                print(f"[NV Broadcast] VCam CPU rebuild failed: {e}", flush=True)

        print(
            "[NV Broadcast] VCam pipeline failed to start — disabling vcam "
            f"({last_state})",
            flush=True,
        )
        self._vcam_enabled = False
        self._vcam_failed = True
        return False

    def configure(self, source_device, vcam_device,
                  width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT,
                  fps=DEFAULT_FPS, output_format="YUY2",
                  effects_fps=30, prefer_hw_decode: bool = False):
        capture_key = (source_device, width, height, fps)
        if self._capture_cache_key is not None and capture_key != self._capture_cache_key:
            with self._lock:
                self._latest_frame = None
                self._last_preview_frame = None
                self._frozen_frame = None
                self._frozen_yuy2 = None
        self._source_device = source_device
        self._vcam_device = vcam_device
        self._width = width
        self._height = height
        self._fps = fps
        self._output_format = output_format
        self._effects_fps = min(effects_fps, fps)
        self._prefer_hw_decode = prefer_hw_decode
        self._capture_candidate_index = 0
        self._capture_retry_pending = False
        self._capture_started = False
        self._camera_busy_retries = 0
        self._camera_busy_retry_at = 0.0
        self._capture_cache_key = capture_key
        from nvbroadcast.core.platform import IS_MACOS
        if IS_MACOS:
            self._capture_candidates = [{
                "format": "raw", "width": width, "height": height, "fps": fps,
            }]
        else:
            from nvbroadcast.video.virtual_camera import camera_capture_candidates
            self._capture_candidates = camera_capture_candidates(
                source_device, width, height, fps
            )
        with self._capture_success_cache_lock:
            cached_format = self._capture_success_cache.get(
                self._capture_cache_key
            )
        if cached_format is not None:
            self._capture_candidates = sorted(
                self._capture_candidates,
                key=lambda candidate: candidate["format"] != cached_format,
            )
        self._capture_format = self._capture_candidates[0]["format"]

    def _mark_capture_started(self) -> None:
        """Record the first valid frame and remember its advertised format."""
        if self._capture_started:
            return
        self._capture_started = True
        self._camera_busy_retries = 0
        key = self._capture_cache_key
        if key is None:
            return
        with self._capture_success_cache_lock:
            self._capture_success_cache.pop(key, None)
            self._capture_success_cache[key] = self._capture_format
            while len(self._capture_success_cache) > self._capture_success_cache_limit:
                oldest = next(iter(self._capture_success_cache))
                self._capture_success_cache.pop(oldest)

    def _select_decoder(self, effects_mode: bool) -> str:
        """Choose camera decode path for the active mode.

        Killer mode is intended to be the one explicit hardware-decode path.
        Other modes should remain stable and comparable, so they stay on the
        software JPEG path unless hardware decode was specifically requested.
        """
        from nvbroadcast.core.platform import IS_MACOS

        if IS_MACOS:
            return "videoconvert"

        # jpegdec has no GPU replacement in stock GStreamer, but the
        # post-decode conversion to BGRA can run on CUDA.
        convert = self._convert_segment("BGRA")

        if self._capture_format == "raw":
            return convert if effects_mode else "identity"

        if self._prefer_hw_decode and self._has_gst_element("nvjpegdec"):
            if effects_mode:
                return "nvjpegdec ! cudadownload ! videoconvert n-threads=2 qos=false"
            return "nvjpegdec ! cudadownload"

        if effects_mode:
            return f"jpegdec ! {convert}"
        return "jpegdec"

    def set_effect_callback(self, callback, *, delayed: bool = False):
        """Register the per-frame effect callback.

        A ``delayed`` callback is called as ``callback(frame, w, h, source)``
        and returns a DelayedEffectOutput, so it may answer with an earlier
        frame (for example from a pipelined inference stage) together with
        that frame's EffectFrameSource. Either callback may wrap its bytes in
        EffectFrame to report whether effects actually processed the frame.
        """
        self._effect_callback = callback
        self._effect_callback_delayed = delayed

    def set_inference_gate(self, gate):
        """Register ``gate() -> bool``, checked per frame without blocking.

        While it returns False the direct GPU path emits nothing for the
        slot instead of running inference beside a retired stage job.
        """
        self._inference_gate = gate

    def _inference_allowed(self) -> bool:
        gate = self._inference_gate
        return gate is None or bool(gate())

    def _run_effect_callback(self, frame_data, width, height, source):
        """Return ``(output, processed, source)`` for this capture slot.

        A delayed result is rejected as a whole, before its source is
        adopted, when it comes from a replaced capture generation or is not
        a complete BGRA frame. Otherwise the caller would fall back to the
        current raw pixels under the earlier frame's timestamp.
        """
        callback = self._effect_callback
        try:
            if callback is None:
                return frame_data, False, source
            if self._effect_callback_delayed:
                result = callback(frame_data, width, height, source)
                if result is None or result.output is None or result.source is None:
                    # The stage is filling or retiring. This is not an effect
                    # failure, and no frame should be emitted for the slot.
                    return None, False, None
                if result.source.capture_generation != self._capture_generation:
                    return None, False, None
                output = result.output
                output_source = result.source
            else:
                output = callback(frame_data, width, height)
                output_source = source

            if isinstance(output, EffectFrame):
                processed = output.processed
                output = output.data
            else:
                processed = output is not frame_data

            try:
                valid = output is not None and len(output) == width * height * 4
            except TypeError:
                valid = False
            if not valid:
                if self._effect_callback_delayed:
                    return None, False, None
                return frame_data, False, source
            return output, processed, output_source
        except Exception as exc:
            self._report_effect_error(exc)
            # A real callback failure keeps capture alive with the current raw
            # frame and its current timestamp. It is distinct from stage warmup.
            return frame_data, False, source

    def set_frame_processor(self, processor, plan_callback,
                            *, wait_for_inflight: bool = False):
        """Register the device-resident frame path.

        ``processor`` is a GpuFramePath; ``plan_callback()`` is consulted
        per frame and returns (gpu_pure, mirror, inline_inference). When
        gpu_pure is False the frame round-trips through the legacy bytes
        effect callback (CPU face effects) but still uses the GPU for
        colorspace conversion and the convert-free vcam leg.
        """
        previous = self._frame_processor
        changed = processor is not previous
        self._frame_processor = processor
        self._frame_plan = plan_callback
        if changed:
            self._gpu_path_demoted = False
            self._gpu_path_errors = 0
            self._gpu_capture_active = False
            self._gpu_jpeg_active = False
            self._gpu_jpeg_demoted = False
            self._gpu_frame_size = (0, 0)
            self._frozen_yuy2 = None
            if self._running and self._effects_active:
                self._queue_rebuild()

        if wait_for_inflight and previous is not None and changed:
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                with self._callback_lock:
                    if self._callbacks_in_flight <= 0:
                        break
                time.sleep(0.001)

    def _gpu_path_enabled(self) -> bool:
        return (
            self._frame_processor is not None
            and not self._gpu_path_demoted
            and self._output_format == "YUY2"
            and os.getenv("NVBROADCAST_NO_GPU_FRAME_PATH") != "1"
        )

    def _inference_due(self) -> bool:
        """Effects-fps throttle: False on frames whose inference is skipped."""
        if self._effects_fps < self._fps:
            self._throttle_acc += 1.0 - (self._effects_fps / self._fps)
            if self._throttle_acc >= 1.0:
                self._throttle_acc -= 1.0
                return False
        return True

    def set_frame_tick_callback(self, callback):
        """Call callback() once per frame the effects path finishes, on
        both the CPU and the GPU frame path (for the FPS reading)."""
        self._frame_tick_callback = callback

    def _tick_output_frame(self) -> None:
        callback = self._frame_tick_callback
        if callback is not None:
            callback()

    def set_alpha_callback(self, callback):
        """Set callback for background alpha inference (heavy work)."""
        self._alpha_callback = callback

    def set_alpha_worker_enabled(self, enabled: bool):
        """Enable/disable background alpha inference worker.

        When inline inference is active, alpha updates must not run in parallel
        against the same cached matte or replacement edges will fight themselves.
        """
        with self._alpha_condition:
            self._alpha_worker_enabled = enabled
            if not enabled:
                self._alpha_pending = None

    @property
    def inline_alpha_ready(self) -> bool:
        """Whether background inference has stopped accepting and processing frames."""
        with self._alpha_condition:
            return not self._alpha_worker_enabled and not self._effects_busy

    def _submit_alpha_frame(self, frame_data: bytes, width: int, height: int) -> None:
        """Queue the newest frame on a persistent background inference worker."""
        with self._alpha_condition:
            if not self._alpha_worker_enabled or self._alpha_shutdown:
                return
            # Reuse one thread so CUDA inference keeps a stable owner.
            if self._alpha_thread is None or not self._alpha_thread.is_alive():
                self._alpha_thread = threading.Thread(
                    target=self._alpha_worker_loop,
                    name="nvbroadcast-alpha",
                    daemon=True,
                )
                self._alpha_thread.start()
            self._alpha_pending = (frame_data, width, height)
            self._alpha_condition.notify()

    def _alpha_worker_loop(self) -> None:
        """Own alpha inference on one persistent worker thread."""
        while True:
            with self._alpha_condition:
                while self._alpha_pending is None and not self._alpha_shutdown:
                    self._alpha_condition.wait()
                if self._alpha_shutdown:
                    return
                frame_data, width, height = self._alpha_pending
                self._alpha_pending = None
                self._effects_busy = True
            try:
                if self._alpha_callback:
                    self._alpha_callback(frame_data, width, height)
            except Exception as e:
                if self._frame_count <= 10 or self._frame_count % 300 == 0:
                    print(f"[NV Broadcast] Alpha/effects error: {e}", flush=True)
            finally:
                with self._alpha_condition:
                    self._effects_busy = False
                    self._alpha_condition.notify_all()

    def _stop_alpha_worker(self, timeout_seconds: float = 0.5) -> None:
        """Stop the dedicated alpha worker during app shutdown."""
        thread = None
        with self._alpha_condition:
            self._alpha_shutdown = True
            self._alpha_pending = None
            thread = self._alpha_thread
            self._alpha_condition.notify_all()
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout_seconds)
        with self._alpha_condition:
            self._alpha_thread = None
            self._alpha_shutdown = False

    def set_preview_callback(self, callback):
        self._preview_callback = callback

    def set_capture_idle(self, idle: bool) -> bool:
        """Idle the capture pipeline while keeping the vcam device open.

        PAUSED stops the camera stream at the source (webcam LED off, no
        JPEG decode, no conversion, no callbacks) but keeps every element
        alive. In effects mode the separate vcam appsrc pipeline stays
        PLAYING, so v4l2loopback keeps its writer and meeting apps still
        see the device; resume is one state change back to PLAYING.
        """
        if self._pipeline is None or self._capture_idle == idle:
            return self._capture_idle
        try:
            target = Gst.State.PAUSED if idle else Gst.State.PLAYING
            if self._pipeline.set_state(target) == Gst.StateChangeReturn.FAILURE:
                print("[NV Broadcast] Capture idle state change failed", flush=True)
                return self._capture_idle
            self._capture_idle = idle
            if not idle:
                # The camera restarts its stream on resume.
                self._gpu_jpeg_startup_grace = _GPU_JPEG_STARTUP_GRACE_FRAMES
            print(f"[NV Broadcast] Capture {'idled (power save)' if idle else 'resumed'}",
                  flush=True)
        except Exception as e:
            print(f"[NV Broadcast] Capture idle toggle failed: {e}", flush=True)
        return self._capture_idle

    @property
    def capture_idle(self) -> bool:
        return self._capture_idle

    def set_preview_enabled(self, enabled: bool):
        """Gate the preview timer on window visibility.

        Building a Gdk texture is a full-frame copy plus a GPU upload per
        tick; while the window is hidden the timer itself is removed so the
        main loop stops waking at frame rate entirely.
        """
        self._preview_enabled = bool(enabled)
        if self._preview_enabled:
            self._start_preview_timer()
        else:
            self._stop_preview_timer()

    def _start_preview_timer(self):
        if (self._preview_timer_id or not self._preview_enabled
                or not self._preview_callback or self._pipeline is None):
            return
        preview_ms = max(16, 1000 // self._fps)  # Match camera fps (16ms = 60fps)
        self._preview_timer_id = GLib.timeout_add(preview_ms, self._tick_preview)

    def _stop_preview_timer(self):
        if self._preview_timer_id:
            GLib.source_remove(self._preview_timer_id)
            self._preview_timer_id = 0

    def set_paused(self, paused: bool):
        """Freeze/unfreeze video output. Camera stays on but output freezes."""
        with self._lock:
            if paused:
                frame = self._last_preview_frame
                if frame is None:
                    frame = self._latest_frame
                self._frozen_frame = bytes(frame) if frame is not None else None
            else:
                self._frozen_frame = None
                self._frozen_yuy2 = None
            self._paused = paused

    def set_effects_active(self, active: bool):
        """Switch between passthrough (fast) and effects (processing) mode."""
        if active == self._effects_active:
            return
        if not self._running:
            self._effects_active = active
            return

        # Rebuild pipeline in the new mode only after teardown completes.
        self._effects_active = active
        self._queue_rebuild()

    def _queue_rebuild(self):
        """Schedule one teardown-safe rebuild on the GTK main loop."""
        # A recovery idle may still be queued after a terminal bus error.
        # It must not reopen a capture that the application has already stopped.
        if self._capture_error_reported_generation == self._capture_generation:
            return False
        if (self._pipeline is None
                and not self._running and not self._rebuild_pending):
            return False
        self._rebuild_pending = True
        if self._rebuild_source_id:
            return
        self._rebuild_source_id = GLib.timeout_add(
            10, self._rebuild_pipeline, priority=GLib.PRIORITY_HIGH
        )

    def _cancel_rebuild(self):
        """Drop any pending internal rebuild request."""
        if self._rebuild_source_id:
            GLib.source_remove(self._rebuild_source_id)
            self._rebuild_source_id = 0
        self._rebuild_pending = False
        self._capture_retry_pending = False
        self._camera_busy_retry_at = 0.0

    def _setup_macos_virtual_camera(self) -> None:
        """Open the supported OBS virtual-camera backend on macOS."""
        self._vcam_pipeline = None
        self._vcam_appsrc = None
        self._close_macos_virtual_camera()

        try:
            import pyvirtualcam

            self._pyvirtualcam = pyvirtualcam.Camera(
                width=self._width,
                height=self._height,
                fps=self._fps,
                fmt=pyvirtualcam.PixelFormat.BGR,
                backend="obs",
            )
            print(
                "[NV Broadcast] macOS virtual camera: "
                f"{self._pyvirtualcam.device}"
            )
        except Exception as exc:
            self._vcam_enabled = False
            self._vcam_failed = True
            print(f"[NV Broadcast] macOS virtual camera not available: {exc}")

    def _send_macos_virtual_camera_frame(self, frame_bgra: bytes) -> None:
        """Send one BGRA frame to pyvirtualcam as contiguous BGR pixels."""
        camera = self._pyvirtualcam
        if camera is None:
            return

        try:
            import numpy as np

            expected = self._width * self._height * 4
            if len(frame_bgra) != expected:
                return
            bgra = np.frombuffer(frame_bgra, dtype=np.uint8).reshape(
                self._height, self._width, 4
            )
            camera.send(np.ascontiguousarray(bgra[:, :, :3]))
        except Exception as exc:
            print(f"[NV Broadcast] macOS virtual camera stopped: {exc}")
            self._close_macos_virtual_camera()
            self._vcam_enabled = False
            self._vcam_failed = True

    def _close_macos_virtual_camera(self) -> None:
        camera = self._pyvirtualcam
        self._pyvirtualcam = None
        if camera is not None:
            try:
                camera.close()
            except Exception:
                pass

    def build(self, vcam_enabled: bool = True) -> None:
        self._note_effect_result(False)
        self._vcam_enabled = vcam_enabled
        self._vcam_failed = False

        if self._effects_active:
            self._build_effects_pipeline(vcam_enabled)
        else:
            self._build_passthrough_pipeline(vcam_enabled)

        self._start_preview_timer()

    def _build_passthrough_pipeline(self, vcam_enabled: bool):
        """Direct GStreamer pipeline - ZERO Python processing.

        webcam -> decode/convert -> tee -> videoconvert -> v4l2sink (virtual cam)
                                      |-> appsink (preview only, low priority)

        CPU usage: near zero (all in GStreamer C code).
        """
        from nvbroadcast.core.platform import IS_MACOS, get_gst_camera_caps

        self._capture_generation += 1
        generation = self._capture_generation
        self._capture_started = False
        self._gpu_jpeg_startup_grace = _GPU_JPEG_STARTUP_GRACE_FRAMES

        tee_branch = ""
        if vcam_enabled and not IS_MACOS:
            tee_branch = (
                f"tee name=t "
                f"t. ! queue max-size-buffers=2 leaky=downstream ! "
                f"{self._convert_segment(self._output_format)} ! "
                f"video/x-raw,format={self._output_format},width={self._width},"
                f"height={self._height},framerate={self._fps}/1 ! "
                f"{self._v4l2sink_segment()} "
                f"t. ! queue max-size-buffers=1 leaky=downstream ! "
                f"videoconvert n-threads=2 qos=false ! video/x-raw,format=BGRA ! "
                f"appsink name=preview emit-signals=true max-buffers=1 drop=true sync=false"
            )
        else:
            tee_branch = (
                "videoconvert n-threads=2 qos=false ! video/x-raw,format=BGRA ! "
                "appsink name=preview emit-signals=true max-buffers=1 drop=true sync=false"
            )

        # Camera source — platform-aware
        camera_src = get_gst_camera_caps(
            self._source_device, self._width, self._height, self._fps,
            capture_format=self._capture_format,
        )

        decoder = self._select_decoder(effects_mode=False)

        self._pipeline = Gst.parse_launch(
            f"{camera_src} ! "
            f"{decoder} ! "
            f"{tee_branch}"
        )

        preview_sink = self._pipeline.get_by_name("preview")
        if preview_sink:
            preview_sink.connect("new-sample", self._on_preview_sample, generation)

        bus = self._pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message::error", self._on_error, generation)

        if vcam_enabled and IS_MACOS:
            self._setup_macos_virtual_camera()

    def _build_effects_pipeline(self, vcam_enabled: bool):
        """appsink/appsrc pipeline for Python effect processing."""
        from nvbroadcast.core.platform import IS_MACOS, get_gst_camera_caps

        self._capture_generation += 1
        generation = self._capture_generation
        self._capture_started = False
        self._gpu_jpeg_startup_grace = _GPU_JPEG_STARTUP_GRACE_FRAMES

        camera_src = get_gst_camera_caps(
            self._source_device, self._width, self._height, self._fps,
            capture_format=self._capture_format,
        )

        fresh_queue = (
            "queue max-size-buffers=1 max-size-bytes=0 "
            "max-size-time=0 leaky=downstream"
        )

        self._gpu_capture_active = self._gpu_path_enabled() and not IS_MACOS
        self._gpu_jpeg_active = (
            self._gpu_capture_active
            and self._capture_format != "raw"
            and not self._gpu_jpeg_demoted
            and getattr(self._frame_processor, "supports_jpeg", False)
        )
        if self._gpu_jpeg_active:
            # nvImageCodec decodes the MJPEG frames on the GPU: only the
            # compressed bytes (~100-300KB) ever cross into Python.
            self._pipeline = Gst.parse_launch(
                f"{camera_src} ! "
                f"{fresh_queue} ! "
                f"appsink name=sink"
            )
            sink = self._pipeline.get_by_name("sink")
            sink.set_property("caps", Gst.Caps.from_string(
                f"image/jpeg,width={self._width},height={self._height}"
            ))
        elif self._gpu_capture_active:
            # Device-resident path: hand the appsink the decoder's NATIVE
            # format (jpegdec emits I420 — 1.4MB vs 3.7MB BGRA) and do all
            # colorspace conversion on the GPU. No convert element at all.
            if self._capture_format == "raw":
                decoder = "identity"
            else:
                decoder = "jpegdec"
            self._pipeline = Gst.parse_launch(
                f"{camera_src} ! "
                f"{fresh_queue} ! "
                f"{decoder} ! "
                f"{fresh_queue} ! "
                f"appsink name=sink"
            )
            sink = self._pipeline.get_by_name("sink")
            sink.set_property("caps", Gst.Caps.from_string(
                "video/x-raw,format=(string){ I420, NV12, YUY2, BGRA },"
                f"width={self._width},height={self._height}"
            ))
        else:
            decoder = self._select_decoder(effects_mode=True)
            # No videorate — frame throttling is done in Python
            # (_on_effects_sample) so mode/profile changes never require a
            # pipeline restart. The leaky queues keep the capture path pinned
            # to the newest frame if Python or face effects fall behind.
            self._pipeline = Gst.parse_launch(
                f"{camera_src} ! "
                f"{fresh_queue} ! "
                f"{decoder} ! "
                f"video/x-raw,format=BGRA,width={self._width},height={self._height} ! "
                f"{fresh_queue} ! "
                f"appsink name=sink"
            )
            sink = self._pipeline.get_by_name("sink")
        sink.set_property("emit-signals", True)
        sink.set_property("max-buffers", 1)
        sink.set_property("drop", True)
        sink.set_property("sync", False)
        sink.set_property("qos", True)
        sink.set_property("processing-deadline", 0)
        sink.set_property("max-lateness", 0)
        sink.set_property("enable-last-sample", False)
        if self._gpu_capture_active:
            sink.connect("new-sample", self._on_effects_sample_gpu, generation)
        else:
            sink.connect("new-sample", self._on_effects_sample, generation)

        bus = self._pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message::error", self._on_error, generation)

        if vcam_enabled:
            if IS_MACOS:
                self._setup_macos_virtual_camera()
            else:
                self._pyvirtualcam = None
                self._build_vcam_pipeline()

    def _build_vcam_pipeline(self) -> None:
        """Build the appsrc → v4l2sink virtual-camera pipeline."""
        if self._gpu_capture_active:
            # The frame processor already delivers output-format YUY2 —
            # feed the sink directly, no convert element, half the bytes.
            # PAR, colorimetry, and progressive scan must be explicit:
            # v4l2sink accept-caps is a SUBSET check against device caps that
            # pin these fields (a convert element used to fixate them; without
            # one, omitting a field means "any" and negotiation fails).
            # 2:4:7:1 is the BT.601 colorimetry the conversion kernel produces
            # and the legacy leg negotiated.
            self._vcam_used_cuda = False
            self._vcam_pipeline = Gst.parse_launch(
                f"appsrc name=src is-live=true format=time "
                f"caps=video/x-raw,format=YUY2,width={self._width},"
                f"height={self._height},framerate={self._fps}/1,"
                f"pixel-aspect-ratio=1/1,colorimetry=2:4:7:1,"
                f"interlace-mode=progressive ! "
                f"queue max-size-buffers=1 max-size-bytes=0 "
                f"max-size-time=0 leaky=downstream ! "
                f"{self._v4l2sink_segment()}"
            )
            appsrc_bytes = self._width * self._height * 2
        else:
            convert = self._convert_segment(self._output_format)
            self._vcam_used_cuda = "cudaconvert" in convert
            self._vcam_pipeline = Gst.parse_launch(
                f"appsrc name=src is-live=true format=time "
                f"caps=video/x-raw,format=BGRA,width={self._width},"
                f"height={self._height},framerate={self._fps}/1 ! "
                f"queue max-size-buffers=1 max-size-bytes=0 "
                f"max-size-time=0 leaky=downstream ! "
                f"{convert} ! "
                f"video/x-raw,format={self._output_format},width={self._width},"
                f"height={self._height},framerate={self._fps}/1 ! "
                f"{self._v4l2sink_segment()}"
            )
            appsrc_bytes = self._width * self._height * 4
        self._vcam_appsrc = self._vcam_pipeline.get_by_name("src")
        if self._vcam_appsrc:
            self._vcam_appsrc.set_property("max-buffers", 1)
            self._vcam_appsrc.set_property("max-bytes", appsrc_bytes)
            self._vcam_appsrc.set_property("leaky-type", 2)
            self._vcam_appsrc.set_property("block", False)

        vbus = self._vcam_pipeline.get_bus()
        vbus.add_signal_watch()
        vbus.connect("message::error", self._on_vcam_error)

    def _on_preview_sample(self, appsink, capture_generation=None):
        """Deliver passthrough frames to preview and any active recording."""
        with self._callback_lock:
            self._callbacks_in_flight += 1
        if not self._running:
            with self._callback_lock:
                self._callbacks_in_flight -= 1
            return Gst.FlowReturn.EOS
        try:
            sample = appsink.emit("pull-sample")
            if not sample:
                return Gst.FlowReturn.OK
            capture_time = self._capture_recording_time(
                sample, appsink.get_parent(), capture_generation)

            # Keep the recorded video clock advancing while the preview is frozen.
            if self._paused:
                frozen = self._frozen_frame
                if frozen is not None:
                    self._mark_capture_started()
                    if self._recording and self._rec_appsrc:
                        self._push_recording_frame(
                            frozen, sample.get_buffer().duration, capture_time=capture_time)
                return Gst.FlowReturn.OK

            buf = sample.get_buffer()
            ok, info = buf.map(Gst.MapFlags.READ)
            if not ok:
                return Gst.FlowReturn.OK

            frame_data = bytes(info.data)
            duration = buf.duration
            buf.unmap(info)
            self._mark_capture_started()

            with self._lock:
                self._latest_frame = frame_data

            if self._vcam_enabled and self._running:
                self._send_macos_virtual_camera_frame(frame_data)

            if self._recording and self._rec_appsrc:
                self._push_recording_frame(frame_data, duration, capture_time=capture_time)

            self._frame_count += 1
            return Gst.FlowReturn.OK
        finally:
            with self._callback_lock:
                self._callbacks_in_flight -= 1

    def set_effects_fps(self, efps: int):
        """Change effects throttle at runtime — no pipeline restart needed."""
        self._effects_fps = min(efps, self._fps)

    def _on_effects_sample(self, appsink, capture_generation=None):
        """Capture callback — composites EVERY frame inline for zero edge lag.

        Architecture:
        - Background thread: runs heavy AI inference to update the alpha mask
        - Inline (this callback): composites the CURRENT frame with latest alpha
          + applies face effects, beautify, mirror (all lightweight)

        Result: edges always match the current frame position. The alpha mask
        may be 1-2 frames old but compositing is always fresh.
        """
        with self._callback_lock:
            self._callbacks_in_flight += 1
        if not self._running:
            with self._callback_lock:
                self._callbacks_in_flight -= 1
            return Gst.FlowReturn.EOS
        try:
            sample = appsink.emit("pull-sample")
            if not sample:
                return Gst.FlowReturn.OK
            capture_time = self._capture_recording_time(
                sample, appsink.get_parent(), capture_generation)

            buf = sample.get_buffer()
            ok, info = buf.map(Gst.MapFlags.READ)
            if not ok:
                return Gst.FlowReturn.OK

            frame_data = bytes(info.data)
            # Copy timing info before unmapping — buf may be recycled after unmap
            buf_pts = buf.pts
            buf_duration = buf.duration
            buf.unmap(info)

            expected = self._width * self._height * 4
            if len(frame_data) != expected:
                return Gst.FlowReturn.OK

            self._mark_capture_started()
            self._frame_count += 1

            # Paused: push frozen frame, skip all processing
            paused = self._paused
            output = self._frozen_frame if paused else None
            if output is not None:
                self._note_effect_result(False)
                appsrc = self._vcam_appsrc
                if self._vcam_enabled and self._running:
                    if appsrc:
                        vcam_buf = Gst.Buffer.new_allocate(None, len(output), None)
                        vcam_buf.fill(0, output)
                        vcam_buf.pts = buf_pts
                        vcam_buf.duration = buf_duration
                        appsrc.emit("push-buffer", vcam_buf)
                    else:
                        self._send_macos_virtual_camera_frame(output)
                if self._recording and self._rec_appsrc:
                    self._push_recording_frame(output, buf_duration, capture_time=capture_time)
                return Gst.FlowReturn.OK

            # Background: kick off alpha inference (heavy, non-blocking)
            if self._alpha_worker_enabled and self._alpha_callback:
                if self._inference_due():
                    self._submit_alpha_frame(frame_data, self._width, self._height)

            # Inline: composite current frame with latest alpha + all light effects
            source = EffectFrameSource(
                buf_pts, buf_duration, capture_time,
                self._capture_generation if capture_generation is None
                else capture_generation)
            output, processed, source = self._run_effect_callback(
                frame_data, self._width, self._height, source)
            if source is None:
                # A delayed stage has no finished frame for this slot.
                return Gst.FlowReturn.OK
            buf_pts, buf_duration, capture_time = (
                source.pts, source.duration, source.capture_time)
            self._tick_output_frame()

            # Store for preview
            with self._lock:
                self._latest_frame = output

            # Push to vcam at full fps
            appsrc = self._vcam_appsrc
            if self._vcam_enabled and self._running:
                if appsrc:
                    vcam_buf = Gst.Buffer.new_allocate(None, len(output), None)
                    vcam_buf.fill(0, output)
                    vcam_buf.pts = buf_pts
                    vcam_buf.duration = buf_duration
                    appsrc.emit("push-buffer", vcam_buf)
                else:
                    self._send_macos_virtual_camera_frame(output)

            # Push to recording if active
            if self._recording and self._rec_appsrc:
                self._push_recording_frame(output, buf_duration, capture_time=capture_time)

            self._note_effect_result(processed and not paused)
            return Gst.FlowReturn.OK
        finally:
            with self._callback_lock:
                self._callbacks_in_flight -= 1

    def _on_effects_sample_gpu(self, appsink, capture_generation=None):
        """Device-resident capture callback (GpuFramePath).

        Per frame: one small native-format ingest copy, one H2D, effects on
        the GPU, one YUY2 D2H directly into the outgoing Gst buffer. BGRA
        only materializes on frames where preview/recording/CPU stages ask.
        """
        with self._callback_lock:
            self._callbacks_in_flight += 1
        if not self._running:
            with self._callback_lock:
                self._callbacks_in_flight -= 1
            return Gst.FlowReturn.EOS
        try:
            sample = appsink.emit("pull-sample")
            if not sample:
                return Gst.FlowReturn.OK
            capture_time = self._capture_recording_time(
                sample, appsink.get_parent(), capture_generation)
            buf = sample.get_buffer()
            buf_pts = buf.pts
            buf_duration = buf.duration

            # Replay the BGRA recording frame independently of virtual-camera output.
            paused = self._paused
            if paused:
                frozen = self._frozen_frame
                frozen_yuy2 = self._frozen_yuy2
                if frozen_yuy2 is not None or (
                    frozen is not None and not (self._vcam_enabled and self._vcam_appsrc)
                ):
                    self._mark_capture_started()
                    self._note_effect_result(False)
                    if frozen_yuy2 is not None:
                        self._push_yuy2_bytes(frozen_yuy2, buf_pts, buf_duration)
                    if frozen is not None and self._recording and self._rec_appsrc:
                        self._push_recording_frame(frozen, buf_duration, capture_time=capture_time)
                    return Gst.FlowReturn.OK

            negotiated_size = None
            try:
                proc = self._frame_processor
                s = sample.get_caps().get_structure(0)
                is_jpeg = s.get_name() == "image/jpeg"
                fmt = "JPEG" if is_jpeg else s.get_string("format")
                width = s.get_value("width")
                height = s.get_value("height")
                negotiated_size = (width, height)
                if proc is None:
                    self._note_effect_result(False)
                    self._replay_last_yuy2(
                        negotiated_size, buf_pts, buf_duration)
                    return Gst.FlowReturn.OK
                if not proc.configure(width, height, fmt):
                    raise _GpuPathFatal(
                        f"appsink negotiated unsupported {fmt} {width}x{height}")
                self._gpu_frame_size = (width, height)

                ok, info = buf.map(Gst.MapFlags.READ)
                if not ok:
                    return Gst.FlowReturn.OK
                try:
                    if is_jpeg:
                        grace = self._gpu_jpeg_startup_grace
                        if grace > 0:
                            self._gpu_jpeg_startup_grace = grace - 1
                        try:
                            proc.ingest_jpeg(info.data)
                        except Exception as exc:
                            if grace > 0:
                                raise _GpuJpegStartupFrame(str(exc)) from exc
                            raise
                    else:
                        proc.ingest(info.data)
                finally:
                    buf.unmap(info)

                self._mark_capture_started()
                self._frame_count += 1
                if self._frame_plan is not None:
                    gpu_pure, mirror, inline = self._frame_plan()
                else:
                    gpu_pure, mirror, inline = True, False, True
                inference_due = self._inference_due()

                if gpu_pure:
                    if not self._inference_allowed():
                        # A retired pipelined stage job still owns the
                        # matte state; emit nothing for this slot.
                        self._gpu_path_errors = 0
                        return Gst.FlowReturn.OK
                    try:
                        processed = proc.composite(
                            mirror=mirror, inline_inference=inline)
                    except CancelledError:
                        # Quit cancelled this frame. Do not publish source pixels
                        # or bridge the gap with a frame under the cancelled PTS.
                        return Gst.FlowReturn.OK
                    if (not inline and self._alpha_worker_enabled
                            and self._alpha_callback and inference_due):
                        src = proc.download_bgra(source=True)
                        self._submit_alpha_frame(src.tobytes(), width, height)
                else:
                    # Mixed mode: CPU stages run through the legacy bytes
                    # callback on the GPU-converted source frame.
                    frame_bytes = proc.download_bgra(source=True).tobytes()
                    if (self._alpha_worker_enabled and self._alpha_callback
                            and inference_due):
                        self._submit_alpha_frame(frame_bytes, width, height)
                    source = EffectFrameSource(
                        buf_pts, buf_duration, capture_time,
                        self._capture_generation if capture_generation is None
                        else capture_generation)
                    output, processed, source = self._run_effect_callback(
                        frame_bytes, width, height, source)
                    if source is None:
                        # No finished delayed frame for this slot; never emit
                        # the unprocessed current source instead.
                        self._gpu_path_errors = 0
                        return Gst.FlowReturn.OK
                    buf_pts, buf_duration, capture_time = (
                        source.pts, source.duration, source.capture_time)
                    if output is not frame_bytes:
                        proc.set_output_bgra(output)

                # BGRA copy only for consumers that actually need one.
                if (self._preview_enabled and self._preview_callback) \
                        or (self._recording and self._rec_appsrc):
                    out_bgra = proc.download_bgra()
                    with self._lock:
                        self._latest_frame = out_bgra
                    if self._recording and self._rec_appsrc:
                        frozen = self._frozen_frame if self._paused else None
                        self._push_recording_frame(
                            frozen if frozen is not None else out_bgra.tobytes(),
                            buf_duration, capture_time=capture_time,
                        )

                appsrc = self._vcam_appsrc
                if self._vcam_enabled and self._running and appsrc:
                    # PyGObject maps buffers as a bytes COPY, so the pinned
                    # download + C-side fill() is the only correct way to
                    # get the frame into the outgoing buffer.
                    payload = proc.download_yuy2().tobytes()
                    if self._paused and self._frozen_yuy2 is None:
                        self._frozen_yuy2 = payload
                    self._last_good_yuy2 = (payload, (width, height))
                    vcam_buf = Gst.Buffer.new_allocate(None, len(payload), None)
                    vcam_buf.fill(0, payload)
                    vcam_buf.pts = buf_pts
                    vcam_buf.duration = buf_duration
                    appsrc.emit("push-buffer", vcam_buf)

                self._gpu_path_errors = 0
                self._note_effect_result(processed and not paused)
                self._tick_output_frame()
                return Gst.FlowReturn.OK
            except _GpuJpegStartupFrame as e:
                print("[NV Broadcast] Skipped unreadable camera frame at "
                      f"stream start: {e}", flush=True)
                if negotiated_size is not None:
                    try:
                        self._replay_last_yuy2(
                            negotiated_size, buf_pts, buf_duration)
                    except Exception:
                        pass
                return Gst.FlowReturn.OK
            except Exception as e:
                self._note_effect_result(False)
                if isinstance(e, _GpuPathFatal):
                    self._gpu_path_errors = 3
                else:
                    self._gpu_path_errors += 1
                print(f"[NV Broadcast] GPU frame path error "
                      f"({self._gpu_path_errors}/3): {e}", flush=True)
                # Bridge the gap with the last good frame so the virtual
                # camera never stalls while transient failures accumulate
                # or the demotion rebuild is in flight.
                if negotiated_size is not None:
                    try:
                        self._replay_last_yuy2(
                            negotiated_size, buf_pts, buf_duration)
                    except Exception:
                        pass
                if self._gpu_path_errors >= 3:
                    self._gpu_path_errors = 0
                    if self._gpu_jpeg_active and not self._gpu_jpeg_demoted:
                        # Stage 1: give up only on GPU JPEG decode and
                        # rebuild with jpegdec feeding the same GPU path.
                        self._gpu_jpeg_demoted = True
                        print("[NV Broadcast] Demoting GPU JPEG decode to "
                              "jpegdec", flush=True)
                        GLib.idle_add(self._queue_rebuild)
                    elif not self._gpu_path_demoted:
                        # Stage 2: one-shot demotion, mirroring
                        # _cuda_convert_demoted — legacy BGRA path for good.
                        self._gpu_path_demoted = True
                        print("[NV Broadcast] Demoting to CPU frame path",
                              flush=True)
                        GLib.idle_add(self._queue_rebuild)
                return Gst.FlowReturn.OK
        finally:
            with self._callback_lock:
                self._callbacks_in_flight -= 1

    def _push_yuy2_bytes(self, payload: bytes, pts, duration) -> None:
        appsrc = self._vcam_appsrc
        if not (self._vcam_enabled and self._running and appsrc):
            return
        vcam_buf = Gst.Buffer.new_allocate(None, len(payload), None)
        vcam_buf.fill(0, payload)
        vcam_buf.pts = pts
        vcam_buf.duration = duration
        appsrc.emit("push-buffer", vcam_buf)

    def _replay_last_yuy2(self, frame_size, pts, duration) -> None:
        last = self._last_good_yuy2
        if (
            last is not None
            and last[1] == frame_size
            and len(last[0]) == frame_size[0] * frame_size[1] * 2
        ):
            self._push_yuy2_bytes(last[0], pts, duration)

    def _update_alpha_bg(self, frame_data, width, height):
        """Run alpha inference in background — never blocks the capture."""
        if self._alpha_callback:
            self._alpha_callback(frame_data, width, height)

    def _capture_recording_time(self, sample, capture_pipeline=_CURRENT_CAPTURE, capture_generation=None):
        """Snapshot the sample's event time before effects can delay delivery.

        The appsink's actual parent and signal generation identify the source,
        so a retiring appsink cannot use a replacement pipeline's base. Only
        the integer generation is signal user-data, avoiding a reference cycle.
        A token is retained even before Rec starts, to reject that old frame if
        a recording starts while the callback is processing it.
        """
        capture = self._pipeline if capture_pipeline is _CURRENT_CAPTURE else capture_pipeline
        generation = (self._capture_generation if capture_generation is None
                      else capture_generation)
        with self._recording_lock:
            session = self._recording_session
            recording = self._recording
        invalid = _RecordingFrameTime(session, generation, capture)
        if not recording or capture is None:
            return invalid
        try:
            clock = capture.get_clock()
            base = capture.get_base_time()
            segment = sample.get_segment()
            pts = sample.get_buffer().pts
            if (clock is None or not 0 <= base < Gst.CLOCK_TIME_NONE
                    or pts == Gst.CLOCK_TIME_NONE or segment is None
                    or segment.format != Gst.Format.TIME):
                return invalid
            running = segment.to_running_time(Gst.Format.TIME, pts)
            if running == Gst.CLOCK_TIME_NONE or not 0 <= base + running < Gst.CLOCK_TIME_NONE:
                return invalid
            return _RecordingFrameTime(session, generation, capture, clock, base + running)
        except (AttributeError, TypeError, ValueError, OverflowError):
            return invalid

    def _push_recording_frame(self, payload, duration=Gst.CLOCK_TIME_NONE, *, capture_time=None):
        """Rebase a proven capture event onto the recorder's shared clock.

        Camera PTS can be minutes old relative to Rec's origin. Convert its
        segment running time to an absolute event on the capture clock, then
        subtract the recorder base. Processing time must not become A/V skew.
        Missing source timing and legacy callers retain arrival timestamps.
        A stale session/source, different clock, or pre-Rec event is dropped.
        """
        with self._recording_lock:
            appsrc = self._rec_appsrc
            recorder = self._recording_pipeline
            session = self._recording_session
            mapping_clock = self._recording_capture_clock
            if not (self._recording and appsrc):
                return Gst.FlowReturn.FLUSHING
        pts = None
        mapping_base = None
        if capture_time is not None:
            if (capture_time.capture_pipeline is None
                    or capture_time.session != session
                    or capture_time.capture_generation != self._capture_generation
                    or capture_time.capture_pipeline is not self._pipeline):
                return Gst.FlowReturn.OK
            if capture_time.absolute_time is not None and mapping_clock is not None:
                if (recorder is None or capture_time.clock != mapping_clock
                        or recorder.get_clock() != capture_time.clock
                        or capture_time.capture_pipeline.get_clock() != capture_time.clock):
                    return Gst.FlowReturn.OK
                base = recorder.get_base_time()
                if not 0 <= base < Gst.CLOCK_TIME_NONE:
                    return Gst.FlowReturn.OK
                pts = capture_time.absolute_time - base
                if not 0 <= pts < Gst.CLOCK_TIME_NONE:
                    return Gst.FlowReturn.OK
                mapping_base = base
        buffer = Gst.Buffer.new_allocate(None, len(payload), None)
        buffer.fill(0, payload)
        if duration == Gst.CLOCK_TIME_NONE or not duration:
            duration = Gst.SECOND // max(1, self._fps)
        buffer.duration = duration
        # appsrc is explicitly nonblocking. Serialize this final identity check
        # and enqueue with stop/restart, without holding the lock across effects.
        with self._recording_lock:
            if (not self._recording or session != self._recording_session
                    or appsrc is not self._rec_appsrc
                    or recorder is not self._recording_pipeline):
                return Gst.FlowReturn.FLUSHING
            if capture_time is not None and (
                    capture_time.capture_generation != self._capture_generation
                    or capture_time.capture_pipeline is not self._pipeline):
                return Gst.FlowReturn.OK
            if mapping_base is not None and (
                    recorder.get_clock() != capture_time.clock
                    or capture_time.capture_pipeline.get_clock() != capture_time.clock
                    or recorder.get_base_time() != mapping_base):
                return Gst.FlowReturn.OK
            if pts is None and recorder is not None:
                # Keep arrival fallback explicit when its clock is usable, so
                # later mapped events cannot move backward. Do not clamp them.
                try:
                    clock, base = recorder.get_clock(), recorder.get_base_time()
                    now = clock.get_time() if clock is not None else Gst.CLOCK_TIME_NONE
                    if 0 <= base <= now < Gst.CLOCK_TIME_NONE:
                        pts = now - base
                except (AttributeError, TypeError, ValueError, OverflowError):
                    pass
            if (pts is not None and self._recording_last_pts is not None
                    and pts <= self._recording_last_pts):
                return Gst.FlowReturn.OK
            if pts is not None:
                buffer.pts = pts
                buffer.dts = pts
            result = appsrc.emit("push-buffer", buffer)
            if result == Gst.FlowReturn.OK and pts is not None:
                self._recording_last_pts = pts
            return result

    @staticmethod
    def _recording_audio_source(mic_device: str = "") -> tuple[str | None, str]:
        """Use the same live source check as Meeting's separate WAV capture."""
        return probe_audio_source(mic_device) if mic_device else probe_audio_source()

    def set_recording_error_callback(self, callback):
        self._recording_error_callback = callback

    def set_recording_finalize_callback(self, callback):
        self._recording_finalize_callback = callback

    def _remove_recording_bus_watch(self):
        bus = self._recording_bus
        if bus is not None:
            if self._recording_bus_handler:
                bus.disconnect(self._recording_bus_handler)
            bus.remove_signal_watch()
        self._recording_bus = None
        self._recording_bus_handler = 0

    @staticmethod
    def _recording_error_is_video_encoder(message) -> bool:
        """Return whether a GStreamer error came from the selected encoder.

        Audio-source, AAC, muxer, and filesink failures must not blacklist a
        proven video encoder.  The recording graphs give only the selected
        H.264 element this stable name so attribution does not depend on
        localized or driver-specific error text.
        """
        if message is None:
            return False
        try:
            source = message.src
            return bool(
                source is not None
                and source.get_name() == "recording_video_encoder"
            )
        except Exception:
            return False

    def _invalidate_failed_recording_encoder(self, message) -> bool:
        """Drop a selected encoder only for an error emitted by that element."""
        if not self._recording_error_is_video_encoder(message):
            return False

        with self._recording_codec_probe_lock:
            encoder_name = self._recording_encoder_name
            if not encoder_name:
                return False
            self._recording_encoder_exclusions.add(encoder_name)
            # Invalidate any worker result that was based on the failed choice.
            self._recording_codec_probe_generation += 1
            self._recording_encoder_name = ""
            self._recording_encoder = ""
            self._recording_encoder_probe_error = ""
            self._recording_aac_candidates = []
            self._recording_aac_probe_errors = []
            self._recording_codec_probe_state = "idle"
            self._recording_encoder_probe_thread = None

        print(
            f"[NV Broadcast] Recording encoder {encoder_name} failed at runtime; "
            "probing the next fallback",
            flush=True,
        )
        return True

    def _on_recording_error(self, _bus, message, recording_pipeline):
        if recording_pipeline is not self._recording_pipeline or not self._recording:
            return
        error, debug = message.parse_error()
        retry_video_encoder = self._invalidate_failed_recording_encoder(message)
        self._recording_audio_error = error.message
        self._recording_has_audio = False
        with self._recording_lock:
            self._recording = False
            self._rec_appsrc = None
            self._recording_pipeline = None
        self._recording_finalizing = True
        self._recording_finalize_success = False
        self._recording_finalize_done.clear()
        self._remove_recording_bus_watch()
        print(f"[NV Broadcast] Recording failed: {error.message}", flush=True)
        if debug:
            print(f"[NV Broadcast] Recording debug: {debug}", flush=True)
        # A failing PipeWire source can hang while changing to NULL. Keep the
        # GTK main loop responsive while its GStreamer resources are released.
        def _cleanup_failed_recording():
            try:
                recording_pipeline.set_state(Gst.State.NULL)
            finally:
                self._recording_finalizing = False
                self._recording_finalize_done.set()
                if retry_video_encoder:
                    self.prepare_recording_codecs()

        threading.Thread(target=_cleanup_failed_recording, daemon=True).start()
        if self._recording_error_callback:
            self._recording_error_callback(error.message)

    @staticmethod
    def _probe_recording_graph(graph: str) -> tuple[bool, str]:
        """Run an encode probe in a process that can be killed if a driver hangs."""
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "nvbroadcast.video.recording_probe",
                    graph,
                ],
                capture_output=True,
                text=True,
                timeout=4,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, "encode probe process timed out"
        except Exception as exc:
            return False, str(exc) or exc.__class__.__name__

        prefix = "NVBROADCAST_RECORDING_PROBE="
        for line in reversed(result.stdout.splitlines()):
            if not line.startswith(prefix):
                continue
            try:
                payload = json.loads(line[len(prefix):])
            except (TypeError, ValueError):
                break
            usable = payload.get("usable") is True
            error = str(payload.get("error") or "")
            return usable, error

        detail = (result.stderr or result.stdout).strip().replace("\n", " | ")
        if len(detail) > 500:
            detail = detail[-500:]
        return False, detail or f"encode probe exited with status {result.returncode}"

    def _recording_encoder_candidates(self) -> list[tuple[str, str]]:
        """Return installed H.264 encoder graphs in preferred order."""
        from nvbroadcast.core.platform import IS_MACOS

        candidates: list[tuple[str, str]] = []
        cpu_nv12 = "videoconvert n-threads=2 qos=false ! video/x-raw,format=NV12"
        if (
            not IS_MACOS
            and "nvautogpuh264enc" not in self._recording_encoder_exclusions
            and self._has_gst_element("nvautogpuh264enc")
        ):
            candidates.append((
                "nvautogpuh264enc",
                f"{cpu_nv12} ! nvautogpuh264enc "
                "preset=p4 tune=low-latency bitrate=8000 "
                "name=recording_video_encoder",
            ))
        if (
            not IS_MACOS
            and "nvcudah264enc" not in self._recording_encoder_exclusions
            and self._has_gst_element("nvcudah264enc")
        ):
            candidates.append((
                "nvcudah264enc",
                f"{cpu_nv12} ! nvcudah264enc "
                "preset=p4 tune=low-latency bitrate=8000 "
                "name=recording_video_encoder",
            ))
        if (
            not IS_MACOS
            and "nvh264enc" not in self._recording_encoder_exclusions
            and self._has_gst_element("nvh264enc")
        ):
            # Older GStreamer exposes only this fixed-device NVENC element.
            # Newer drivers can reject all of its legacy presets, so it must
            # pass the same real encode probe as every other candidate.
            candidates.append((
                "nvh264enc",
                f"{cpu_nv12} ! nvh264enc "
                "preset=low-latency-hq bitrate=8000 "
                "name=recording_video_encoder",
            ))
        if (
            "x264enc" not in self._recording_encoder_exclusions
            and self._has_gst_element("x264enc")
        ):
            candidates.append((
                "x264enc",
                "videoconvert n-threads=2 qos=false ! "
                "video/x-raw,format=I420 ! "
                "x264enc tune=zerolatency speed-preset=ultrafast bitrate=8000 "
                "name=recording_video_encoder",
            ))
        if (
            "openh264enc" not in self._recording_encoder_exclusions
            and self._has_gst_element("openh264enc")
        ):
            candidates.append((
                "openh264enc",
                "videoconvert n-threads=2 qos=false ! "
                "video/x-raw,format=I420 ! "
                "openh264enc rate-control=bitrate complexity=low bitrate=8000000 "
                "name=recording_video_encoder",
            ))
        return candidates

    def _find_recording_encoder(self) -> tuple[str, str]:
        """Return the first H.264 encoder that completes a real frame."""
        if not self._has_gst_element("h264parse"):
            raise RuntimeError("No usable H.264 recording encoder is available")

        failures = []
        for name, encoder in self._recording_encoder_candidates():
            graph = (
                "videotestsrc num-buffers=2 ! "
                f"video/x-raw,format=BGRA,width={self._width},"
                f"height={self._height},framerate={self._fps}/1 ! "
                f"{encoder} ! h264parse config-interval=-1 ! "
                "video/x-h264,stream-format=avc,alignment=au ! "
                "fakesink name=probe_sink sync=false"
            )
            usable, error = self._probe_recording_graph(graph)
            if usable:
                print(f"[NV Broadcast] Recording encoder: {name}", flush=True)
                return name, encoder
            failures.append(f"{name}: {error}")

        if failures:
            print(
                "[NV Broadcast] H.264 encoder probes failed: "
                + "; ".join(failures),
                flush=True,
            )
        raise RuntimeError("No usable H.264 recording encoder is available")

    def _find_recording_aac_encoders(
        self,
    ) -> tuple[list[tuple[str, str]], list[str]]:
        """Probe installed AAC encoders before a UI recording can use them."""
        usable_candidates: list[tuple[str, str]] = []
        failures: list[str] = []
        for aac_encoder, pcm_format in (
            ("avenc_aac", "F32LE"),
            ("voaacenc", "S16LE"),
            ("fdkaacenc", "S16LE"),
        ):
            if not self._has_gst_element(aac_encoder):
                continue
            usable, error = self._probe_recording_graph(
                "audiotestsrc num-buffers=8 samplesperbuffer=256 ! "
                "audioconvert ! audioresample ! "
                f"audio/x-raw,format={pcm_format},layout=interleaved,"
                "rate=48000,channels=1 ! "
                f"{aac_encoder} bitrate=128000 ! aacparse ! "
                "audio/mpeg,mpegversion=4,stream-format=raw ! "
                "fakesink name=probe_sink sync=false"
            )
            if usable:
                usable_candidates.append((aac_encoder, pcm_format))
            else:
                failures.append(f"{aac_encoder}: {error}")
        if failures:
            print(
                "[NV Broadcast] AAC encoder probes failed: "
                + "; ".join(failures),
                flush=True,
            )
        return usable_candidates, failures

    def prepare_recording_codecs(self) -> None:
        """Warm video and audio codec probes without blocking the caller."""
        with self._recording_codec_probe_lock:
            if self._recording_codec_probe_state in {"running", "succeeded"}:
                return
            thread = self._recording_encoder_probe_thread
            if thread is not None and thread.is_alive():
                return

            self._recording_codec_probe_generation += 1
            generation = self._recording_codec_probe_generation
            done = threading.Event()
            self._recording_encoder_probe_done = done
            self._recording_encoder_probe_error = ""
            self._recording_codec_probe_state = "running"
            self._recording_codec_probe_started_at = time.monotonic()

            def _prepare():
                error = ""
                encoder_name = ""
                encoder = ""
                aac_candidates: list[tuple[str, str]] = []
                aac_errors: list[str] = []
                try:
                    encoder_name, encoder = self._find_recording_encoder()
                    aac_candidates, aac_errors = (
                        self._find_recording_aac_encoders()
                    )
                except Exception as exc:
                    error = str(exc) or exc.__class__.__name__
                finally:
                    with self._recording_codec_probe_lock:
                        if generation == self._recording_codec_probe_generation:
                            if error:
                                self._recording_encoder_probe_error = error
                                self._recording_codec_probe_state = "failed"
                            else:
                                self._recording_encoder_name = encoder_name
                                self._recording_encoder = encoder
                                self._recording_aac_candidates = aac_candidates
                                self._recording_aac_probe_errors = aac_errors
                                self._recording_codec_probe_state = "succeeded"
                            self._recording_encoder_probe_thread = None
                        done.set()

            thread = threading.Thread(
                target=_prepare,
                name="recording-codec-probe",
                daemon=True,
            )
            self._recording_encoder_probe_thread = thread
        try:
            thread.start()
        except Exception as exc:
            with self._recording_codec_probe_lock:
                if generation == self._recording_codec_probe_generation:
                    self._recording_encoder_probe_error = (
                        str(exc) or exc.__class__.__name__
                    )
                    self._recording_codec_probe_state = "failed"
                    self._recording_encoder_probe_thread = None
                    done.set()

    def prepare_recording_encoder(self) -> None:
        """Backward-compatible alias for warming all recording codecs."""
        self.prepare_recording_codecs()

    def _select_recording_encoder(self, *, wait: bool = True) -> str:
        """Read a completed codec probe, optionally waiting off UI paths."""
        while True:
            start_probe = False
            with self._recording_codec_probe_lock:
                state = self._recording_codec_probe_state
                if state == "succeeded":
                    if not self._recording_encoder:
                        raise RuntimeError(
                            "No usable H.264 recording encoder is available"
                        )
                    return self._recording_encoder
                if state == "failed":
                    error = self._recording_encoder_probe_error or (
                        "No usable H.264 recording encoder is available"
                    )
                    # A later attempt may retry transient driver/session errors.
                    self._recording_codec_probe_state = "idle"
                    self._recording_encoder_probe_thread = None
                    self._recording_encoder_probe_error = ""
                    raise RuntimeError(error)
                if state == "idle":
                    start_probe = True
                    done = None
                    started_at = 0.0
                else:
                    done = self._recording_encoder_probe_done
                    started_at = self._recording_codec_probe_started_at

            if start_probe:
                self.prepare_recording_codecs()
                continue

            elapsed = max(0.0, time.monotonic() - started_at)
            remaining = self._RECORDING_CODEC_PROBE_TIMEOUT_SECONDS - elapsed
            if not wait:
                if remaining <= 0:
                    raise RuntimeError("H.264 recording encoder check timed out")
                raise RuntimeError("Recording codec check is still running")
            if remaining <= 0 or done is None or not done.wait(remaining):
                raise RuntimeError("H.264 recording encoder check timed out")

    def start_recording(
        self, filepath: str, *, wait_for_codecs: bool = True, mic_device: str = ""
    ):
        """Start recording the processed output to an MP4 file."""
        if self._recording or self._recording_finalizing:
            raise RuntimeError("A recording is active or still finalizing")
        self._recording_has_audio = False
        self._recording_audio_error = ""
        self._recording_aac_encoder = ""
        self._recording_finalize_success = False

        encoder = self._select_recording_encoder(wait=wait_for_codecs)
        with self._recording_codec_probe_lock:
            aac_candidates = list(self._recording_aac_candidates)
            aac_probe_errors = list(self._recording_aac_probe_errors)
        video_tail = (
            f"{encoder} ! h264parse config-interval=-1 ! "
            "video/x-h264,stream-format=avc,alignment=au"
        )

        source, audio_error = (self._recording_audio_source(mic_device) if mic_device
                               else self._recording_audio_source())
        recording_pipeline = None
        has_audio = False
        if source:
            # Codec warmup has already proved these concrete AAC graphs.
            aac_errors = list(aac_probe_errors)
            for aac_encoder, pcm_format in aac_candidates:
                try:
                    recording_pipeline = Gst.parse_launch(
                        f"mp4mux name=mux fragment-duration=1000 ! filesink name=recfile "
                        f"appsrc name=recsrc is-live=true format=time "
                        f"do-timestamp=true "
                        f"caps=video/x-raw,format=BGRA,width={self._width},"
                        f"height={self._height},framerate={self._fps}/1 ! "
                        f"queue max-size-buffers=3 leaky=downstream ! "
                        f"{video_tail} ! mux.video_0 "
                        f"{source} name=recording_audio_source ! audioconvert ! audioresample ! "
                        f"audio/x-raw,format={pcm_format},layout=interleaved,"
                        f"rate=48000,channels=1 ! "
                        f"queue max-size-buffers=10 ! "
                        f"{aac_encoder} bitrate=128000 ! aacparse ! "
                        f"audio/mpeg,mpegversion=4,stream-format=raw ! mux.audio_0"
                    )
                except GLib.Error as exc:
                    aac_errors.append(f"{aac_encoder}: {exc.message}")
                    continue
                has_audio = True
                self._recording_aac_encoder = aac_encoder
                break
            if not has_audio:
                audio_error = (f"{source}: {'; '.join(aac_errors)}" if aac_errors
                               else "No AAC recording encoder is installed")

        if recording_pipeline is None:
            recording_pipeline = Gst.parse_launch(
                f"appsrc name=recsrc is-live=true format=time "
                f"do-timestamp=true "
                f"caps=video/x-raw,format=BGRA,width={self._width},"
                f"height={self._height},framerate={self._fps}/1 ! "
                f"queue max-size-buffers=3 leaky=downstream ! "
                f"{video_tail} ! "
                f"mp4mux fragment-duration=1000 ! "
                f"filesink name=recfile"
            )
            print(f"[NV Broadcast] Recording video only: {audio_error}", flush=True)

        # User-selected device names and paths must be properties, not pipeline
        # syntax: quotes and spaces in them must remain literal values.
        if has_audio and mic_device:
            prop, target = audio_source_target(source, mic_device)
            recording_pipeline.get_by_name("recording_audio_source").set_property(prop, target)
        recording_pipeline.get_by_name("recfile").set_property("location", filepath)
        rec_appsrc = recording_pipeline.get_by_name("recsrc")
        rec_appsrc.set_property("block", False)
        # Audio must not select an unrelated recorder clock: samples carry
        # absolute event times on this capture clock. The actual clock is
        # checked again when each processed frame is delivered.
        capture = self._pipeline
        capture_clock = capture.get_clock() if capture is not None else None
        if capture_clock is not None:
            recording_pipeline.use_clock(capture_clock)
        recording_bus = recording_pipeline.get_bus()
        if recording_pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            startup_error = recording_bus.timed_pop_filtered(
                0, Gst.MessageType.ERROR
            )
            retry_video_encoder = self._invalidate_failed_recording_encoder(
                startup_error
            )
            self._recording_finalizing = True
            self._recording_finalize_success = False
            self._recording_finalize_done.clear()

            def _cleanup_failed_start():
                try:
                    recording_pipeline.set_state(Gst.State.NULL)
                finally:
                    self._recording_finalizing = False
                    self._recording_finalize_done.set()
                    if retry_video_encoder:
                        self.prepare_recording_codecs()

            threading.Thread(
                target=_cleanup_failed_start,
                name="recording-start-cleanup",
                daemon=True,
            ).start()
            raise RuntimeError("Recording pipeline could not start")
        with self._recording_lock:
            self._recording_session += 1
            self._recording_last_pts = None
            # Without a clock at Rec start, preserve video with arrival timing
            # for this session instead of later dropping every camera frame.
            self._recording_capture_clock = capture_clock
            self._recording_pipeline = recording_pipeline
            self._rec_appsrc = rec_appsrc
            self._recording_has_audio = has_audio
            self._recording_audio_error = audio_error
            self._recording = True
        recording_bus.add_signal_watch()
        self._recording_bus = recording_bus
        self._recording_bus_handler = recording_bus.connect(
            "message::error", self._on_recording_error, recording_pipeline
        )
        print(f"[NV Broadcast] Recording started: {filepath}")

    def stop_recording(self, *, wait: bool = True):
        """Stop recording and finalize the MP4 file."""
        with self._recording_lock:
            if not self._recording:
                return False
            self._recording = False
            recording_pipeline = self._recording_pipeline
            recording_appsrc = self._rec_appsrc
            self._recording_pipeline = None
            self._rec_appsrc = None
        self._remove_recording_bus_watch()
        if recording_pipeline is None:
            return False
        self._recording_finalizing = True
        self._recording_finalize_success = False
        self._recording_finalize_done.clear()

        finished = threading.Event()
        result = {"finalized": False, "error": "Timed out finalizing the recording"}
        finalize_callback = self._recording_finalize_callback

        def _finalize():
            # Both appsrc and the live audio source must receive EOS. Ending
            # only appsrc leaves audio running until the timeout, producing an
            # audio track up to two seconds longer than the video.
            try:
                # Wake appsrc's streaming task before sending synchronous EOS
                # to the live audio source. The muxer may be waiting for video
                # while audio holds its stream lock; no more frames arrive
                # once _recording is cleared.
                if recording_appsrc is not None:
                    recording_appsrc.emit("end-of-stream")
                if recording_pipeline.send_event(Gst.Event.new_eos()):
                    message = recording_pipeline.get_bus().timed_pop_filtered(
                        2 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR
                    )
                    if message is not None and message.type == Gst.MessageType.EOS:
                        result["finalized"] = True
                        result["error"] = ""
                    elif message is not None:
                        result["error"] = message.parse_error()[0].message
                else:
                    result["error"] = "Could not finalize the recording pipeline"
            except Exception as exc:
                result["error"] = str(exc)
            finally:
                try:
                    recording_pipeline.set_state(Gst.State.NULL)
                finally:
                    self._recording_finalize_success = result["finalized"]
                    if not result["finalized"]:
                        self._recording_audio_error = result["error"]
                    self._recording_finalizing = False
                    finished.set()
                    self._recording_finalize_done.set()
                    if result["finalized"]:
                        print("[NV Broadcast] Recording stopped")
                    else:
                        print(
                            "[NV Broadcast] Recording finalization failed: "
                            f"{result['error']}",
                            flush=True,
                        )
                    if finalize_callback:
                        GLib.idle_add(
                            finalize_callback,
                            result["finalized"], result["error"],
                        )

        threading.Thread(target=_finalize, daemon=True).start()
        if not wait:
            return False
        if not finished.wait(2.5):
            self._recording_audio_error = "Recording finalization is still running"
            print(f"[NV Broadcast] {self._recording_audio_error}", flush=True)
            return False
        return result["finalized"]

    def wait_for_recording_finalization(self, timeout_seconds: float = 5.0) -> bool:
        """Wait off the UI thread for an asynchronous recording finalizer."""
        if self._recording_finalizing:
            if not self._recording_finalize_done.wait(timeout_seconds):
                return False
        return self._recording_finalize_success

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def recording_finalizing(self) -> bool:
        return self._recording_finalizing

    @property
    def recording_has_audio(self) -> bool:
        return self._recording and self._recording_has_audio

    @property
    def recording_audio_error(self) -> str:
        return self._recording_audio_error

    @property
    def virtual_camera_active(self) -> bool:
        """Return whether the requested virtual-camera output initialized."""
        return self._vcam_enabled and not self._vcam_failed

    def _tick_preview(self) -> bool:
        with self._lock:
            capture = self._pipeline
            if capture is None:
                self._preview_timer_id = 0
                return False
            generation = self._capture_generation
            frame = self._latest_frame
            self._latest_frame = None

        if frame is None or self._preview_callback is None:
            return True
        if not self._preview_enabled:
            # Window hidden: skip the full-frame copy + texture upload.
            return True

        # The GPU frame path stores a numpy BGRA array; the legacy path bytes.
        if isinstance(frame, bytearray):
            frame = bytes(frame)
        elif not isinstance(frame, bytes):
            try:
                frame = frame.tobytes()
            except AttributeError:
                return True
        expected = self._width * self._height * 4
        if len(frame) != expected:
            return True

        try:
            gbytes = GLib.Bytes.new(frame)
            texture = Gdk.MemoryTexture.new(
                self._width, self._height,
                Gdk.MemoryFormat.B8G8R8A8,
                gbytes, self._width * 4,
            )
            self._preview_callback(texture)
            with self._lock:
                if (not self._paused and capture is self._pipeline
                        and generation == self._capture_generation):
                    # Pause View can snapshot the displayed frame between captures.
                    self._last_preview_frame = frame
        except Exception as e:
            if self._frame_count < 5:
                print(f"[NV Broadcast] Preview error: {e}")

        return True

    def _rebuild_pipeline(self):
        """Rebuild pipeline after mode change once devices are actually free."""
        if not self._rebuild_pending:
            self._rebuild_source_id = 0
            return False

        if self._pipeline is not None:
            self.stop(clear_rebuild_request=False)
            return True

        if not self._teardown_done:
            return True

        # A busy camera is retried after a delay, with the failed capture
        # already torn down so nothing of ours holds a device meanwhile.
        if time.monotonic() < self._camera_busy_retry_at:
            return True

        self._rebuild_source_id = 0
        self._camera_busy_retry_at = 0.0
        try:
            self._capture_retry_pending = False
            self._capture_started = False
            self.build(vcam_enabled=self._vcam_enabled)
            self.start()
        except Exception as exc:
            # A retained recorder must not continue with only audio if the
            # replacement capture pipeline cannot be constructed.
            self._fail_capture(str(exc))
            raise
        finally:
            self._rebuild_pending = False
        return False

    def start(self):
        # Start vcam first — if it fails, disable it but keep streaming
        if self._vcam_pipeline:
            self._vcam_failed = False
            self._start_vcam_with_retry()
        if self._pipeline:
            self._pipeline.set_state(Gst.State.PLAYING)
        self._running = True

    def stop(self, clear_rebuild_request: bool = True):
        if clear_rebuild_request:
            self._cancel_rebuild()
        self._stop_preview_timer()
        self._capture_idle = False
        with self._teardown_lock:
            if not self._teardown_done:
                return
            self._running = False
            with self._alpha_condition:
                self._alpha_pending = None
                self._alpha_condition.notify_all()

            cap = self._pipeline
            vcam = self._vcam_pipeline
            with self._lock:
                self._pipeline = None
                self._latest_frame = None
                self._last_preview_frame = None
                # The recorder outlives a mode rebuild on the same capture.
                # Its displayed pause snapshot is independent of the old graph.
                if not (self._rebuild_pending and self._recording and self._paused):
                    self._frozen_frame = None
                self._frozen_yuy2 = None
            self._vcam_pipeline = None
            self._vcam_appsrc = None
            self._pending_frame = None
            self._last_good_yuy2 = None
            self._teardown_capture = cap
            self._teardown_vcam = vcam

            self._teardown_done = False
            if self._teardown_source_id:
                GLib.source_remove(self._teardown_source_id)
            self._teardown_source_id = GLib.timeout_add(
                10, self._poll_teardown, priority=GLib.PRIORITY_HIGH
            )

    def shutdown_sync(self, timeout_seconds: float = 3.0):
        """Synchronous teardown for app shutdown.

        The normal `stop()` path is deferred to keep the UI responsive. During
        application shutdown we want the opposite: drain callbacks deterministically
        and release native resources before Python/GTK starts finalizing.
        """
        self._cancel_rebuild()
        self._stop_preview_timer()
        with self._teardown_lock:
            self._running = False
            if self._teardown_source_id:
                GLib.source_remove(self._teardown_source_id)
                self._teardown_source_id = 0

            cap = self._pipeline if self._pipeline is not None else self._teardown_capture
            vcam = self._vcam_pipeline if self._vcam_pipeline is not None else self._teardown_vcam

            with self._lock:
                self._pipeline = None
                self._latest_frame = None
                self._last_preview_frame = None
                self._frozen_frame = None
                self._frozen_yuy2 = None
            self._vcam_pipeline = None
            self._vcam_appsrc = None
            self._pending_frame = None
            self._last_good_yuy2 = None
            self._teardown_capture = None
            self._teardown_vcam = None
            self._teardown_done = False

        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            with self._callback_lock:
                callbacks_busy = self._callbacks_in_flight
            if callbacks_busy <= 0 and not self._effects_busy:
                break
            time.sleep(0.01)

        try:
            if self._recording:
                self.stop_recording(wait=False)
            # Rec may already have queued EOS on the background thread.
            # Give that writer the same bounded wait before the app exits.
            if self._recording_finalizing and not self.wait_for_recording_finalization():
                print("[NV Broadcast] Recording did not finalize before shutdown", flush=True)

            self._close_macos_virtual_camera()

            if vcam and not self._vcam_failed:
                vcam.set_state(Gst.State.NULL)
            if cap:
                cap.set_state(Gst.State.NULL)
        finally:
            self._stop_alpha_worker(timeout_seconds=max(0.0, deadline - time.monotonic()))
            self._teardown_done = True

    def _poll_teardown(self):
        with self._callback_lock:
            callbacks_busy = self._callbacks_in_flight
        if callbacks_busy > 0 or self._effects_busy:
            return True

        cap = self._teardown_capture
        vcam = self._teardown_vcam
        self._teardown_capture = None
        self._teardown_vcam = None
        self._teardown_source_id = 0

        try:
            # Internal effect/backend rebuilds replace the camera pipelines,
            # not the independent recorder. User stop cancels the rebuild
            # request first and still finalizes the MP4 here.
            if self._recording and not self._rebuild_pending:
                self.stop_recording(wait=False)

            # Clean up the macOS vcam backend first so it stops holding output
            # resources before the GStreamer side is released.
            self._close_macos_virtual_camera()

            if cap:
                cap.set_state(Gst.State.NULL)

            if vcam and not self._vcam_failed:
                vcam.set_state(Gst.State.NULL)
        finally:
            # A retiring streaming callback can publish while Stop drains it.
            # Discard those buffers before another capture can reuse this object.
            with self._lock:
                self._latest_frame = None
                if not (self._rebuild_pending and self._recording and self._paused):
                    self._frozen_frame = None
                self._frozen_yuy2 = None
            self._teardown_done = True
        return False

    @staticmethod
    def _has_gst_element(name: str) -> bool:
        """Check if a GStreamer element is available."""
        factory = Gst.ElementFactory.find(name)
        return factory is not None

    @classmethod
    def _cuda_convert_available(cls) -> bool:
        """One-time probe: does cudaupload!cudaconvert!cudadownload work?

        Element registration alone is not enough — CUDA context creation or
        caps negotiation can still fail at runtime, so push real buffers once.
        """
        if cls._cuda_convert_probe_result is not None:
            return cls._cuda_convert_probe_result
        if os.getenv("NVBROADCAST_NO_CUDA_CONVERT") == "1":
            cls._cuda_convert_probe_result = False
            return False
        if not all(cls._has_gst_element(e)
                   for e in ("cudaupload", "cudaconvert", "cudadownload")):
            cls._cuda_convert_probe_result = False
            return False
        ok = False
        pipe = None
        try:
            pipe = Gst.parse_launch(
                "videotestsrc num-buffers=2 ! "
                "video/x-raw,format=BGRA,width=320,height=240 ! "
                "cudaupload ! cudaconvert ! cudadownload ! "
                "video/x-raw,format=YUY2 ! fakesink"
            )
            if pipe.set_state(Gst.State.PLAYING) != Gst.StateChangeReturn.FAILURE:
                msg = pipe.get_bus().timed_pop_filtered(
                    2 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR)
                ok = bool(msg) and msg.type == Gst.MessageType.EOS
        except Exception:
            ok = False
        finally:
            if pipe is not None:
                try:
                    pipe.set_state(Gst.State.NULL)
                except Exception:
                    pass
        cls._cuda_convert_probe_result = ok
        print(
            "[NV Broadcast] CUDA convert offload: "
            f"{'enabled' if ok else 'unavailable, using CPU videoconvert'}",
            flush=True,
        )
        return ok

    def _convert_segment(self, out_format: str) -> str:
        """Colorspace-conversion segment — GPU when the CUDA probe passed."""
        if (not self._cuda_convert_demoted
                and out_format in _CUDA_SAFE_FORMATS
                and self._cuda_convert_available()):
            return "cudaupload ! cudaconvert ! cudadownload"
        return "videoconvert n-threads=2 qos=false"

    def _stop_recording_after_capture_error(self, message: str) -> None:
        """Finalize available media without reporting a clean capture result."""
        if not self._recording:
            return
        callback = self._recording_finalize_callback

        def report_incomplete(_success, finalize_error):
            if callback:
                return callback(False, finalize_error or message)
            return False

        # stop_recording captures its completion callback before starting the
        # worker. Restore the normal callback for any subsequent recording.
        self._recording_finalize_callback = report_incomplete
        try:
            self.stop_recording(wait=False)
        finally:
            self._recording_finalize_callback = callback
        self._recording_audio_error = message
        if self._recording_error_callback:
            self._recording_error_callback(message)

    def set_effect_error_callback(self, callback):
        """Notify with (pipeline, message) on the GTK main loop when the
        effect chain starts failing, and with (pipeline, None) once it
        has worked again for a while."""
        self._effect_error_callback = callback

    def _report_effect_error(self, exc: Exception) -> None:
        """Log a failed effect frame without flooding the log.

        The frame goes out unprocessed, so the first failure is always
        logged and shown; later ones are summed into one line every
        _EFFECT_ERROR_LOG_INTERVAL_SECONDS.
        """
        self._effect_ok_frames = 0
        now = time.monotonic()
        last = self._effect_error_logged_at
        if last is None or now - last >= self._EFFECT_ERROR_LOG_INTERVAL_SECONDS:
            skipped = self._effect_errors_unlogged
            more = f" ({skipped} more since the last report)" if skipped else ""
            print(f"[NV Broadcast] Effects error: {exc}{more}; "
                  "sending the unprocessed frame", flush=True)
            self._effect_error_logged_at = now
            self._effect_errors_unlogged = 0
        else:
            self._effect_errors_unlogged += 1
        if not self._effect_failing:
            self._effect_failing = True
            callback = self._effect_error_callback
            if callback is not None:
                GLib.idle_add(callback, self, str(exc) or type(exc).__name__)

    def _note_effect_result(self, processed: bool) -> None:
        if not self._effect_failing:
            return
        if not processed:
            self._effect_ok_frames = 0
            return
        self._effect_ok_frames += 1
        if self._effect_ok_frames < self._EFFECT_RECOVERY_FRAMES:
            return
        self._effect_failing = False
        self._effect_ok_frames = 0
        skipped = self._effect_errors_unlogged
        self._effect_errors_unlogged = 0
        self._effect_error_logged_at = None
        more = f" ({skipped} unreported failures)" if skipped else ""
        print(f"[NV Broadcast] Effects working again{more}", flush=True)
        callback = self._effect_error_callback
        if callback is not None:
            GLib.idle_add(callback, self, None)

    def set_capture_error_callback(self, callback):
        """Notify with (pipeline, generation, message) after terminal failure."""
        self._capture_error_callback = callback

    def _fail_capture(self, message: str) -> None:
        generation = self._capture_generation
        if self._capture_error_reported_generation == generation:
            return
        self._capture_error_reported_generation = generation
        try:
            self._stop_recording_after_capture_error(message)
        finally:
            # A finalization callback may replace this capture before returning.
            if self._capture_generation == generation:
                self.stop()
                if self._capture_error_callback:
                    self._capture_error_callback(self, generation, message)

    def _on_error(self, bus, msg, generation=None):
        if (
            generation is not None
            and generation != self._capture_generation
        ):
            return
        err, debug = msg.parse_error()
        camera_source = (
            self._pipeline.get_by_name("camera_source")
            if self._pipeline is not None else None
        )
        source_failed_during_startup = (
            camera_source is not None
            and getattr(msg, "src", None) == camera_source
            and not self._capture_started
        )
        camera_busy = source_failed_during_startup and err.matches(
            Gst.resource_error_quark(), Gst.ResourceError.BUSY
        )
        if (
            source_failed_during_startup
            and not camera_busy
            and debug
            and err.matches(Gst.resource_error_quark(), Gst.ResourceError.OPEN_READ_WRITE)
            and debug.rstrip().endswith(f"\nsystem error: {GLib.strerror(errno.EBUSY)}")
        ):
            # v4l2src reports open(2) failures with a generic resource code.
            # Its system-error line carries errno's localized description.
            factory = camera_source.get_factory()
            camera_busy = factory is not None and factory.get_name() == "v4l2src"
        if camera_busy and not self._capture_retry_pending:
            # Another process holds the device. Retry the same mode; the
            # format and frame-path fallbacks below cannot help with that.
            attempt = self._camera_busy_retries
            if attempt < len(_CAMERA_BUSY_RETRY_DELAYS):
                delay = _CAMERA_BUSY_RETRY_DELAYS[attempt]
                self._camera_busy_retries = attempt + 1
                self._camera_busy_retry_at = time.monotonic() + delay
                self._capture_retry_pending = True
                print(
                    f"[NV Broadcast] Camera {self._source_device} is busy; "
                    f"retrying in {delay:g}s "
                    f"({attempt + 1}/{len(_CAMERA_BUSY_RETRY_DELAYS)})",
                    flush=True,
                )
                self._queue_rebuild()
                return
            print(f"[NV Broadcast] Capture error: {err.message}", flush=True)
            print(
                "[NV Broadcast] Camera still busy after "
                f"{len(_CAMERA_BUSY_RETRY_DELAYS)} retries; another "
                "application is using it",
                flush=True,
            )
            self._fail_capture(err.message)
            return

        next_index = self._capture_candidate_index + 1
        if (
            source_failed_during_startup
            and not self._capture_retry_pending
            and next_index < len(self._capture_candidates)
        ):
            previous = self._capture_candidates[self._capture_candidate_index]
            candidate = self._capture_candidates[next_index]
            self._capture_candidate_index = next_index
            self._capture_format = candidate["format"]
            self._capture_retry_pending = True
            print(
                "[NV Broadcast] Camera startup failed for "
                f"{previous['format']} {self._width}x{self._height}@{self._fps}; "
                f"retrying {candidate['format']}",
                flush=True,
            )
            self._queue_rebuild()
            return

        if self._capture_retry_pending:
            return

        print(f"[NV Broadcast] Capture error: {err.message}")
        if debug:
            print(f"[NV Broadcast] Debug: {debug}")

        # GPU-path capture failures (e.g. caps negotiation) fall back to the
        # legacy BGRA pipeline instead of leaving the camera dead.
        if self._gpu_capture_active and not self._gpu_path_demoted:
            self._gpu_path_demoted = True
            print("[NV Broadcast] Demoting to CPU frame path after "
                  "capture pipeline error", flush=True)
            GLib.idle_add(self._queue_rebuild)
            return

        self._fail_capture(err.message)

    def _on_vcam_error(self, bus, msg):
        err, debug = msg.parse_error()
        self._vcam_appsrc = None
        if self._vcam_pipeline is not None:
            try:
                self._vcam_pipeline.set_state(Gst.State.NULL)
            except Exception:
                pass
            self._vcam_pipeline = None
        print(f"[NV Broadcast] VCam error: {err.message}")
        print(f"[NV Broadcast] VCam state: {self._describe_vcam_state()}")
        if debug:
            print(f"[NV Broadcast] Debug: {debug}")
        # A GPU-path vcam failure demotes the whole device-resident path —
        # the YUY2 appsrc leg only exists when that path feeds it.
        if self._gpu_capture_active and not self._gpu_path_demoted:
            self._gpu_path_demoted = True
            print("[NV Broadcast] Demoting to CPU frame path after "
                  "vcam pipeline error", flush=True)
            GLib.idle_add(self._queue_rebuild)
            return
        # A CUDA hiccup must not cost the virtual camera: demote to the CPU
        # convert path once and rebuild instead of declaring failure.
        if self._vcam_used_cuda and not self._cuda_convert_demoted:
            self._cuda_convert_demoted = True
            print("[NV Broadcast] Demoting vcam to CPU videoconvert after "
                  "CUDA pipeline error", flush=True)
            GLib.idle_add(self._rebuild_vcam_after_demotion)
            return
        self._vcam_failed = True

    def _rebuild_vcam_after_demotion(self) -> bool:
        """Rebuild the vcam pipeline on the CPU path after a CUDA demotion."""
        try:
            self._build_vcam_pipeline()
            if not self._start_vcam_with_retry():
                self._vcam_failed = True
        except Exception as e:
            print(f"[NV Broadcast] VCam CPU rebuild failed: {e}", flush=True)
            self._vcam_failed = True
        return False
