"""App-level dispatch of pipelined inline inference without devices or models."""

import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from nvbroadcast import app as app_module
from nvbroadcast.app import NVBroadcastApp
from nvbroadcast.video.inference_stage import PipelinedInferenceStage


def _src(index, generation=1):
    return SimpleNamespace(pts=index, capture_generation=generation)


class PipelinedFrameDispatchTests(unittest.TestCase):
    def _app(self, *, inline=True, enabled=True):
        app = NVBroadcastApp.__new__(NVBroadcastApp)
        app._inline_inference = inline
        app.config = SimpleNamespace(use_tensorrt=False)
        app._video_effects = SimpleNamespace(
            enabled=enabled, _cpu_inference=False)
        app._video_pipeline = SimpleNamespace(inline_alpha_ready=True)
        app._inference_stage_owner = None
        self.inferred = []

        def infer(frame, width, height):
            self.inferred.append(frame)
            return f"alpha({frame.decode()})"

        app._inference_stage = PipelinedInferenceStage(
            infer, lambda value: value + "+refined")
        self.addCleanup(app._inference_stage.shutdown)
        self.rendered = []

        def process(frame, width, height, staged=None, **_kwargs):
            self.rendered.append((frame, None if staged is None else staged.prepared))
            return b"out:" + frame

        app._process_frame = process
        return app

    def test_outputs_keep_their_own_frame_alpha_and_source(self):
        app = self._app()
        results = [app._process_effect_frame(f"f{i}".encode(), 4, 2, _src(i))
                   for i in range(6)]
        # Nothing is emitted while the two stages fill; afterwards every
        # output carries the source of the frame whose pixels it holds.
        self.assertEqual([r.output for r in results],
                         [None, None, b"out:f0", b"out:f1", b"out:f2", b"out:f3"])
        for result in results[2:]:
            self.assertEqual(result.output, b"out:f" + str(result.source.pts).encode())
        for frame, prepared in self.rendered:
            self.assertEqual(prepared, f"alpha({frame.decode()})+refined")

    def test_serial_policy_retires_the_stage_and_renders_inline(self):
        app = self._app()
        app._process_effect_frame(b"f0", 4, 2, _src(0))
        app._process_effect_frame(b"f1", 4, 2, _src(1))
        app._inline_inference = False
        # Retiring never blocks; a slot is skipped while queued jobs finish.
        for index in range(2, 200):
            result = app._process_effect_frame(f"f{index}".encode(), 4, 2, _src(index))
            if result.output is not None:
                break
            self.assertEqual(result, (None, None))
            time.sleep(0.005)
        self.assertEqual(result.output, b"out:" + f"f{result.source.pts}".encode())
        self.assertEqual(self.rendered[-1], (result.output[4:], None))
        self.assertFalse(app._inference_stage.active)

    def test_no_pipelining_while_the_async_worker_still_owns_the_matte(self):
        app = self._app()
        app._video_pipeline.inline_alpha_ready = False
        result = app._process_effect_frame(b"f0", 4, 2, _src(0))
        self.assertEqual((result.output, result.source.pts), (b"out:f0", 0))
        self.assertEqual(self.rendered, [(b"f0", None)])
        self.assertEqual(self.inferred, [])
        app._video_pipeline.inline_alpha_ready = True
        self.assertEqual(app._process_effect_frame(b"f1", 4, 2, _src(1)), (None, None))
        self.assertEqual(self.inferred, [b"f1"])

    def test_disabled_effects_never_pipeline(self):
        app = self._app(enabled=False)
        self.assertEqual(app._process_effect_frame(b"f0", 4, 2, _src(0)).output, b"out:f0")
        self.assertEqual(self.rendered, [(b"f0", None)])
        self.assertEqual(self.inferred, [])

    def test_env_opt_out_keeps_serial_path(self):
        app = self._app()
        with mock.patch.dict(app_module.os.environ,
                             {"NVBROADCAST_PIPELINED_INFERENCE": "0"}):
            self.assertEqual(app._process_effect_frame(b"f0", 4, 2).output, b"out:f0")
        self.assertEqual(self.inferred, [])

    def test_cpu_inference_keeps_serial_path(self):
        app = self._app()
        app._video_effects._cpu_inference = True
        result = app._process_effect_frame(b"f0", 4, 2, _src(0))
        self.assertEqual((result.output, result.source.pts), (b"out:f0", 0))
        self.assertEqual(self.inferred, [])

    def test_tensorrt_keeps_serial_path(self):
        app = self._app()
        app.config.use_tensorrt = True
        result = app._process_effect_frame(b"f0", 4, 2, _src(0))
        self.assertEqual((result.output, result.source.pts), (b"out:f0", 0))
        self.assertEqual(self.inferred, [])

    def test_new_capture_pipeline_never_shows_previous_capture_frames(self):
        app = self._app()
        for index in range(4):
            app._process_effect_frame(f"old{index}".encode(), 4, 2, _src(index))
        app._video_pipeline = SimpleNamespace(inline_alpha_ready=True)
        outputs = [app._process_effect_frame(f"new{i}".encode(), 4, 2, _src(i)).output
                   for i in range(3)]
        self.assertEqual(outputs, [None, None, b"out:new0"])

    def test_internal_rebuild_generation_never_shows_previous_frames(self):
        app = self._app()
        for index in range(4):
            app._process_effect_frame(f"old{index}".encode(), 4, 2, _src(index, 1))
        results = [app._process_effect_frame(f"new{i}".encode(), 4, 2, _src(i, 2))
                   for i in range(3)]
        self.assertEqual([r.output for r in results], [None, None, b"out:new0"])
        self.assertEqual(results[2].source.capture_generation, 2)



class StalledDrainHandoffTests(unittest.TestCase):
    """After a drain times out, no reset or async inference races the job."""

    def setUp(self):
        self.release = threading.Event()
        self.addCleanup(self.release.set)
        self.events = []
        self.main_loop = []

        def infer(frame, width, height):
            if frame == b"stall":
                self.release.wait(5)
            self.events.append(("infer", frame))
            return frame

        app = NVBroadcastApp.__new__(NVBroadcastApp)
        app._inline_inference = True
        app.config = SimpleNamespace(use_tensorrt=False)
        app._video_effects = SimpleNamespace(
            enabled=True,
            _cpu_inference=False,
            update_alpha=lambda frame, w, h: self.events.append(("async", frame)))
        app._video_pipeline = mock.Mock()
        app._inference_stage_owner = app._video_pipeline
        app._inference_stage = PipelinedInferenceStage(infer, lambda value: value)
        app._inference_stage.DRAIN_TIMEOUT_S = 0.05
        self.addCleanup(app._inference_stage.shutdown)
        app._process_frame = lambda frame, w, h, staged=None, **_kwargs: (
            self.events.append(("serial", frame)), b"out:" + frame)[-1]
        app._inference_stage.advance(b"stall", 4, 2)
        self.app = app

    def _run_main_loop(self):
        while self.main_loop:
            self.main_loop.pop(0)()

    def _wait_idle(self):
        deadline = time.monotonic() + 2
        while not self.app._inference_stage.idle and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(self.app._inference_stage.idle)

    def test_matte_reset_waits_for_the_stalled_job(self):
        reset = lambda: self.events.append(("reset", None))
        self.assertFalse(self.app._reset_inference_stage(then=reset))
        self.assertNotIn(("reset", None), self.events)
        self.release.set()
        self._wait_idle()
        self.assertEqual(self.events, [("infer", b"stall"), ("reset", None)])

    def test_serial_and_async_inference_skip_while_the_job_runs(self):
        self.app._inline_inference = False
        result = self.app._process_effect_frame(b"f1", 4, 2, _src(1))
        self.assertEqual(result, (None, None))
        self.app._update_alpha(b"f1", 4, 2)
        self.assertEqual(self.events, [])
        self.release.set()
        self._wait_idle()
        self.assertEqual(self.app._process_effect_frame(b"f2", 4, 2, _src(2)).output,
                         b"out:f2")
        self.app._update_alpha(b"f2", 4, 2)
        self.assertEqual(self.events, [("infer", b"stall"), ("serial", b"f2"),
                                       ("async", b"f2")])

    def test_async_worker_handoff_waits_for_the_stalled_job(self):
        self.app._compute_inline_inference = lambda: False
        enable = self.app._video_pipeline.set_alpha_worker_enabled
        with mock.patch.object(app_module.GLib, "idle_add",
                               side_effect=lambda fn, *a: self.main_loop.append(fn)):
            self.app._refresh_inference_policy()
            enable.assert_called_once_with(False)
            self.release.set()
            self._wait_idle()
            self._run_main_loop()
        self.assertEqual(enable.call_args_list[-1], mock.call(True))

    def test_serial_capture_callback_never_waits_for_the_stalled_job(self):
        self.app._inference_stage.DRAIN_TIMEOUT_S = 2.0
        self.app._inline_inference = False
        started = time.monotonic()
        for index in range(3):
            self.assertEqual(
                self.app._process_effect_frame(b"f", 4, 2, _src(index)), (None, None))
        self.assertLess(time.monotonic() - started, 0.1)

    def test_new_capture_owner_never_waits_for_the_stalled_job(self):
        self.app._inference_stage.DRAIN_TIMEOUT_S = 2.0
        self.app._video_pipeline = mock.Mock()
        started = time.monotonic()
        self.assertEqual(
            self.app._process_effect_frame(b"f", 4, 2, _src(0, 2)), (None, None))
        self.assertLess(time.monotonic() - started, 0.1)
        self.assertNotIn(("infer", b"f"), self.events)

    def test_every_enable_goes_through_the_handoff_guard(self):
        # Profile changes call the policy again after the handoff guard.
        self.app._compute_inline_inference = lambda: False
        enable = self.app._video_pipeline.set_alpha_worker_enabled
        with mock.patch.object(app_module.GLib, "idle_add",
                               side_effect=lambda fn, *a: self.main_loop.append(fn)):
            self.app._refresh_inference_policy()
            self.app._apply_alpha_worker_policy()
            self.app._apply_alpha_worker_policy()
            self.assertNotIn(mock.call(True), enable.call_args_list)
            self.release.set()
            self._wait_idle()
            self._run_main_loop()
        self.assertEqual(enable.call_args_list[-1], mock.call(True))
        self.assertEqual(enable.call_args_list.count(mock.call(True)), 1)

    def test_app_never_enables_the_worker_outside_the_policy(self):
        import inspect
        import re
        enable = re.compile(r"set_alpha_worker_enabled\((?!False\))")
        source = inspect.getsource(NVBroadcastApp)
        policy = inspect.getsource(NVBroadcastApp._apply_alpha_worker_policy)
        # Disabling may happen anywhere; enabling only through the policy.
        self.assertGreater(len(enable.findall(policy)), 0)
        self.assertEqual(len(enable.findall(source)), len(enable.findall(policy)))

    def test_idle_handoff_enables_the_async_worker_immediately(self):
        self.release.set()
        self.app._inference_stage.drain(timeout=2)
        self.app._compute_inline_inference = lambda: False
        self.app._refresh_inference_policy()
        self.app._video_pipeline.set_alpha_worker_enabled.assert_called_once_with(True)



class QuitWithInFlightJobTests(unittest.TestCase):
    def test_quit_does_not_wait_for_the_job_and_cleans_up_after_it(self):
        release, cleaned = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        order = []

        def infer(frame, width, height):
            release.wait(5)
            order.append("infer")
            return frame

        stage = PipelinedInferenceStage(infer, lambda value: value)
        stage.DRAIN_TIMEOUT_S = 0.1
        stage.advance(b"f0", 4, 2)
        app = NVBroadcastApp.__new__(NVBroadcastApp)
        for name in (
            "_remove_shutdown_signal_handlers",
            "_cancel_startup_tray_wait",
            "_cancel_noise_intensity_restart",
            "_stop_mode_availability",
        ):
            setattr(app, name, mock.Mock())
        for name in ("_window", "_hotkey_manager", "_vcam_monitor", "_tray",
                     "_meeting_capture", "_video_pipeline", "_pipeline_teardown",
                     "_audio_pipeline", "_speaker_monitor"):
            setattr(app, name, None)
        app.config = object()
        app._transcriber = mock.Mock()
        app._autoframe = mock.Mock()
        app._beautifier = mock.Mock()
        app._perf_monitor = mock.Mock()
        app._inference_stage = stage
        app._video_effects = mock.Mock()
        app._video_effects.cleanup.side_effect = lambda: (
            order.append("cleanup"), cleaned.set())
        with mock.patch.object(app_module, "save_config"), \
             mock.patch.object(app_module.Adw.Application, "do_shutdown") as gtk_shutdown:
            started = time.monotonic()
            app.do_shutdown()
            elapsed = time.monotonic() - started
        self.assertLess(elapsed, 0.5)
        gtk_shutdown.assert_called_once_with(app)
        # The worker still owns the effects; they are released after it.
        app._video_effects.cleanup.assert_not_called()
        # main() then exits without waiting for the job.
        self.assertTrue(app._inference_job_running_at_quit)
        release.set()
        self.assertTrue(cleaned.wait(2))
        self.assertEqual(order, ["infer", "cleanup"])


if __name__ == "__main__":
    unittest.main()
