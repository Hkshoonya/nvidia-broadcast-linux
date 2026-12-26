"""Effect failures must be logged and shown, not hidden after frame 5."""

import unittest
from types import SimpleNamespace
from unittest import mock

import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst

from nvbroadcast.video.pipeline import EffectFrame, VideoPipeline


class EffectFailureReportingTests(unittest.TestCase):
    """Failed effect frames go out unprocessed, so they must be visible."""

    def _pipeline(self):
        pipeline = VideoPipeline()
        pipeline.set_effect_error_callback(mock.Mock())
        return pipeline

    def test_first_failure_is_logged_and_reported(self):
        pipeline = self._pipeline()
        with mock.patch("builtins.print") as print_mock, mock.patch(
            "nvbroadcast.video.pipeline.GLib.idle_add"
        ) as idle_add:
            pipeline._report_effect_error(RuntimeError("CUDA out of memory"))
        rendered = str(print_mock.call_args)
        self.assertIn("CUDA out of memory", rendered)
        self.assertIn("unprocessed frame", rendered)
        idle_add.assert_called_once_with(
            pipeline._effect_error_callback, pipeline, "CUDA out of memory"
        )

    def test_repeated_failures_are_summarized_not_lost(self):
        pipeline = self._pipeline()
        clock = [100.0]
        with mock.patch("builtins.print") as print_mock, mock.patch(
            "nvbroadcast.video.pipeline.GLib.idle_add"
        ) as idle_add, mock.patch(
            "nvbroadcast.video.pipeline.time.monotonic",
            side_effect=lambda: clock[0],
        ):
            for _ in range(300):
                pipeline._report_effect_error(RuntimeError("boom"))
                clock[0] += 1 / 30
        lines = [str(c.args[0]) for c in print_mock.call_args_list]
        self.assertEqual(len(lines), 1)
        with mock.patch("builtins.print") as print_mock, mock.patch(
            "nvbroadcast.video.pipeline.GLib.idle_add"
        ), mock.patch(
            "nvbroadcast.video.pipeline.time.monotonic",
            return_value=clock[0] + 0.1,
        ):
            pipeline._report_effect_error(RuntimeError("boom"))
        self.assertIn("more since the last report", str(print_mock.call_args))
        idle_add.assert_called_once()

    def test_recovery_needs_a_run_of_good_frames(self):
        pipeline = self._pipeline()
        with mock.patch("builtins.print"), mock.patch(
            "nvbroadcast.video.pipeline.GLib.idle_add"
        ) as idle_add:
            pipeline._report_effect_error(RuntimeError("boom"))
            for _ in range(29):
                pipeline._note_effect_result(True)
            pipeline._report_effect_error(RuntimeError("boom"))
            for _ in range(29):
                pipeline._note_effect_result(True)
            self.assertEqual(idle_add.call_count, 1)
            pipeline._note_effect_result(True)
        self.assertEqual(idle_add.call_count, 2)
        idle_add.assert_called_with(
            pipeline._effect_error_callback, pipeline, None
        )
        self.assertFalse(pipeline._effect_failing)

    def test_new_failure_streak_is_logged_immediately_after_recovery(self):
        pipeline = self._pipeline()
        clock = [100.0]
        with mock.patch("builtins.print") as print_mock, mock.patch(
            "nvbroadcast.video.pipeline.GLib.idle_add"
        ), mock.patch(
            "nvbroadcast.video.pipeline.time.monotonic",
            side_effect=lambda: clock[0],
        ):
            pipeline._report_effect_error(RuntimeError("first failure"))
            for _ in range(pipeline._EFFECT_RECOVERY_FRAMES):
                pipeline._note_effect_result(True)
            clock[0] += 1.0
            pipeline._report_effect_error(RuntimeError("second failure"))

        error_lines = [
            str(call.args[0])
            for call in print_mock.call_args_list
            if "Effects error" in str(call.args[0])
        ]
        self.assertEqual(len(error_lines), 2)
        self.assertIn("first failure", error_lines[0])
        self.assertIn("second failure", error_lines[1])

    def test_success_without_failure_reports_nothing(self):
        pipeline = self._pipeline()
        with mock.patch(
            "nvbroadcast.video.pipeline.GLib.idle_add"
        ) as idle_add:
            for _ in range(100):
                pipeline._note_effect_result(True)
        idle_add.assert_not_called()

    def test_cpu_path_failure_after_startup_is_still_reported(self):
        pipeline = self._pipeline()
        pipeline._frame_count = 1000
        pipeline._report_effect_error = mock.Mock()
        pipeline._effect_callback = mock.Mock(side_effect=RuntimeError("x"))
        pipeline._width, pipeline._height = 2, 1
        pipeline._running = True
        pipeline._vcam_enabled = False
        buf = Gst.Buffer.new_wrapped(b"\x01" * 8)
        sample = mock.Mock()
        sample.get_buffer.return_value = buf
        sample.get_caps.return_value = Gst.Caps.from_string(
            "video/x-raw,format=BGRA,width=2,height=1")
        appsink = mock.Mock()
        appsink.emit.return_value = sample
        pipeline._on_effects_sample(appsink)
        pipeline._report_effect_error.assert_called_once()

    @staticmethod
    def _appsink():
        sample = mock.Mock()
        sample.get_buffer.return_value = Gst.Buffer.new_wrapped(b"\x01" * 8)
        sample.get_caps.return_value = Gst.Caps.from_string(
            "video/x-raw,format=BGRA,width=2,height=1")
        appsink = mock.Mock()
        appsink.emit.return_value = sample
        return appsink

    def test_cpu_and_mixed_fallback_keep_output_but_reset_the_streak(self):
        raw, partial_frame, composited = b"\x01" * 8, b"\x02" * 8, b"\x03" * 8
        for mixed in (False, True):
            for fallback, expected in (
                (None, raw),
                (EffectFrame(b"invalid", True), raw),
                (EffectFrame(partial_frame, False), partial_frame),
            ):
                with self.subTest(mixed=mixed, fallback=fallback), mock.patch(
                    "nvbroadcast.video.pipeline.GLib.idle_add"
                ) as idle_add:
                    pipeline = self._pipeline()
                    pipeline._width, pipeline._height = 2, 1
                    pipeline._running = True
                    pipeline._vcam_enabled = False
                    pipeline.set_effect_callback(mock.Mock(return_value=composited))
                    consume = pipeline._on_effects_sample
                    if mixed:
                        consume = pipeline._on_effects_sample_gpu
                        proc = mock.Mock()
                        proc.download_bgra.return_value.tobytes.return_value = raw
                        pipeline.set_frame_processor(proc, lambda: (False, False, True))

                    pipeline._report_effect_error(RuntimeError("generated failure"))
                    appsink = self._appsink()
                    for _ in range(29):
                        self.assertEqual(consume(appsink), Gst.FlowReturn.OK)
                    if mixed:
                        proc.set_output_bgra.reset_mock()
                    pipeline._effect_callback.return_value = fallback
                    self.assertEqual(consume(appsink), Gst.FlowReturn.OK)
                    if mixed:
                        if expected is raw:
                            proc.set_output_bgra.assert_not_called()
                        else:
                            proc.set_output_bgra.assert_called_once_with(expected)
                    else:
                        self.assertEqual(pipeline._latest_frame, expected)
                    pipeline._effect_callback.return_value = EffectFrame(composited, True)
                    for _ in range(29):
                        self.assertEqual(consume(appsink), Gst.FlowReturn.OK)
                    self.assertEqual(idle_add.call_count, 1)
                    self.assertEqual(consume(appsink), Gst.FlowReturn.OK)
                    self.assertEqual(idle_add.call_count, 2)
                    idle_add.assert_called_with(pipeline._effect_error_callback, pipeline, None)

    def test_native_gpu_fallback_resets_and_thirty_composites_recover(self):
        pipeline = self._pipeline()
        pipeline._running = True
        pipeline._vcam_enabled = False
        proc = mock.Mock()
        proc.composite.side_effect = [True] * 29 + [False] + [True] * 30
        pipeline.set_frame_processor(proc, lambda: (True, False, True))
        appsink = self._appsink()
        with mock.patch("nvbroadcast.video.pipeline.GLib.idle_add") as idle_add:
            pipeline._report_effect_error(RuntimeError("generated CPU failure"))
            for _ in range(59):
                self.assertEqual(pipeline._on_effects_sample_gpu(appsink), Gst.FlowReturn.OK)
            self.assertEqual(idle_add.call_count, 1)
            self.assertEqual(pipeline._on_effects_sample_gpu(appsink), Gst.FlowReturn.OK)
        self.assertEqual(idle_add.call_count, 2)
        idle_add.assert_called_with(pipeline._effect_error_callback, pipeline, None)

    def test_pause_before_a_frozen_frame_exists_breaks_recovery(self):
        for native_gpu in (False, True):
            with self.subTest(native_gpu=native_gpu), mock.patch(
                "nvbroadcast.video.pipeline.GLib.idle_add"
            ) as idle_add:
                pipeline = self._pipeline()
                pipeline._width, pipeline._height = 2, 1
                pipeline._running = True
                pipeline._vcam_appsrc = mock.Mock()
                effect = mock.Mock(return_value=EffectFrame(b"\x02" * 8, True))
                consume = pipeline._on_effects_sample
                if native_gpu:
                    proc = mock.Mock()
                    proc.configure.return_value = True
                    proc.composite = effect = mock.Mock(return_value=True)
                    proc.download_yuy2.return_value = memoryview(b"\x03" * 4)
                    pipeline.set_frame_processor(proc, lambda: (True, False, True))
                    consume = pipeline._on_effects_sample_gpu
                else:
                    pipeline.set_effect_callback(effect)

                pipeline._report_effect_error(RuntimeError("generated failure"))
                for _ in range(29):
                    pipeline._note_effect_result(True)
                pipeline.set_paused(True)
                self.assertIsNone(pipeline._frozen_frame)
                self.assertEqual(consume(self._appsink()), Gst.FlowReturn.OK)
                effect.assert_called_once()
                self.assertEqual(idle_add.call_count, 1)
                self.assertEqual(pipeline._effect_ok_frames, 0)

    def test_app_distinguishes_missing_matte_from_byte_identical_composite(self):
        import numpy as np

        from nvbroadcast.app import NVBroadcastApp
        from nvbroadcast.video.effects import VideoEffects

        effects = VideoEffects()
        effects._initialized = effects._bg_removal_enabled = True
        app = SimpleNamespace(
            _video_effects=effects,
            _beautifier=SimpleNamespace(enabled=False),
            _eye_contact=SimpleNamespace(enabled=False),
            _relighter=SimpleNamespace(enabled=False),
            _autoframe=SimpleNamespace(enabled=False),
            _perf_monitor=mock.Mock(),
            _should_infer_inline=lambda: False,
            _mirror=True,
        )
        frame = np.full((3, 4, 4), 102, np.uint8).tobytes()
        result = NVBroadcastApp._process_frame(app, frame, 4, 3, report_status=True)
        self.assertEqual(result, EffectFrame(frame, False))

        effects._cached_alpha = np.ones((3, 4), np.float32)
        result = NVBroadcastApp._process_frame(app, frame, 4, 3, report_status=True)
        self.assertEqual(result, EffectFrame(frame, True))

        effects.reset_cached_mattes()
        result = NVBroadcastApp._process_frame(app, frame, 4, 3, report_status=True)
        self.assertEqual(result, EffectFrame(frame, False))
        self.assertEqual(NVBroadcastApp._process_frame(app, frame, 4, 3), frame)

    def test_app_tracks_in_place_beautify_without_a_background_effect(self):
        from nvbroadcast.app import NVBroadcastApp
        from nvbroadcast.video.beautify import FaceBeautifier

        beautifier = FaceBeautifier()
        beautifier._initialized = beautifier._enabled = True
        app = SimpleNamespace(
            _video_effects=SimpleNamespace(enabled=False),
            _beautifier=beautifier,
            _eye_contact=SimpleNamespace(enabled=False),
            _relighter=SimpleNamespace(enabled=False),
            _autoframe=SimpleNamespace(enabled=False),
            _perf_monitor=mock.Mock(),
            _mirror=False,
        )
        frame = b"\x80" * (4 * 3 * 4)
        with mock.patch("nvbroadcast.app.get_shared_landmarker",
                        return_value=SimpleNamespace(ready=False)):
            result = NVBroadcastApp._process_frame(app, frame, 4, 3, report_status=True)
            self.assertEqual(result, EffectFrame(frame, False))
            beautifier.edge_darken = 0.5
            result = NVBroadcastApp._process_frame(app, frame, 4, 3, report_status=True)
        self.assertTrue(result.processed)
        self.assertNotEqual(result.data, frame)

    def test_app_shows_failure_and_recovery_for_current_pipeline_only(self):
        from nvbroadcast.app import NVBroadcastApp

        pipeline = object()
        window = mock.Mock()
        app = SimpleNamespace(_video_pipeline=pipeline, _window=window)
        self.assertFalse(NVBroadcastApp._on_effect_error(app, pipeline, "boom"))
        self.assertIn("unprocessed image", window.set_status.call_args.args[0])
        NVBroadcastApp._on_effect_error(app, pipeline, None)
        self.assertIn("working again", window.set_status.call_args.args[0])
        NVBroadcastApp._on_effect_error(app, object(), "stale")
        self.assertEqual(window.set_status.call_count, 2)


if __name__ == "__main__":
    unittest.main()
