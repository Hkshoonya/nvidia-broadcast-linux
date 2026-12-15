"""Effect failures must be logged and shown, not hidden after frame 5."""

import unittest
from types import SimpleNamespace
from unittest import mock

import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst

from nvbroadcast.video.pipeline import VideoPipeline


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
                pipeline._note_effect_success()
            pipeline._report_effect_error(RuntimeError("boom"))
            for _ in range(29):
                pipeline._note_effect_success()
            self.assertEqual(idle_add.call_count, 1)
            pipeline._note_effect_success()
        self.assertEqual(idle_add.call_count, 2)
        idle_add.assert_called_with(
            pipeline._effect_error_callback, pipeline, None
        )
        self.assertFalse(pipeline._effect_failing)

    def test_success_without_failure_reports_nothing(self):
        pipeline = self._pipeline()
        with mock.patch(
            "nvbroadcast.video.pipeline.GLib.idle_add"
        ) as idle_add:
            for _ in range(100):
                pipeline._note_effect_success()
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
