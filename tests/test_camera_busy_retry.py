"""Busy-camera retries and the GPU JPEG start-up grace window (#255)."""

import errno
import unittest
from types import SimpleNamespace
from unittest import mock

import gi
gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst

from nvbroadcast.video.pipeline import (
    _GPU_JPEG_STARTUP_GRACE_FRAMES,
    VideoPipeline,
)


def _set_camera_source(pipeline):
    camera_source = mock.Mock()
    pipeline._pipeline = mock.Mock()
    pipeline._pipeline.get_by_name.return_value = camera_source
    return camera_source


class CameraBusyRetryTests(unittest.TestCase):
    """A camera held by another process is retried in the same mode."""

    def _pipeline(self, candidates=("mjpeg",), gpu=True):
        pipeline = VideoPipeline()
        pipeline._source_device = "/dev/video0"
        pipeline._capture_candidates = [
            {"format": fmt, "width": 1280, "height": 720, "fps": 30}
            for fmt in candidates
        ]
        pipeline._capture_format = candidates[0]
        pipeline._gpu_capture_active = gpu
        pipeline._running = True
        camera_source = _set_camera_source(pipeline)
        return pipeline, camera_source

    @staticmethod
    def _busy(source):
        msg = mock.Mock()
        msg.parse_error.return_value = (
            GLib.Error.new_literal(
                Gst.resource_error_quark(),
                "Device '/dev/video0' is busy",
                int(Gst.ResourceError.BUSY),
            ),
            "v4l2_calls.c: open",
        )
        msg.src = source
        return msg

    def test_busy_camera_keeps_format_and_gpu_path_and_retries(self):
        pipeline, source = self._pipeline(candidates=("mjpeg", "raw"))
        with mock.patch(
            "nvbroadcast.video.pipeline.GLib.timeout_add", return_value=73
        ) as timeout_add, mock.patch(
            "nvbroadcast.video.pipeline.GLib.idle_add"
        ) as idle_add, mock.patch(
            "nvbroadcast.video.pipeline.time.monotonic", return_value=100.0
        ):
            pipeline._on_error(None, self._busy(source))

        self.assertEqual(pipeline._capture_format, "mjpeg")
        self.assertEqual(pipeline._capture_candidate_index, 0)
        self.assertFalse(pipeline._gpu_path_demoted)
        idle_add.assert_not_called()
        self.assertTrue(pipeline._capture_retry_pending)
        self.assertTrue(pipeline._rebuild_pending)
        self.assertEqual(pipeline._camera_busy_retries, 1)
        self.assertEqual(pipeline._camera_busy_retry_at, 100.5)
        timeout_add.assert_called_once_with(
            10, pipeline._rebuild_pipeline, priority=mock.ANY
        )

    def test_second_error_from_the_same_busy_attempt_is_ignored(self):
        pipeline, source = self._pipeline()
        with mock.patch(
            "nvbroadcast.video.pipeline.GLib.timeout_add", return_value=73
        ) as timeout_add:
            pipeline._on_error(None, self._busy(source))
            pipeline._on_error(None, self._busy(source))
        self.assertEqual(pipeline._camera_busy_retries, 1)
        timeout_add.assert_called_once()

    def test_v4l2_busy_open_retries_without_changing_format(self):
        pipeline, source = self._pipeline(candidates=("mjpeg", "raw"))
        source.get_factory.return_value.get_name.return_value = "v4l2src"
        msg = self._open_failed(source, errno.EBUSY)
        with mock.patch.object(pipeline, "_queue_rebuild") as rebuild:
            pipeline._on_error(None, msg)
        self.assertEqual(pipeline._camera_busy_retries, 1)
        self.assertEqual(pipeline._capture_format, "mjpeg")
        self.assertFalse(pipeline._gpu_path_demoted)
        rebuild.assert_called_once_with()

    def test_unrelated_open_errors_keep_format_fallback(self):
        for factory, system_error in (("v4l2src", errno.EACCES), ("other", errno.EBUSY)):
            with self.subTest(factory=factory, errno=system_error):
                pipeline, source = self._pipeline(candidates=("mjpeg", "raw"))
                source.get_factory.return_value.get_name.return_value = factory
                with mock.patch.object(pipeline, "_queue_rebuild"):
                    pipeline._on_error(None, self._open_failed(source, system_error))
                self.assertEqual(pipeline._camera_busy_retries, 0)
                self.assertEqual(pipeline._capture_format, "raw")

    @staticmethod
    def _open_failed(source, system_error):
        msg = mock.Mock(src=source)
        msg.parse_error.return_value = (
            GLib.Error.new_literal(
                Gst.resource_error_quark(),
                "Could not open device for reading and writing.",
                int(Gst.ResourceError.OPEN_READ_WRITE),
            ),
            f"v4l2_calls.c: gst_v4l2_open ():\nsystem error: {GLib.strerror(system_error)}",
        )
        return msg

    def test_rebuild_waits_for_the_busy_delay_after_teardown(self):
        pipeline = VideoPipeline()
        pipeline._running = True
        pipeline._rebuild_pending = True
        pipeline._rebuild_source_id = 73
        pipeline._pipeline = None
        pipeline._teardown_done = True
        pipeline._camera_busy_retry_at = 100.5
        pipeline.build = mock.Mock()
        pipeline.start = mock.Mock()

        with mock.patch(
            "nvbroadcast.video.pipeline.time.monotonic", return_value=100.2
        ):
            self.assertTrue(pipeline._rebuild_pipeline())
        pipeline.build.assert_not_called()
        self.assertEqual(pipeline._rebuild_source_id, 73)

        with mock.patch(
            "nvbroadcast.video.pipeline.time.monotonic", return_value=100.6
        ):
            self.assertFalse(pipeline._rebuild_pipeline())
        pipeline.build.assert_called_once()
        pipeline.start.assert_called_once()
        self.assertEqual(pipeline._camera_busy_retry_at, 0.0)

    def test_backoff_runs_out_then_capture_fails_without_fallbacks(self):
        pipeline, source = self._pipeline(candidates=("mjpeg", "raw"))
        pipeline._fail_capture = mock.Mock()
        delays = []
        with mock.patch(
            "nvbroadcast.video.pipeline.GLib.timeout_add", return_value=73
        ), mock.patch(
            "nvbroadcast.video.pipeline.GLib.idle_add"
        ) as idle_add, mock.patch(
            "nvbroadcast.video.pipeline.time.monotonic", return_value=0.0
        ):
            for _ in range(4):
                pipeline._on_error(None, self._busy(source))
                delays.append(pipeline._camera_busy_retry_at)
                # The rebuild ran and the new capture failed again.
                pipeline._capture_retry_pending = False
            pipeline._on_error(None, self._busy(source))

        self.assertEqual(delays, [0.5, 1.0, 2.0, 4.0])
        pipeline._fail_capture.assert_called_once_with(
            "Device '/dev/video0' is busy"
        )
        self.assertEqual(pipeline._capture_format, "mjpeg")
        self.assertFalse(pipeline._gpu_path_demoted)
        idle_add.assert_not_called()

    def test_first_frame_resets_the_busy_budget(self):
        pipeline, _source = self._pipeline()
        pipeline._camera_busy_retries = 3
        pipeline._mark_capture_started()
        self.assertEqual(pipeline._camera_busy_retries, 0)

    def test_stop_cancels_a_pending_busy_retry(self):
        pipeline, source = self._pipeline()
        with mock.patch(
            "nvbroadcast.video.pipeline.GLib.timeout_add", return_value=73
        ), mock.patch(
            "nvbroadcast.video.pipeline.GLib.source_remove"
        ) as source_remove:
            pipeline._on_error(None, self._busy(source))
            pipeline._cancel_rebuild()
        source_remove.assert_called_once_with(73)
        self.assertFalse(pipeline._rebuild_pending)
        self.assertFalse(pipeline._capture_retry_pending)
        self.assertEqual(pipeline._camera_busy_retry_at, 0.0)

    def test_busy_error_after_frames_arrived_uses_the_normal_path(self):
        pipeline, source = self._pipeline()
        pipeline._capture_started = True
        with mock.patch(
            "nvbroadcast.video.pipeline.GLib.idle_add"
        ) as idle_add:
            pipeline._on_error(None, self._busy(source))
        self.assertEqual(pipeline._camera_busy_retries, 0)
        self.assertTrue(pipeline._gpu_path_demoted)
        idle_add.assert_called_once_with(pipeline._queue_rebuild)


class GpuJpegStartupGraceTests(unittest.TestCase):
    """Unreadable MJPEG frames at stream start do not demote GPU decode."""

    def _pipeline(self, processor):
        pipeline = VideoPipeline()
        pipeline._running = True
        pipeline._vcam_enabled = True
        pipeline._vcam_appsrc = mock.Mock()
        pipeline._frame_processor = processor
        pipeline._frame_plan = None
        pipeline._gpu_jpeg_active = True
        return pipeline

    @staticmethod
    def _jpeg_appsink(width=4, height=2):
        buf = mock.Mock()
        buf.pts = 0
        buf.duration = 0
        buf.map.return_value = (True, SimpleNamespace(data=b"\xff\xd8"))
        structure = mock.Mock()
        structure.get_name.return_value = "image/jpeg"
        structure.get_value.side_effect = lambda key: {
            "width": width, "height": height}[key]
        caps = mock.Mock()
        caps.get_structure.return_value = structure
        sample = mock.Mock()
        sample.get_buffer.return_value = buf
        sample.get_caps.return_value = caps
        appsink = mock.Mock()
        appsink.emit.return_value = sample
        return appsink

    @staticmethod
    def _bad_jpeg_processor():
        processor = mock.Mock()
        processor.configure.return_value = True
        processor.ingest_jpeg.side_effect = RuntimeError(
            "nvimgcodec returned no image")
        return processor

    def test_startup_decode_failures_are_skipped_and_replayed(self):
        pipeline = self._pipeline(self._bad_jpeg_processor())
        payload = b"\x80" * 16
        pipeline._last_good_yuy2 = (payload, (4, 2))

        with mock.patch(
            "nvbroadcast.video.pipeline.GLib.idle_add"
        ) as idle_add:
            for _ in range(_GPU_JPEG_STARTUP_GRACE_FRAMES):
                result = pipeline._on_effects_sample_gpu(self._jpeg_appsink())
                self.assertEqual(result, Gst.FlowReturn.OK)

        self.assertEqual(pipeline._gpu_path_errors, 0)
        self.assertFalse(pipeline._gpu_jpeg_demoted)
        idle_add.assert_not_called()
        pushes = [c for c in pipeline._vcam_appsrc.emit.call_args_list
                  if c.args[0] == "push-buffer"]
        self.assertEqual(len(pushes), _GPU_JPEG_STARTUP_GRACE_FRAMES)

    def test_failures_after_the_grace_window_still_demote(self):
        pipeline = self._pipeline(self._bad_jpeg_processor())
        pipeline._gpu_jpeg_startup_grace = 0

        with mock.patch(
            "nvbroadcast.video.pipeline.GLib.idle_add"
        ) as idle_add:
            for _ in range(3):
                pipeline._on_effects_sample_gpu(self._jpeg_appsink())

        self.assertTrue(pipeline._gpu_jpeg_demoted)
        idle_add.assert_called_once_with(pipeline._queue_rebuild)

    def test_grace_counts_frames_not_only_failures(self):
        processor = self._bad_jpeg_processor()
        pipeline = self._pipeline(processor)
        processor.ingest_jpeg.side_effect = None
        processor.download_yuy2.return_value = memoryview(b"\x80" * 16)
        for _ in range(_GPU_JPEG_STARTUP_GRACE_FRAMES):
            pipeline._on_effects_sample_gpu(self._jpeg_appsink())
        self.assertEqual(pipeline._gpu_jpeg_startup_grace, 0)

    def test_resume_from_power_save_restarts_the_grace_window(self):
        pipeline = self._pipeline(self._bad_jpeg_processor())
        pipeline._pipeline = mock.Mock()
        pipeline._pipeline.set_state.return_value = (
            Gst.StateChangeReturn.SUCCESS)
        pipeline._gpu_jpeg_startup_grace = 0
        pipeline.set_capture_idle(True)
        self.assertEqual(pipeline._gpu_jpeg_startup_grace, 0)
        pipeline.set_capture_idle(False)
        self.assertEqual(
            pipeline._gpu_jpeg_startup_grace, _GPU_JPEG_STARTUP_GRACE_FRAMES)


if __name__ == "__main__":
    unittest.main()
