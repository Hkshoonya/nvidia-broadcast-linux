import subprocess
import unittest
import threading
import time
from concurrent.futures import CancelledError
from types import SimpleNamespace
from unittest import mock

import gi
gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst

from nvbroadcast.video.pipeline import VideoPipeline


class VideoPipelineRebuildTests(unittest.TestCase):
    def setUp(self):
        with VideoPipeline._capture_success_cache_lock:
            VideoPipeline._capture_success_cache.clear()

    def tearDown(self):
        with VideoPipeline._capture_success_cache_lock:
            VideoPipeline._capture_success_cache.clear()

    def _fake_gst_pipeline(self):
        fake_pipeline = mock.Mock()
        fake_sink = mock.Mock()
        fake_bus = mock.Mock()
        fake_pipeline.get_by_name.return_value = fake_sink
        fake_pipeline.get_bus.return_value = fake_bus
        return fake_pipeline

    def test_effects_pipeline_uses_raw_source_without_jpeg_decode(self):
        pipeline = VideoPipeline()
        with mock.patch(
            "nvbroadcast.video.virtual_camera.camera_capture_candidates",
            return_value=[{
                "format": "raw", "width": 640, "height": 480, "fps": 30,
            }],
        ):
            pipeline.configure(
                "/dev/video1",
                "/dev/video10",
                width=640,
                height=480,
                fps=30,
            )
        pipeline._effects_active = True

        fake_pipeline = self._fake_gst_pipeline()
        with mock.patch("nvbroadcast.video.pipeline.Gst.parse_launch", return_value=fake_pipeline) as parse_launch:
            pipeline.build(vcam_enabled=False)

        pipeline_str = parse_launch.call_args.args[0]
        self.assertIn("v4l2src name=camera_source", pipeline_str)
        self.assertIn("video/x-raw,width=640,height=480,framerate=30/1", pipeline_str)
        self.assertNotIn("image/jpeg", pipeline_str)
        self.assertNotIn("jpegdec", pipeline_str)

    def test_effects_pipeline_keeps_mjpeg_decode_when_supported(self):
        pipeline = VideoPipeline()
        with mock.patch(
            "nvbroadcast.video.virtual_camera.camera_capture_candidates",
            return_value=[{
                "format": "mjpeg", "width": 1280, "height": 720, "fps": 30,
            }],
        ):
            pipeline.configure(
                "/dev/video1",
                "/dev/video10",
                width=1280,
                height=720,
                fps=30,
            )
        pipeline._effects_active = True

        fake_pipeline = self._fake_gst_pipeline()
        with mock.patch("nvbroadcast.video.pipeline.Gst.parse_launch", return_value=fake_pipeline) as parse_launch:
            pipeline.build(vcam_enabled=False)

        pipeline_str = parse_launch.call_args.args[0]
        self.assertIn("image/jpeg,width=1280,height=720,framerate=30/1", pipeline_str)
        self.assertIn("jpegdec", pipeline_str)

    @staticmethod
    def _capture_error(message, debug, source=None, busy=False):
        if busy:
            domain, code = Gst.resource_error_quark(), Gst.ResourceError.BUSY
        else:
            domain, code = Gst.stream_error_quark(), Gst.StreamError.FAILED
        msg = mock.Mock()
        msg.parse_error.return_value = (
            GLib.Error.new_literal(domain, message, int(code)), debug
        )
        msg.src = source
        return msg

    @staticmethod
    def _set_camera_source(pipeline):
        camera_source = mock.Mock()
        pipeline._pipeline = mock.Mock()
        pipeline._pipeline.get_by_name.return_value = camera_source
        return camera_source

    def test_camera_source_startup_error_tries_next_advertised_format(self):
        pipeline = VideoPipeline()
        pipeline._capture_candidates = [
            {"format": "mjpeg", "width": 640, "height": 360, "fps": 30},
            {"format": "raw", "width": 640, "height": 360, "fps": 30},
        ]
        pipeline._capture_format = "mjpeg"
        pipeline._gpu_capture_active = True
        camera_source = self._set_camera_source(pipeline)

        with mock.patch(
            "nvbroadcast.video.pipeline.GLib.timeout_add", return_value=73
        ) as timeout_add:
            pipeline._on_error(
                None,
                self._capture_error(
                    "A future GStreamer error message.",
                    "No implementation-specific text required.",
                    camera_source,
                ),
            )

        self.assertEqual(pipeline._capture_format, "raw")
        self.assertEqual(pipeline._capture_candidate_index, 1)
        self.assertTrue(pipeline._capture_retry_pending)
        self.assertFalse(pipeline._gpu_path_demoted)
        timeout_add.assert_called_once_with(
            10, pipeline._rebuild_pipeline, priority=mock.ANY
        )
        self.assertTrue(pipeline._rebuild_pending)
        self.assertEqual(pipeline._rebuild_source_id, 73)

    def test_secondary_error_during_candidate_retry_is_ignored(self):
        pipeline = VideoPipeline()
        pipeline._capture_candidates = [
            {"format": "mjpeg", "width": 640, "height": 360, "fps": 30},
            {"format": "raw", "width": 640, "height": 360, "fps": 30},
        ]
        pipeline._capture_candidate_index = 1
        pipeline._capture_format = "raw"
        pipeline._capture_retry_pending = True
        pipeline._gpu_capture_active = True

        with mock.patch(
            "nvbroadcast.video.pipeline.GLib.idle_add"
        ) as idle_add:
            pipeline._on_error(
                None,
                self._capture_error(
                    "Internal data stream error.",
                    "streaming stopped, reason not-negotiated (-4)",
                ),
            )

        self.assertFalse(pipeline._gpu_path_demoted)
        idle_add.assert_not_called()

    def test_error_from_retired_pipeline_generation_is_ignored(self):
        pipeline = VideoPipeline()
        pipeline._capture_generation = 4
        message = self._capture_error(
            "Internal data stream error.", "retired pipeline"
        )

        with mock.patch(
            "nvbroadcast.video.pipeline.GLib.idle_add"
        ) as idle_add:
            pipeline._on_error(None, message, generation=3)

        message.parse_error.assert_not_called()
        idle_add.assert_not_called()

    def test_capture_bus_error_handler_records_pipeline_generation(self):
        pipeline = VideoPipeline()
        with mock.patch(
            "nvbroadcast.video.virtual_camera.camera_capture_candidates",
            return_value=[{
                "format": "raw", "width": 640, "height": 480, "fps": 30,
            }],
        ):
            pipeline.configure(
                "/dev/video1", "/dev/video10",
                width=640, height=480, fps=30,
            )
        pipeline._effects_active = True
        fake_pipeline = self._fake_gst_pipeline()

        with mock.patch(
            "nvbroadcast.video.pipeline.Gst.parse_launch",
            return_value=fake_pipeline,
        ):
            pipeline.build(vcam_enabled=False)

        fake_pipeline.get_bus.return_value.connect.assert_any_call(
            "message::error", pipeline._on_error, 1
        )
        self.assertEqual(pipeline._capture_generation, 1)

    def test_successful_fallback_is_preferred_by_replacement_pipeline(self):
        candidates = [
            {"format": "mjpeg", "width": 640, "height": 360, "fps": 30},
            {"format": "raw", "width": 640, "height": 360, "fps": 30},
        ]
        first = VideoPipeline()
        with mock.patch(
            "nvbroadcast.video.virtual_camera.camera_capture_candidates",
            return_value=candidates,
        ):
            first.configure(
                "/dev/video1", "/dev/video10",
                width=640, height=360, fps=30,
            )
        first._capture_candidate_index = 1
        first._capture_format = "raw"
        first._mark_capture_started()

        replacement = VideoPipeline()
        with mock.patch(
            "nvbroadcast.video.virtual_camera.camera_capture_candidates",
            return_value=candidates,
        ):
            replacement.configure(
                "/dev/video1", "/dev/video10",
                width=640, height=360, fps=30,
            )

        self.assertEqual(replacement._capture_format, "raw")
        self.assertEqual(
            [candidate["format"] for candidate in replacement._capture_candidates],
            ["raw", "mjpeg"],
        )

    def test_failed_candidate_is_not_cached_before_a_valid_frame(self):
        pipeline = VideoPipeline()
        pipeline._capture_cache_key = ("/dev/video1", 640, 360, 30)
        pipeline._capture_candidates = [
            {"format": "mjpeg", "width": 640, "height": 360, "fps": 30},
            {"format": "raw", "width": 640, "height": 360, "fps": 30},
        ]
        pipeline._capture_format = "mjpeg"
        camera_source = self._set_camera_source(pipeline)

        with mock.patch(
            "nvbroadcast.video.pipeline.GLib.idle_add", return_value=73
        ):
            pipeline._on_error(
                None,
                self._capture_error("startup failed", None, camera_source),
            )

        self.assertNotIn(
            pipeline._capture_cache_key, VideoPipeline._capture_success_cache
        )

    def test_runtime_camera_error_does_not_change_capture_candidate(self):
        pipeline = VideoPipeline()
        pipeline._capture_candidates = [
            {"format": "mjpeg", "width": 1280, "height": 720, "fps": 30},
            {"format": "raw", "width": 1280, "height": 720, "fps": 30},
        ]
        pipeline._capture_format = "mjpeg"
        pipeline._capture_started = True
        pipeline._gpu_capture_active = True
        camera_source = self._set_camera_source(pipeline)

        with mock.patch(
            "nvbroadcast.video.pipeline.GLib.idle_add", return_value=74
        ) as idle_add:
            pipeline._on_error(
                None,
                self._capture_error(
                    "Internal data stream error.", "device disconnected",
                    camera_source,
                ),
            )

        self.assertEqual(pipeline._capture_format, "mjpeg")
        self.assertEqual(pipeline._capture_candidate_index, 0)
        self.assertTrue(pipeline._gpu_path_demoted)
        idle_add.assert_called_once_with(pipeline._queue_rebuild)

    def test_startup_error_reports_when_no_advertised_candidate_remains(self):
        pipeline = VideoPipeline()
        pipeline._capture_candidates = [
            {"format": "mjpeg", "width": 640, "height": 360, "fps": 30},
        ]
        pipeline._gpu_capture_active = False
        camera_source = self._set_camera_source(pipeline)

        with mock.patch("builtins.print") as print_mock, mock.patch(
            "nvbroadcast.video.pipeline.GLib.idle_add"
        ) as idle_add:
            pipeline._on_error(
                None,
                self._capture_error(
                    "Failed to allocate required memory.",
                    "Buffer pool activation failed",
                    camera_source,
                ),
            )

        rendered = "\n".join(str(call) for call in print_mock.call_args_list)
        self.assertIn("Failed to allocate required memory.", rendered)
        self.assertIn("Buffer pool activation failed", rendered)
        idle_add.assert_not_called()

    def _gpu_pipeline(self, output_format="YUY2", capture="mjpeg"):
        pipeline = VideoPipeline()
        with mock.patch(
            "nvbroadcast.video.virtual_camera.camera_capture_candidates",
            return_value=[{
                "format": capture, "width": 1280, "height": 720, "fps": 30,
            }],
        ):
            pipeline.configure(
                "/dev/video1", "/dev/video10",
                width=1280, height=720, fps=30,
                output_format=output_format,
            )
        pipeline._effects_active = True
        processor = mock.Mock()
        processor.configure.return_value = True
        processor.supports_jpeg = False
        pipeline.set_frame_processor(processor, lambda: (True, False, True))
        return pipeline

    def test_gpu_jpeg_capture_leg_skips_jpegdec(self):
        pipeline = self._gpu_pipeline()
        pipeline._frame_processor.supports_jpeg = True
        fake_pipeline = self._fake_gst_pipeline()
        with mock.patch("nvbroadcast.video.pipeline.Gst.parse_launch",
                        return_value=fake_pipeline) as parse_launch:
            pipeline.build(vcam_enabled=False)
        pipeline_str = parse_launch.call_args.args[0]
        self.assertNotIn("jpegdec", pipeline_str)
        sink = fake_pipeline.get_by_name.return_value
        caps_calls = [c for c in sink.set_property.call_args_list
                      if c.args and c.args[0] == "caps"]
        self.assertIn("image/jpeg", caps_calls[0].args[1].to_string())
        self.assertTrue(pipeline._gpu_jpeg_active)

    def test_gpu_jpeg_demotion_falls_back_to_jpegdec_leg(self):
        pipeline = self._gpu_pipeline()
        pipeline._frame_processor.supports_jpeg = True
        pipeline._gpu_jpeg_demoted = True
        fake_pipeline = self._fake_gst_pipeline()
        with mock.patch("nvbroadcast.video.pipeline.Gst.parse_launch",
                        return_value=fake_pipeline) as parse_launch:
            pipeline.build(vcam_enabled=False)
        pipeline_str = parse_launch.call_args.args[0]
        self.assertIn("jpegdec", pipeline_str)
        self.assertFalse(pipeline._gpu_jpeg_active)
        self.assertTrue(pipeline._gpu_capture_active)

    def test_gpu_capture_leg_has_no_convert_element(self):
        pipeline = self._gpu_pipeline()
        fake_pipeline = self._fake_gst_pipeline()
        with mock.patch("nvbroadcast.video.pipeline.Gst.parse_launch",
                        return_value=fake_pipeline) as parse_launch:
            pipeline.build(vcam_enabled=False)
        pipeline_str = parse_launch.call_args.args[0]
        self.assertIn("jpegdec", pipeline_str)
        self.assertNotIn("videoconvert", pipeline_str)
        self.assertNotIn("cudaconvert", pipeline_str)
        self.assertNotIn("BGRA", pipeline_str)
        # the appsink caps restrict to formats the GPU kernels support
        sink = fake_pipeline.get_by_name.return_value
        caps_calls = [c for c in sink.set_property.call_args_list
                      if c.args and c.args[0] == "caps"]
        self.assertEqual(len(caps_calls), 1)
        self.assertIn("I420", caps_calls[0].args[1].to_string())

    def test_gpu_vcam_leg_is_convert_free_yuy2(self):
        pipeline = self._gpu_pipeline()
        fake_pipeline = self._fake_gst_pipeline()
        with mock.patch("nvbroadcast.video.pipeline.Gst.parse_launch",
                        return_value=fake_pipeline) as parse_launch:
            pipeline.build(vcam_enabled=True)
        vcam_str = parse_launch.call_args_list[-1].args[0]
        self.assertIn("format=YUY2", vcam_str)
        self.assertIn("interlace-mode=progressive", vcam_str)
        self.assertIn("v4l2sink", vcam_str)
        self.assertNotIn("videoconvert", vcam_str)
        self.assertNotIn("cudaconvert", vcam_str)

    def test_demoted_gpu_path_rebuilds_legacy_strings(self):
        pipeline = self._gpu_pipeline()
        pipeline._gpu_path_demoted = True
        fake_pipeline = self._fake_gst_pipeline()
        with mock.patch("nvbroadcast.video.pipeline.Gst.parse_launch",
                        return_value=fake_pipeline) as parse_launch:
            pipeline.build(vcam_enabled=False)
        pipeline_str = parse_launch.call_args.args[0]
        self.assertIn("format=BGRA", pipeline_str)

    def test_non_yuy2_output_format_uses_legacy_path(self):
        pipeline = self._gpu_pipeline(output_format="NV12")
        fake_pipeline = self._fake_gst_pipeline()
        with mock.patch("nvbroadcast.video.pipeline.Gst.parse_launch",
                        return_value=fake_pipeline) as parse_launch:
            pipeline.build(vcam_enabled=False)
        pipeline_str = parse_launch.call_args.args[0]
        self.assertIn("format=BGRA", pipeline_str)
        self.assertFalse(pipeline._gpu_capture_active)

    def test_replacing_live_frame_processor_queues_rebuild_and_resets_demotion(self):
        pipeline = self._gpu_pipeline()
        pipeline._running = True
        pipeline._gpu_path_demoted = True
        replacement = mock.Mock()

        with mock.patch(
            "nvbroadcast.video.pipeline.GLib.timeout_add", return_value=71
        ) as timeout_add:
            pipeline.set_frame_processor(
                replacement, lambda: (True, False, True))

        self.assertIs(pipeline._frame_processor, replacement)
        self.assertFalse(pipeline._gpu_path_demoted)
        self.assertTrue(pipeline._rebuild_pending)
        timeout_add.assert_called_once()

    def test_detaching_frame_processor_waits_for_inflight_callback(self):
        pipeline = self._gpu_pipeline()
        pipeline._callbacks_in_flight = 1

        worker = threading.Thread(
            target=lambda: pipeline.set_frame_processor(
                None, None, wait_for_inflight=True)
        )
        worker.start()
        time.sleep(0.02)

        self.assertTrue(worker.is_alive())
        with pipeline._callback_lock:
            pipeline._callbacks_in_flight = 0
        worker.join(1.0)

        self.assertFalse(worker.is_alive())
        self.assertIsNone(pipeline._frame_processor)

    def test_macos_both_pipeline_modes_initialize_obs_backend(self):
        import nvbroadcast.core.platform as platform_mod

        for builder_name in (
            "_build_passthrough_pipeline",
            "_build_effects_pipeline",
        ):
            with self.subTest(builder=builder_name):
                pipeline = VideoPipeline()
                pipeline._source_device = "0"
                pipeline._capture_format = "raw"
                pipeline._width = 640
                pipeline._height = 480
                pipeline._fps = 30
                fake_pipeline = self._fake_gst_pipeline()

                with mock.patch.object(platform_mod, "IS_MACOS", True), \
                     mock.patch(
                         "nvbroadcast.video.pipeline.Gst.parse_launch",
                         return_value=fake_pipeline,
                     ), mock.patch.object(
                         pipeline, "_setup_macos_virtual_camera"
                     ) as setup_vcam:
                    getattr(pipeline, builder_name)(True)

                setup_vcam.assert_called_once_with()

    def test_macos_backend_uses_obs_with_bgr_pixel_format(self):
        pipeline = VideoPipeline()
        pipeline._width = 640
        pipeline._height = 480
        pipeline._fps = 30
        camera = SimpleNamespace(device="OBS Virtual Camera", close=mock.Mock())
        camera_factory = mock.Mock(return_value=camera)
        bgr_format = object()
        pyvirtualcam = SimpleNamespace(
            Camera=camera_factory,
            PixelFormat=SimpleNamespace(BGR=bgr_format),
        )

        with mock.patch.dict("sys.modules", {"pyvirtualcam": pyvirtualcam}):
            pipeline._setup_macos_virtual_camera()

        camera_factory.assert_called_once_with(
            width=640,
            height=480,
            fps=30,
            fmt=bgr_format,
            backend="obs",
        )
        self.assertIs(pipeline._pyvirtualcam, camera)
        self.assertFalse(pipeline._vcam_failed)
        self.assertTrue(pipeline.virtual_camera_active)

    def test_macos_frame_conversion_is_contiguous_bgr(self):
        pipeline = VideoPipeline()
        pipeline._width = 2
        pipeline._height = 1
        camera = SimpleNamespace(send=mock.Mock(), close=mock.Mock())
        pipeline._pyvirtualcam = camera

        pipeline._send_macos_virtual_camera_frame(
            bytes((10, 20, 30, 255, 40, 50, 60, 255))
        )

        sent = camera.send.call_args.args[0]
        self.assertEqual(sent.tolist(), [[[10, 20, 30], [40, 50, 60]]])
        self.assertTrue(sent.flags.c_contiguous)

    def test_macos_send_failure_disables_only_virtual_camera(self):
        pipeline = VideoPipeline()
        pipeline._width = 1
        pipeline._height = 1
        pipeline._vcam_enabled = True
        camera = SimpleNamespace(
            send=mock.Mock(side_effect=RuntimeError("backend stopped")),
            close=mock.Mock(),
        )
        pipeline._pyvirtualcam = camera

        pipeline._send_macos_virtual_camera_frame(bytes((10, 20, 30, 255)))

        camera.close.assert_called_once_with()
        self.assertIsNone(pipeline._pyvirtualcam)
        self.assertFalse(pipeline._vcam_enabled)
        self.assertTrue(pipeline._vcam_failed)
        self.assertFalse(pipeline.virtual_camera_active)

    def test_set_effects_active_queues_only_one_rebuild(self):
        pipeline = VideoPipeline()
        pipeline._running = True

        with mock.patch("nvbroadcast.video.pipeline.GLib.timeout_add", return_value=41) as timeout_add:
            pipeline.set_effects_active(True)
            pipeline.set_effects_active(False)

        timeout_add.assert_called_once_with(
            10, pipeline._rebuild_pipeline, priority=mock.ANY
        )
        self.assertTrue(pipeline._rebuild_pending)
        self.assertEqual(pipeline._rebuild_source_id, 41)
        self.assertFalse(pipeline._effects_active)

    def test_rebuild_waits_for_teardown_before_restart(self):
        pipeline = VideoPipeline()
        pipeline._pipeline = object()
        pipeline._vcam_enabled = False
        pipeline._rebuild_pending = True
        pipeline._rebuild_source_id = 17
        pipeline._capture_retry_pending = True

        def fake_stop(*, clear_rebuild_request=True):
            self = pipeline
            self._pipeline = None
            self._teardown_done = False

        pipeline.stop = mock.Mock(side_effect=fake_stop)
        pipeline.build = mock.Mock()
        pipeline.start = mock.Mock()

        first = pipeline._rebuild_pipeline()

        pipeline.stop.assert_called_once_with(clear_rebuild_request=False)
        pipeline.build.assert_not_called()
        pipeline.start.assert_not_called()
        self.assertTrue(first)

        pipeline._teardown_done = True
        second = pipeline._rebuild_pipeline()

        pipeline.build.assert_called_once_with(vcam_enabled=False)
        pipeline.start.assert_called_once_with()
        self.assertFalse(second)
        self.assertFalse(pipeline._rebuild_pending)
        self.assertFalse(pipeline._capture_retry_pending)
        self.assertEqual(pipeline._rebuild_source_id, 0)

    def test_stop_cancels_pending_rebuild(self):
        pipeline = VideoPipeline()
        pipeline._running = True
        pipeline._pipeline = mock.Mock()
        pipeline._rebuild_pending = True
        pipeline._rebuild_source_id = 123
        pipeline._capture_retry_pending = True

        with mock.patch("nvbroadcast.video.pipeline.GLib.source_remove") as source_remove, \
             mock.patch("nvbroadcast.video.pipeline.GLib.timeout_add", return_value=456):
            pipeline.stop()

        source_remove.assert_called_once_with(123)
        self.assertFalse(pipeline._rebuild_pending)
        self.assertEqual(pipeline._rebuild_source_id, 0)
        self.assertFalse(pipeline._capture_retry_pending)
        self.assertEqual(pipeline._teardown_source_id, 456)

    def test_internal_capture_rebuild_keeps_the_recording_pipeline(self):
        pipeline = VideoPipeline()
        capture = mock.Mock()
        recorder = mock.Mock()
        appsrc = mock.Mock()
        pipeline._pipeline = capture
        pipeline._running = True
        pipeline._recording = True
        pipeline._recording_pipeline = recorder
        pipeline._rec_appsrc = appsrc
        pipeline._rebuild_pending = True
        with mock.patch("nvbroadcast.video.pipeline.GLib.timeout_add", return_value=1), \
             mock.patch.object(pipeline, "stop_recording") as stop_recording:
            pipeline.stop(clear_rebuild_request=False)
            self.assertFalse(pipeline._poll_teardown())
        stop_recording.assert_not_called()
        capture.set_state.assert_called_once_with(Gst.State.NULL)
        self.assertTrue(pipeline.is_recording)
        self.assertIs(pipeline._recording_pipeline, recorder)
        self.assertIs(pipeline._rec_appsrc, appsrc)

    def test_user_stop_during_rebuild_still_finalizes_recording(self):
        pipeline = VideoPipeline()
        pipeline._recording = True
        pipeline._rebuild_pending = True
        with mock.patch("nvbroadcast.video.pipeline.GLib.timeout_add", return_value=1), \
             mock.patch.object(pipeline, "stop_recording") as stop_recording:
            pipeline.stop()
            self.assertFalse(pipeline._poll_teardown())
        self.assertFalse(pipeline._rebuild_pending)
        stop_recording.assert_called_once_with(wait=False)

    def test_failed_capture_rebuild_finalizes_the_retained_recording(self):
        pipeline = VideoPipeline()
        pipeline._recording = True
        pipeline._rebuild_pending = True
        with mock.patch.object(pipeline, "build", side_effect=RuntimeError("source failed")), \
             mock.patch.object(pipeline, "stop_recording") as stop_recording:
            with self.assertRaisesRegex(RuntimeError, "source failed"):
                pipeline._rebuild_pipeline()
        self.assertFalse(pipeline._rebuild_pending)
        stop_recording.assert_called_once_with(wait=False)

    def test_terminal_capture_error_finalizes_and_reports_incomplete_recording(self):
        pipeline = VideoPipeline()
        pipeline._recording = True
        pipeline._recording_error_callback = mock.Mock()
        callback = mock.Mock(return_value=False)
        pipeline._recording_finalize_callback = callback
        message = mock.Mock(src=None)
        message.parse_error.return_value = (SimpleNamespace(message="camera restart failed"), "")
        captured = []
        with mock.patch.object(pipeline, "stop_recording", side_effect=lambda **_: captured.append(
            pipeline._recording_finalize_callback
        )) as stop_recording:
            pipeline._on_error(None, message)
        stop_recording.assert_called_once_with(wait=False)
        pipeline._recording_error_callback.assert_called_once_with("camera restart failed")
        self.assertIs(pipeline._recording_finalize_callback, callback)
        captured[0](True, "")
        callback.assert_called_once_with(False, "camera restart failed")

    def test_recoverable_gpu_capture_error_keeps_recording_for_retry(self):
        pipeline = VideoPipeline()
        pipeline._recording = True
        pipeline._gpu_capture_active = True
        message = mock.Mock(src=None)
        message.parse_error.return_value = (SimpleNamespace(message="GPU failed"), "")
        with mock.patch("nvbroadcast.video.pipeline.GLib.idle_add") as idle, \
             mock.patch.object(pipeline, "stop_recording") as stop_recording:
            pipeline._on_error(None, message)
        stop_recording.assert_not_called()
        idle.assert_called_once_with(pipeline._queue_rebuild)

    def test_effects_sample_uses_stable_vcam_appsrc_reference(self):
        pipeline = VideoPipeline()
        pipeline._running = True
        pipeline._vcam_enabled = True
        pipeline._width = 2
        pipeline._height = 2
        pipeline._effect_callback = lambda frame, _w, _h: frame

        frame = bytes([0] * (pipeline._width * pipeline._height * 4))
        sample_buffer = Gst.Buffer.new_wrapped(frame)
        sample_buffer.pts = 123
        sample_buffer.duration = 456

        sample = mock.Mock()
        sample.get_buffer.return_value = sample_buffer
        appsink = mock.Mock()
        appsink.emit.return_value = sample

        class RaceAppSrc:
            def __init__(self, owner):
                self.owner = owner
                self.calls = 0

            def __bool__(self):
                self.owner._vcam_appsrc = None
                return True

            def emit(self, signal_name, _buffer):
                self.calls += 1
                return None

        appsrc = RaceAppSrc(pipeline)
        pipeline._vcam_appsrc = appsrc

        result = pipeline._on_effects_sample(appsink)

        self.assertEqual(result, Gst.FlowReturn.OK)
        self.assertEqual(appsrc.calls, 1)

    def test_macos_passthrough_sample_sends_frame_to_virtual_camera(self):
        pipeline = VideoPipeline()
        pipeline._running = True
        pipeline._vcam_enabled = True
        pipeline._width = 2
        pipeline._height = 1
        frame = bytes((10, 20, 30, 255, 40, 50, 60, 255))
        sample_buffer = Gst.Buffer.new_wrapped(frame)
        sample = mock.Mock()
        sample.get_buffer.return_value = sample_buffer
        appsink = mock.Mock()
        appsink.emit.return_value = sample

        with mock.patch.object(
            pipeline, "_send_macos_virtual_camera_frame"
        ) as send_frame:
            result = pipeline._on_preview_sample(appsink)

        self.assertEqual(result, Gst.FlowReturn.OK)
        send_frame.assert_called_once_with(frame)

    def test_macos_effects_sample_sends_processed_frame_to_virtual_camera(self):
        pipeline = VideoPipeline()
        pipeline._running = True
        pipeline._vcam_enabled = True
        pipeline._width = 2
        pipeline._height = 1
        input_frame = bytes((10, 20, 30, 255, 40, 50, 60, 255))
        output_frame = bytes((60, 50, 40, 255, 30, 20, 10, 255))
        pipeline._effect_callback = lambda _frame, _w, _h: output_frame
        sample_buffer = Gst.Buffer.new_wrapped(input_frame)
        sample_buffer.pts = 123
        sample_buffer.duration = 456
        sample = mock.Mock()
        sample.get_buffer.return_value = sample_buffer
        appsink = mock.Mock()
        appsink.emit.return_value = sample

        with mock.patch.object(
            pipeline, "_send_macos_virtual_camera_frame"
        ) as send_frame:
            result = pipeline._on_effects_sample(appsink)

        self.assertEqual(result, Gst.FlowReturn.OK)
        send_frame.assert_called_once_with(output_frame)

    def test_alpha_submission_after_disable_does_not_start_worker(self):
        pipeline = VideoPipeline()
        callback = mock.Mock()
        pipeline.set_alpha_callback(callback)
        pipeline.set_alpha_worker_enabled(False)

        try:
            pipeline._submit_alpha_frame(bytes(16), 2, 2)
            self.assertIsNone(pipeline._alpha_thread)
            self.assertIsNone(pipeline._alpha_pending)
            callback.assert_not_called()
        finally:
            pipeline._stop_alpha_worker()

    def test_alpha_worker_reuses_single_thread_and_keeps_latest_frame(self):
        pipeline = VideoPipeline()
        seen_threads = []
        processed_markers = []
        first_started = threading.Event()
        second_done = threading.Event()

        def alpha_callback(frame_data, _width, _height):
            seen_threads.append(threading.get_ident())
            processed_markers.append(frame_data[0])
            if len(processed_markers) == 1:
                first_started.set()
                time.sleep(0.05)
            elif len(processed_markers) >= 2:
                second_done.set()

        pipeline.set_alpha_callback(alpha_callback)

        try:
            pipeline._submit_alpha_frame(bytes([1]) * 16, 2, 2)
            self.assertTrue(first_started.wait(1.0))
            pipeline._submit_alpha_frame(bytes([2]) * 16, 2, 2)
            pipeline._submit_alpha_frame(bytes([3]) * 16, 2, 2)
            self.assertTrue(second_done.wait(1.0))
        finally:
            pipeline._stop_alpha_worker()

        self.assertGreaterEqual(len(processed_markers), 2)
        self.assertEqual(processed_markers[0], 1)
        self.assertEqual(processed_markers[1], 3)
        self.assertEqual(len(set(seen_threads)), 1)


class GpuPathFailureBridgingTests(unittest.TestCase):
    """A GPU frame path error must never leave the virtual camera without a
    frame: the last good payload is replayed while errors accumulate or the
    demotion rebuild is in flight."""

    def _make_pipeline(self, processor):
        pipeline = VideoPipeline()
        pipeline._running = True
        pipeline._vcam_enabled = True
        pipeline._vcam_appsrc = mock.Mock()
        pipeline._frame_processor = processor
        pipeline._frame_plan = None
        return pipeline

    @staticmethod
    def _make_appsink(fmt="I420", width=4, height=2):
        buf = mock.Mock()
        buf.pts = 0
        buf.duration = 0
        structure = mock.Mock()
        structure.get_name.return_value = "video/x-raw"
        structure.get_string.return_value = fmt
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

    def test_transient_error_replays_last_good_frame(self):
        processor = mock.Mock()
        processor.configure.return_value = True
        processor.ingest.side_effect = RuntimeError("transient CUDA hiccup")
        pipeline = self._make_pipeline(processor)
        payload = b"\x80" * (4 * 2 * 2)
        pipeline._last_good_yuy2 = (payload, (4, 2))
        pipeline._gpu_frame_size = (4, 2)

        result = pipeline._on_effects_sample_gpu(self._make_appsink())

        self.assertEqual(result, Gst.FlowReturn.OK)
        self.assertEqual(pipeline._gpu_path_errors, 1)
        self.assertFalse(pipeline._gpu_path_demoted)
        pushes = [c for c in pipeline._vcam_appsrc.emit.call_args_list
                  if c.args[0] == "push-buffer"]
        self.assertEqual(len(pushes), 1, "vcam must still receive a frame")
        self.assertEqual(pushes[0].args[1].get_size(), len(payload))

    def test_cancelled_gpu_frame_is_not_recorded_or_published(self):
        processor = mock.Mock()
        processor.configure.return_value = True
        processor.composite.side_effect = CancelledError
        pipeline = self._make_pipeline(processor)
        pipeline._last_good_yuy2 = (b"\x80" * 16, (4, 2))
        pipeline._recording = True
        pipeline._rec_appsrc = mock.Mock()
        appsink = self._make_appsink()
        appsink.emit.return_value.get_buffer.return_value.map.return_value = (
            True, SimpleNamespace(data=b"\x00" * 12))

        result = pipeline._on_effects_sample_gpu(appsink)

        self.assertEqual(result, Gst.FlowReturn.OK)
        processor.composite.assert_called_once()
        processor.download_bgra.assert_not_called()
        pipeline._rec_appsrc.emit.assert_not_called()
        pipeline._vcam_appsrc.emit.assert_not_called()
        self.assertEqual(pipeline._gpu_path_errors, 0)
        self.assertEqual(pipeline._callbacks_in_flight, 0)

    def test_stale_sized_frame_is_not_replayed(self):
        processor = mock.Mock()
        processor.configure.return_value = True
        processor.ingest.side_effect = RuntimeError("transient CUDA hiccup")
        pipeline = self._make_pipeline(processor)
        pipeline._last_good_yuy2 = (b"\x80" * 16, (2, 2))  # pre-rebuild size

        pipeline._on_effects_sample_gpu(self._make_appsink(width=4, height=2))

        pushes = [c for c in pipeline._vcam_appsrc.emit.call_args_list
                  if c.args[0] == "push-buffer"]
        self.assertEqual(pushes, [], "wrong-sized payload must not be pushed")

    def test_rejected_new_caps_never_replay_previous_sized_frame(self):
        processor = mock.Mock()
        processor.configure.return_value = False
        pipeline = self._make_pipeline(processor)
        pipeline._last_good_yuy2 = (b"\x80" * 8, (2, 2))
        pipeline._gpu_frame_size = (2, 2)

        pipeline._on_effects_sample_gpu(
            self._make_appsink(width=4, height=2))

        pushes = [c for c in pipeline._vcam_appsrc.emit.call_args_list
                  if c.args[0] == "push-buffer"]
        self.assertEqual(pushes, [], "old caps payload must not cross the change")
        self.assertTrue(pipeline._gpu_path_demoted)

    def test_unsupported_negotiation_demotes_immediately(self):
        processor = mock.Mock()
        processor.configure.return_value = False  # can never succeed on retry
        pipeline = self._make_pipeline(processor)

        result = pipeline._on_effects_sample_gpu(self._make_appsink())

        self.assertEqual(result, Gst.FlowReturn.OK)
        self.assertTrue(pipeline._gpu_path_demoted,
                        "persistent failure should not burn the 3-strike budget")


class VideoPipelineRecordingTests(unittest.TestCase):
    X264_GRAPH = (
        "videoconvert n-threads=2 qos=false ! video/x-raw,format=I420 ! "
        "x264enc tune=zerolatency speed-preset=ultrafast bitrate=8000"
    )

    def test_start_rejects_a_second_output_without_changing_the_first(self):
        pipeline = VideoPipeline()
        original = mock.Mock()
        pipeline._recording = True
        pipeline._recording_pipeline = original
        with self.assertRaisesRegex(RuntimeError, "active or still finalizing"):
            pipeline.start_recording("/tmp/second.mp4")
        self.assertIs(pipeline._recording_pipeline, original)
        self.assertTrue(pipeline.is_recording)

    def test_recording_frame_uses_recording_clock_instead_of_capture_pts(self):
        pipeline = VideoPipeline()
        pipeline._recording = True
        pipeline._rec_appsrc = mock.Mock()
        pipeline._rec_appsrc.emit.return_value = Gst.FlowReturn.OK

        result = pipeline._push_recording_frame(b"\x00" * 16, 123456)

        self.assertEqual(result, Gst.FlowReturn.OK)
        pushed = pipeline._rec_appsrc.emit.call_args.args[1]
        self.assertEqual(pushed.pts, Gst.CLOCK_TIME_NONE)
        self.assertEqual(pushed.duration, 123456)

    def test_passthrough_capture_records_without_effects_or_visible_preview(self):
        for recording in (False, True):
            with self.subTest(recording=recording):
                pipeline = VideoPipeline()
                pipeline._running = True
                pipeline._vcam_enabled = False
                pipeline._preview_enabled = False
                pipeline._recording = recording
                pipeline._rec_appsrc = mock.Mock()
                pipeline._rec_appsrc.emit.return_value = Gst.FlowReturn.OK
                frame = bytes((10, 20, 30, 255, 40, 50, 60, 255))
                buffer = Gst.Buffer.new_wrapped(frame)
                buffer.pts = 60 * Gst.SECOND
                buffer.duration = Gst.SECOND // 30
                sample = Gst.Sample.new(buffer, None, None, None)
                sink = mock.Mock()
                sink.emit.return_value = sample
                capture = SimpleNamespace(get_clock=lambda: None)
                pipeline._pipeline = capture
                sink.get_parent.return_value = capture

                self.assertEqual(pipeline._on_preview_sample(sink), Gst.FlowReturn.OK)
                self.assertFalse(pipeline._effects_active)
                self.assertEqual(pipeline._latest_frame, frame)
                self.assertEqual(pipeline._callbacks_in_flight, 0)
                if recording:
                    pipeline._rec_appsrc.emit.assert_called_once()
                    signal, pushed = pipeline._rec_appsrc.emit.call_args.args
                    self.assertEqual(signal, "push-buffer")
                    self.assertEqual(pushed.extract_dup(0, pushed.get_size()), frame)
                    self.assertEqual(pushed.duration, buffer.duration)
                    self.assertEqual(pushed.pts, Gst.CLOCK_TIME_NONE)
                else:
                    pipeline._rec_appsrc.emit.assert_not_called()

    def test_audio_source_requires_a_live_buffer_and_tries_pipewire(self):
        pipeline = VideoPipeline()
        failed_pulse = SimpleNamespace(returncode=1, stderr="connection refused")
        working_pipewire = SimpleNamespace(returncode=0, stderr="")
        with mock.patch(
            "nvbroadcast.audio.source_probe.Gst.ElementFactory.find",
            return_value=object(),
        ), mock.patch(
            "nvbroadcast.audio.source_probe.os.path.exists", return_value=True
        ), mock.patch(
            "nvbroadcast.audio.source_probe.subprocess.run",
            side_effect=[failed_pulse, working_pipewire],
        ) as run:
            source, error = pipeline._recording_audio_source()

        self.assertEqual((source, error), ("pipewiresrc", ""))
        self.assertEqual([call.args[0][-1] for call in run.call_args_list],
                         ["pulsesrc", "pipewiresrc"])
        self.assertIn("audio/x-raw", run.call_args_list[0].args[0][2])
        self.assertTrue(all(call.kwargs["timeout"] == 2
                            for call in run.call_args_list))

    def test_recording_probes_and_routes_selected_microphone(self):
        pipeline = VideoPipeline()
        pipeline._recording_aac_candidates = [("avenc_aac", "F32LE")]
        recording = mock.Mock()
        recording.set_state.return_value = Gst.StateChangeReturn.SUCCESS
        selected = 'mic with "quotes" ! unusual name'
        with mock.patch.object(pipeline, "_recording_audio_source", return_value=("pulsesrc", "")) as probe, \
             mock.patch.object(pipeline, "_select_recording_encoder", return_value=self.X264_GRAPH), \
             mock.patch("nvbroadcast.video.pipeline.Gst.parse_launch", return_value=recording) as parse:
            pipeline.start_recording("/tmp/selected.mp4", mic_device=selected)
        probe.assert_called_once_with(selected)
        self.assertNotIn(selected, parse.call_args.args[0])
        recording.get_by_name("recording_audio_source").set_property.assert_any_call("device", selected)
        self.assertTrue(pipeline.recording_has_audio)

    def test_selected_microphone_probe_sets_device_outside_pipeline_text(self):
        from nvbroadcast.audio.source_probe import probe_audio_source
        selected = 'nondefault "microphone"'
        with mock.patch("nvbroadcast.audio.source_probe.Gst.ElementFactory.find", return_value=object()), \
             mock.patch("nvbroadcast.audio.source_probe.subprocess.run", return_value=SimpleNamespace(returncode=0)) as run:
            self.assertEqual(probe_audio_source(selected), ("pulsesrc", ""))
        args = run.call_args.args[0]
        self.assertEqual(args[-3:], ["pulsesrc", "device", selected])
        self.assertNotIn(selected, args[2])
        self.assertIn("set_property", args[2])

    def test_selected_pipewire_microphone_uses_resolved_target(self):
        from nvbroadcast.audio.source_probe import probe_audio_source
        with mock.patch("nvbroadcast.audio.source_probe.Gst.ElementFactory.find", side_effect=lambda name: object() if name == "pipewiresrc" else None), \
             mock.patch("nvbroadcast.audio.source_probe.os.path.exists", return_value=True), \
             mock.patch("nvbroadcast.audio.devices.resolve_pipewire_target", return_value="alsa_input.selected"), \
             mock.patch("nvbroadcast.audio.source_probe.subprocess.run", return_value=SimpleNamespace(returncode=0)) as run:
            self.assertEqual(probe_audio_source("42"), ("pipewiresrc", ""))
        self.assertEqual(run.call_args.args[0][-3:], ["pipewiresrc", "target-object", "alsa_input.selected"])

    def test_unavailable_selected_microphone_does_not_probe_default(self):
        from nvbroadcast.audio.source_probe import probe_audio_source
        with mock.patch("nvbroadcast.audio.source_probe.Gst.ElementFactory.find", side_effect=lambda name: object() if name == "pulsesrc" else None), \
             mock.patch("nvbroadcast.audio.devices.resolve_pulse_source_name", return_value=""), \
             mock.patch("nvbroadcast.audio.source_probe.subprocess.run") as run:
            source, error = probe_audio_source("123")
        self.assertIsNone(source)
        self.assertIn("Selected microphone is unavailable", error)
        run.assert_not_called()

    def test_missing_audio_reports_video_only_and_sets_path_with_spaces(self):
        pipeline = VideoPipeline()
        pipeline._has_gst_element = lambda name: name == "x264enc"
        recording = mock.Mock()
        recording_file, recording_src = mock.Mock(), mock.Mock()
        recording.get_by_name.side_effect = {
            "recfile": recording_file, "recsrc": recording_src,
        }.__getitem__
        recording.set_state.return_value = Gst.StateChangeReturn.SUCCESS
        path = "/tmp/NVB recording with spaces.mp4"

        with mock.patch.object(
            pipeline, "_recording_audio_source",
            return_value=(None, "PulseAudio connection refused"),
        ), mock.patch.object(
            pipeline, "_select_recording_encoder", return_value=self.X264_GRAPH,
        ), mock.patch(
            "nvbroadcast.video.pipeline.Gst.parse_launch",
            return_value=recording,
        ) as parse_launch:
            pipeline.start_recording(path)

        self.assertTrue(pipeline.is_recording)
        self.assertFalse(pipeline.recording_has_audio)
        self.assertIn("connection refused", pipeline.recording_audio_error)
        self.assertNotIn(path, parse_launch.call_args.args[0])
        self.assertIn("do-timestamp=true", parse_launch.call_args.args[0])
        recording.get_by_name.assert_any_call("recfile")
        recording_file.set_property.assert_called_once_with(
            "location", path
        )

    def test_aac_parse_failure_reports_video_only(self):
        from gi.repository import GLib

        pipeline = VideoPipeline()
        pipeline._has_gst_element = lambda name: name in {"x264enc", "avenc_aac"}
        pipeline._recording_aac_candidates = [("avenc_aac", "F32LE")]
        recording = mock.Mock()
        recording.set_state.return_value = Gst.StateChangeReturn.SUCCESS
        with mock.patch.object(
            pipeline, "_recording_audio_source", return_value=("pulsesrc", "")
        ), mock.patch.object(
            pipeline, "_select_recording_encoder", return_value=self.X264_GRAPH,
        ), mock.patch.object(
            pipeline, "_probe_recording_graph"
        ) as probe, mock.patch(
            "nvbroadcast.video.pipeline.Gst.parse_launch",
            side_effect=[GLib.Error("AAC encoder missing"), recording],
        ) as parse_launch:
            pipeline.start_recording("/tmp/recording.mp4")

        self.assertEqual(parse_launch.call_count, 2)
        self.assertIn("format=F32LE", parse_launch.call_args_list[0].args[0])
        self.assertFalse(pipeline.recording_has_audio)
        self.assertIn("AAC encoder missing", pipeline.recording_audio_error)
        probe.assert_not_called()

    def test_missing_aac_encoders_reports_video_only(self):
        pipeline = VideoPipeline()
        pipeline._has_gst_element = lambda name: name == "x264enc"
        recording = mock.Mock()
        recording.set_state.return_value = Gst.StateChangeReturn.SUCCESS
        with mock.patch.object(
            pipeline, "_recording_audio_source", return_value=("pulsesrc", "")
        ), mock.patch.object(
            pipeline, "_select_recording_encoder", return_value=self.X264_GRAPH,
        ), mock.patch(
            "nvbroadcast.video.pipeline.Gst.parse_launch",
            return_value=recording,
        ) as parse_launch:
            pipeline.start_recording("/tmp/recording.mp4")

        parse_launch.assert_called_once()
        self.assertFalse(pipeline.recording_has_audio)
        self.assertEqual(pipeline.recording_audio_error,
                         "No AAC recording encoder is installed")

    def test_voaacenc_recovers_when_libav_aac_parse_fails(self):
        from gi.repository import GLib

        pipeline = VideoPipeline()
        pipeline._has_gst_element = lambda name: name in {
            "x264enc", "avenc_aac", "voaacenc"
        }
        pipeline._recording_aac_candidates = [
            ("avenc_aac", "F32LE"), ("voaacenc", "S16LE")
        ]
        recording = mock.Mock()
        recording.set_state.return_value = Gst.StateChangeReturn.SUCCESS
        with mock.patch.object(
            pipeline, "_recording_audio_source", return_value=("pulsesrc", "")
        ), mock.patch.object(
            pipeline, "_select_recording_encoder", return_value=self.X264_GRAPH,
        ), mock.patch.object(
            pipeline, "_probe_recording_graph"
        ) as probe, mock.patch(
            "nvbroadcast.video.pipeline.Gst.parse_launch",
            side_effect=[GLib.Error("libav AAC unavailable"), recording],
        ) as parse_launch:
            pipeline.start_recording("/tmp/recording.mp4")

        self.assertEqual(parse_launch.call_count, 2)
        self.assertIn("avenc_aac bitrate=128000", parse_launch.call_args_list[0].args[0])
        self.assertIn("format=F32LE", parse_launch.call_args_list[0].args[0])
        self.assertIn("voaacenc bitrate=128000", parse_launch.call_args_list[1].args[0])
        self.assertIn("format=S16LE", parse_launch.call_args_list[1].args[0])
        self.assertTrue(pipeline.recording_has_audio)
        self.assertEqual(pipeline.recording_audio_error, "")
        probe.assert_not_called()

    def test_fdkaacenc_recovers_when_other_aac_graphs_fail(self):
        from gi.repository import GLib

        pipeline = VideoPipeline()
        pipeline._has_gst_element = lambda name: name in {
            "x264enc", "avenc_aac", "voaacenc", "fdkaacenc"
        }
        pipeline._recording_aac_candidates = [
            ("avenc_aac", "F32LE"),
            ("voaacenc", "S16LE"),
            ("fdkaacenc", "S16LE"),
        ]
        recording = mock.Mock()
        recording.set_state.return_value = Gst.StateChangeReturn.SUCCESS
        with mock.patch.object(
            pipeline, "_recording_audio_source", return_value=("pulsesrc", "")
        ), mock.patch.object(
            pipeline, "_select_recording_encoder", return_value=self.X264_GRAPH,
        ), mock.patch.object(
            pipeline, "_probe_recording_graph"
        ) as probe, mock.patch(
            "nvbroadcast.video.pipeline.Gst.parse_launch",
            side_effect=[
                GLib.Error("libav AAC unavailable"),
                GLib.Error("VisualOn AAC unavailable"),
                recording,
            ],
        ) as parse_launch:
            pipeline.start_recording("/tmp/recording.mp4")

        self.assertEqual(parse_launch.call_count, 3)
        graph = parse_launch.call_args_list[2].args[0]
        self.assertIn("format=S16LE,layout=interleaved", graph)
        self.assertIn("fdkaacenc bitrate=128000", graph)
        self.assertIn("stream-format=raw", graph)
        self.assertTrue(pipeline.recording_has_audio)
        self.assertEqual(pipeline._recording_aac_encoder, "fdkaacenc")
        probe.assert_not_called()

    def test_encoder_selection_probes_registered_candidates_before_use(self):
        pipeline = VideoPipeline()
        pipeline._has_gst_element = lambda name: name in {
            "h264parse", "nvautogpuh264enc", "x264enc", "openh264enc"
        }
        with mock.patch.object(
            pipeline, "_probe_recording_graph",
            side_effect=[(False, "NVENC initialization failed"), (True, "")],
        ) as probe:
            selected = pipeline._select_recording_encoder()

        self.assertEqual(probe.call_count, 2)
        self.assertIn("nvautogpuh264enc preset=p4", probe.call_args_list[0].args[0])
        self.assertIn("x264enc tune=zerolatency", selected)
        self.assertNotIn("openh264enc", selected)

    def test_runtime_video_encoder_error_invalidates_only_selected_encoder(self):
        pipeline = VideoPipeline()
        pipeline._recording_encoder_name = "nvautogpuh264enc"
        pipeline._recording_encoder = "nvautogpuh264enc name=recording_video_encoder"
        pipeline._recording_aac_candidates = [("avenc_aac", "F32LE")]
        pipeline._recording_codec_probe_state = "succeeded"
        previous_generation = pipeline._recording_codec_probe_generation
        message = SimpleNamespace(
            src=SimpleNamespace(get_name=lambda: "recording_video_encoder")
        )

        self.assertTrue(pipeline._invalidate_failed_recording_encoder(message))

        self.assertEqual(
            pipeline._recording_encoder_exclusions, {"nvautogpuh264enc"}
        )
        self.assertEqual(pipeline._recording_encoder_name, "")
        self.assertEqual(pipeline._recording_encoder, "")
        self.assertEqual(pipeline._recording_aac_candidates, [])
        self.assertEqual(pipeline._recording_codec_probe_state, "idle")
        self.assertEqual(
            pipeline._recording_codec_probe_generation, previous_generation + 1
        )

    def test_runtime_audio_error_does_not_invalidate_video_encoder(self):
        pipeline = VideoPipeline()
        pipeline._recording_encoder_name = "nvautogpuh264enc"
        pipeline._recording_encoder = "nvautogpuh264enc name=recording_video_encoder"
        pipeline._recording_codec_probe_state = "succeeded"
        message = SimpleNamespace(
            src=SimpleNamespace(get_name=lambda: "recording_audio_encoder")
        )

        self.assertFalse(pipeline._invalidate_failed_recording_encoder(message))

        self.assertEqual(pipeline._recording_encoder_exclusions, set())
        self.assertEqual(pipeline._recording_encoder_name, "nvautogpuh264enc")
        self.assertEqual(pipeline._recording_codec_probe_state, "succeeded")

    def test_failed_encoder_is_skipped_by_the_next_codec_probe(self):
        pipeline = VideoPipeline()
        pipeline._recording_encoder_exclusions.add("nvautogpuh264enc")
        pipeline._has_gst_element = lambda name: name in {
            "h264parse", "nvautogpuh264enc", "x264enc"
        }
        with mock.patch.object(
            pipeline, "_probe_recording_graph", return_value=(True, "")
        ) as probe:
            name, selected = pipeline._find_recording_encoder()

        self.assertEqual(name, "x264enc")
        self.assertIn("x264enc tune=zerolatency", selected)
        self.assertNotIn("nvautogpuh264enc", probe.call_args.args[0])

    def test_immediate_video_encoder_failure_prepares_next_fallback(self):
        pipeline = VideoPipeline()
        pipeline._recording_encoder_name = "nvautogpuh264enc"
        pipeline._recording_encoder = "nvautogpuh264enc name=recording_video_encoder"
        pipeline._recording_codec_probe_state = "succeeded"
        recording = mock.Mock()
        bus = mock.Mock()
        recording.get_bus.return_value = bus
        startup_error = SimpleNamespace(
            src=SimpleNamespace(get_name=lambda: "recording_video_encoder")
        )
        bus.timed_pop_filtered.return_value = startup_error
        cleanup_started = threading.Event()
        release_cleanup = threading.Event()

        def set_state(state):
            if state == Gst.State.PLAYING:
                return Gst.StateChangeReturn.FAILURE
            cleanup_started.set()
            release_cleanup.wait(2)
            return Gst.StateChangeReturn.SUCCESS

        recording.set_state.side_effect = set_state
        with mock.patch.object(
            pipeline, "_recording_audio_source",
            return_value=(None, "No live audio source"),
        ), mock.patch(
            "nvbroadcast.video.pipeline.Gst.parse_launch",
            return_value=recording,
        ), mock.patch.object(
            pipeline, "prepare_recording_codecs"
        ) as prepare:
            try:
                with self.assertRaisesRegex(RuntimeError, "could not start"):
                    pipeline.start_recording("/tmp/recording.mp4")
                self.assertTrue(cleanup_started.wait(1))
                self.assertTrue(pipeline.recording_finalizing)
                self.assertFalse(pipeline._recording_finalize_done.is_set())
                with self.assertRaisesRegex(RuntimeError, "still finalizing"):
                    pipeline.start_recording("/tmp/overlapping.mp4")
            finally:
                release_cleanup.set()
            deadline = time.monotonic() + 1
            while prepare.call_count == 0 and time.monotonic() < deadline:
                time.sleep(0.01)

        self.assertEqual(
            pipeline._recording_encoder_exclusions, {"nvautogpuh264enc"}
        )
        prepare.assert_called_once_with()

    def test_immediate_audio_failure_keeps_selected_video_encoder(self):
        pipeline = VideoPipeline()
        pipeline._recording_encoder_name = "nvautogpuh264enc"
        pipeline._recording_encoder = "nvautogpuh264enc name=recording_video_encoder"
        pipeline._recording_codec_probe_state = "succeeded"
        recording = mock.Mock()
        bus = mock.Mock()
        recording.get_bus.return_value = bus
        bus.timed_pop_filtered.return_value = SimpleNamespace(
            src=SimpleNamespace(get_name=lambda: "recording_audio_source")
        )
        cleanup_done = threading.Event()

        def set_state(state):
            if state == Gst.State.PLAYING:
                return Gst.StateChangeReturn.FAILURE
            cleanup_done.set()
            return Gst.StateChangeReturn.SUCCESS

        recording.set_state.side_effect = set_state
        with mock.patch.object(
            pipeline, "_recording_audio_source",
            return_value=(None, "No live audio source"),
        ), mock.patch(
            "nvbroadcast.video.pipeline.Gst.parse_launch",
            return_value=recording,
        ), mock.patch.object(
            pipeline, "prepare_recording_codecs"
        ) as prepare:
            with self.assertRaisesRegex(RuntimeError, "could not start"):
                pipeline.start_recording("/tmp/recording.mp4")
            self.assertTrue(cleanup_done.wait(1))

        self.assertEqual(pipeline._recording_encoder_exclusions, set())
        self.assertEqual(pipeline._recording_encoder_name, "nvautogpuh264enc")
        self.assertEqual(pipeline._recording_codec_probe_state, "succeeded")
        prepare.assert_not_called()

    def test_openh264_fallback_uses_i420_and_bits_per_second(self):
        pipeline = VideoPipeline()
        pipeline._has_gst_element = lambda name: name in {
            "h264parse", "openh264enc"
        }
        with mock.patch.object(
            pipeline, "_probe_recording_graph", return_value=(True, "")
        ) as probe:
            selected = pipeline._select_recording_encoder()

        self.assertIn("video/x-raw,format=I420", selected)
        self.assertIn("openh264enc rate-control=bitrate complexity=low", selected)
        self.assertIn("bitrate=8000000", selected)
        self.assertIn("stream-format=avc,alignment=au", probe.call_args.args[0])

    def test_hung_codec_probe_process_is_bounded(self):
        with mock.patch(
            "nvbroadcast.video.pipeline.subprocess.run",
            side_effect=subprocess.TimeoutExpired("recording-probe", 4),
        ):
            usable, error = VideoPipeline._probe_recording_graph(
                "videotestsrc ! fakesink name=probe_sink"
            )

        self.assertFalse(usable)
        self.assertEqual(error, "encode probe process timed out")

    def test_recording_encoder_warmup_does_not_block_the_caller(self):
        pipeline = VideoPipeline()
        release = threading.Event()

        def wait_for_release():
            release.wait(2)
            return "x264enc", self.X264_GRAPH

        with mock.patch.object(
            pipeline, "_find_recording_encoder", side_effect=wait_for_release
        ), mock.patch.object(
            pipeline, "_find_recording_aac_encoders", return_value=([], [])
        ):
            started = time.monotonic()
            pipeline.prepare_recording_encoder()
            elapsed = time.monotonic() - started
            self.assertLess(elapsed, 0.25)
            self.assertTrue(pipeline._recording_encoder_probe_thread.is_alive())
            release.set()
            self.assertTrue(pipeline._recording_encoder_probe_done.wait(2))

        self.assertEqual(pipeline._recording_encoder, self.X264_GRAPH)

    def test_ui_encoder_selection_never_waits_for_blocked_warmup(self):
        pipeline = VideoPipeline()
        release = threading.Event()

        def wait_for_release():
            release.wait(2)
            return "x264enc", self.X264_GRAPH

        with mock.patch.object(
            pipeline, "_find_recording_encoder", side_effect=wait_for_release
        ), mock.patch.object(
            pipeline, "_find_recording_aac_encoders", return_value=([], [])
        ):
            pipeline.prepare_recording_codecs()
            started = time.monotonic()
            with self.assertRaisesRegex(RuntimeError, "still running"):
                pipeline._select_recording_encoder(wait=False)
            self.assertLess(time.monotonic() - started, 0.1)
            release.set()
            self.assertTrue(pipeline._recording_encoder_probe_done.wait(2))

    def test_failed_codec_warmup_is_reported_and_can_retry(self):
        pipeline = VideoPipeline()
        attempts = iter([
            RuntimeError("temporary NVENC failure"),
            ("x264enc", self.X264_GRAPH),
        ])

        def find_encoder():
            result = next(attempts)
            if isinstance(result, Exception):
                raise result
            return result

        with mock.patch.object(
            pipeline, "_find_recording_encoder", side_effect=find_encoder
        ) as find, mock.patch.object(
            pipeline, "_find_recording_aac_encoders", return_value=([], [])
        ):
            pipeline.prepare_recording_codecs()
            self.assertTrue(pipeline._recording_encoder_probe_done.wait(2))
            with self.assertRaisesRegex(RuntimeError, "temporary NVENC failure"):
                pipeline._select_recording_encoder(wait=False)

            pipeline.prepare_recording_codecs()
            self.assertEqual(
                pipeline._select_recording_encoder(wait=True), self.X264_GRAPH
            )

        self.assertEqual(find.call_count, 2)

    def test_concurrent_codec_warmup_starts_one_worker(self):
        pipeline = VideoPipeline()
        release = threading.Event()

        def wait_for_release():
            release.wait(2)
            return "x264enc", self.X264_GRAPH

        with mock.patch.object(
            pipeline, "_find_recording_encoder", side_effect=wait_for_release
        ) as find, mock.patch.object(
            pipeline, "_find_recording_aac_encoders", return_value=([], [])
        ):
            callers = [
                threading.Thread(target=pipeline.prepare_recording_codecs)
                for _ in range(2)
            ]
            for caller in callers:
                caller.start()
            for caller in callers:
                caller.join(1)
            self.assertEqual(find.call_count, 1)
            release.set()
            self.assertTrue(pipeline._recording_encoder_probe_done.wait(2))

    def test_recording_writes_h264_and_aac_to_path_with_spaces(self):
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        gi.require_version("GstPbutils", "1.0")
        from gi.repository import GstPbutils

        Gst.init([])
        required = ("audiotestsrc", "aacparse", "h264parse", "mp4mux")
        missing = [name for name in required if Gst.ElementFactory.find(name) is None]
        if missing:
            self.skipTest(f"GStreamer recording plugins unavailable: {missing}")
        video_encoders = [name for name in ("x264enc", "openh264enc")
                          if Gst.ElementFactory.find(name) is not None]
        if not video_encoders:
            self.skipTest("No CPU H.264 recording encoder is installed")
        aac_encoders = [name for name in ("avenc_aac", "voaacenc")
                        if Gst.ElementFactory.find(name) is not None]
        if not aac_encoders:
            self.skipTest("No AAC recording encoder is installed")

        with tempfile.TemporaryDirectory(prefix="NVB recording test ") as directory:
            # The media graph runs in a bounded child process so a codec
            # deadlock cannot hang the rest of the test suite.
            script = """
import sys, time
from unittest import mock
from nvbroadcast.video.pipeline import VideoPipeline, Gst
p = VideoPipeline()
p._width, p._height, p._fps = 64, 48, 15
with mock.patch.object(p, '_has_gst_element',
                       side_effect=lambda name: name in {
                           'h264parse', sys.argv[2], sys.argv[3]
                       }), \\
     mock.patch.object(p, '_recording_audio_source',
                       return_value=('audiotestsrc is-live=true num-buffers=70', '')):
    p.start_recording(sys.argv[1])
    assert p.recording_has_audio
    pixels = bytes((20, 40, 60, 255)) * (64 * 48)
    for index in range(20):
        assert p._push_recording_frame(
            pixels, Gst.SECOND // 15) == Gst.FlowReturn.OK
        time.sleep(1 / 15)
    assert p.stop_recording(), p.recording_audio_error

decoded = {
    'audio': {'buffers': 0, 'bytes': 0, 'first_pts': None, 'end': 0},
    'video': {'buffers': 0, 'bytes': 0, 'first_pts': None, 'end': 0},
}

def count_decoded_buffer(_sink, buffer, _pad, stream_type):
    stream = decoded[stream_type]
    stream['buffers'] += 1
    stream['bytes'] += buffer.get_size()
    if buffer.pts != Gst.CLOCK_TIME_NONE:
        duration = (buffer.duration
                    if buffer.duration != Gst.CLOCK_TIME_NONE else 0)
        if stream['first_pts'] is None:
            stream['first_pts'] = buffer.pts
        else:
            stream['first_pts'] = min(stream['first_pts'], buffer.pts)
        stream['end'] = max(stream['end'], buffer.pts + duration)

player = Gst.ElementFactory.make('playbin')
audio_sink = Gst.ElementFactory.make('fakesink')
video_sink = Gst.ElementFactory.make('fakesink')
assert player and audio_sink and video_sink
for stream_type, sink in (('audio', audio_sink), ('video', video_sink)):
    sink.set_property('sync', False)
    sink.set_property('signal-handoffs', True)
    sink.connect('handoff', count_decoded_buffer, stream_type)
player.set_property('audio-sink', audio_sink)
player.set_property('video-sink', video_sink)
player.set_property('uri', Gst.filename_to_uri(sys.argv[1]))
try:
    assert player.set_state(Gst.State.PLAYING) != Gst.StateChangeReturn.FAILURE
    message = player.get_bus().timed_pop_filtered(
        5 * Gst.SECOND, Gst.MessageType.ERROR | Gst.MessageType.EOS)
    assert message is not None, 'Timed out decoding the recording'
    if message.type == Gst.MessageType.ERROR:
        error, debug = message.parse_error()
        raise AssertionError(f'Decode failed: {error.message}; {debug}')
    assert message.type == Gst.MessageType.EOS
finally:
    player.set_state(Gst.State.NULL)

for stream in decoded.values():
    assert stream['buffers'] > 0, decoded
    assert stream['bytes'] > 0, decoded
    assert stream['first_pts'] is not None, decoded
    stream['span'] = stream['end'] - stream['first_pts']
    assert stream['span'] > Gst.SECOND, decoded
assert decoded['video']['buffers'] >= 15, decoded
assert decoded['audio']['buffers'] >= 40, decoded
span_difference = abs(decoded['audio']['span'] - decoded['video']['span'])
assert span_difference < Gst.SECOND // 2, decoded
"""
            for video_encoder in video_encoders:
                for aac_encoder in aac_encoders:
                    with self.subTest(video_encoder=video_encoder,
                                      aac_encoder=aac_encoder):
                        path = str(
                            Path(directory) /
                            f"camera {video_encoder} and {aac_encoder}.mp4"
                        )
                        result = subprocess.run(
                            [sys.executable, "-c", script, path,
                             video_encoder, aac_encoder],
                            capture_output=True, text=True, timeout=12, check=False,
                        )
                        self.assertEqual(result.returncode, 0,
                                         result.stdout + result.stderr)

                        info = GstPbutils.Discoverer.new(5 * Gst.SECOND).discover_uri(
                            Gst.filename_to_uri(path)
                        )
                        self.assertEqual(info.get_result(), GstPbutils.DiscovererResult.OK)
                        self.assertEqual(len(info.get_video_streams()), 1)
                        self.assertEqual(len(info.get_audio_streams()), 1)
                        self.assertIn(
                            "audio/mpeg",
                            info.get_audio_streams()[0].get_caps().to_string(),
                        )
                        self.assertGreater(info.get_duration(), Gst.SECOND)
                        self.assertLess(info.get_duration(), 4 * Gst.SECOND)

    def test_stop_wakes_video_source_before_ending_live_audio(self):
        pipeline = VideoPipeline()
        recording = mock.Mock()
        appsrc = mock.Mock()
        video_ended = threading.Event()
        appsrc.emit.side_effect = lambda signal: video_ended.set() if signal == "end-of-stream" else None
        recording.send_event.side_effect = lambda event: video_ended.wait(0.2)
        recording.get_bus().timed_pop_filtered.return_value = mock.Mock(type=Gst.MessageType.EOS)
        pipeline._recording = True
        pipeline._recording_pipeline = recording
        pipeline._rec_appsrc = appsrc

        self.assertTrue(pipeline.stop_recording())
        appsrc.emit.assert_called_once_with("end-of-stream")
        recording.set_state.assert_called_once_with(Gst.State.NULL)
        self.assertFalse(pipeline.recording_finalizing)

    def test_stop_returns_when_pipeline_eos_blocks(self):
        pipeline = VideoPipeline()
        recording = mock.Mock()
        release = threading.Event()
        recording.send_event.side_effect = lambda _event: release.wait(5)
        pipeline._recording = True
        pipeline._recording_pipeline = recording
        try:
            started = time.monotonic()
            self.assertFalse(pipeline.stop_recording())
            self.assertLess(time.monotonic() - started, 3)
            self.assertFalse(pipeline.is_recording)
            self.assertTrue(pipeline.recording_finalizing)
            with self.assertRaisesRegex(RuntimeError, "still finalizing"):
                pipeline.start_recording("/tmp/overlapping.mp4")
        finally:
            release.set()
        deadline = time.monotonic() + 1
        while pipeline.recording_finalizing and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertFalse(pipeline.recording_finalizing)

    def test_nonblocking_stop_returns_immediately_while_eos_blocks(self):
        pipeline = VideoPipeline()
        recording = mock.Mock()
        release = threading.Event()
        recording.send_event.side_effect = lambda _event: release.wait(5)
        pipeline._recording = True
        pipeline._recording_pipeline = recording
        try:
            started = time.monotonic()
            self.assertFalse(pipeline.stop_recording(wait=False))
            self.assertLess(time.monotonic() - started, 0.1)
            self.assertTrue(pipeline.recording_finalizing)
        finally:
            release.set()
        self.assertTrue(pipeline._recording_finalize_done.wait(1))
        self.assertFalse(pipeline.recording_finalizing)

    def test_shutdown_waits_for_recording_already_finalizing(self):
        pipeline = VideoPipeline()
        recording = mock.Mock()
        release_eos = threading.Event()
        recording.send_event.side_effect = lambda _event: release_eos.wait(5)
        recording.get_bus().timed_pop_filtered.return_value = mock.Mock(
            type=Gst.MessageType.EOS
        )
        pipeline._recording = True
        pipeline._recording_pipeline = recording
        wait_for_finalization = pipeline.wait_for_recording_finalization

        def finish_during_shutdown():
            release_eos.set()
            return wait_for_finalization()

        try:
            pipeline.stop_recording(wait=False)
            self.assertTrue(pipeline.recording_finalizing)
            with mock.patch.object(
                pipeline, "wait_for_recording_finalization",
                side_effect=finish_during_shutdown,
            ):
                pipeline.shutdown_sync()
            self.assertTrue(pipeline._recording_finalize_success)
            recording.set_state.assert_called_once_with(Gst.State.NULL)
        finally:
            release_eos.set()
            pipeline._recording_finalize_done.wait(1)

    def test_runtime_error_blocks_restart_until_cleanup_completes(self):
        pipeline = VideoPipeline()
        recording = mock.Mock()
        cleanup_started = threading.Event()
        release_cleanup = threading.Event()

        def hold_cleanup(_state):
            cleanup_started.set()
            release_cleanup.wait(2)

        recording.set_state.side_effect = hold_cleanup
        pipeline._recording = True
        pipeline._recording_pipeline = recording
        pipeline._recording_bus = mock.Mock()
        pipeline._recording_bus_handler = 1
        pipeline._recording_finalize_success = True
        pipeline._recording_finalize_done.set()
        message = mock.Mock()
        message.parse_error.return_value = (
            SimpleNamespace(message="Microphone disconnected"), "capture error"
        )
        try:
            pipeline._on_recording_error(None, message, recording)
            self.assertTrue(cleanup_started.wait(1))
            self.assertFalse(pipeline.is_recording)
            self.assertTrue(pipeline.recording_finalizing)
            self.assertFalse(pipeline._recording_finalize_success)
            self.assertFalse(pipeline._recording_finalize_done.is_set())
            with self.assertRaisesRegex(RuntimeError, "still finalizing"):
                pipeline.start_recording("/tmp/overlapping.mp4")
        finally:
            release_cleanup.set()
        deadline = time.monotonic() + 1
        while pipeline.recording_finalizing and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertFalse(pipeline.recording_finalizing)
        self.assertTrue(pipeline._recording_finalize_done.is_set())
        self.assertFalse(pipeline.wait_for_recording_finalization(0))

    def test_runtime_audio_error_stops_recording_and_notifies_ui(self):
        import subprocess
        import sys

        required = ("audiotestsrc", "identity", "avenc_aac", "aacparse",
                    "x264enc", "h264parse", "mp4mux")
        missing = [name for name in required if Gst.ElementFactory.find(name) is None]
        if missing:
            self.skipTest(f"GStreamer recording plugins unavailable: {missing}")

        script = """
import tempfile, time
from pathlib import Path
from unittest import mock
from gi.repository import GLib
from nvbroadcast.video.pipeline import VideoPipeline
p = VideoPipeline()
p._width, p._height, p._fps = 64, 48, 15
notify = mock.Mock()
p.set_recording_error_callback(notify)
with tempfile.TemporaryDirectory() as directory, \\
         mock.patch.object(p, '_has_gst_element',
                           side_effect=lambda name: name in {
                               'h264parse', 'x264enc', 'avenc_aac'
                           }), \\
     mock.patch.object(p, '_recording_audio_source',
                       return_value=('audiotestsrc is-live=true ! identity error-after=5', '')):
    p.start_recording(str(Path(directory) / 'failing.mp4'))
    deadline = time.monotonic() + 3
    context = GLib.MainContext.default()
    while p.is_recording and time.monotonic() < deadline:
        if context.pending():
            context.iteration(False)
        time.sleep(0.01)
    assert not p.is_recording
    assert not p.recording_has_audio
    assert 'Failed after iterations' in p.recording_audio_error
    notify.assert_called_once()
"""
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True,
            text=True, timeout=8, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()


class DelayedEffectCallbackTests(unittest.TestCase):
    """A delayed effect result keeps its own frame's timing and generation."""

    def _pipeline(self, callback):
        from nvbroadcast.video.pipeline import EffectFrameSource  # noqa: F401
        pipeline = VideoPipeline()
        pipeline._running = True
        pipeline._vcam_enabled = True
        pipeline._width, pipeline._height = 2, 1
        pipeline._capture_generation = 5
        pipeline._vcam_appsrc = mock.Mock()
        pipeline.set_effect_callback(callback, delayed=True)
        return pipeline

    @staticmethod
    def _sample(pts, marker):
        buffer = Gst.Buffer.new_wrapped(bytes((marker, 0, 0, 255)) * 2)
        buffer.pts = pts
        buffer.duration = 33
        sample = mock.Mock()
        sample.get_buffer.return_value = buffer
        appsink = mock.Mock()
        appsink.emit.return_value = sample
        return appsink

    def test_output_uses_the_source_frame_timing_and_recording_event(self):
        from nvbroadcast.video.pipeline import DelayedEffectOutput
        held = []

        def callback(frame, _w, _h, source):
            held.append((frame, source))
            if len(held) < 2:
                return DelayedEffectOutput(None, None)
            frame, source = held.pop(0)
            return DelayedEffectOutput(frame, source)

        pipeline = self._pipeline(callback)
        pipeline._recording = True
        pipeline._rec_appsrc = mock.Mock()
        pushed, recorded = [], []
        pipeline._vcam_appsrc.emit.side_effect = lambda _s, buf: pushed.append(buf.pts)
        with mock.patch.object(pipeline, "_capture_recording_time",
                               side_effect=lambda sample, *_a: ("event", sample.get_buffer().pts)), \
             mock.patch.object(pipeline, "_push_recording_frame",
                               side_effect=lambda out, dur, capture_time: recorded.append((out[0], capture_time))):
            pipeline._on_effects_sample(self._sample(1000, 1), 5)
            self.assertEqual(pushed, [])  # nothing ready, nothing emitted
            pipeline._on_effects_sample(self._sample(2000, 2), 5)
        self.assertEqual(pushed, [1000])
        self.assertEqual(recorded, [(1, ("event", 1000))])
        self.assertEqual(pipeline._latest_frame[0], 1)

    def test_result_from_a_replaced_generation_is_dropped(self):
        from nvbroadcast.video.pipeline import DelayedEffectOutput, EffectFrameSource
        stale = EffectFrameSource(10, 33, None, 4)
        pipeline = self._pipeline(
            lambda frame, _w, _h, _source: DelayedEffectOutput(frame, stale))
        pipeline._on_effects_sample(self._sample(2000, 2), 5)
        pipeline._vcam_appsrc.emit.assert_not_called()
        self.assertIsNone(pipeline._latest_frame)

    def test_processed_status_survives_the_delayed_frame_wrapper(self):
        from nvbroadcast.video.pipeline import DelayedEffectOutput, EffectFrame

        output = b"\x05" * 8
        pipeline = self._pipeline(
            lambda _frame, _w, _h, source: DelayedEffectOutput(
                EffectFrame(output, True), source))
        pipeline._note_effect_result = mock.Mock()

        pipeline._on_effects_sample(self._sample(2000, 2), 5)

        self.assertEqual(pipeline._latest_frame, output)
        pipeline._note_effect_result.assert_called_once_with(True)


class DelayedEffectCallbackGpuMixedTests(unittest.TestCase):
    def _run(self, result_for):
        from nvbroadcast.video.pipeline import DelayedEffectOutput
        processor = mock.Mock()
        processor.configure.return_value = True
        processor.download_bgra.return_value = mock.Mock(tobytes=lambda: b"\x01" * 32)
        processor.download_yuy2.return_value = mock.Mock(tobytes=lambda: b"\x02" * 16)
        pipeline = GpuPathFailureBridgingTests._make_pipeline(self, processor)
        pipeline._frame_plan = lambda: (False, False, True)  # mixed mode
        pipeline._capture_generation = 3
        pipeline.set_effect_callback(
            lambda frame, _w, _h, source: result_for(DelayedEffectOutput, source),
            delayed=True)
        appsink = GpuPathFailureBridgingTests._make_appsink()
        buf = appsink.emit.return_value.get_buffer.return_value
        buf.pts = 900
        buf.map.return_value = (True, mock.Mock(data=b"\x00" * 12))
        pipeline._on_effects_sample_gpu(appsink, 3)
        return pipeline, processor

    def test_no_ready_frame_emits_nothing_instead_of_the_raw_source(self):
        pipeline, processor = self._run(lambda result, _source: result(None, None))
        pipeline._vcam_appsrc.emit.assert_not_called()
        processor.set_output_bgra.assert_not_called()
        self.assertEqual(pipeline._gpu_path_errors, 0)

    def test_delayed_frame_is_pushed_with_its_own_timestamp(self):
        from dataclasses import replace
        pipeline, processor = self._run(
            lambda result, source: result(b"\x05" * 32, replace(source, pts=400)))
        processor.set_output_bgra.assert_called_once_with(b"\x05" * 32)
        buffer = pipeline._vcam_appsrc.emit.call_args.args[1]
        self.assertEqual(buffer.pts, 400)


class DelayedEffectValidationTests(unittest.TestCase):
    """An invalid delayed result never lends its timestamp to raw pixels."""

    def test_cpu_path_rejects_an_incomplete_delayed_frame(self):
        from dataclasses import replace
        from nvbroadcast.video.pipeline import DelayedEffectOutput
        for bad in (b"\x05" * 3, "not a frame", 42):
            with self.subTest(output=bad):
                pipeline = DelayedEffectCallbackTests._pipeline(
                    self, lambda frame, _w, _h, source, bad=bad:
                        DelayedEffectOutput(bad, replace(source, pts=400)))
                pipeline._on_effects_sample(
                    DelayedEffectCallbackTests._sample(2000, 2), 5)
                pipeline._vcam_appsrc.emit.assert_not_called()
                self.assertIsNone(pipeline._latest_frame)

    def test_gpu_mixed_path_rejects_an_incomplete_delayed_frame(self):
        from dataclasses import replace
        pipeline, processor = DelayedEffectCallbackGpuMixedTests._run(
            self, lambda result, source: result(b"\x05" * 7, replace(source, pts=400)))
        pipeline._vcam_appsrc.emit.assert_not_called()
        processor.set_output_bgra.assert_not_called()
        processor.download_yuy2.assert_not_called()


class DirectGpuInferenceGateTests(unittest.TestCase):
    def test_switch_from_mixed_to_direct_retires_queued_frames(self):
        from nvbroadcast import app as app_module
        from nvbroadcast.core.config import AppConfig
        from nvbroadcast.video.inference_stage import PipelinedInferenceStage

        processor = mock.Mock()
        processor.configure.return_value = True
        processor.download_bgra.return_value = mock.Mock(tobytes=lambda: b"\x01" * 32)
        processor.download_yuy2.return_value = mock.Mock(tobytes=lambda: b"\x02" * 16)
        pipeline = GpuPathFailureBridgingTests._make_pipeline(self, processor)
        pipeline._capture_generation = 3

        app = app_module.NVBroadcastApp.__new__(app_module.NVBroadcastApp)
        app.config = AppConfig(performance_profile="max_quality")
        app._video_pipeline = None
        app._pipeline_teardown = None
        app._inference_stage_owner = None
        app._inference_stage = PipelinedInferenceStage(lambda frame, _w, _h: frame)
        self.addCleanup(app._inference_stage.shutdown)
        app._inline_inference = True
        app._video_effects = SimpleNamespace(enabled=True, can_route_gpu_output=lambda: True)
        app._eye_contact = SimpleNamespace(enabled=True, reset_status=mock.Mock())
        app._beautifier = SimpleNamespace(enabled=False)
        app._relighter = SimpleNamespace(enabled=False)
        app._autoframe = SimpleNamespace(enabled=False)
        app._mirror = False
        app._sync_gpu_frame_path = mock.Mock(side_effect=lambda *_: setattr(
            pipeline, "_frame_plan", app._gpu_frame_plan))
        app._use_nvdec = False
        app._vcam_available = False
        app._active_vcam_device = mock.Mock(return_value="/dev/test-output")
        app._get_valid_fps = mock.Mock(return_value=app.config.video.fps)
        app._reset_frame_state = mock.Mock()
        app._perf_monitor = mock.Mock()
        app._sync_tray_status = mock.Mock()
        app._window = mock.Mock()
        app._window.get_visible.return_value = False

        app_sink = GpuPathFailureBridgingTests._make_appsink()
        buffer = app_sink.emit.return_value.get_buffer.return_value
        buffer.map.return_value = (True, mock.Mock(data=b"\x00" * 12))
        with (
            mock.patch.object(app_module, "VideoPipeline", return_value=pipeline),
            mock.patch.object(app_module, "save_config"),
            mock.patch("nvbroadcast.video.virtual_camera.resolve_camera_device", return_value="/dev/test"),
            mock.patch("nvbroadcast.video.virtual_camera.select_camera_mode", return_value={
                "width": app.config.video.width, "height": app.config.video.height,
                "fps": app.config.video.fps,
            }),
            mock.patch.multiple(pipeline, configure=mock.DEFAULT, build=mock.DEFAULT,
                                start=mock.DEFAULT, prepare_recording_codecs=mock.DEFAULT),
        ):
            self.assertTrue(app._do_start_pipeline("/dev/test"))
            pipeline._on_effects_sample_gpu(app_sink, 3)
            app._inference_stage._pending[0].future.result(timeout=2)
            processor.composite.assert_not_called()

            app.set_eye_contact(False)
            self.assertFalse(pipeline._rebuild_pending)
            pipeline._on_effects_sample_gpu(app_sink, 3)

        processor.composite.assert_called_once_with(mirror=False, inline_inference=True)
        pipeline._vcam_appsrc.emit.assert_called_once()
        self.assertTrue(app._inference_stage.idle)

    def _run(self, gate_open):
        processor = mock.Mock()
        processor.configure.return_value = True
        processor.download_bgra.return_value = mock.Mock(tobytes=lambda: b"\x01" * 32)
        processor.download_yuy2.return_value = mock.Mock(tobytes=lambda: b"\x02" * 16)
        pipeline = GpuPathFailureBridgingTests._make_pipeline(self, processor)
        pipeline._frame_plan = lambda: (True, False, True)  # direct GPU path
        gate = mock.Mock(return_value=gate_open)
        pipeline.set_inference_gate(gate)
        appsink = GpuPathFailureBridgingTests._make_appsink()
        buf = appsink.emit.return_value.get_buffer.return_value
        buf.map.return_value = (True, mock.Mock(data=b"\x00" * 12))
        pipeline._on_effects_sample_gpu(appsink, pipeline._capture_generation)
        return pipeline, processor, gate

    def test_closed_gate_skips_inference_without_blocking(self):
        pipeline, processor, gate = self._run(False)
        gate.assert_called_once_with()
        processor.composite.assert_not_called()
        pipeline._vcam_appsrc.emit.assert_not_called()
        self.assertEqual(pipeline._gpu_path_errors, 0)

    def test_open_gate_composites(self):
        pipeline, processor, _gate = self._run(True)
        processor.composite.assert_called_once()
        pipeline._vcam_appsrc.emit.assert_called_once()
