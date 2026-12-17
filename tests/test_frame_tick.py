"""The FPS reading counts frames on the CPU and the GPU frame path."""

import unittest
from types import SimpleNamespace
from unittest import mock

import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst

from nvbroadcast.video.pipeline import VideoPipeline


def _raw_appsink(fmt="I420", width=4, height=2):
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


class FrameTickTests(unittest.TestCase):
    """The FPS reading must count frames on the CPU and the GPU path."""

    def test_gpu_path_ticks_once_per_finished_frame(self):
        processor = mock.Mock()
        processor.configure.return_value = True
        processor.download_yuy2.return_value = memoryview(b"\x80" * 16)
        pipeline = VideoPipeline()
        pipeline._running = True
        pipeline._vcam_enabled = True
        pipeline._vcam_appsrc = mock.Mock()
        pipeline._frame_processor = processor
        pipeline._frame_plan = None
        tick = mock.Mock()
        pipeline.set_frame_tick_callback(tick)

        appsink = _raw_appsink()
        buf = appsink.emit.return_value.get_buffer.return_value
        buf.map.return_value = (True, SimpleNamespace(data=b"\x00" * 12))

        for _ in range(3):
            pipeline._on_effects_sample_gpu(appsink)
        self.assertEqual(tick.call_count, 3)

    def test_gpu_path_error_does_not_tick(self):
        processor = mock.Mock()
        processor.configure.return_value = True
        processor.ingest.side_effect = RuntimeError("transient")
        pipeline = VideoPipeline()
        pipeline._running = True
        pipeline._frame_processor = processor
        pipeline._frame_plan = None
        tick = mock.Mock()
        pipeline.set_frame_tick_callback(tick)
        appsink = _raw_appsink()
        buf = appsink.emit.return_value.get_buffer.return_value
        buf.map.return_value = (True, SimpleNamespace(data=b"\x00" * 12))
        pipeline._on_effects_sample_gpu(appsink)
        tick.assert_not_called()

    def test_cpu_path_ticks_once_per_frame(self):
        pipeline = VideoPipeline()
        pipeline._width, pipeline._height = 2, 1
        pipeline._running = True
        pipeline._vcam_enabled = False
        pipeline._effect_callback = lambda frame, w, h: frame
        tick = mock.Mock()
        pipeline.set_frame_tick_callback(tick)
        sample = mock.Mock()
        sample.get_buffer.return_value = Gst.Buffer.new_wrapped(b"\x01" * 8)
        appsink = mock.Mock()
        appsink.emit.return_value = sample
        for _ in range(2):
            pipeline._on_effects_sample(appsink)
        self.assertEqual(tick.call_count, 2)


if __name__ == "__main__":
    unittest.main()
