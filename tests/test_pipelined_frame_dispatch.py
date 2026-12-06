"""App-level dispatch of pipelined inline inference without devices or models."""

from types import SimpleNamespace
import unittest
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
        app._video_effects = SimpleNamespace(enabled=enabled)
        app._video_pipeline = object()
        app._inference_stage_owner = None
        self.inferred = []

        def infer(frame, width, height):
            self.inferred.append(frame)
            return f"alpha({frame.decode()})"

        app._inference_stage = PipelinedInferenceStage(
            infer, lambda value: value + "+refined")
        self.addCleanup(app._inference_stage.shutdown)
        self.rendered = []

        def process(frame, width, height, staged=None):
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

    def test_serial_policy_drains_and_renders_inline(self):
        app = self._app()
        app._process_effect_frame(b"f0", 4, 2, _src(0))
        app._process_effect_frame(b"f1", 4, 2, _src(1))
        app._inline_inference = False
        result = app._process_effect_frame(b"f2", 4, 2, _src(2))
        self.assertEqual((result.output, result.source.pts), (b"out:f2", 2))
        self.assertEqual(self.rendered[-1], (b"f2", None))
        self.assertFalse(app._inference_stage.active)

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

    def test_new_capture_pipeline_never_shows_previous_capture_frames(self):
        app = self._app()
        for index in range(4):
            app._process_effect_frame(f"old{index}".encode(), 4, 2, _src(index))
        app._video_pipeline = object()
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


if __name__ == "__main__":
    unittest.main()
