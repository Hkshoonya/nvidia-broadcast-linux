"""Ordering, identity and freshness contract of the pipelined inference stage."""

import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from nvbroadcast.video import inference_stage
from nvbroadcast.video.inference_stage import PipelinedInferenceStage


def _src(index, generation=1):
    return SimpleNamespace(pts=index, capture_generation=generation)


class PipelinedInferenceStageTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.lock = threading.Lock()

        def prepare(frame, width, height):
            with self.lock:
                self.calls.append(frame)
            return ("alpha", frame, width, height)

        self.stage = PipelinedInferenceStage(prepare)
        self.addCleanup(self.stage.shutdown)

    def test_each_frame_returns_with_its_own_result_and_source(self):
        self.assertIsNone(self.stage.advance("f0", 4, 2, _src(0)))
        for index in range(1, 6):
            staged = self.stage.advance(f"f{index}", 4, 2, _src(index))
            self.assertEqual(staged.frame, f"f{index - 1}")
            self.assertEqual(staged.prepared, ("alpha", f"f{index - 1}", 4, 2))
            # The older frame keeps its own capture identity, not the newer one.
            self.assertEqual(staged.source.pts, index - 1)
        self.stage.drain()
        self.assertEqual(self.calls, [f"f{index}" for index in range(6)])

    def test_size_change_never_returns_the_other_size(self):
        self.stage.advance("small", 4, 2, _src(0))
        self.assertIsNone(self.stage.advance("large", 8, 4, _src(1)))
        self.assertEqual(self.stage.advance("next", 8, 4, _src(2)).frame, "large")
        # The discarded job still ran before the next one started.
        self.assertEqual(self.calls, ["small", "large", "next"])

    def test_capture_generation_change_never_returns_the_previous_capture(self):
        self.stage.advance("old", 4, 2, _src(0, generation=1))
        self.assertIsNone(self.stage.advance("new0", 4, 2, _src(1, generation=2)))
        staged = self.stage.advance("new1", 4, 2, _src(2, generation=2))
        self.assertEqual((staged.frame, staged.source.capture_generation), ("new0", 2))

    def test_stale_pending_frame_is_dropped(self):
        clock = [100.0]
        with mock.patch.object(inference_stage.time, "monotonic",
                               side_effect=lambda: clock[0]):
            self.stage.advance("old", 4, 2)
            clock[0] += PipelinedInferenceStage.MAX_PENDING_AGE_S + 0.1
            self.assertIsNone(self.stage.advance("new", 4, 2))
            clock[0] += 0.01
            self.assertEqual(self.stage.advance("after", 4, 2).frame, "new")

    def test_drain_discards_in_flight_frame(self):
        self.stage.advance("f0", 4, 2)
        self.assertTrue(self.stage.drain())
        self.assertFalse(self.stage.active)
        self.assertIsNone(self.stage.advance("f1", 4, 2))

    def test_inference_errors_reach_the_caller_for_that_frame(self):
        def failing(frame, *_args):
            raise RuntimeError(f"failed {frame}")

        stage = PipelinedInferenceStage(failing, lambda value: value)
        self.addCleanup(stage.shutdown)
        stage.advance("f0", 4, 2)
        stage.advance("f1", 4, 2)
        with self.assertRaisesRegex(RuntimeError, "failed f0"):
            stage.advance("f2", 4, 2)


class StalledWorkerTests(unittest.TestCase):
    def setUp(self):
        self.release = threading.Event()
        self.addCleanup(self.release.set)

        def prepare(frame, *_args):
            if frame == "stall":
                self.release.wait(5)
            return frame

        self.stage = PipelinedInferenceStage(prepare)
        self.stage.MAX_PENDING_AGE_S = 0.2
        self.addCleanup(self.stage.shutdown)

    def test_wait_never_exceeds_the_frame_age_limit(self):
        self.stage.advance("stall", 4, 2)
        started = time.monotonic()
        self.assertIsNone(self.stage.advance("f1", 4, 2))
        waited = time.monotonic() - started
        self.assertLess(waited, self.stage.MAX_PENDING_AGE_S + 0.05)
        # While the stalled job runs, frames are skipped without blocking or
        # queueing behind it.
        started = time.monotonic()
        self.assertIsNone(self.stage.advance("f2", 4, 2))
        self.assertLess(time.monotonic() - started, 0.05)
        self.release.set()
        self.assertTrue(self.stage.drain(timeout=2))
        # Afterwards the stage refills with fresh frames only.
        self.assertIsNone(self.stage.advance("g0", 4, 2))
        self.assertEqual(self.stage.advance("g1", 4, 2).frame, "g0")

    def test_drain_is_bounded(self):
        self.stage.advance("stall", 4, 2)
        started = time.monotonic()
        self.assertFalse(self.stage.drain(timeout=0.1))
        self.assertLess(time.monotonic() - started, 0.3)
        self.assertTrue(self.stage.active)


class ChainedStageTests(unittest.TestCase):
    def test_chained_stages_keep_per_stage_order_and_pairing(self):
        seen = {"infer": [], "refine": [], "matte": []}
        lock = threading.Lock()

        def record(name, value):
            with lock:
                seen[name].append(value)

        def infer(frame, width, height):
            record("infer", frame)
            return [frame]

        def refine(value):
            record("refine", value[0])
            return value + ["refined"]

        def matte(value):
            record("matte", value[0])
            return value + ["matte"]

        stage = PipelinedInferenceStage(infer, refine, matte)
        self.addCleanup(stage.shutdown)
        self.assertEqual(stage.depth, 3)
        outputs = []
        for index in range(8):
            staged = stage.advance(f"f{index}", 4, 2, _src(index))
            if staged is not None:
                outputs.append((staged.frame, staged.prepared, staged.source.pts))
        self.assertEqual([frame for frame, _, _ in outputs],
                         [f"f{index}" for index in range(5)])
        for frame, prepared, pts in outputs:
            self.assertEqual(prepared, [frame, "refined", "matte"])
            self.assertEqual(f"f{pts}", frame)
        stage.drain()
        for name in seen:
            self.assertEqual(seen[name], [f"f{index}" for index in range(8)])

    def test_refill_returns_none_until_full(self):
        stage = PipelinedInferenceStage(
            lambda frame, *_: frame, lambda value: value)
        self.addCleanup(stage.shutdown)
        self.assertIsNone(stage.advance("f0", 4, 2))
        self.assertIsNone(stage.advance("f1", 4, 2))
        self.assertEqual(stage.advance("f2", 4, 2).frame, "f0")


if __name__ == "__main__":
    unittest.main()
