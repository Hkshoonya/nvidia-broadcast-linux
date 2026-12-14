"""Ordering, identity and freshness contract of the pipelined inference stage."""

import os
import subprocess
import sys
import textwrap
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from nvbroadcast.video import inference_stage
from nvbroadcast.video.inference_stage import PipelinedInferenceStage

SRC = Path(__file__).resolve().parents[1] / "src"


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


class OldestFrameAgeTests(unittest.TestCase):
    """The age budget applies to the frame being returned, not the newest."""

    def setUp(self):
        self.clock = [100.0]
        patcher = mock.patch.object(inference_stage.time, "monotonic",
                                    side_effect=lambda: self.clock[0])
        patcher.start()
        self.addCleanup(patcher.stop)

    def _advance(self, stage, frame, at):
        self.clock[0] = 100.0 + at
        staged = stage.advance(frame, 4, 2, _src(frame))
        if stage._pending:
            stage._pending[-1].future.result(timeout=2)  # job finished
        return staged

    def test_finished_oldest_frame_past_its_budget_is_not_returned(self):
        stage = PipelinedInferenceStage(
            lambda frame, *_: frame, lambda value: value, lambda value: value)
        self.addCleanup(stage.shutdown)
        self.assertEqual(stage.depth, 3)
        self.assertIsNone(self._advance(stage, "f0", 0.00))
        self.assertIsNone(self._advance(stage, "f1", 0.30))
        self.assertIsNone(self._advance(stage, "f2", 0.45))
        # f0 is finished but 0.55 s old while the newest (f2) is 0.10 s old.
        self.assertIsNone(self._advance(stage, "f3", 0.55))
        # The newer frames were kept and are still within their budget.
        staged = self._advance(stage, "f4", 0.60)
        self.assertEqual((staged.frame, staged.source.pts), ("f1", "f1"))
        self.assertEqual(self._advance(stage, "f5", 0.61).frame, "f2")

    def test_frame_finishing_after_its_budget_is_not_returned(self):
        release = threading.Event()

        def prepare(frame, *_args):
            if frame == "slow":
                release.wait(5)
                self.clock[0] = 100.6  # finishes past the 0.5 s budget
            return frame

        stage = PipelinedInferenceStage(prepare)
        self.addCleanup(stage.shutdown)
        self.addCleanup(release.set)
        self.clock[0] = 100.0
        stage.advance("slow", 4, 2)
        self.clock[0] = 100.2
        threading.Timer(0.02, release.set).start()
        self.assertIsNone(stage.advance("next", 4, 2))


class DeferredResetTests(unittest.TestCase):
    """A reset that outlives a bounded drain must wait for the stalled job."""

    def setUp(self):
        self.release = threading.Event()
        self.addCleanup(self.release.set)
        self.order = []

        def prepare(frame, *_args):
            if frame == "stall":
                self.release.wait(5)
            self.order.append(frame)
            return frame

        self.stage = PipelinedInferenceStage(prepare, lambda value: value)
        self.addCleanup(self.stage.shutdown)
        self.stage.advance("stall", 4, 2)

    def test_callback_waits_for_the_stalled_job(self):
        self.assertFalse(self.stage.drain(timeout=0.05))
        ran = threading.Event()
        self.assertFalse(self.stage.run_when_idle(
            lambda: (self.order.append("reset"), ran.set())))
        self.assertFalse(ran.is_set())
        self.assertFalse(self.stage.idle)
        # Nothing new is queued meanwhile, so nothing races the reset.
        self.assertIsNone(self.stage.advance("f1", 4, 2))
        self.release.set()
        self.assertTrue(ran.wait(2))
        self.assertEqual(self.order, ["stall", "reset"])
        self.assertTrue(self.stage.idle)
        self.assertIsNone(self.stage.advance("g0", 4, 2))
        self.assertIsNone(self.stage.advance("g1", 4, 2))
        self.assertEqual(self.stage.advance("g2", 4, 2).frame, "g0")

    def test_frames_wait_while_the_deferred_callback_runs(self):
        self.stage.drain(timeout=0.05)
        inside, finish = threading.Event(), threading.Event()
        self.stage.run_when_idle(lambda: (inside.set(), finish.wait(5)))
        self.release.set()
        self.assertTrue(inside.wait(2))
        self.assertFalse(self.stage.idle)
        self.assertIsNone(self.stage.advance("f1", 4, 2))
        self.assertNotIn("f1", self.order)
        finish.set()
        deadline = time.monotonic() + 2
        while not self.stage.idle and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(self.stage.idle)

    def test_immediate_callback_keeps_admission_closed(self):
        self.release.set()
        self.assertTrue(self.stage.drain(timeout=2))
        inside, finish = threading.Event(), threading.Event()
        results = []

        def reset():
            inside.set()
            finish.wait(5)
            self.order.append("reset")

        runner = threading.Thread(target=lambda: results.append(
            self.stage.run_when_idle(reset)))
        runner.start()
        self.assertTrue(inside.wait(2))
        # The reset runs on another thread right now; nothing may start.
        self.assertFalse(self.stage.idle)
        self.assertIsNone(self.stage.advance("f1", 4, 2))
        self.assertIsNone(self.stage.advance("f2", 4, 2))
        self.assertNotIn("f1", self.order)
        finish.set()
        runner.join(2)
        self.assertEqual(results, [True])
        self.assertEqual(self.order, ["stall", "reset"])
        self.assertTrue(self.stage.idle)

    def test_retire_never_blocks_on_a_stalled_job(self):
        started = time.monotonic()
        self.assertFalse(self.stage.retire())
        self.assertLess(time.monotonic() - started, 0.05)
        self.release.set()
        deadline = time.monotonic() + 2
        while not self.stage.retire() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(self.stage.idle)

    def test_idle_stage_runs_the_callback_immediately(self):
        self.release.set()
        self.assertTrue(self.stage.drain(timeout=2))
        calls = []
        self.assertTrue(self.stage.run_when_idle(lambda: calls.append(1)))
        self.assertEqual(calls, [1])


class ShutdownTests(unittest.TestCase):
    """Quit must not wait for a stalled job; the job keeps its resources."""

    def setUp(self):
        self.release = threading.Event()
        self.addCleanup(self.release.set)
        self.order = []

        def infer(frame, *_args):
            if frame == "stall":
                self.release.wait(5)
            self.order.append(("infer", frame))
            return frame

        def refine(value):
            self.order.append(("refine", value))
            return value

        self.stage = PipelinedInferenceStage(infer, refine)
        self.stage.DRAIN_TIMEOUT_S = 0.1

    def test_shutdown_returns_within_the_drain_budget(self):
        self.stage.advance("stall", 4, 2)
        cleaned = threading.Event()
        started = time.monotonic()
        self.assertFalse(self.stage.shutdown(
            then=lambda: (self.order.append(("cleanup", None)), cleaned.set())))
        self.assertLess(time.monotonic() - started, 0.4)
        self.assertFalse(cleaned.is_set())
        # Closed for good: nothing new is queued.
        self.assertIsNone(self.stage.advance("late", 4, 2))
        threads = [t for t in threading.enumerate() if t.name.startswith("nvb-infer-stage")]
        self.release.set()
        self.assertTrue(cleaned.wait(2))
        # The stalled job and its later stage finished before the cleanup ran.
        self.assertEqual(self.order, [("infer", "stall"), ("refine", "stall"),
                                      ("cleanup", None)])
        for thread in threads:
            thread.join(2)
            self.assertFalse(thread.is_alive())

    def test_idle_shutdown_cleans_up_immediately(self):
        self.assertIsNone(self.stage.advance("f0", 4, 2))
        calls = []
        self.assertTrue(self.stage.shutdown(then=lambda: calls.append(1)))
        self.assertEqual(calls, [1])
        self.assertIsNone(self.stage.advance("late", 4, 2))
        self.assertNotIn(("infer", "late"), self.order)


class ProcessExitTests(unittest.TestCase):
    """A stalled job must not keep the Python process alive after Quit."""

    def test_process_exits_while_a_stage_job_is_held(self):
        script = textwrap.dedent("""
            import threading, time
            from nvbroadcast.video.inference_stage import PipelinedInferenceStage
            hold = threading.Event()
            stage = PipelinedInferenceStage(lambda frame, *_: hold.wait(20))
            stage.DRAIN_TIMEOUT_S = 0.1
            stage.advance("held", 4, 2)
            time.sleep(0.05)
            print("shutdown", stage.shutdown(then=lambda: print("cleanup")), flush=True)
        """)
        started = time.monotonic()
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True,
            timeout=15, env={**os.environ, "PYTHONPATH": str(SRC)})
        elapsed = time.monotonic() - started
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("shutdown False", result.stdout)
        # The held job never finished, so the cleanup never ran under it.
        self.assertNotIn("cleanup", result.stdout)
        self.assertLess(elapsed, 5.0)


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
