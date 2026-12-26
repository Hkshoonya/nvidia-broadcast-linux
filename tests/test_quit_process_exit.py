"""main() must not let a stalled inference job keep the process alive."""

import os
import subprocess
import sys
import textwrap
import time
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"

_SCRIPT = textwrap.dedent("""
    import atexit
    import sys
    import threading
    import types

    import nvbroadcast.__main__ as entry
    from nvbroadcast.video.inference_stage import PipelinedInferenceStage

    atexit.register(print, "regular interpreter exit")

    class FakeApp:
        def run(self, argv):
            entered = threading.Event()
            release = threading.Event()

            def infer(frame, width, height):
                entered.set()
                release.wait(20)

            stage = PipelinedInferenceStage(infer)
            stage.DRAIN_TIMEOUT_S = 0.1
            stage.advance("held", 4, 2)
            assert entered.wait(5)
            if not {held}:
                release.set()
            self._inference_job_running_at_quit = not stage.shutdown(
                then=lambda: print("effects cleaned"))
            print("gtk returned", flush=False)
            return {status}

    sys.modules["nvbroadcast.app"] = types.SimpleNamespace(NVBroadcastApp=FakeApp)
    entry._redirect_output_to_log = lambda: None
    sys.exit(entry.main())
""")


class QuitProcessExitTests(unittest.TestCase):
    def _run(self, held, status):
        started = time.monotonic()
        result = subprocess.run(
            [sys.executable, "-c", _SCRIPT.format(held=held, status=status)],
            check=False, capture_output=True, text=True, timeout=15,
            env={**os.environ, "PYTHONPATH": str(SRC)})
        return result, time.monotonic() - started

    def test_running_job_at_quit_exits_at_once_and_flushes_output(self):
        result, elapsed = self._run(held=True, status=7)
        self.assertEqual(result.returncode, 7, result.stderr)
        self.assertIn("gtk returned", result.stdout)
        self.assertNotIn("effects cleaned", result.stdout)
        self.assertNotIn("regular interpreter exit", result.stdout)
        self.assertLess(elapsed, 5.0)

    def test_normal_quit_keeps_the_regular_interpreter_exit(self):
        result, _ = self._run(held=False, status=0)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("gtk returned", result.stdout)
        self.assertIn("effects cleaned", result.stdout)
        self.assertIn("regular interpreter exit", result.stdout)


if __name__ == "__main__":
    unittest.main()
