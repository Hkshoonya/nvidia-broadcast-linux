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
    import sys, threading, time, types
    import nvbroadcast.__main__ as entry

    class FakeApp:
        def run(self, argv):
            # Stands in for a stage worker still inside a held job; a
            # non-daemon thread would block a normal interpreter exit.
            threading.Thread(target=time.sleep, args=({hold},)).start()
            self._inference_job_running_at_quit = {flag}
            print("gtk returned", flush=False)
            return 0

    sys.modules["nvbroadcast.app"] = types.SimpleNamespace(NVBroadcastApp=FakeApp)
    entry._redirect_output_to_log = lambda: None
    sys.exit(entry.main())
""")


class QuitProcessExitTests(unittest.TestCase):
    def _run(self, flag, hold):
        started = time.monotonic()
        result = subprocess.run(
            [sys.executable, "-c", _SCRIPT.format(flag=flag, hold=hold)],
            capture_output=True, text=True, timeout=30,
            env={**os.environ, "PYTHONPATH": str(SRC)})
        return result, time.monotonic() - started

    def test_running_job_at_quit_exits_at_once_and_flushes_output(self):
        result, elapsed = self._run(True, 20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("gtk returned", result.stdout)
        self.assertLess(elapsed, 5.0)

    def test_normal_quit_keeps_the_regular_interpreter_exit(self):
        result, elapsed = self._run(False, 1.5)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("gtk returned", result.stdout)
        self.assertGreaterEqual(elapsed, 1.5)


if __name__ == "__main__":
    unittest.main()
