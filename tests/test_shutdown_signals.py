import os
import signal
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from gi.repository import GLib

from nvbroadcast.app import NVBroadcastApp


REPO_ROOT = Path(__file__).resolve().parents[1]

_CHILD = textwrap.dedent(
    """
    import os, signal, sys
    from gi.repository import Gio, GLib
    from nvbroadcast.app import _add_unix_signal_handler

    send_second = sys.argv[1] == "second"

    class App(Gio.Application):
        def do_startup(self):
            Gio.Application.do_startup(self)
            _add_unix_signal_handler(signal.SIGTERM, self.on_signal)

        def on_signal(self, signum):
            print("handled", signum, flush=True)
            self.quit()
            return GLib.SOURCE_REMOVE

        def do_activate(self):
            self.hold()
            GLib.timeout_add(
                50, lambda: os.kill(os.getpid(), signal.SIGTERM) or False)

        def do_shutdown(self):
            print("shutdown-ran", flush=True)
            if send_second:
                os.kill(os.getpid(), signal.SIGTERM)
                print("survived-second", flush=True)
            Gio.Application.do_shutdown(self)

    app = App(application_id="com.example.NVBroadcastSignalTest",
              flags=Gio.ApplicationFlags.NON_UNIQUE)
    sys.exit(app.run([]))
    """
)


def _run_child(mode: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT / "src"), *filter(None, [env.get("PYTHONPATH")])]
    )
    return subprocess.run(
        [sys.executable, "-c", _CHILD, mode],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
        cwd=REPO_ROOT,
    )


class ShutdownSignalTests(unittest.TestCase):
    def test_startup_handlers_cover_sigterm_and_sigint(self):
        app = SimpleNamespace(_quit_from_signal=mock.Mock())
        with mock.patch("nvbroadcast.app._add_unix_signal_handler") as add:
            NVBroadcastApp._install_shutdown_signal_handlers(app)
        self.assertEqual(
            [call.args[0] for call in add.call_args_list],
            [signal.SIGTERM, signal.SIGINT],
        )
        for call in add.call_args_list:
            self.assertIs(call.args[1], app._quit_from_signal)

    def test_handler_failure_does_not_stop_startup(self):
        app = SimpleNamespace(_quit_from_signal=mock.Mock())
        with mock.patch(
            "nvbroadcast.app._add_unix_signal_handler",
            side_effect=RuntimeError("no signal support"),
        ):
            NVBroadcastApp._install_shutdown_signal_handlers(app)

    def test_signal_quits_through_the_application_once(self):
        app = SimpleNamespace(quit=mock.Mock())
        result = NVBroadcastApp._quit_from_signal(app, signal.SIGTERM)
        app.quit.assert_called_once_with()
        self.assertEqual(result, GLib.SOURCE_REMOVE)

    def test_real_sigterm_runs_application_shutdown(self):
        result = _run_child("first")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"handled {int(signal.SIGTERM)}", result.stdout)
        self.assertIn("shutdown-ran", result.stdout)

    def test_second_sigterm_uses_the_default_action(self):
        result = _run_child("second")
        self.assertIn("shutdown-ran", result.stdout)
        self.assertNotIn("survived-second", result.stdout)
        self.assertEqual(result.returncode, -signal.SIGTERM, result.stderr)


if __name__ == "__main__":
    unittest.main()
