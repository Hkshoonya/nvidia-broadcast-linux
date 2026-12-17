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
    import os, sys
    from gi.repository import Gio, GLib
    from nvbroadcast.app import NVBroadcastApp

    first_signal, second_signal = map(int, sys.argv[1:])

    class App(Gio.Application):
        _install_shutdown_signal_handlers = NVBroadcastApp._install_shutdown_signal_handlers
        _quit_from_signal = NVBroadcastApp._quit_from_signal
        _remove_shutdown_signal_handlers = NVBroadcastApp._remove_shutdown_signal_handlers

        def do_startup(self):
            Gio.Application.do_startup(self)
            self._shutdown_signal_sources = {}
            self._install_shutdown_signal_handlers()

        def do_activate(self):
            self.hold()
            GLib.timeout_add(
                50, lambda: os.kill(os.getpid(), first_signal) or False)

        def do_shutdown(self):
            self._remove_shutdown_signal_handlers()
            print("shutdown-ran", flush=True)
            if second_signal:
                os.kill(os.getpid(), second_signal)
                print("survived-second", flush=True)
            Gio.Application.do_shutdown(self)

    app = App(application_id="com.example.NVBroadcastSignalTest",
              flags=Gio.ApplicationFlags.NON_UNIQUE)
    sys.exit(app.run([]))
    """
)


def _run_child(first_signal: int, second_signal: int = 0) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT / "src"), *filter(None, [env.get("PYTHONPATH")])]
    )
    return subprocess.run(
        [sys.executable, "-c", _CHILD, str(first_signal), str(second_signal)],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
        cwd=REPO_ROOT,
    )


class ShutdownSignalTests(unittest.TestCase):
    def test_startup_handlers_cover_sigterm_and_sigint(self):
        app = SimpleNamespace(_quit_from_signal=mock.Mock(), _shutdown_signal_sources={})
        with mock.patch(
            "nvbroadcast.app._add_unix_signal_handler", side_effect=[11, 12]
        ) as add:
            NVBroadcastApp._install_shutdown_signal_handlers(app)
        self.assertEqual(
            [call.args[0] for call in add.call_args_list],
            [signal.SIGTERM, signal.SIGINT],
        )
        for call in add.call_args_list:
            self.assertIs(call.args[1], app._quit_from_signal)
        self.assertEqual(app._shutdown_signal_sources, {signal.SIGTERM: 11, signal.SIGINT: 12})

    def test_handler_failure_does_not_stop_startup(self):
        app = SimpleNamespace(_quit_from_signal=mock.Mock(), _shutdown_signal_sources={})
        with mock.patch(
            "nvbroadcast.app._add_unix_signal_handler",
            side_effect=RuntimeError("no signal support"),
        ):
            NVBroadcastApp._install_shutdown_signal_handlers(app)

    def test_signal_quits_through_the_application_once(self):
        app = SimpleNamespace(
            quit=mock.Mock(), _shutdown_signal_sources={signal.SIGTERM: 11, signal.SIGINT: 12}
        )
        result = NVBroadcastApp._quit_from_signal(app, signal.SIGTERM)
        app.quit.assert_called_once_with()
        self.assertEqual(result, GLib.SOURCE_REMOVE)
        self.assertEqual(app._shutdown_signal_sources, {signal.SIGINT: 12})

    def test_real_sigterm_and_sigint_run_application_shutdown(self):
        for signum in (signal.SIGTERM, signal.SIGINT):
            with self.subTest(signum=signum):
                result = _run_child(signum)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"{signum.name} received", result.stdout)
                self.assertIn("shutdown-ran", result.stdout)

    def test_second_signal_uses_the_default_action_during_shutdown(self):
        for first in (signal.SIGTERM, signal.SIGINT):
            for second in (signal.SIGTERM, signal.SIGINT):
                with self.subTest(first=first, second=second):
                    result = _run_child(first, second)
                    self.assertIn("shutdown-ran", result.stdout)
                    self.assertNotIn("survived-second", result.stdout)
                    self.assertEqual(result.returncode, -second, result.stderr)


if __name__ == "__main__":
    unittest.main()
