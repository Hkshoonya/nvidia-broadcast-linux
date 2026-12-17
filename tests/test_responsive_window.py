"""Real GTK allocation checks; run with NVBROADCAST_TEST_LAYOUT=1 under Xvfb.

Opt-in keeps the ordinary unit suite from opening windows on a user's desktop.
Device discovery, backend probes, saved profiles, and periodic work are mocked.
"""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import threading
from types import MethodType, SimpleNamespace
import unittest
from unittest import mock

from nvbroadcast.core.config import AppConfig
from nvbroadcast.ui.window import Adw, Gdk, Gio, GLib, Gtk, NVBroadcastWindow
from nvbroadcast.video.eye_contact import EyeContactStatus
from nvbroadcast.app import NVBroadcastApp
from nvbroadcast.runtime.process_scope import ProviderProbeScope, run_probe_process


@unittest.skipUnless(
    os.environ.get("NVBROADCAST_TEST_LAYOUT") == "1",
    "requires an explicitly enabled isolated GTK display",
)
class ResponsiveWindowTests(unittest.TestCase):
    @staticmethod
    def _owned_process_alive(pid):
        try:
            os.kill(pid, 0)
            stat = Path(f"/proc/{pid}/stat")
            return not (stat.exists() and stat.read_text().rsplit(") ", 1)[1].split()[0] == "Z")
        except ProcessLookupError:
            return False

    @classmethod
    def setUpClass(cls):
        cls.app = Adw.Application(
            application_id="com.doczeus.NVBroadcast.LayoutTest",
            flags=Gio.ApplicationFlags.NON_UNIQUE,
        )
        cls.app.register(None)
        # DejaVu Sans is the runner's fallback and has wider glyphs than the
        # desktop's Noto Sans. Keep allocation checks on the stricter font.
        cls.settings = Gtk.Settings.get_default()
        cls.previous_font = cls.settings.get_property("gtk-font-name")
        cls.settings.set_property("gtk-font-name", "DejaVu Sans 10")
        cls.css = Gtk.CssProvider()
        cls.css.load_from_path(str(
            Path(__file__).parents[1] / "src/nvbroadcast/ui/style.css"
        ))
        Gtk.StyleContext.add_provider_for_display(
            Gdk.Display.get_default(), cls.css,
            Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION,
        )

    @classmethod
    def tearDownClass(cls):
        cls.settings.set_property("gtk-font-name", cls.previous_font)
        Gtk.StyleContext.remove_provider_for_display(
            Gdk.Display.get_default(), cls.css,
        )

    def setUp(self):
        self.app.config = AppConfig()
        self.app.dependency_installer = mock.Mock()
        self.app.dependency_installer.is_available.side_effect = None
        self.app.dependency_installer.is_available.return_value = True
        self.app.dependency_installer.unsupported_reason_for_mode.side_effect = None
        self.app.dependency_installer.unsupported_reason_for_mode.return_value = ""
        self.app.dependency_installer.temporary_unavailable_reason_for_mode.side_effect = None
        self.app.dependency_installer.temporary_unavailable_reason_for_mode.return_value = None
        self.app.dependency_installer.missing_for_mode.side_effect = None
        self.app.dependency_installer.missing_for_mode.return_value = []
        self.app.dependency_installer.describe.side_effect = (
            lambda package: {"title": package}
        )
        self.app.perf_monitor = SimpleNamespace(format_status=lambda: "")
        self.app.eye_contact_status = EyeContactStatus("disabled")
        self.app._window = None
        self.app._restoring = True
        self.app._audio_pipeline = None
        self.app._mode_availability_closed = False
        self.app._setup_wizard_open = False
        self.app._mode_availability_workers = {}
        self.app._mode_probe_scope = ProviderProbeScope()
        self.addCleanup(self.app._mode_probe_scope.close)
        self.app._refresh_mode_availability_async = mock.Mock()
        self.app.dependency_installer.busy = False
        self.app.set_vcam_device = mock.Mock(return_value=True)
        self.periodic_callbacks = []
        self.patches = self.enterContext(ExitStack())
        self.patches.enter_context(mock.patch("nvbroadcast.ui.window.save_config"))
        self.patches.enter_context(mock.patch("nvbroadcast.app.save_config"))
        for method in (
            "_request_camera_refresh", "_populate_mics", "_populate_speakers",
            "_update_gpu_info", "_rebuild_profile_popover", "sync_hotkey_settings",
        ):
            self.patches.enter_context(mock.patch.object(NVBroadcastWindow, method))
        for name, result in (
            ("nvbroadcast.ui.window.list_camera_modes", []),
            ("nvbroadcast.ui.window.get_firefox_profiles", []),
            ("nvbroadcast.core.gpu.detect_gpus", []),
            ("nvbroadcast.ui.window.GLib.timeout_add_seconds", 0),
        ):
            if name == "nvbroadcast.ui.window.GLib.timeout_add_seconds":
                self.patches.enter_context(mock.patch(
                    name, side_effect=lambda interval, callback: (
                        self.periodic_callbacks.append((interval, callback)) or 0
                    ),
                ))
            else:
                self.patches.enter_context(mock.patch(name, return_value=result))
        self.window = NVBroadcastWindow(self.app)
        self.app._window = self.window
        self.app._restoring = False
        self.window._set_profile_name("Default")
        for selector, name, device in (
            (self.window._camera_selector, "Test Camera", "/dev/video0"),
            (self.window._mic_selector, "Test Microphone", "test-mic"),
            (self.window._speaker_selector, "Test Speakers", "test-speaker"),
        ):
            selector.set_devices([{"name": name, "device": device}])
        self.addCleanup(self.window.destroy)
        header = self.window.get_content().get_first_child()
        self.actions = header.get_next_sibling()
        self.body = self.actions.get_next_sibling()
        self.paned = self.body.get_content()
        self.controls_pane = self.paned.get_end_child()
        self.section_nav = self.controls_pane.get_first_child()
        self.scroll = self.section_nav.get_next_sibling()
        self.controls = self.scroll.get_child().get_child()

    def test_first_run_constructor_stays_responsive_and_explicit_cpu_reaps_its_probe(self):
        from nvbroadcast.ui.setup_wizard import SetupWizard

        app = self.app
        app._on_setup_closed = mock.Mock()
        app._setup_wizard_open = True
        caps = {
            "cpu_cores": 8, "gpu_name": "", "gpu_vram_mb": 0,
            "has_nvidia": False, "has_apple_silicon": False,
            "has_linux_arm64": False, "has_gl_compositor": False,
            "has_cupy": False, "recommended_mode": "auto",
            "recommended_resolved_mode": "cpu_quality",
        }
        calls, ticks, selections = [], [], []
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "pids.json"
            script = (
                "import json,os,pathlib,subprocess,sys,time; "
                "child=subprocess.Popen([sys.executable,'-I','-c','import time;time.sleep(60)']); "
                "marker=pathlib.Path(sys.argv[1]); temporary=marker.with_suffix('.tmp'); "
                "temporary.write_text(json.dumps([os.getpid(),child.pid])); temporary.replace(marker); "
                "time.sleep(60)"
            )

            def detect(gpu, *, probe_cuda=True):
                calls.append((probe_cuda, threading.get_ident()))
                if probe_cuda:
                    run_probe_process(
                        [sys.executable, "-I", "-c", script, str(marker)],
                        env={"PATH": os.defpath}, stdin=subprocess.DEVNULL,
                        check=False, capture_output=True, text=True, timeout=120,
                    )
                return dict(caps)

            with (
                mock.patch("nvbroadcast.ui.setup_wizard.detect_gpus", return_value=[]),
                mock.patch("nvbroadcast.ui.setup_wizard.detect_system_capabilities", side_effect=detect),
            ):
                begin = time.monotonic()
                wizard = SetupWizard(self.window, app)
                self.assertLess(time.monotonic() - begin, 0.3)
                wizard.connect("setup-complete", lambda _wizard, *args: selections.append(args))
                wizard.present()
                heartbeat = GLib.timeout_add(10, lambda: (ticks.append(time.monotonic()) or True))
                try:
                    deadline = time.monotonic() + 3
                    while not marker.exists() and time.monotonic() < deadline:
                        self._settle(0.01)
                    self.assertTrue(marker.exists())
                    self._settle(0.1)
                    self.assertGreaterEqual(len(ticks), 3)
                    self.assertFalse(wizard._start_btn.get_sensitive())
                    self.assertFalse(wizard._skip_btn.get_sensitive())
                    wizard._on_start(None)
                    wizard._on_skip(None)
                    self.assertFalse(selections)
                    wizard._mode_buttons["cpu_light"].set_active(True)
                    self.assertTrue(wizard._start_btn.get_sensitive())
                    self.assertFalse(wizard._skip_btn.get_sensitive())
                    wizard._on_start(None)
                    self.assertEqual(selections, [("performance", 0, "cpu")])
                    self.assertTrue(wizard._capability_refresh_closed)
                    pids = json.loads(marker.read_text())
                    deadline = time.monotonic() + 2
                    while any(self._owned_process_alive(pid) for pid in pids) and time.monotonic() < deadline:
                        self._settle(0.005)
                    self.assertFalse(any(self._owned_process_alive(pid) for pid in pids))
                    self.assertEqual([item for item in calls if item[1] == threading.get_ident()],
                                     [(False, threading.get_ident())])
                    self.assertEqual(len(calls), 2)
                    self.assertEqual(app.config.compute_gpu, 0)
                    app._refresh_mode_availability_async.assert_not_called()
                    with app._mode_probe_scope.activate():
                        pass
                finally:
                    wizard._close_capability_refresh()
                    wizard.destroy()
                    for thread in threading.enumerate():
                        if thread.name.startswith("nvbroadcast-setup-gpu-"):
                            thread.join(timeout=2)
                            self.assertFalse(thread.is_alive())
                    GLib.source_remove(heartbeat)

    def test_construction_and_cached_rebuilds_never_run_provider_checks(self):
        installer = self.app.dependency_installer
        installer.mode_availability_snapshot.assert_not_called()
        self.assertFalse(self.window._mode_availability_ready)
        snapshot = {
            "gpu_index": 0, "has_cuda": False, "has_tensorrt": False,
            "modes": {},
        }
        installer.mode_availability_snapshot.side_effect = AssertionError("GTK provider probe")
        self.window.rebuild_mode_selector("cpu", "balanced", availability_snapshot=snapshot)
        for _ in range(20):
            self.window.rebuild_mode_selector("cpu", "balanced")
        installer.mode_availability_snapshot.assert_not_called()
        self.app._refresh_mode_availability_async.assert_not_called()

    def test_missing_snapshot_requests_worker_and_keeps_cpu_controls_available(self):
        self.window.rebuild_mode_selector("cpu", "balanced")
        self.app._refresh_mode_availability_async.assert_called_once_with(0)
        self.app.dependency_installer.mode_availability_snapshot.assert_not_called()
        devices = {item["device"]: item["name"] for item in self.window._mode_devices}
        self.assertIn("checking selected GPU", devices["doczeus"])
        self.assertEqual(devices["cpu_light"], "CPU - Fast")

    def test_blocked_provider_worker_keeps_real_gtk_heartbeat_running(self):
        self._show(430, 540)
        app = self.app
        app._dependency_installer = app.dependency_installer
        app._dependency_installer.restart_pending.return_value = False
        app._mode_availability_generation = 0
        app._mode_availability_request = None
        app._mode_availability_refresh_in_flight = False
        app._pending_auto_start_gpu = None
        app._pending_auto_mode_gpu = None
        app._pending_compute_focus = None
        app._maybe_warn_weak_device = mock.Mock(return_value=False)
        for method in (
            "_refresh_mode_availability_async", "_resume_mode_availability",
            "_start_mode_availability_worker", "_finish_mode_availability_refresh",
        ):
            setattr(app, method, MethodType(getattr(NVBroadcastApp, method), app))
        entered, release = threading.Event(), threading.Event()
        threads, ticks = [], []

        def slow_snapshot(gpu):
            threads.append(threading.get_ident())
            entered.set()
            if not release.wait(3):
                raise AssertionError("test did not release the provider worker")
            return {"gpu_index": gpu, "has_cuda": False, "has_tensorrt": False, "modes": {}}

        app.dependency_installer.mode_availability_snapshot.side_effect = slow_snapshot
        heartbeat = GLib.timeout_add(10, lambda: (ticks.append(time.monotonic()) or True))
        try:
            with mock.patch("nvbroadcast.core.config.detect_system_capabilities", return_value={
                "cpu_cores": 8, "has_nvidia": False, "gpu_vram_mb": 0,
            }):
                begin = time.monotonic()
                self.window.rebuild_mode_selector("cpu", "balanced")
                self.assertLess(time.monotonic() - begin, 0.2)
                try:
                    self.assertTrue(entered.wait(1))
                    for _ in range(20):
                        self.window.rebuild_mode_selector("cpu", "balanced")
                    self._settle(0.15)
                    self.assertGreaterEqual(len(ticks), 3)
                    self.assertEqual(len(threads), 1)
                    self.assertNotEqual(threads[0], threading.get_ident())
                    self.assertFalse(self.window._mode_availability_ready)
                finally:
                    release.set()
                    deadline = time.monotonic() + 3
                    while app._mode_availability_refresh_in_flight and time.monotonic() < deadline:
                        self._settle(0.01)
                self.assertFalse(app._mode_availability_refresh_in_flight)
                self.assertTrue(self.window._mode_availability_ready)
        finally:
            release.set()
            GLib.source_remove(heartbeat)

    def test_eye_contact_uses_existing_row_and_heartbeat_in_compact_layout(self):
        self._show(420, 540)
        self.window._set_card_expanded("eye_contact", True, persist=False)
        self._settle()
        row = self.window._eye_contact_toggle
        parent = row.get_parent()
        children = []
        child = parent.get_first_child()
        while child is not None:
            children.append(child)
            child = child.get_next_sibling()
        heartbeat = [(interval, callback) for interval, callback in self.periodic_callbacks
                     if callback.__name__ == "_update_perf"]
        self.assertEqual(len(heartbeat), 1)
        self.assertEqual(heartbeat[0][0], 1)
        update = heartbeat[0][1]
        for state, expected in (
            ("correcting", "Correction active"),
            ("no_face", "Waiting for a face"),
            ("tracking_error", "Eye tracking error"),
            ("eyes_unclear", "Eyes not clear enough to adjust"),
            ("outside_range", "Gaze outside adjustment range"),
            ("adjustment_small", "Tracking; adjustment is small"),
            ("stopped", "Start Broadcast to track eyes"),
            ("waiting", "Waiting for eye tracking"),
            ("disabled", "Redirect gaze to look at camera"),
        ):
            with self.subTest(state=state):
                self.app.eye_contact_status = EyeContactStatus(state)
                self.assertTrue(update())
                self.assertEqual(row.get_subtitle(), expected)
        self.assertIs(row.get_parent(), parent)
        # Status updates reuse the switch row and add no rows of their own.
        after = []
        child = parent.get_first_child()
        while child is not None:
            after.append(child)
            child = child.get_next_sibling()
        self.assertEqual(after, children)
        success, bounds = row.compute_bounds(self.window.get_content())
        self.assertTrue(success)
        self.assertGreater(bounds.get_width(), 0)
        self.assertLessEqual(bounds.get_x() + bounds.get_width(), self.window.get_width())

    def test_saved_recording_is_accessible_in_compact_window(self):
        self._show(420, 540)
        self.app.last_recording_path = "/home/test/My Videos/a saved recording.mp4"
        self.window.on_recording_finalized(True, "")
        self.assertTrue(self.window._open_recording_btn.get_sensitive())
        self.assertEqual(self.window._saved_recording_path, self.app.last_recording_path)
        self.assertIn(self.app.last_recording_path, self.window._status_bar.get_tooltip_text())
        success, bounds = self.window._recordings_menu.compute_bounds(self.window.get_content())
        self.assertTrue(success)
        self.assertGreaterEqual(bounds.get_x(), 0)
        self.assertLessEqual(bounds.get_x() + bounds.get_width(), self.window.get_width())
        self.window._recordings_menu.popup()
        self._settle()
        self.assertTrue(self.window._recordings_menu.get_popover().get_visible())

    def test_mode_list_puts_working_cpu_modes_before_busy_gpu_modes(self):
        self.window._mode_availability_ready = True
        gpu_modes = {
            "doczeus", "cuda_max", "cuda_balanced", "zeus", "killer", "cuda_perf"
        }
        snapshot = {
            "gpu_index": 0,
            "has_cuda": False,
            "has_tensorrt": False,
            "modes": {
                mode: {
                    "unsupported": "GPU memory busy" if mode in gpu_modes else "",
                    "temporary": "GPU memory busy" if mode in gpu_modes else "",
                    "missing": (),
                }
                for mode in (*gpu_modes, "cpu_quality", "cpu_light", "cpu_low")
            },
        }

        devices = self.window._build_mode_devices(snapshot)
        keys = [device["device"] for device in devices]
        labels = {device["device"]: device["name"] for device in devices}

        self.assertEqual(keys[:4], ["auto", "cpu_quality", "cpu_light", "cpu_low"])
        self.assertGreater(keys.index("doczeus"), keys.index("cpu_low"))
        self.assertIn("GPU busy - select to retry", labels["doczeus"])

    def test_mode_list_skips_tensorrt_probe_when_cuda_is_unavailable(self):
        self.window._mode_availability_ready = True
        snapshot = {
            "gpu_index": 0,
            "has_cuda": False,
            "has_tensorrt": False,
            "modes": {
                mode: {"unsupported": "", "temporary": "", "missing": ()}
                for mode in (
                    "doczeus", "cuda_max", "cuda_balanced", "zeus", "killer",
                    "cuda_perf", "cpu_quality", "cpu_light", "cpu_low",
                )
            },
        }

        devices = self.window._build_mode_devices(snapshot)

        self.assertTrue(any(device["device"] == "cpu_quality" for device in devices))

    def test_background_browse_without_file_dialog_opens_native_chooser(self):
        class GtkWithoutFileDialog:
            def __getattr__(self, name):
                if name == "FileDialog":
                    raise AttributeError(name)
                return getattr(Gtk, name)

        picker = self.window._bg_image_picker
        browse = picker.get_last_child().get_last_child()
        selections = []
        picker.connect("image-selected", lambda _picker, path: selections.append(path))
        self.window.present()
        with tempfile.TemporaryDirectory() as directory:
            previous = str(Path(directory) / "previous.png")
            picker.set_selected_path(previous)
            with mock.patch("nvbroadcast.ui.controls.Gtk", GtkWithoutFileDialog()):
                browse.emit("clicked")
                chooser = picker._native_chooser
                self.assertIsInstance(chooser, Gtk.FileChooserNative)
                self.addCleanup(chooser.destroy)
                self.assertTrue(chooser.get_visible())
                # Map the modal window before simulating its response.
                self._settle()
                self.assertEqual(chooser.get_filter().get_name(), "Images")
                browse.emit("clicked")
                self.assertIs(picker._native_chooser, chooser)
                chooser.emit("response", Gtk.ResponseType.CANCEL)
                self._settle()

        self.assertIsNone(picker._native_chooser)
        self.assertEqual(picker.selected_path, previous)
        self.assertFalse(selections)

    @staticmethod
    def _settle(duration=0.15):
        deadline = time.monotonic() + duration
        context = GLib.MainContext.default()
        while time.monotonic() < deadline:
            while context.pending() and time.monotonic() < deadline:
                context.iteration(False)
            time.sleep(0.005)

    def _show(self, width, height=800):
        if not self.window._responsive_breakpoints:
            self.skipTest("compact layout requires libadwaita 1.4 breakpoints")
        self.window.set_default_size(width, height)
        self.window.present()
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            self._settle(0.025)
            if (
                width - 16 <= self.window.get_width() <= width
                and height - 16 <= self.window.get_height() <= height
            ):
                # Let breakpoint signals and the following allocation settle
                # before asserting sizes after a multi-step resize.
                self._settle(0.2)
                return
        self.fail(
            f"window did not reach {width}x{height}: "
            f"got {self.window.get_width()}x{self.window.get_height()}"
        )

    def test_sections_wrap_and_fit_portrait_widths(self):
        for width, stacked in (
            (1280, False), (1080, None), (1024, None),
            (980, False), (900, "switch"), (850, "switch"), (800, "switch"),
            (600, "switch"), (480, "switch"), (420, "switch"),
        ):
            with self.subTest(width=width):
                self._show(width)
                self.assertLessEqual(
                    self.window.get_content().measure(
                        Gtk.Orientation.HORIZONTAL, -1
                    ).minimum,
                    self.window.get_width(),
                )
                self.assertLessEqual(self.window.get_width(), width)
                camera = self.controls.get_child_at_index(0)
                audio = self.controls.get_child_at_index(1)
                if stacked == "switch":
                    self.assertTrue(self.section_nav.get_visible())
                    self.assertTrue(camera.get_visible())
                    self.assertFalse(audio.get_visible())
                    if width == 850:
                        _, bounds = camera.compute_bounds(self.controls)
                        self.assertGreaterEqual(
                            bounds.get_width(), self.controls.get_width() - 16
                        )
                    self.window._audio_section_btn.set_active(True)
                    self._settle()
                    self.assertTrue(audio.get_visible())
                    self.assertFalse(camera.get_visible())
                    self.window._camera_section_btn.set_active(True)
                    self._settle()
                    continue
                self.assertFalse(self.section_nav.get_visible())
                _, cam_bounds = camera.compute_bounds(self.controls)
                _, aud_bounds = audio.compute_bounds(self.controls)
                if stacked is True:
                    self.assertEqual(cam_bounds.get_x(), aud_bounds.get_x())
                    self.assertGreaterEqual(aud_bounds.get_y(), cam_bounds.get_height())
                elif stacked is False:
                    self.assertEqual(cam_bounds.get_y(), aud_bounds.get_y())
                    self.assertGreater(aud_bounds.get_x(), cam_bounds.get_x())
                for bounds in (cam_bounds, aud_bounds):
                    self.assertLessEqual(
                        bounds.get_x() + bounds.get_width(),
                        self.controls.get_width(),
                    )

    def test_wide_layout_keeps_both_sections_in_view_with_wider_fonts(self):
        settings = Gtk.Settings.get_default()
        previous_font = settings.get_property("gtk-font-name")
        self.addCleanup(settings.set_property, "gtk-font-name", previous_font)
        camera = self.controls.get_child_at_index(0)
        audio = self.controls.get_child_at_index(1)
        for size in (10, 11, 12, 14):
            with self.subTest(font_size=size):
                settings.set_property("gtk-font-name", f"DejaVu Sans {size}")
                self._show(980)
                self.assertFalse(self.section_nav.get_visible())
                self.assertTrue(camera.get_visible())
                self.assertTrue(audio.get_visible())
                _, camera_bounds = camera.compute_bounds(self.controls)
                _, audio_bounds = audio.compute_bounds(self.controls)
                self.assertEqual(camera_bounds.get_y(), audio_bounds.get_y())
                self.assertLessEqual(
                    audio_bounds.get_x() + audio_bounds.get_width(),
                    self.controls.get_width(),
                )
                self.assertLessEqual(
                    self.window.get_content().measure(
                        Gtk.Orientation.HORIZONTAL, -1
                    ).minimum,
                    self.window.get_width(),
                )

    def test_header_actions_and_meeting_notes_fit_narrow_window(self):
        self._show(1280)
        self.window._notes_sidebar_btn.set_active(True)
        self._settle(0.3)
        self.assertFalse(self.body.get_folded())
        self.assertTrue(self.body.get_reveal_flap())
        self.assertTrue(self.paned.is_sensitive())

        self._show(540)
        self._settle(0.3)
        self.assertTrue(self.body.get_folded())
        self.assertLessEqual(self.window.get_width(), 540)
        self.assertGreaterEqual(self.paned.get_width(), self.window.get_width() - 10)
        self.assertFalse(self.paned.is_sensitive())

        self._show(1280)
        self._settle(0.3)
        self.assertFalse(self.body.get_folded())
        self.assertTrue(self.body.get_reveal_flap())
        self.assertTrue(self.paned.is_sensitive())
        self._show(540)
        self._settle(0.3)
        self.assertTrue(self.body.get_folded())
        self.assertFalse(self.paned.is_sensitive())

        self.window.set_update_available(
            "1.5.3", "Update Available", "A new release", "https://example.com"
        )
        self._settle()
        self.assertLessEqual(self.window.get_width(), 540)
        content = self.window.get_content()
        _, actions_bounds = self.actions.compute_bounds(content)
        _, body_bounds = self.body.compute_bounds(content)
        self.assertLessEqual(
            actions_bounds.get_y() + actions_bounds.get_height(), body_bounds.get_y()
        )
        for button in (
            self.window._record_btn,
            self.window._notes_sidebar_btn,
            self.window._meeting_btn,
            self.window._update_btn,
        ):
            _, bounds = button.compute_bounds(self.actions)
            self.assertGreater(button.get_width(), 0)
            self.assertGreaterEqual(bounds.get_x(), 0)
            self.assertLessEqual(
                bounds.get_x() + bounds.get_width(), self.actions.get_width()
            )

        self.window._notes_sidebar_btn.grab_focus()
        self.assertIs(self.window.get_focus(), self.window._notes_sidebar_btn)
        self.window._notes_sidebar_btn.set_active(False)
        self._settle(0.3)
        self.assertFalse(self.body.get_reveal_flap())
        self.assertTrue(self.paned.is_sensitive())

    def test_long_profile_name_does_not_block_resize(self):
        name = "Wide Profile " * 8
        self.window._set_profile_name(name)
        self._show(480)
        self.assertLessEqual(self.window.get_width(), 480)
        self.assertEqual(self.window._profile_text.get_text(), name)
        self.assertIn(name, self.window._profile_btn.get_tooltip_text())
        self.assertLessEqual(self.window._profile_btn.get_width(), 200)
        self.window._profile_btn.popup()
        self._settle()
        self.assertTrue(self.window._profile_popover.get_visible())
        self.window._profile_btn.popdown()

    def test_minimum_height_shows_first_control_with_update_and_large_text(self):
        settings = Gtk.Settings.get_default()
        previous_dpi = settings.get_property("gtk-xft-dpi")
        self.addCleanup(settings.set_property, "gtk-xft-dpi", previous_dpi)
        self.window.set_update_available(
            "1.5.3", "Update Available", "A new release", "https://example.com"
        )
        for scale in (1.0, 2.0):
            with self.subTest(scale=scale):
                settings.set_property("gtk-xft-dpi", int(96 * 1024 * scale))
                self._show(420, 540)
                self.assertEqual(self.window.get_size_request()[1], 540)
                self.assertTrue(self.window._hide_btn.get_active())
                self.assertLessEqual(self.paned.get_position(), 40)
                self.assertFalse(
                    self.window._profile_text.get_layout().is_ellipsized()
                )
                self.assertLessEqual(
                    self.window.get_content().measure(
                        Gtk.Orientation.HORIZONTAL, -1
                    ).minimum,
                    self.window.get_width(),
                )
                for tab, dropdown in (
                    (self.window._camera_section_btn, self.window._camera_selector._dropdown),
                    (self.window._audio_section_btn, self.window._mic_selector._dropdown),
                ):
                    tab.set_active(True)
                    self._settle()
                    success, bounds = dropdown.compute_bounds(self.scroll)
                    self.assertTrue(success)
                    self.assertGreaterEqual(bounds.get_y(), 0)
                    self.assertLessEqual(
                        bounds.get_y() + bounds.get_height(),
                        self.scroll.get_height(),
                    )

    def test_preview_auto_hide_respects_manual_choice_and_divider(self):
        self._show(420, 540)
        self.assertTrue(self.window._hide_btn.get_active())
        self.assertFalse(self.window._preview_frame.get_visible())
        self._show(1280, 900)
        self.assertFalse(self.window._hide_btn.get_active())
        self.assertTrue(self.window._preview_frame.get_visible())

        self.paned.set_position(300)
        self._settle()
        self.window._hide_btn.set_active(True)
        self._settle()
        self.assertLessEqual(self.paned.get_position(), 40)
        self.window._hide_btn.set_active(False)
        self._settle()
        self.assertEqual(self.paned.get_position(), 300)

        self._show(420, 540)
        self.window._hide_btn.set_active(False)
        self._settle()
        self.assertTrue(self.window._preview_frame.get_visible())
        self.window._hide_btn.set_active(True)
        self._show(1280, 900)
        self.assertTrue(self.window._hide_btn.get_active())
        self.assertFalse(self.window._preview_frame.get_visible())

    def test_compact_actions_and_preview_buttons_fit_client_bounds(self):
        """Compact controls must remain clickable at the content minimum."""
        self.window._camera_selector.set_devices([{
            "name": "EMEET SmartCam S600: EMEET SmartCam (usb-0000:03:00.0-2)",
            "device": "/dev/video0",
        }])
        self.window._format_selector.set_devices([{
            "name": "YUY2 — Chrome, Edge, Zoom, Discord, Meet and WebRTC clients",
            "device": "YUY2",
        }])
        self.window._mic_selector.set_devices([{
            "name": "Blue Microphones: Blue Yeti X USB Audio Device",
            "device": "test-mic",
        }])
        self.window._speaker_selector.set_devices([{
            "name": "NVIDIA High Definition Audio Digital Stereo Output",
            "device": "test-speaker",
        }])
        self.window._perf_label.set_text(
            "8 fps  |  GPU 0 20%  |  VRAM 2310MB/10240MB  |  50°C"
        )
        self._show(420, 540)
        self._settle(0.25)
        content = self.window.get_content()

        def assert_inside(widget, parent, label):
            self.assertTrue(widget.get_visible(), label)
            _, bounds = widget.compute_bounds(parent)
            self.assertGreaterEqual(bounds.get_x(), 0, label)
            self.assertGreaterEqual(bounds.get_y(), 0, label)
            self.assertLessEqual(
                bounds.get_x() + bounds.get_width(), parent.get_width(), label
            )
            self.assertLessEqual(
                bounds.get_y() + bounds.get_height(), parent.get_height(), label
            )
            _, content_bounds = widget.compute_bounds(content)
            self.assertGreaterEqual(content_bounds.get_x(), 0, label)
            self.assertLessEqual(
                content_bounds.get_x() + content_bounds.get_width(),
                content.get_width(),
                label,
            )

        for button, label in (
            (self.window._record_btn, "Record"),
            (self.window._notes_sidebar_btn, "Notes"),
            (self.window._meeting_btn, "Meeting"),
        ):
            assert_inside(button, self.actions, label)

        self.assertLessEqual(content.get_width(), self.window.get_width())
        self.assertLessEqual(
            content.measure(Gtk.Orientation.HORIZONTAL, -1).minimum,
            self.window.get_width(),
        )

        preview_bar = self.window._hide_btn.get_parent()
        self.assertFalse(self.window._freeze_btn.get_visible())
        assert_inside(self.window._hide_btn, preview_bar, "Show Preview")

        self.window._hide_btn.set_active(False)
        self._settle(0.25)
        self.assertTrue(self.window._preview_frame.get_visible())
        self.assertGreaterEqual(self.window._preview.get_height(), 100)
        assert_inside(self.window._freeze_btn, preview_bar, "Pause View shown")
        assert_inside(self.window._hide_btn, preview_bar, "Hide Preview")

    def test_compact_audio_is_reachable_by_switcher_and_tab(self):
        self._show(600, 640)
        camera = self.controls.get_child_at_index(0)
        audio = self.controls.get_child_at_index(1)
        self.assertTrue(camera.child_focus(Gtk.DirectionType.TAB_FORWARD))
        self.window._audio_section_btn.grab_focus()
        self.window._audio_section_btn.set_active(True)
        self._settle()
        self.assertFalse(camera.get_visible())
        self.assertTrue(audio.get_visible())
        reached_audio = False
        for _ in range(100):
            self.window.child_focus(Gtk.DirectionType.TAB_FORWARD)
            focus = self.window.get_focus()
            if focus is not None and focus.is_ancestor(audio):
                reached_audio = True
                break
        self.assertTrue(reached_audio, "Tab traversal must reach the stacked Audio section")
        self._settle()
        adjustment = self.scroll.get_vadjustment()
        self.assertAlmostEqual(adjustment.get_value(), 0)
        end = adjustment.get_upper() - adjustment.get_page_size()
        adjustment.set_value(end)
        self._settle()
        self.assertAlmostEqual(adjustment.get_value(), end)
        self.assertGreater(end, 0)

    def test_flatpak_pulse_reopen_note_fits_minimum_audio_panel(self):
        with (
            mock.patch("nvbroadcast.ui.window.running_in_flatpak", return_value=True),
            mock.patch("nvbroadcast.ui.window.flatpak_pulse_socket_requires_reopen",
                       return_value=False) as requires_reopen,
        ):
            self.window = NVBroadcastWindow(self.app)
            self.addCleanup(self.window.destroy)
            self._show(420, 540)
            self.window._audio_section_btn.set_active(True)
            self._settle()
            note = self.window._flatpak_pulse_note
            self.assertFalse(note.get_visible())
            update = next(callback for _, callback in reversed(self.periodic_callbacks)
                          if callback.__name__ == "_update_perf")
            requires_reopen.return_value = True
            self.assertTrue(update())
            self._settle()
            self.assertTrue(note.get_mapped())
            self.assertIn("fully quit Broadcast, then reopen it", note.get_text())
            self.assertFalse(note.get_layout().is_ellipsized())
            content = self.window.get_content()
            for widget in (self.window._mic_selector._dropdown, note):
                success, bounds = widget.compute_bounds(content)
                self.assertTrue(success)
                self.assertGreater(bounds.get_height(), 0)
                self.assertLessEqual(bounds.get_x() + bounds.get_width(), self.window.get_width())
                self.assertLessEqual(bounds.get_y() + bounds.get_height(), self.window.get_height())
            requires_reopen.return_value = False
            self.assertTrue(update())
            self.assertFalse(note.get_visible())

    def test_divider_can_give_stacked_controls_more_vertical_space(self):
        self._show(600, 640)
        before = self.scroll.get_height()
        self.window._hide_btn.set_active(True)
        self.paned.set_position(0)
        self._settle()
        self.assertFalse(self.window._preview_frame.get_visible())
        self.assertGreater(self.scroll.get_height(), before)

    def test_compact_header_and_preview_follow_resizing(self):
        self._show(1280, 900)
        self.assertFalse(self.window._stream_btn.is_ancestor(self.actions))
        self.assertFalse(self.section_nav.get_visible())
        self.assertTrue(self.controls.get_child_at_index(0).get_visible())
        self.assertTrue(self.controls.get_child_at_index(1).get_visible())
        self.assertGreaterEqual(self.window._preview.get_height(), 350)

        self._show(729, 720)
        self.assertTrue(self.window._stream_btn.is_ancestor(self.actions))
        self.assertTrue(self.section_nav.get_visible())
        self.assertLessEqual(self.window.get_width(), 729)
        self.assertLessEqual(self.window._preview.get_height(), 310)

        self._show(540, 640)
        self.assertTrue(self.window._stream_btn.is_ancestor(self.actions))
        self.assertLessEqual(self.window.get_width(), 540)
        self.assertGreaterEqual(self.window._preview.get_height(), 160)
        self.assertLessEqual(self.window._preview.get_height(), 220)
        self.assertGreaterEqual(self.scroll.get_height(), 170)

        self._show(540, 800)
        self.assertTrue(self.window._stream_btn.is_ancestor(self.actions))
        self.assertGreater(self.window._preview.get_height(), 220)
        self.assertLessEqual(self.window._preview.get_height(), 300)
        self._show(540, 640)
        self.assertTrue(self.window._stream_btn.is_ancestor(self.actions))
        self.assertLessEqual(self.window._preview.get_height(), 220)

        self._show(960, 720)
        self.assertTrue(self.window._stream_btn.is_ancestor(self.actions))
        self._show(980, 720)
        self.assertFalse(self.window._stream_btn.is_ancestor(self.actions))
        self._show(960, 720)
        self.assertTrue(self.window._stream_btn.is_ancestor(self.actions))

        self._show(800, 800)
        self.assertTrue(self.window._stream_btn.is_ancestor(self.actions))
        self.assertTrue(self.section_nav.get_visible())
        self._show(980, 800)
        self.assertFalse(self.window._stream_btn.is_ancestor(self.actions))
        self.assertFalse(self.section_nav.get_visible())
        self.assertTrue(self.controls.get_child_at_index(1).get_visible())
        self.assertLessEqual(self.window._preview.get_height(), 320)
        self._show(980, 900)
        self.assertLessEqual(self.window._preview.get_height(), 320)
        self._show(1280, 900)
        self.assertFalse(self.window._stream_btn.is_ancestor(self.actions))
        self.assertGreaterEqual(self.window._preview.get_height(), 350)

    def test_audio_and_update_remain_reachable_at_420px(self):
        self.window.set_update_available(
            "1.5.3", "Update Available", "A new release", "https://example.com"
        )
        self._show(420, 540)
        self.assertLessEqual(self.window.get_width(), 420)
        self.assertLessEqual(self.actions.get_width(), self.window.get_width())
        self.assertGreater(self.window._update_btn.get_width(), 0)
        update_bounds = self.window._update_btn.compute_bounds(self.actions)[1]
        self.assertLessEqual(
            update_bounds.get_x() + update_bounds.get_width(),
            self.actions.get_width(),
        )

        format_dropdown = self.window._format_selector._dropdown
        self.assertLess(format_dropdown.measure(Gtk.Orientation.HORIZONTAL, -1).minimum, 200)
        self.assertIn("Chrome", format_dropdown.get_tooltip_text())

        self.window._settings_btn.set_active(True)
        self._settle()
        _, bounds = format_dropdown.compute_bounds(self.window.get_content())
        self.assertLessEqual(bounds.get_x() + bounds.get_width(), self.window.get_width())
        self.window._settings_btn.set_active(False)
        self._settle()

        self.window._audio_section_btn.set_active(True)
        self._settle()
        audio = self.controls.get_child_at_index(1)
        self.assertTrue(audio.get_visible())
        adjustment = self.scroll.get_vadjustment()
        adjustment.set_value(adjustment.get_upper() - adjustment.get_page_size())
        self._settle()
        _, bounds = audio.compute_bounds(self.scroll)
        self.assertLess(bounds.get_y(), self.scroll.get_height())
        self.assertGreater(bounds.get_y() + bounds.get_height(), 0)

        self.window._notes_sidebar_btn.set_active(True)
        self._settle(0.3)
        self.assertTrue(self.body.get_folded())
        self.assertLessEqual(self.window._meeting_sidebar.get_width(), self.window.get_width())
        self.window._notes_sidebar_btn.set_active(False)
        self._settle(0.3)
        self.assertTrue(self.paned.is_sensitive())

    def test_device_popup_keeps_full_names_at_compact_width(self):
        self._show(420, 540)
        self.window._settings_btn.set_active(True)
        self._settle()
        dropdown = self.window._format_selector._dropdown
        toggle = dropdown.get_first_child()
        toggle.set_active(True)
        self._settle(0.3)

        def labels(widget):
            found = []
            child = widget.get_first_child()
            while child is not None:
                if isinstance(child, Gtk.Label):
                    found.append(child)
                found.extend(labels(child))
                child = child.get_next_sibling()
            return found

        popup_labels = labels(dropdown)
        for device in self.window._format_selector._devices:
            self.assertTrue(any(
                label.get_text() == device["name"]
                and label.get_wrap()
                and label.get_ellipsize().value_nick == "none"
                for label in popup_labels
            ), device["name"])
        toggle.set_active(False)

    def test_settings_page_swaps_with_main_controls(self):
        for width, height in ((1280, 900), (420, 540)):
            with self.subTest(width=width):
                self._show(width, height)
                # Compact widths show one section at a time (Camera tab).
                main = (self.window._camera_selector._dropdown,
                        self.window._bg_toggle)
                if not self.window._compact_controls:
                    main += (self.window._mic_selector._dropdown,
                             self.window._noise_toggle)
                for widget in main:
                    self.assertTrue(widget.get_mapped())
                self.assertFalse(self.window._format_selector._dropdown.get_mapped())

                self.window._settings_btn.set_active(True)
                self._settle()
                self.assertFalse(self.scroll.get_visible())
                self.assertFalse(self.section_nav.get_visible())
                for widget in (self.window._format_selector._dropdown,
                               self.window._speaker_selector._dropdown,
                               self.window._blur_slider):
                    self.assertTrue(widget.is_ancestor(self.window._settings_flow))
                self.assertTrue(self.window._format_selector._dropdown.get_mapped())
                success, bounds = self.window._settings_btn.compute_bounds(
                    self.window.get_content()
                )
                self.assertTrue(success)
                self.assertLessEqual(
                    bounds.get_x() + bounds.get_width(), self.window.get_width()
                )

                self.window._settings_btn.set_active(False)
                self._settle()
                self.assertTrue(self.scroll.get_visible())
                for widget in main:
                    self.assertTrue(widget.get_mapped())

    def test_compact_about_closes_menu_before_opening_dialog(self):
        self._show(420, 540)
        self.window._compact_menu.popup()
        self._settle()
        self.assertTrue(self.window._compact_popover.get_visible())
        items = self.window._compact_popover.get_child()
        about = items.get_first_child().get_next_sibling().get_next_sibling()
        with mock.patch.object(self.window, "_show_about") as show_about:
            about.emit("clicked")
        self._settle()
        self.assertFalse(self.window._compact_popover.get_visible())
        show_about.assert_called_once_with(about)

    def test_resizing_to_compact_keeps_focused_audio_visible(self):
        self._show(1280, 900)
        audio = self.controls.get_child_at_index(1)
        self.window._mic_selector._dropdown.grab_focus()
        self.assertTrue(self.window.get_focus().is_ancestor(audio))

        self._show(540, 640)
        self.assertTrue(self.window._audio_section_btn.get_active())
        self.assertTrue(audio.get_visible())
        self.assertFalse(self.controls.get_child_at_index(0).get_visible())
        focus = self.window.get_focus()
        self.assertTrue(
            focus is self.window._audio_section_btn or focus.is_ancestor(audio)
        )
        if focus is self.window._audio_section_btn:
            self.assertTrue(self.window.child_focus(Gtk.DirectionType.TAB_FORWARD))
            self.assertTrue(self.window.get_focus().is_ancestor(audio))

        self._show(540, 800)
        self.assertTrue(self.window._audio_section_btn.get_active())
        self.assertTrue(audio.get_visible())
        self._show(1280, 900)
        self.assertTrue(audio.get_visible())
        self.assertTrue(self.controls.get_child_at_index(0).get_visible())
        for width, height in ((850, 800), (1080, 900), (420, 540)):
            with self.subTest(width=width):
                self._show(width, height)
                self.assertTrue(audio.get_visible())
                self.assertTrue(self.window.get_focus().get_mapped())
                if self.section_nav.get_visible():
                    self.assertTrue(self.window._audio_section_btn.get_active())

    def test_large_text_and_meeting_states_fit_compact_width(self):
        settings = Gtk.Settings.get_default()
        previous_dpi = settings.get_property("gtk-xft-dpi")
        self.addCleanup(settings.set_property, "gtk-xft-dpi", previous_dpi)
        self.window._record_btn.set_label("Stop Rec")

        for scale in (1.0, 1.5, 2.0):
            with self.subTest(scale=scale):
                settings.set_property("gtk-xft-dpi", int(96 * 1024 * scale))
                self._show(420, 540)
                self.window._set_meeting_button_state("active")
                self._settle()
                self.assertEqual(self.window._meeting_btn.get_label(), "End")
                self.assertLessEqual(
                    self.window.get_content().measure(
                        Gtk.Orientation.HORIZONTAL, -1
                    ).minimum,
                    self.window.get_width(),
                )
                self.window._audio_section_btn.set_active(True)
                self._settle()
                self.assertLessEqual(
                    self.window.get_content().measure(
                        Gtk.Orientation.HORIZONTAL, -1
                    ).minimum,
                    self.window.get_width(),
                )
                self.window._camera_section_btn.set_active(True)

                self._show(1280, 900)
                self.assertEqual(
                    self.window._meeting_btn.get_label(),
                    "End" if self.window._compact_controls else "End Meeting",
                )
                if scale == 1.0:
                    self.assertFalse(self.window._compact_controls)
                self._show(420, 540)
                self.assertEqual(self.window._meeting_btn.get_label(), "End")

                self.app.meeting_active = True
                self.app.meeting_finalizing = False
                self.app.stop_meeting_async = mock.Mock(return_value=True)
                self.window._on_meeting_toggle(self.window._meeting_btn)
                self._settle()
                self.assertEqual(self.window._meeting_btn.get_label(), "Saving")
                self.assertFalse(self.window._meeting_btn.get_sensitive())
                self.assertLessEqual(
                    self.window.get_content().measure(
                        Gtk.Orientation.HORIZONTAL, -1
                    ).minimum,
                    self.window.get_width(),
                )
                self._show(1280, 900)
                self.assertEqual(
                    self.window._meeting_btn.get_label(),
                    "Saving" if self.window._compact_controls else "Finalizing...",
                )
                self._show(420, 540)
                self.assertEqual(self.window._meeting_btn.get_label(), "Saving")

                self.app.stop_meeting_async.call_args.args[0]("", "Meeting saved")
                self.assertEqual(self.window._meeting_btn.get_label(), "Meeting")
                self.assertTrue(self.window._meeting_btn.get_sensitive())
                self.app.meeting_active = False

    def test_without_breakpoint_api_uses_legacy_desktop_layout(self):
        with mock.patch(
            "nvbroadcast.ui.window._supports_responsive_breakpoints",
            return_value=False,
        ):
            legacy = NVBroadcastWindow(self.app)
        self.addCleanup(legacy.destroy)
        self.assertFalse(legacy._responsive_breakpoints)
        self.assertEqual(legacy.get_size_request()[0], 730)
        legacy.set_default_size(600, 800)
        legacy.present()
        self._settle()
        self.assertGreaterEqual(legacy.get_width(), 720)
        self.assertFalse(legacy._section_nav.get_visible())
        self.assertTrue(legacy._camera_flow_child.get_visible())
        self.assertTrue(legacy._audio_flow_child.get_visible())

    def test_scaled_breakpoint_boundary_has_no_desktop_gap(self):
        settings = Gtk.Settings.get_default()
        previous_dpi = settings.get_property("gtk-xft-dpi")
        self.addCleanup(settings.set_property, "gtk-xft-dpi", previous_dpi)
        settings.set_property("gtk-xft-dpi", int(96 * 1024 * 1.5))
        for width in (1450, 1451, 1452):
            with self.subTest(width=width):
                self._show(width, 640)
                self.assertIsNotNone(self.window.get_current_breakpoint())
                self.assertLessEqual(self.window._preview.get_height(), 260)
