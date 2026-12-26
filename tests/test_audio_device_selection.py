"""Regression coverage for microphone selection and persistence."""

from types import SimpleNamespace
import unittest
from unittest import mock

from nvbroadcast.app import NVBroadcastApp
from nvbroadcast.audio.pipeline import AudioPipeline
from nvbroadcast.core.config import AppConfig
from nvbroadcast.ui.window import NVBroadcastWindow


class MicrophoneSelectionTests(unittest.TestCase):
    @staticmethod
    def _window(mics, saved=""):
        window = NVBroadcastWindow.__new__(NVBroadcastWindow)
        window._mic_selector = mock.Mock()
        window._app = SimpleNamespace(
            config=SimpleNamespace(audio=SimpleNamespace(mic_device=saved)),
            list_microphones=mock.Mock(return_value=mics),
            set_microphone=mock.Mock(),
        )
        return window

    @mock.patch("nvbroadcast.ui.window.flatpak_pulse_socket_requires_reopen", side_effect=[True, False])
    def test_flatpak_restart_instruction_tracks_socket_state(self, requires_reopen):
        window = self._window([])
        window._flatpak_pulse_note = None
        window._refresh_flatpak_pulse_note()
        requires_reopen.assert_not_called()

        window._flatpak_pulse_note = mock.Mock()
        window._refresh_flatpak_pulse_note()
        window._refresh_flatpak_pulse_note()

        self.assertEqual(window._flatpak_pulse_note.set_visible.call_args_list,
                         [mock.call(True), mock.call(False)])
        window._app.set_microphone.assert_not_called()

    def test_first_visible_microphone_is_persisted_on_first_launch(self):
        mics = [{"name": "Desk Mic", "device": "alsa_input.desk"}]
        window = self._window(mics)

        window._populate_mics()

        window._mic_selector.set_devices.assert_called_once_with(mics)
        window._mic_selector.set_selected_index.assert_called_once_with(0)
        window._app.set_microphone.assert_called_once_with("alsa_input.desk")

    def test_saved_microphone_remains_selected_without_rewriting_config(self):
        mics = [
            {"name": "Desk Mic", "device": "alsa_input.desk"},
            {"name": "Headset", "device": "alsa_input.headset"},
        ]
        window = self._window(mics, saved="alsa_input.headset")

        window._populate_mics()

        window._mic_selector.set_selected_index.assert_called_once_with(1)
        window._app.set_microphone.assert_not_called()

    @mock.patch("nvbroadcast.ui.window.IS_LINUX", True)
    def test_missing_named_microphone_stays_selected_until_user_picks_another(self):
        saved = "alsa_input.unplugged"
        mics = [{"name": "Desk Mic", "device": "alsa_input.desk"}]
        window = self._window(mics, saved=saved)

        window._populate_mics()

        window._mic_selector.set_devices.assert_called_once_with([
            *mics, {"name": "Saved microphone unavailable", "device": saved},
        ])
        window._mic_selector.set_selected_index.assert_called_once_with(1)
        window._app.set_microphone.assert_not_called()

        window.set_status = mock.Mock()
        window._on_mic_changed(window._mic_selector, "alsa_input.desk")

        window._app.set_microphone.assert_called_once_with("alsa_input.desk")

    @mock.patch("nvbroadcast.ui.window.IS_LINUX", True)
    def test_default_fallback_does_not_clear_a_missing_named_microphone(self):
        mics = [{"name": "Default Microphone", "device": ""}]
        saved = "alsa_input.unplugged"
        window = self._window(mics, saved=saved)

        window._populate_mics()

        window._mic_selector.set_devices.assert_called_once_with([
            {"name": "Saved microphone unavailable", "device": saved},
        ])
        window._mic_selector.set_selected_index.assert_called_once_with(0)
        window._app.set_microphone.assert_not_called()

    def test_default_fallback_clears_a_missing_legacy_microphone_id(self):
        mics = [{"name": "Default Microphone", "device": ""}]
        window = self._window(mics, saved="55")

        window._populate_mics()

        window._mic_selector.set_selected_index.assert_called_once_with(0)
        window._app.set_microphone.assert_called_once_with("")

    @mock.patch("nvbroadcast.ui.window.IS_MACOS", True)
    @mock.patch("nvbroadcast.ui.window.IS_LINUX", False)
    def test_missing_coreaudio_uid_stays_selected(self):
        mics = [{"name": "Built-in Microphone", "device": "coreaudio:uid:builtin"}]
        saved = "coreaudio:uid:unplugged"
        window = self._window(mics, saved=saved)

        window._populate_mics()

        window._mic_selector.set_devices.assert_called_once_with([
            *mics, {"name": "Saved microphone unavailable", "device": saved},
        ])
        window._mic_selector.set_selected_index.assert_called_once_with(1)
        window._app.set_microphone.assert_not_called()

    @mock.patch("nvbroadcast.ui.window.IS_MACOS", True)
    @mock.patch("nvbroadcast.ui.window.IS_LINUX", False)
    def test_missing_legacy_coreaudio_id_retains_existing_fallback(self):
        mics = [{"name": "Built-in Microphone", "device": "coreaudio:uid:builtin"}]
        window = self._window(mics, saved="coreaudio:id:42")

        window._populate_mics()

        window._mic_selector.set_devices.assert_called_once_with(mics)
        window._mic_selector.set_selected_index.assert_called_once_with(0)
        window._app.set_microphone.assert_called_once_with("coreaudio:uid:builtin")

    def test_empty_device_list_does_not_change_configuration(self):
        window = self._window([])

        window._populate_mics()

        window._mic_selector.set_devices.assert_called_once_with([])
        window._mic_selector.set_selected_index.assert_not_called()
        window._app.set_microphone.assert_not_called()

    @mock.patch("nvbroadcast.app.save_config")
    def test_application_persists_selected_microphone(self, save_config):
        app = NVBroadcastApp.__new__(NVBroadcastApp)
        app.config = AppConfig()
        app._audio_pipeline = None

        app.set_microphone("alsa_input.desk")

        self.assertEqual(app.config.audio.mic_device, "alsa_input.desk")
        save_config.assert_called_once_with(app.config)

    @mock.patch("nvbroadcast.app.save_config")
    def test_application_rebuilds_running_audio_for_new_microphone(self, save_config):
        app = NVBroadcastApp.__new__(NVBroadcastApp)
        app.config = AppConfig()
        app._audio_pipeline = SimpleNamespace(_running=True)
        app._rebuild_audio_pipeline = mock.Mock()

        app.set_microphone("alsa_input.headset")

        app._rebuild_audio_pipeline.assert_called_once_with(restart=True)
        save_config.assert_called_once_with(app.config)

    def test_reselecting_unresolved_pulse_input_resumes_only_requested_audio(self):
        for state in ("waiting for selection", "stopped", "disabled"):
            with self.subTest(state=state), \
                 mock.patch("nvbroadcast.app.save_config"), \
                 mock.patch("nvbroadcast.app.has_virtual_mic_backend", return_value=True) as backend, \
                 mock.patch("nvbroadcast.audio.virtual_mic.virtual_mic_backend", return_value="pulse"), \
                 mock.patch.multiple(
                     "nvbroadcast.audio.pipeline",
                     has_virtual_mic_backend=mock.Mock(return_value=True),
                     virtual_mic_backend=mock.Mock(return_value="pulse"),
                     resolve_pulse_source_name=mock.Mock(return_value=""),
                     create_virtual_mic=mock.Mock(return_value=True),
                     destroy_virtual_mic=mock.DEFAULT,
                 ), \
                 mock.patch.object(AudioPipeline, "_start_helper_process", return_value=True) as start:
                app = NVBroadcastApp.__new__(NVBroadcastApp)
                app.config = AppConfig()
                app.config.audio.mic_device = "55"
                app._audio_pipeline = None
                app._refresh_audio_pipeline()

                pipeline = app._audio_pipeline
                self.assertFalse(pipeline._running)
                start.assert_not_called()
                if state == "stopped":
                    pipeline.stop()
                elif state == "disabled":
                    backend.return_value = False

                app.set_microphone("alsa_input.desk")

                should_start = state == "waiting for selection"
                self.assertEqual(app.config.audio.mic_device, "alsa_input.desk")
                self.assertEqual(pipeline._helper_state()["mic_device"], "alsa_input.desk")
                self.assertEqual(pipeline._running, should_start)
                self.assertEqual(start.call_count, int(should_start))


if __name__ == "__main__":
    unittest.main()
