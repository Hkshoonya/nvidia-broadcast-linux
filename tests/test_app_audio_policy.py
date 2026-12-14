import unittest
from types import SimpleNamespace
from unittest import mock

from nvbroadcast.app import NVBroadcastApp
from nvbroadcast.core.config import AppConfig
from nvbroadcast.ui.window import NVBroadcastWindow


class AppAudioPolicyTests(unittest.TestCase):
    @staticmethod
    def _fake_app(*, noise_removal=False, voice_fx_enabled=False):
        fake = SimpleNamespace(
            config=SimpleNamespace(
                audio=SimpleNamespace(
                    noise_removal=noise_removal,
                    voice_fx_enabled=voice_fx_enabled,
                )
            )
        )
        fake._audio_pipeline_should_publish = lambda: NVBroadcastApp._audio_pipeline_should_publish(fake)
        return fake

    @mock.patch("nvbroadcast.app.has_virtual_mic_backend", return_value=True)
    def test_audio_pipeline_runs_as_passthrough_when_virtual_mic_backend_exists(self, _backend):
        fake = self._fake_app(noise_removal=False, voice_fx_enabled=False)
        self.assertTrue(NVBroadcastApp._audio_pipeline_should_publish(fake))
        self.assertTrue(NVBroadcastApp._audio_pipeline_should_run(fake))

    @mock.patch("nvbroadcast.app.has_virtual_mic_backend", return_value=False)
    def test_audio_pipeline_does_not_run_without_backend_or_effects(self, _backend):
        fake = self._fake_app(noise_removal=False, voice_fx_enabled=False)
        self.assertFalse(NVBroadcastApp._audio_pipeline_should_publish(fake))
        self.assertFalse(NVBroadcastApp._audio_pipeline_should_run(fake))

    @mock.patch("nvbroadcast.app.has_virtual_mic_backend", return_value=False)
    def test_audio_pipeline_runs_without_backend_when_effects_enabled(self, _backend):
        fake = self._fake_app(noise_removal=True, voice_fx_enabled=False)
        self.assertTrue(NVBroadcastApp._audio_pipeline_should_run(fake))

    @mock.patch("nvbroadcast.app.save_config")
    def test_camera_power_save_toggle_does_not_restart_audio(self, save_config):
        fake = SimpleNamespace(
            config=SimpleNamespace(auto_idle=True),
            _idle_active=False,
            _idle_strikes=2,
            _audio_pipeline=mock.Mock(),
            _restart_audio_pipeline_for_live_settings=mock.Mock(),
        )

        NVBroadcastApp.set_auto_idle(fake, False)

        self.assertFalse(fake.config.auto_idle)
        self.assertEqual(fake._idle_strikes, 0)
        save_config.assert_called_once_with(fake.config)
        fake._restart_audio_pipeline_for_live_settings.assert_not_called()

    @mock.patch("nvbroadcast.app.save_config")
    @mock.patch("nvbroadcast.app.GLib.source_remove")
    @mock.patch("nvbroadcast.app.GLib.timeout_add", side_effect=[10, 11, 12])
    def test_noise_intensity_updates_helper_once_after_slider_settles(
        self, timeout_add, source_remove, save_config
    ):
        app = NVBroadcastApp.__new__(NVBroadcastApp)
        app.config = AppConfig()
        pipeline = app._audio_pipeline = mock.Mock(_running=True, uses_helper_process=True)

        for value in (0.3, 0.5, 0.7):
            app.set_noise_intensity(value)

        self.assertEqual(app.config.audio.noise_intensity, 0.7)
        self.assertEqual(pipeline.effects.intensity, 0.7)
        save_config.assert_called_with(app.config)
        self.assertEqual(source_remove.call_args_list, [mock.call(10), mock.call(11)])
        self.assertEqual([call.args[0] for call in timeout_add.call_args_list], [400, 400, 400])
        pipeline.apply_live_noise_intensity.assert_not_called()

        self.assertFalse(timeout_add.call_args.args[1]())

        pipeline.apply_live_noise_intensity.assert_called_once_with()
        pipeline.restart_helper.assert_not_called()
        self.assertEqual(app._noise_intensity_restart_source_id, 0)
        self.assertEqual(source_remove.call_count, 2)

    @mock.patch("nvbroadcast.app.save_config")
    @mock.patch("nvbroadcast.app.GLib.source_remove")
    @mock.patch("nvbroadcast.app.GLib.timeout_add", return_value=10)
    def test_immediate_helper_refresh_absorbs_pending_noise_intensity(
        self, _timeout_add, source_remove, _save_config
    ):
        app = NVBroadcastApp.__new__(NVBroadcastApp)
        app.config = AppConfig()
        pipeline = app._audio_pipeline = mock.Mock(_running=True, uses_helper_process=True)
        app.set_noise_intensity(0.6)

        app.set_noise_engine("rnnoise")

        source_remove.assert_called_once_with(10)
        pipeline.restart_helper.assert_called_once_with()
        self.assertEqual(app._noise_intensity_restart_source_id, 0)
        self.assertEqual(pipeline.effects.intensity, 0.6)
        self.assertEqual(pipeline.effects.engine, "rnnoise")

    def test_transcriber_preload_waits_while_streaming(self):
        fake = SimpleNamespace(
            _meeting_active=False,
            _meeting_finalizing=False,
            _streaming=True,
            _preload_transcriber=mock.Mock(),
        )
        self.assertTrue(NVBroadcastApp._preload_transcriber_when_idle(fake))
        fake._preload_transcriber.assert_not_called()

    def test_transcriber_preload_runs_once_idle(self):
        fake = SimpleNamespace(
            _meeting_active=False,
            _meeting_finalizing=False,
            _streaming=False,
            _preload_transcriber=mock.Mock(),
        )
        self.assertFalse(NVBroadcastApp._preload_transcriber_when_idle(fake))
        fake._preload_transcriber.assert_called_once_with()

    @mock.patch("nvbroadcast.app.time.sleep")
    @mock.patch("nvbroadcast.app.subprocess.run")
    @mock.patch("nvbroadcast.app.IS_LINUX", True)
    def test_gui_startup_stops_active_headless_vcam_service(self, run, _sleep):
        app = NVBroadcastApp.__new__(NVBroadcastApp)
        run.side_effect = [
            mock.Mock(returncode=0),
            mock.Mock(returncode=0),
        ]

        self.assertTrue(NVBroadcastApp._stop_headless_vcam_service(app))

        self.assertEqual(run.call_args_list[0].args[0], [
            "systemctl", "--user", "is-active", "--quiet", "nvbroadcast-vcam.service",
        ])
        self.assertEqual(run.call_args_list[1].args[0], [
            "systemctl", "--user", "stop", "nvbroadcast-vcam.service",
        ])

    @mock.patch("nvbroadcast.app.subprocess.run", return_value=mock.Mock(returncode=3))
    @mock.patch("nvbroadcast.app.IS_LINUX", True)
    def test_gui_startup_leaves_inactive_headless_vcam_service_alone(self, run):
        app = NVBroadcastApp.__new__(NVBroadcastApp)

        self.assertFalse(NVBroadcastApp._stop_headless_vcam_service(app))
        run.assert_called_once()

    @mock.patch("nvbroadcast.app.subprocess.run")
    @mock.patch("nvbroadcast.app.IS_LINUX", True)
    @mock.patch.dict("nvbroadcast.app.os.environ", {"SNAP": "/snap/nvbroadcast/1"})
    def test_snap_startup_skips_host_headless_service(self, run):
        app = NVBroadcastApp.__new__(NVBroadcastApp)

        self.assertFalse(NVBroadcastApp._stop_headless_vcam_service(app))
        run.assert_not_called()

    @mock.patch("nvbroadcast.app.subprocess.run")
    @mock.patch("nvbroadcast.app.running_in_flatpak", return_value=True)
    @mock.patch("nvbroadcast.app.IS_LINUX", True)
    def test_flatpak_startup_skips_host_headless_service(
        self, _flatpak, run
    ):
        app = NVBroadcastApp.__new__(NVBroadcastApp)

        self.assertFalse(NVBroadcastApp._stop_headless_vcam_service(app))
        run.assert_not_called()

    @mock.patch(
        "nvbroadcast.app.subprocess.run",
        side_effect=PermissionError("strict confinement"),
    )
    @mock.patch("nvbroadcast.app.IS_LINUX", True)
    def test_gui_startup_tolerates_denied_systemctl(self, run):
        app = NVBroadcastApp.__new__(NVBroadcastApp)

        self.assertFalse(NVBroadcastApp._stop_headless_vcam_service(app))
        run.assert_called_once()

    def test_meeting_cannot_replace_an_active_rec_file(self):
        pipeline = mock.Mock(is_recording=True)
        app = SimpleNamespace(_video_pipeline=pipeline, _meeting_finalizing=False)
        with mock.patch("nvbroadcast.app.create_session") as create_session:
            self.assertEqual(NVBroadcastApp.start_meeting(app), "")
        create_session.assert_not_called()
        pipeline.start_recording.assert_not_called()
        pipeline.stop_recording.assert_not_called()

    def test_rec_cannot_replace_an_active_meeting_file(self):
        pipeline = mock.Mock(is_recording=True)
        app = SimpleNamespace(_meeting_active=True, _meeting_finalizing=False,
                              _video_pipeline=pipeline)
        self.assertEqual(NVBroadcastApp.start_recording(app), "")
        NVBroadcastApp.stop_recording(app)
        pipeline.start_recording.assert_not_called()
        pipeline.stop_recording.assert_not_called()

    def test_record_button_stops_without_blocking_the_ui(self):
        pipeline = mock.Mock()
        app = SimpleNamespace(_meeting_active=False, _video_pipeline=pipeline)

        NVBroadcastApp.stop_recording(app)

        pipeline.stop_recording.assert_called_once_with(wait=False)

    def test_record_button_cannot_stop_a_meeting(self):
        app = SimpleNamespace(meeting_active=True, is_recording=True,
                              stop_recording=mock.Mock())
        window = SimpleNamespace(_app=app, set_status=mock.Mock())
        NVBroadcastWindow._on_record_toggle(window, None)
        app.stop_recording.assert_not_called()
        window.set_status.assert_called_once_with("End the meeting before using Rec")

    def test_meeting_button_requires_stopping_rec_first(self):
        app = SimpleNamespace(meeting_finalizing=False, meeting_active=False,
                              is_recording=True, recording_finalizing=False,
                              start_meeting=mock.Mock())
        window = SimpleNamespace(_app=app, set_status=mock.Mock())
        NVBroadcastWindow._on_meeting_toggle(window, None)
        app.start_meeting.assert_not_called()
        window.set_status.assert_called_once_with(
            "Stop or finish Rec before starting a meeting"
        )

    def test_recording_error_clears_failed_meeting_video_path(self):
        window = SimpleNamespace(on_recording_error=mock.Mock())
        app = SimpleNamespace(_meeting_active=True, _meeting_video_path="meeting.mp4",
                              _last_recording_path="meeting.mp4", _window=window)
        NVBroadcastApp._on_recording_error(app, "audio source disconnected")
        self.assertEqual(app._meeting_video_path, "")
        self.assertEqual(app._last_recording_path, "")
        window.on_recording_error.assert_called_once_with("audio source disconnected")

    def test_recording_error_resets_rec_button(self):
        button = mock.Mock()
        window = SimpleNamespace(
            _app=SimpleNamespace(meeting_active=False), _record_btn=button,
            set_status=mock.Mock(),
        )
        NVBroadcastWindow.on_recording_error(window, "audio source disconnected")
        button.set_label.assert_called_once_with("Rec")
        window.set_status.assert_called_once_with(
            "Recording stopped after an audio/video error; "
            "restart the app if Rec remains unavailable"
        )

    def test_rec_explains_cleanup_block_after_recording_error(self):
        pipeline = SimpleNamespace(
            is_recording=False, recording_finalizing=True,
            recording_audio_error="Microphone disconnected",
        )
        app = SimpleNamespace(
            _meeting_active=False, _meeting_finalizing=False,
            _video_pipeline=pipeline,
        )
        self.assertEqual(NVBroadcastApp.start_recording(app), "")
        self.assertIn("restart the app", app._recording_start_error)

    def test_meeting_video_finalize_does_not_replace_transcription_status(self):
        window = SimpleNamespace(on_recording_finalized=mock.Mock())
        app = SimpleNamespace(_window=window, _meeting_active=False,
                              _meeting_finalizing=True, is_recording=False)
        self.assertFalse(NVBroadcastApp._on_recording_finalized(
            app, "meeting", True, ""
        ))
        window.on_recording_finalized.assert_not_called()

    def test_meeting_capture_error_warns_without_claiming_audio(self):
        capture = SimpleNamespace(running=False)
        window = SimpleNamespace(set_status=mock.Mock())
        app = SimpleNamespace(
            _meeting_capture=capture, _meeting_active=True, _window=window,
        )
        self.assertFalse(NVBroadcastApp.meeting_audio_capture_present.fget(app))
        NVBroadcastApp._on_meeting_capture_error(app, capture, "can't connect")
        window.set_status.assert_called_once_with(
            "Meeting transcription audio stopped; check audio devices"
        )

    def test_meeting_status_reports_stale_speaker_route(self):
        app = SimpleNamespace(
            meeting_audio_capture_present=True,
            recording_has_audio=True,
            meeting_audio_route_warning=(
                "saved speaker unavailable; WAV captures microphone only"
            ),
        )
        window = SimpleNamespace(_app=app)
        self.assertEqual(
            NVBroadcastWindow._meeting_recording_status(window, "meeting.mp4"),
            "Meeting audio: saved speaker unavailable; WAV captures microphone only",
        )
        app.recording_has_audio = False
        self.assertIn(
            "saved speaker unavailable",
            NVBroadcastWindow._meeting_recording_status(window, "meeting.mp4"),
        )

    def test_meeting_capture_start_failure_releases_failed_pipeline(self):
        import tempfile
        from pathlib import Path

        capture = mock.Mock()
        capture.start.side_effect = RuntimeError("source could not start")
        pipeline = mock.Mock(is_recording=False, recording_finalizing=False)
        transcriber = mock.Mock()
        transcriber.start.return_value = True
        app = SimpleNamespace(
            _video_pipeline=pipeline, _meeting_finalizing=False,
            _meeting_active=False, _window=None, _transcriber=transcriber,
            config=SimpleNamespace(audio=SimpleNamespace(
                mic_device="", speaker_device=""
            )),
        )
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "nvbroadcast.app.create_session",
            return_value=("session", Path(directory)),
        ), mock.patch(
            "nvbroadcast.app.MeetingAudioCapture", return_value=capture,
        ):
            self.assertTrue(NVBroadcastApp.start_meeting(app))

        capture.stop.assert_called_once_with()
        self.assertIsNone(app._meeting_capture)

    def test_sync_meeting_finalizer_does_not_transcribe_or_save_empty_wav(self):
        import tempfile
        from pathlib import Path

        segment = SimpleNamespace(text="hello", end_time=1.0)
        transcriber = mock.Mock()
        transcriber.stop.return_value = [segment]
        transcriber.get_full_transcript.return_value = "hello"
        summarizer = mock.Mock()
        summarizer.summarize.return_value = SimpleNamespace(
            title="Meeting", summary="hello"
        )
        summarizer.format_notes.return_value = "# Meeting"
        with tempfile.TemporaryDirectory() as directory:
            empty_wav = Path(directory) / "meeting_audio.wav"
            empty_wav.touch()
            app = SimpleNamespace(
                _meeting_active=True, _meeting_capture=None,
                _meeting_audio_path=str(empty_wav),
                _meeting_session_dir=Path(directory),
                _meeting_session_id="session", _meeting_video_path="meeting.mp4",
                _window=None, _transcriber=transcriber,
                _summarizer=summarizer, stop_recording=mock.Mock(),
            )
            with mock.patch("nvbroadcast.app.save_transcript", return_value="transcript.txt"), \
                 mock.patch("nvbroadcast.app.save_session") as save_session:
                NVBroadcastApp.stop_meeting(app)

        transcriber.transcribe_file.assert_not_called()
        self.assertEqual(save_session.call_args.args[0].audio_path, "")

    def test_async_meeting_finalizer_does_not_transcribe_or_save_empty_wav(self):
        import tempfile
        from pathlib import Path

        segment = SimpleNamespace(text="hello", end_time=1.0)
        transcriber = mock.Mock()
        transcriber.get_full_transcript.return_value = "hello"
        summarizer = mock.Mock()
        summarizer.summarize.return_value = SimpleNamespace(
            title="Meeting", summary="hello"
        )
        summarizer.format_notes.return_value = "# Meeting"
        app = SimpleNamespace(_transcriber=transcriber, _summarizer=summarizer)
        with tempfile.TemporaryDirectory() as directory:
            empty_wav = Path(directory) / "meeting_audio.wav"
            empty_wav.touch()
            with mock.patch("nvbroadcast.app.save_transcript", return_value="transcript.txt"), \
                 mock.patch("nvbroadcast.app.save_session") as save_session:
                NVBroadcastApp._finalize_meeting_outputs(
                    app, "session", Path(directory), str(empty_wav),
                    "meeting.mp4", [segment],
                )

        transcriber.transcribe_file.assert_not_called()
        self.assertEqual(save_session.call_args.args[0].audio_path, "")

    def test_missing_h264_encoder_is_reported_to_recording_ui(self):
        import tempfile
        from pathlib import Path

        pipeline = mock.Mock(is_recording=False, recording_finalizing=False)
        pipeline.start_recording.side_effect = RuntimeError(
            "No H.264 recording encoder is installed"
        )
        app = SimpleNamespace(
            _meeting_active=False, _meeting_finalizing=False,
            _video_pipeline=pipeline, _idle_active=False,
            config=SimpleNamespace(audio=SimpleNamespace(mic_device="selected-mic")),
        )
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            Path, "home", return_value=Path(directory)
        ):
            self.assertEqual(NVBroadcastApp.start_recording(app), "")
        self.assertEqual(app._recording_start_error, "H.264 encoder unavailable")
        pipeline.start_recording.assert_called_once()
        self.assertEqual(pipeline.start_recording.call_args.kwargs["mic_device"], "selected-mic")
        self.assertFalse(
            pipeline.start_recording.call_args.kwargs["wait_for_codecs"]
        )

    def test_unusable_h264_encoder_is_reported_to_meeting_ui(self):
        import tempfile
        from pathlib import Path

        pipeline = mock.Mock(is_recording=False, recording_finalizing=False)
        pipeline.start_recording.side_effect = RuntimeError(
            "No usable H.264 recording encoder is available"
        )
        app = SimpleNamespace(
            _meeting_finalizing=False,
            _video_pipeline=pipeline,
            config=SimpleNamespace(audio=SimpleNamespace(mic_device="selected-mic")),
        )
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "nvbroadcast.app.create_session",
            return_value=("session", Path(directory)),
        ):
            self.assertEqual(NVBroadcastApp.start_meeting(app), "")

        self.assertEqual(app._recording_start_error, "H.264 encoder unavailable")
        self.assertEqual(app._meeting_session_id, "")
        self.assertEqual(app._meeting_video_path, "")
        self.assertFalse(
            pipeline.start_recording.call_args.kwargs["wait_for_codecs"]
        )

    def test_codec_warmup_reports_temporary_status(self):
        message = NVBroadcastApp._recording_start_failure_message(
            RuntimeError("Recording codec check is still running"),
            "Recording could not start",
        )
        self.assertEqual(
            message, "Recording codecs are still preparing; try again shortly"
        )


if __name__ == "__main__":
    unittest.main()
