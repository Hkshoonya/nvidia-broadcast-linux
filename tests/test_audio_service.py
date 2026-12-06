import base64
import json
import unittest
from unittest import mock

from nvbroadcast.audio import service


class AudioServiceTests(unittest.TestCase):
    def test_service_stops_when_parent_pid_changes(self):
        state = base64.urlsafe_b64encode(
            json.dumps({"sample_rate": 48000}).encode("utf-8")
        ).decode("ascii")
        fake_pipeline = mock.Mock()
        fake_pipeline._running = True

        fake_event = mock.Mock()
        fake_event.wait.return_value = False

        with mock.patch("nvbroadcast.audio.service._build_pipeline", return_value=fake_pipeline), \
             mock.patch("nvbroadcast.audio.service.threading.Event", return_value=fake_event), \
             mock.patch("nvbroadcast.audio.service.os.getppid", return_value=999):
            rc = service.main(["--state-b64", state, "--parent-pid", "123"])

        self.assertEqual(rc, 0)
        fake_pipeline.start.assert_called_once_with()
        fake_pipeline.stop.assert_called_once_with()

    def test_recovery_waits_for_the_selected_input_before_rebuilding(self):
        state = base64.urlsafe_b64encode(
            json.dumps({"mic_device": "physical-microphone"}).encode()
        ).decode()
        pipeline = mock.Mock()
        pipeline.start.side_effect = lambda: setattr(pipeline, "_running", True)
        pipeline.stop.side_effect = lambda: setattr(pipeline, "_running", False)
        pipeline.pulse_transport_failed.return_value = True
        event = mock.Mock()
        event.is_set.return_value = False
        event.wait.side_effect = [False, False, False, True]
        with mock.patch.object(service, "_build_pipeline", return_value=pipeline), \
             mock.patch.object(service.threading, "Event", return_value=event), \
             mock.patch.object(service.time, "monotonic", side_effect=[10, 11, 11, 13]), \
             mock.patch.object(service, "pulse_capture_source_available", side_effect=[False, True]) as available, \
             mock.patch.object(service, "create_virtual_mic", return_value=True) as create:
            rc = service.main(["--state-b64", state])

        self.assertEqual(rc, 0)
        self.assertEqual(available.call_args_list, [mock.call("physical-microphone")] * 2)
        create.assert_called_once_with(should_continue=mock.ANY)
        pipeline.build.assert_called_once_with()
        self.assertEqual(pipeline.start.call_count, 2)

    def test_recovery_does_not_start_playback_after_cancellation(self):
        state = base64.urlsafe_b64encode(b"{}").decode()
        pipeline = mock.Mock()
        pipeline.start.side_effect = lambda: setattr(pipeline, "_running", True)
        pipeline.stop.side_effect = lambda: setattr(pipeline, "_running", False)
        pipeline.pulse_transport_failed.return_value = True
        event = mock.Mock()
        event.is_set.return_value = False
        event.wait.side_effect = [False, False, True]

        def cancel_during_create(*, should_continue):
            event.is_set.return_value = True
            self.assertFalse(should_continue())
            return True

        with mock.patch.object(service, "_build_pipeline", return_value=pipeline), \
             mock.patch.object(service.threading, "Event", return_value=event), \
             mock.patch.object(service.time, "monotonic", side_effect=[10, 11]), \
             mock.patch.object(service, "pulse_capture_source_available", return_value=True), \
             mock.patch.object(service, "create_virtual_mic", side_effect=cancel_during_create):
            rc = service.main(["--state-b64", state])

        self.assertEqual(rc, 0)
        pipeline.build.assert_not_called()
        pipeline.start.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
