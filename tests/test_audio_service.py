import base64
import itertools
import json
import os
import socket
import struct
import unittest
from unittest import mock

from nvbroadcast.audio import service


class AudioServiceTests(unittest.TestCase):
    def test_live_control_uses_latest_valid_intensity_and_ignores_bad_packets(self):
        sender, receiver = socket.socketpair(type=socket.SOCK_DGRAM)
        with sender, receiver:
            for value in (0.15, 0.35, float("nan"), float("inf"), -0.1, 1.1):
                sender.send(struct.pack("!d", value))
            sender.send(b"short")
            sender.send(struct.pack("!d", 0.9) + b"extra")
            self.assertEqual(service._read_intensity(receiver), 0.35)
            self.assertIsNone(service._read_intensity(receiver))

    def test_service_stops_when_parent_pid_changes(self):
        state = base64.urlsafe_b64encode(
            json.dumps({"sample_rate": 48000}).encode("utf-8")
        ).decode("ascii")
        fake_pipeline = mock.Mock()
        fake_pipeline._running = True
        fake_pipeline.uses_pulse_transport = False

        fake_event = mock.Mock()
        fake_event.wait.return_value = False
        fake_event.is_set.return_value = False

        with mock.patch("nvbroadcast.audio.service._build_pipeline", return_value=fake_pipeline), \
             mock.patch("nvbroadcast.audio.service.threading.Event", return_value=fake_event), \
             mock.patch("nvbroadcast.audio.service.os.getppid", side_effect=[123, 123, 999]):
            rc = service.main(["--state-b64", state, "--parent-pid", "123"])

        self.assertEqual(rc, 0)
        fake_pipeline.start.assert_called_once_with()
        fake_pipeline.stop.assert_called_once_with()

    def test_recovery_waits_for_the_selected_input_before_rebuilding(self):
        state = base64.urlsafe_b64encode(
            json.dumps({"mic_device": "physical-microphone"}).encode()
        ).decode()
        pipeline = mock.Mock()
        pipeline.uses_pulse_transport = True
        pipeline.start.side_effect = lambda: setattr(pipeline, "_running", True)
        pipeline.stop.side_effect = lambda: setattr(pipeline, "_running", False)
        pipeline.pulse_transport_failed.side_effect = [False, True, False]
        pipeline.pulse_transport_ready.return_value = True
        event = mock.Mock()
        event.is_set.return_value = False
        event.wait.side_effect = [False, False, False, True]
        sender, receiver = socket.socketpair(type=socket.SOCK_DGRAM)
        with sender, receiver:
            sender.send(struct.pack("!d", 0.45))
            descriptor = receiver.detach()
            os.set_inheritable(descriptor, True)

            def build_pipeline(_state):
                self.assertFalse(os.get_inheritable(descriptor))
                return pipeline

            with mock.patch.object(service, "_build_pipeline", side_effect=build_pipeline), \
                 mock.patch.object(service.threading, "Event", return_value=event), \
                 mock.patch.object(service.time, "monotonic", side_effect=itertools.count()), \
                 mock.patch.object(service, "pulse_capture_source_available", side_effect=[False, True]) as available, \
                 mock.patch.object(service, "create_virtual_mic", return_value=True) as create:
                rc = service.main(["--state-b64", state, "--intensity-fd", str(descriptor)])

        self.assertEqual(rc, 0)
        self.assertEqual(pipeline.effects.intensity, 0.45)
        with self.assertRaises(OSError):
            os.fstat(descriptor)
        self.assertEqual(available.call_args_list, [mock.call("physical-microphone")] * 2)
        create.assert_called_once_with(should_continue=mock.ANY)
        pipeline.build.assert_called_once_with()
        self.assertEqual(pipeline.start.call_count, 2)

    def test_recovery_does_not_start_playback_after_cancellation(self):
        state = base64.urlsafe_b64encode(b"{}").decode()
        pipeline = mock.Mock()
        pipeline.uses_pulse_transport = True
        pipeline.start.side_effect = lambda: setattr(pipeline, "_running", True)
        pipeline.stop.side_effect = lambda: setattr(pipeline, "_running", False)
        pipeline.pulse_transport_failed.side_effect = [False, True]
        pipeline.pulse_transport_ready.return_value = True
        event = mock.Mock()
        event.is_set.return_value = False
        event.wait.side_effect = [False, False, True]

        def cancel_during_create(*, should_continue):
            event.is_set.return_value = True
            self.assertFalse(should_continue())
            return True

        with mock.patch.object(service, "_build_pipeline", return_value=pipeline), \
             mock.patch.object(service.threading, "Event", return_value=event), \
             mock.patch.object(service.time, "monotonic", side_effect=itertools.count()), \
             mock.patch.object(service, "pulse_capture_source_available", return_value=True), \
             mock.patch.object(service, "create_virtual_mic", side_effect=cancel_during_create):
            rc = service.main(["--state-b64", state])

        self.assertEqual(rc, 0)
        pipeline.build.assert_not_called()
        pipeline.start.assert_called_once_with()

    def test_startup_does_not_start_playback_when_cancelled_during_build(self):
        pipeline = mock.Mock()
        event = mock.Mock()
        event.is_set.return_value = True

        with mock.patch.object(service, "_build_pipeline", return_value=pipeline), \
             mock.patch.object(service.threading, "Event", return_value=event):
            rc = service.main(["--state-b64", base64.urlsafe_b64encode(b"{}").decode()])

        self.assertEqual(rc, 0)
        pipeline.start.assert_not_called()
        pipeline.stop.assert_called_once_with()

    def test_pulse_helper_retries_when_initial_start_fails(self):
        pipeline = mock.Mock()
        pipeline.uses_pulse_transport = True
        pipeline.pulse_transport_failed.return_value = False
        pipeline.pulse_transport_ready.return_value = True
        start_results = iter((False, True))
        pipeline.start.side_effect = lambda: setattr(pipeline, "_running", next(start_results))
        pipeline.stop.side_effect = lambda: setattr(pipeline, "_running", False)
        event = mock.Mock()
        event.is_set.return_value = False
        event.wait.side_effect = [False, True]

        with mock.patch.object(service, "_build_pipeline", return_value=pipeline), \
             mock.patch.object(service.threading, "Event", return_value=event), \
             mock.patch.object(service.time, "monotonic", side_effect=itertools.count()), \
             mock.patch.object(service, "pulse_capture_source_available", return_value=True), \
             mock.patch.object(service, "create_virtual_mic", return_value=True):
            rc = service.main(["--state-b64", base64.urlsafe_b64encode(b"{}").decode()])

        self.assertEqual(rc, 0)
        pipeline.build.assert_called_once_with()
        self.assertEqual(pipeline.start.call_count, 2)

    def test_pulse_start_requires_ready_capture_before_deadline(self):
        pipeline = mock.Mock()
        pipeline._running = True
        pipeline.uses_pulse_transport = True
        pipeline.pulse_transport_failed.return_value = False
        pipeline.pulse_transport_ready.return_value = False
        event = mock.Mock()
        event.wait.return_value = False

        with mock.patch.object(service.time, "monotonic", side_effect=[0, 1, 4]):
            self.assertFalse(service._start_ready(pipeline, event, lambda: True))

        pipeline.start.assert_called_once_with()
        event.wait.assert_called_once_with(0.2)

    def test_numeric_pulse_selection_received_by_helper_fails_closed(self):
        pipeline = mock.Mock()
        pipeline.uses_pulse_transport = True
        state = base64.urlsafe_b64encode(b'{"mic_device": "55"}').decode()
        with mock.patch.object(service, "_build_pipeline", return_value=pipeline), \
             mock.patch.object(service, "create_virtual_mic") as create:
            rc = service.main(["--state-b64", state])

        self.assertEqual(rc, 1)
        create.assert_not_called()
        pipeline.start.assert_not_called()

    def test_service_surfaces_build_failure_instead_of_retrying_it(self):
        state = base64.urlsafe_b64encode(b"{}").decode()
        with mock.patch.object(service, "_build_pipeline", side_effect=RuntimeError("Missing source plugin")), \
             mock.patch.object(service.sys, "stderr") as stderr:
            rc = service.main(["--state-b64", state])

        self.assertEqual(rc, 1)
        stderr.write.assert_any_call("[NV Broadcast] Audio helper could not build capture: Missing source plugin")


if __name__ == "__main__":
    unittest.main()
