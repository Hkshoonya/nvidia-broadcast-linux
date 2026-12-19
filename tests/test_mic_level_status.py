# NVIDIA Broadcast for Linux
# Licensed under GPL-3.0-or-later - see LICENSE file
"""Mic level label: say why the meter is empty (empty jack, no signal)."""

import json
import subprocess
import unittest
from unittest import mock

from nvbroadcast.audio import devices
from nvbroadcast.audio.level_monitor import NO_SIGNAL_AFTER_S, describe_level

MIC = "alsa_input.usb-Generic_USB_Audio-00.HiFi__Mic__source"


def _sources(availability):
    return json.dumps([
        {"name": "other.monitor", "active_port": None, "ports": []},
        {"name": MIC, "active_port": "[In] Mic",
         "ports": [{"name": "[In] Mic", "availability": availability}]},
    ])


def _run(stdout):
    def fake(cmd, **_kw):
        if cmd[:2] == ["pactl", "get-default-source"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=MIC + "\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")
    return fake


class PlugStateTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(devices, "IS_MACOS", False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_empty_jack_is_unplugged(self):
        with mock.patch.object(devices.subprocess, "run", side_effect=_run(_sources("not available"))):
            self.assertEqual(devices.source_plug_state(MIC), "unplugged")

    def test_used_jack_is_plugged(self):
        with mock.patch.object(devices.subprocess, "run", side_effect=_run(_sources("available"))):
            self.assertEqual(devices.source_plug_state(MIC), "plugged")

    def test_unknown_availability_is_unknown(self):
        with mock.patch.object(devices.subprocess, "run", side_effect=_run(_sources("availability unknown"))):
            self.assertEqual(devices.source_plug_state(MIC), "")

    def test_empty_setting_uses_default_source(self):
        with mock.patch.object(devices.subprocess, "run", side_effect=_run(_sources("not available"))):
            self.assertEqual(devices.source_plug_state(""), "unplugged")

    def test_source_without_ports_is_unknown(self):
        with mock.patch.object(devices.subprocess, "run", side_effect=_run(_sources("not available"))):
            self.assertEqual(devices.source_plug_state("other.monitor"), "")

    def test_pactl_missing_is_unknown(self):
        with mock.patch.object(devices.subprocess, "run", side_effect=FileNotFoundError):
            self.assertEqual(devices.source_plug_state(MIC), "")

    def test_bad_json_is_unknown(self):
        with mock.patch.object(devices.subprocess, "run", side_effect=_run("not json")):
            self.assertEqual(devices.source_plug_state(MIC), "")

    def test_macos_is_unknown(self):
        with mock.patch.object(devices, "IS_MACOS", True), \
                mock.patch.object(devices.subprocess, "run") as run:
            self.assertEqual(devices.source_plug_state(MIC), "")
            run.assert_not_called()


class DescribeLevelTests(unittest.TestCase):
    def test_unplugged_wins(self):
        self.assertEqual(describe_level(-12.0, "unplugged", 0.0), "Not plugged in")
        self.assertEqual(describe_level(None, "unplugged", 0.0), "Not plugged in")

    def test_not_monitoring(self):
        self.assertEqual(describe_level(None, "", 0.0), "Off")

    def test_level_shown_in_db(self):
        self.assertEqual(describe_level(-23.4, "plugged", 0.0), "-23 dB")

    def test_short_silence_still_shows_db(self):
        self.assertEqual(describe_level(-60.0, "plugged", NO_SIGNAL_AFTER_S - 1), "-60 dB")

    def test_long_silence_is_no_signal(self):
        self.assertEqual(describe_level(-60.0, "", NO_SIGNAL_AFTER_S), "No signal")


if __name__ == "__main__":
    unittest.main()
