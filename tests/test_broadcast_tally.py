import unittest
from types import SimpleNamespace
from unittest import mock

from nvbroadcast.ui.window import NVBroadcastWindow


class BroadcastTallyTests(unittest.TestCase):
    """The tally follows the broadcast button, the one state every start and
    stop path updates."""

    @staticmethod
    def _window(label):
        window = SimpleNamespace(
            _stream_btn=mock.Mock(),
            _tally_lamp=mock.Mock(),
            _tally_label=mock.Mock(),
            _preview=mock.Mock(),
        )
        window._stream_btn.get_label.return_value = label
        window._sync_tally = NVBroadcastWindow._sync_tally.__get__(window)
        return window

    def test_stop_label_means_on_air(self):
        window = self._window("Stop Broadcast")

        window._sync_tally()

        window._tally_label.set_text.assert_called_once_with("On air")
        window._tally_lamp.add_css_class.assert_called_once_with("on-air")
        window._tally_label.add_css_class.assert_called_once_with("on-air")
        window._preview.set_on_air.assert_called_once_with(True)

    def test_start_label_means_off_air(self):
        window = self._window("Start Broadcast")

        window._sync_tally()

        window._tally_label.set_text.assert_called_once_with("Off air")
        window._tally_lamp.remove_css_class.assert_called_once_with("on-air")
        window._tally_label.remove_css_class.assert_called_once_with("on-air")
        window._tally_lamp.add_css_class.assert_not_called()
        window._preview.set_on_air.assert_called_once_with(False)


if __name__ == "__main__":
    unittest.main()
