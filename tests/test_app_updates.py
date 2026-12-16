import unittest
from types import SimpleNamespace
from unittest import mock

from nvbroadcast.app import NVBroadcastApp
from nvbroadcast.core.config import AppConfig
from nvbroadcast.core.updates import release_info_from_payload


class UpdateCheckThreadingTests(unittest.TestCase):
    def test_worker_hands_the_result_to_the_main_loop_without_saving(self):
        app = SimpleNamespace(
            config=AppConfig(last_update_check=0),
            _window=object(),
            _finish_update_check=mock.Mock(),
        )
        release = object()
        with mock.patch(
            "nvbroadcast.app.fetch_latest_release", return_value=release
        ), mock.patch("nvbroadcast.app.threading.Thread") as thread_cls, mock.patch(
            "nvbroadcast.app.GLib.idle_add"
        ) as idle_add, mock.patch("nvbroadcast.app.save_config") as save:
            NVBroadcastApp._maybe_check_for_updates(app)
            thread_cls.call_args.kwargs["target"]()

        save.assert_not_called()
        self.assertEqual(app.config.last_update_check, 0)
        idle_add.assert_called_once_with(app._finish_update_check, release)

    def test_finish_update_check_records_announces_once_and_saves(self):
        config = AppConfig(last_update_check=0)
        app = SimpleNamespace(
            config=config,
            _update_release=None,
            _show_update_available=mock.Mock(),
        )
        release = release_info_from_payload({
            "tag_name": "v99.0.0",
            "html_url": "https://github.com/Hkshoonya/nvidia-broadcast-linux/releases/tag/v99.0.0",
        })

        with mock.patch("nvbroadcast.app.save_config") as save:
            self.assertFalse(NVBroadcastApp._finish_update_check(app, release))
            self.assertFalse(NVBroadcastApp._finish_update_check(app, release))

        self.assertGreater(config.last_update_check, 0)
        self.assertEqual(config.last_notified_version, "99.0.0")
        self.assertIs(app._update_release, release)
        announce_flags = [
            call.args[-1] for call in app._show_update_available.call_args_list
        ]
        self.assertEqual(announce_flags, [True, False])
        self.assertEqual(save.call_count, 2)

    def test_finish_update_check_saves_check_time_without_release(self):
        config = AppConfig(last_update_check=0)
        app = SimpleNamespace(config=config, _show_update_available=mock.Mock())
        with mock.patch("nvbroadcast.app.save_config") as save:
            NVBroadcastApp._finish_update_check(app, None)
        self.assertGreater(config.last_update_check, 0)
        app._show_update_available.assert_not_called()
        save.assert_called_once_with(config)


if __name__ == "__main__":
    unittest.main()
