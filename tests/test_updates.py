import os
import unittest
from unittest import mock

from nvbroadcast.core.config import AppConfig
from nvbroadcast.core.updates import (
    find_release_asset,
    is_newer_version,
    release_info_from_payload,
    resolve_update_target,
    should_check_for_updates,
)


class UpdateTests(unittest.TestCase):
    def test_version_comparison_handles_v_prefix(self):
        self.assertTrue(is_newer_version("1.0.3", "1.0.2"))
        self.assertFalse(is_newer_version("1.0.2", "1.0.2"))
        self.assertFalse(is_newer_version("1.0.1", "1.0.2"))

    def test_should_check_respects_interval(self):
        config = AppConfig()
        config.last_update_check = 1_000
        self.assertFalse(should_check_for_updates(config, now=1_100, interval_seconds=200))
        self.assertTrue(should_check_for_updates(config, now=1_300, interval_seconds=200))

    def test_should_check_respects_disable_flag(self):
        config = AppConfig(check_for_updates=False, last_update_check=0)
        self.assertFalse(should_check_for_updates(config, now=10_000))

    def test_release_payload_parsing(self):
        release = release_info_from_payload({
            "tag_name": "v1.0.2",
            "html_url": "https://github.com/Hkshoonya/nvidia-broadcast-linux/releases/tag/v1.0.2",
            "published_at": "2026-03-27T00:00:00Z",
            "assets": [
                {
                    "name": "NVBroadcast-1.0.2-1.pkg",
                    "browser_download_url": "https://example.invalid/NVBroadcast-1.0.2-1.pkg",
                }
            ],
        })
        self.assertEqual(release.version, "1.0.2")
        self.assertEqual(release.tag_name, "v1.0.2")
        self.assertIn("/releases/tag/v1.0.2", release.html_url)
        self.assertEqual(find_release_asset(release, ".pkg").name, "NVBroadcast-1.0.2-1.pkg")

    def test_resolve_update_target_prefers_snap_store_inside_snap(self):
        release = release_info_from_payload({
            "tag_name": "v1.1.3",
            "html_url": "https://github.com/Hkshoonya/nvidia-broadcast-linux/releases/tag/v1.1.3",
        })
        with mock.patch.dict(os.environ, {"SNAP": "/snap/nvbroadcast/current"}, clear=False):
            target = resolve_update_target(release)
        self.assertEqual(target.button_label, "Open Snap Update")
        self.assertIn("snapcraft.io/nvbroadcast", target.url)

    def test_resolve_update_target_does_not_offer_native_asset_in_flatpak(self):
        release = release_info_from_payload({
            "tag_name": "v1.5.3",
            "html_url": "https://github.com/Hkshoonya/nvidia-broadcast-linux/releases/tag/v1.5.3",
        })
        with mock.patch(
            "nvbroadcast.core.updates.running_in_flatpak", return_value=True
        ), mock.patch.dict(os.environ, {}, clear=True):
            target = resolve_update_target(release)

        self.assertEqual(target.button_label, "Open Release Notes")
        self.assertIn("Flatpak updates depend on your installation source", target.tooltip)
        self.assertEqual(target.url, release.html_url)

    @mock.patch("sys.platform", "darwin")
    def test_resolve_update_target_prefers_pkg_on_macos(self):
        release = release_info_from_payload({
            "tag_name": "v1.1.3",
            "html_url": "https://github.com/Hkshoonya/nvidia-broadcast-linux/releases/tag/v1.1.3",
            "assets": [
                {
                    "name": "NVBroadcast-1.1.3-1.pkg",
                    "browser_download_url": "https://example.invalid/NVBroadcast-1.1.3-1.pkg",
                }
            ],
        })
        with mock.patch.dict(os.environ, {}, clear=True):
            target = resolve_update_target(release)
        self.assertEqual(target.button_label, "Download macOS Update")
        self.assertTrue(target.url.endswith(".pkg"))



class UpdateCheckThreadingTests(unittest.TestCase):
    def test_worker_hands_the_result_to_the_main_loop_without_saving(self):
        from types import SimpleNamespace

        from nvbroadcast.app import NVBroadcastApp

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
        from types import SimpleNamespace

        from nvbroadcast.app import NVBroadcastApp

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
        from types import SimpleNamespace

        from nvbroadcast.app import NVBroadcastApp

        config = AppConfig(last_update_check=0)
        app = SimpleNamespace(config=config, _show_update_available=mock.Mock())
        with mock.patch("nvbroadcast.app.save_config") as save:
            NVBroadcastApp._finish_update_check(app, None)
        self.assertGreater(config.last_update_check, 0)
        app._show_update_available.assert_not_called()
        save.assert_called_once_with(config)


if __name__ == "__main__":
    unittest.main()
