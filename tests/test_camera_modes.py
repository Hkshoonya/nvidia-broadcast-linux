import subprocess
import unittest
from unittest import mock

from nvbroadcast.video.virtual_camera import (
    camera_capture_candidates,
    camera_mode_candidates,
    clear_camera_probe_cache,
    list_camera_devices,
    list_camera_format_modes,
    list_camera_modes,
    resolve_camera_device,
    select_camera_mode,
    select_camera_capture_format,
)


class CameraModesTests(unittest.TestCase):
    def setUp(self):
        clear_camera_probe_cache()

    def tearDown(self):
        clear_camera_probe_cache()

    def test_list_camera_modes_returns_empty_on_timeout(self):
        with mock.patch("nvbroadcast.video.virtual_camera.subprocess.run", side_effect=subprocess.TimeoutExpired("v4l2-ctl", 3)):
            self.assertEqual(list_camera_modes("/dev/video99"), [])

    def test_resolve_camera_device_returns_empty_when_none_are_usable(self):
        with mock.patch(
            "nvbroadcast.video.virtual_camera.IS_MACOS", False
        ), mock.patch(
            "nvbroadcast.video.virtual_camera.is_usable_camera_device",
            return_value=False,
        ), mock.patch(
            "nvbroadcast.video.virtual_camera.list_camera_devices",
            return_value=[],
        ):
            self.assertIsNone(resolve_camera_device("/dev/video0"))

    def test_list_camera_modes_is_cached(self):
        output = """
ioctl: VIDIOC_ENUM_FMT
        Type: Video Capture
        [0]: 'MJPG' (Motion-JPEG, compressed)
                Size: Discrete 1280x720
                        Interval: Discrete 0.033s (30.000 fps)
"""
        run_result = mock.Mock(returncode=0, stdout=output)
        with mock.patch("nvbroadcast.video.virtual_camera.subprocess.run", return_value=run_result) as run:
            first = list_camera_modes("/dev/video0")
            second = list_camera_modes("/dev/video0")

        self.assertEqual(first, second)
        self.assertEqual(run.call_count, 1)

    def test_clear_camera_probe_cache_refreshes_all_cached_probe_results(self):
        import nvbroadcast.video.virtual_camera as virtual_camera

        format_outputs = iter([
            """
ioctl: VIDIOC_ENUM_FMT
        Type: Video Capture
        [0]: 'YUYV' (YUYV 4:2:2)
                Size: Discrete 640x480
                        Interval: Discrete 0.033s (30.000 fps)
""",
            """
ioctl: VIDIOC_ENUM_FMT
        Type: Video Capture
        [0]: 'MJPG' (Motion-JPEG, compressed)
                Size: Discrete 1280x720
                        Interval: Discrete 0.017s (60.000 fps)
""",
        ])
        info_outputs = iter(["Card type: Camera A", "Card type: Camera B"])

        def fake_run(args, **_kwargs):
            if args == ["v4l2-ctl", "-d", "/dev/video0", "--list-formats-ext"]:
                return mock.Mock(returncode=0, stdout=next(format_outputs))
            if args == ["v4l2-ctl", "-D", "-d", "/dev/video0"]:
                return mock.Mock(returncode=0, stdout=next(info_outputs))
            raise AssertionError(f"Unexpected command: {args}")

        with mock.patch(
            "nvbroadcast.video.virtual_camera.subprocess.run",
            side_effect=fake_run,
        ) as run:
            first_modes = list_camera_modes("/dev/video0")
            first_info = virtual_camera._get_v4l2_device_info("/dev/video0")
            self.assertEqual(list_camera_modes("/dev/video0"), first_modes)
            self.assertEqual(
                virtual_camera._get_v4l2_device_info("/dev/video0"),
                first_info,
            )

            clear_camera_probe_cache()

            self.assertEqual(
                list_camera_modes("/dev/video0"),
                [{"width": 1280, "height": 720, "fps": [60]}],
            )
            self.assertEqual(
                virtual_camera._get_v4l2_device_info("/dev/video0"),
                "Card type: Camera B",
            )

        self.assertEqual(first_modes, [{"width": 640, "height": 480, "fps": [30]}])
        self.assertEqual(first_info, "Card type: Camera A")
        self.assertEqual(run.call_count, 4)

    def test_clear_camera_probe_cache_allows_late_device_discovery(self):
        list_output = """
USB Camera:
        /dev/video0
"""
        device_info = """
Driver Info:
        Card type        : USB Camera
Device Caps     : 0x04200001
        Video Capture
        Streaming
"""
        format_info = """
ioctl: VIDIOC_ENUM_FMT
        Type: Video Capture
        [0]: 'YUYV' (YUYV 4:2:2)
                Size: Discrete 640x480
                        Interval: Discrete 0.033s (30.000 fps)
"""
        camera_ready = False

        def fake_run(args, **_kwargs):
            if args == ["v4l2-ctl", "--list-devices"]:
                return mock.Mock(returncode=0, stdout=list_output)
            if args == ["v4l2-ctl", "-D", "-d", "/dev/video0"]:
                return mock.Mock(
                    returncode=0 if camera_ready else 1,
                    stdout=device_info if camera_ready else "",
                )
            if args == ["v4l2-ctl", "-d", "/dev/video0", "--list-formats-ext"]:
                return mock.Mock(
                    returncode=0 if camera_ready else 1,
                    stdout=format_info if camera_ready else "",
                )
            raise AssertionError(f"Unexpected command: {args}")

        with mock.patch(
            "nvbroadcast.video.virtual_camera.subprocess.run",
            side_effect=fake_run,
        ):
            self.assertEqual(list_camera_devices(), [])

            camera_ready = True
            self.assertEqual(list_camera_devices(), [])

            clear_camera_probe_cache()
            self.assertEqual(
                list_camera_devices(),
                [{"name": "USB Camera", "device": "/dev/video0"}],
            )

    def test_list_camera_devices_returns_empty_on_timeout(self):
        with mock.patch(
            "nvbroadcast.video.virtual_camera.IS_MACOS",
            False,
        ), mock.patch(
            "nvbroadcast.video.virtual_camera.subprocess.run",
            side_effect=subprocess.TimeoutExpired("v4l2-ctl", 3),
        ) as run:
            self.assertEqual(list_camera_devices(), [])

        run.assert_called_once_with(
            ["v4l2-ctl", "--list-devices"],
            capture_output=True,
            text=True,
            timeout=3,
        )

    def test_list_camera_devices_recovers_after_late_default_node_failure(self):
        listing = (
            "USB Camera (usb:test):\n"
            "\t/dev/video3\n"
            "\t/dev/video2 <- /dev/video4\n\n"
            "NV Broadcast (platform:v4l2loopback-010):\n"
            "\t/dev/video10\n"
        )
        info = {
            "/dev/video3": "Device Caps : 0x04800000\n\tMetadata Capture\n",
            "/dev/video2": "Device Caps : 0x04000001\n\tVideo Capture\n",
        }

        def run(args, **_kwargs):
            if args == ["v4l2-ctl", "--list-devices"]:
                return subprocess.CompletedProcess(
                    args, 1, listing, "Cannot open device /dev/video0, exiting.\n"
                )
            if args[:3] == ["v4l2-ctl", "-D", "-d"]:
                return subprocess.CompletedProcess(args, 0, info[args[3]], "")
            if args == ["v4l2-ctl", "-d", "/dev/video2", "--list-formats-ext"]:
                return subprocess.CompletedProcess(args, 1, "", "")
            raise AssertionError(f"Unexpected command: {args}")

        with mock.patch("nvbroadcast.video.virtual_camera.subprocess.run", side_effect=run):
            self.assertEqual(
                list_camera_devices(),
                [{"name": "USB Camera (usb:test)", "device": "/dev/video2"}],
            )

    def test_list_camera_devices_ignores_invalid_partial_output(self):
        valid_listing = "USB Camera:\n\t/dev/video2\n"
        default_error = "Cannot open device /dev/video0, exiting.\n"
        cases = (
            (1, "", default_error),
            (1, "garbled text\n\t/dev/video2\n", default_error),
            (1, "USB Camera:\n\t/dev/video2/../other\n", default_error),
            (1, valid_listing, "Unexpected command failure\n"),
            (-15, valid_listing, default_error),
        )

        for returncode, stdout, stderr in cases:
            with self.subTest(returncode=returncode, stdout=stdout, stderr=stderr), mock.patch(
                "nvbroadcast.video.virtual_camera.subprocess.run",
                return_value=subprocess.CompletedProcess(
                    ["v4l2-ctl", "--list-devices"], returncode, stdout, stderr
                ),
            ) as run:
                self.assertEqual(list_camera_devices(), [])
                run.assert_called_once()

    def test_list_camera_modes_includes_raw_only_modes(self):
        output = """
ioctl: VIDIOC_ENUM_FMT
        Type: Video Capture
        [0]: 'YUYV' (YUYV 4:2:2)
                Size: Discrete 640x480
                        Interval: Discrete 0.033s (30.000 fps)
        [1]: 'MJPG' (Motion-JPEG, compressed)
                Size: Discrete 1280x720
                        Interval: Discrete 0.033s (30.000 fps)
"""
        run_result = mock.Mock(returncode=0, stdout=output)
        with mock.patch("nvbroadcast.video.virtual_camera.subprocess.run", return_value=run_result):
            self.assertEqual(
                list_camera_format_modes("/dev/video0"),
                [
                    {"format": "YUYV", "width": 640, "height": 480, "fps": [30]},
                    {"format": "MJPG", "width": 1280, "height": 720, "fps": [30]},
                ],
            )
            self.assertEqual(
                list_camera_modes("/dev/video0"),
                [
                    {"width": 640, "height": 480, "fps": [30]},
                    {"width": 1280, "height": 720, "fps": [30]},
                ],
            )

    def test_select_camera_capture_format_falls_back_to_raw(self):
        output = """
ioctl: VIDIOC_ENUM_FMT
        Type: Video Capture
        [0]: 'YUYV' (YUYV 4:2:2)
                Size: Discrete 640x480
                        Interval: Discrete 0.033s (30.000 fps)
"""
        run_result = mock.Mock(returncode=0, stdout=output)
        with mock.patch("nvbroadcast.video.virtual_camera.subprocess.run", return_value=run_result):
            self.assertEqual(
                select_camera_capture_format("/dev/video0", 640, 480, 30),
                "raw",
            )

    def test_select_camera_capture_format_prefers_mjpeg_when_available(self):
        output = """
ioctl: VIDIOC_ENUM_FMT
        Type: Video Capture
        [0]: 'YUYV' (YUYV 4:2:2)
                Size: Discrete 1280x720
                        Interval: Discrete 0.033s (30.000 fps)
        [1]: 'MJPG' (Motion-JPEG, compressed)
                Size: Discrete 1280x720
                        Interval: Discrete 0.033s (30.000 fps)
"""
        run_result = mock.Mock(returncode=0, stdout=output)
        with mock.patch("nvbroadcast.video.virtual_camera.subprocess.run", return_value=run_result):
            self.assertEqual(
                select_camera_capture_format("/dev/video0", 1280, 720, 30),
                "mjpeg",
            )

    def test_camera_capture_candidates_keep_exact_geometry(self):
        output = """
ioctl: VIDIOC_ENUM_FMT
        Type: Video Capture
        [0]: 'MJPG' (Motion-JPEG, compressed)
                Size: Discrete 640x360
                        Interval: Discrete 0.033s (30.000 fps)
        [1]: 'YUYV' (YUYV 4:2:2)
                Size: Discrete 640x360
                        Interval: Discrete 0.033s (30.000 fps)
        [2]: 'MJPG' (Motion-JPEG, compressed)
                Size: Discrete 1280x720
                        Interval: Discrete 0.033s (30.000 fps)
"""
        run_result = mock.Mock(returncode=0, stdout=output)
        with mock.patch(
            "nvbroadcast.video.virtual_camera.subprocess.run",
            return_value=run_result,
        ):
            candidates = camera_capture_candidates(
                "/dev/video0", 640, 360, 30
            )

        self.assertEqual(candidates, [
            {"format": "mjpeg", "width": 640, "height": 360, "fps": 30},
            {"format": "raw", "width": 640, "height": 360, "fps": 30},
        ])

    def test_camera_mode_candidates_step_down_from_high_fps_phone_mode(self):
        output = """
ioctl: VIDIOC_ENUM_FMT
        Type: Video Capture
        [0]: 'MJPG' (Motion-JPEG, compressed)
                Size: Discrete 1280x720
                        Interval: Discrete 0.033s (30.000 fps)
        [1]: 'YUYV' (YUYV 4:2:2)
                Size: Discrete 640x480
                        Interval: Discrete 0.033s (30.000 fps)
"""
        run_result = mock.Mock(returncode=0, stdout=output)
        with mock.patch("nvbroadcast.video.virtual_camera.subprocess.run", return_value=run_result):
            candidates = camera_mode_candidates("/dev/video0", 1280, 720, 60)

        self.assertEqual(
            candidates[:2],
            [
                {"format": "mjpeg", "width": 1280, "height": 720, "fps": 30},
                {"format": "raw", "width": 640, "height": 480, "fps": 30},
            ],
        )
        self.assertEqual(
            select_camera_mode("/dev/video0", 1280, 720, 60),
            {"format": "mjpeg", "width": 1280, "height": 720, "fps": 30},
        )

    def test_camera_mode_candidates_parse_stepwise_phone_webcam_modes(self):
        output = """
ioctl: VIDIOC_ENUM_FMT
        Type: Video Capture
        [0]: 'MJPG' (Motion-JPEG, compressed)
                Size: Stepwise 320x240 - 1920x1080 with step 2/2
                        Interval: Stepwise 0.016s - 0.067s with step 0.001s
"""
        run_result = mock.Mock(returncode=0, stdout=output)
        with mock.patch("nvbroadcast.video.virtual_camera.subprocess.run", return_value=run_result):
            modes = list_camera_format_modes("/dev/video0")
            candidates = camera_mode_candidates("/dev/video0", 1280, 720, 60)

        self.assertIn(
            {"format": "MJPG", "width": 1280, "height": 720, "fps": [15, 24, 25, 30, 60, 62]},
            modes,
        )
        self.assertEqual(
            candidates[0],
            {"format": "mjpeg", "width": 1280, "height": 720, "fps": 60},
        )

    def test_list_camera_devices_skips_metadata_and_loopback_nodes(self):
        list_output = """
Dual Webcam:
        /dev/video0
        /dev/video1

NVIDIA Broadcast (platform:v4l2loopback-010):
        /dev/video10
"""
        info_by_device = {
            "/dev/video0": """
Driver Info:
        Card type        : Dual Webcam Metadata
Device Caps     : 0x04a00000
        Metadata Capture
        Streaming
""",
            "/dev/video1": """
Driver Info:
        Card type        : Dual Webcam
Device Caps     : 0x04200001
        Video Capture
        Streaming
""",
        }
        formats_by_device = {
            "/dev/video1": """
ioctl: VIDIOC_ENUM_FMT
        Type: Video Capture
        [0]: 'YUYV' (YUYV 4:2:2)
                Size: Discrete 640x480
                        Interval: Discrete 0.033s (30.000 fps)
"""
        }

        def fake_run(args, **_kwargs):
            if args == ["v4l2-ctl", "--list-devices"]:
                return mock.Mock(returncode=0, stdout=list_output)
            if args[:3] == ["v4l2-ctl", "-D", "-d"]:
                return mock.Mock(returncode=0, stdout=info_by_device.get(args[3], ""))
            if len(args) == 4 and args[0:2] == ["v4l2-ctl", "-d"]:
                return mock.Mock(returncode=0, stdout=formats_by_device.get(args[2], ""))
            raise AssertionError(f"Unexpected command: {args}")

        with mock.patch("nvbroadcast.video.virtual_camera.subprocess.run", side_effect=fake_run):
            self.assertEqual(
                list_camera_devices(),
                [{"name": "Dual Webcam", "device": "/dev/video1"}],
            )

    def test_list_camera_devices_keeps_capture_node_when_formats_probe_fails(self):
        list_output = """
USB Camera:
        /dev/video2
"""
        device_info = """
Driver Info:
        Card type        : USB Camera
Device Caps     : 0x04200001
        Video Capture
        Streaming
"""

        def fake_run(args, **_kwargs):
            if args == ["v4l2-ctl", "--list-devices"]:
                return mock.Mock(returncode=0, stdout=list_output)
            if args[:3] == ["v4l2-ctl", "-D", "-d"]:
                return mock.Mock(returncode=0, stdout=device_info)
            if len(args) == 4 and args[0:2] == ["v4l2-ctl", "-d"]:
                return mock.Mock(returncode=1, stdout="")
            raise AssertionError(f"Unexpected command: {args}")

        with mock.patch("nvbroadcast.video.virtual_camera.subprocess.run", side_effect=fake_run):
            self.assertEqual(
                list_camera_devices(),
                [{"name": "USB Camera", "device": "/dev/video2"}],
            )


if __name__ == "__main__":
    unittest.main()
