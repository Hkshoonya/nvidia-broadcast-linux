import unittest
from types import SimpleNamespace
from unittest.mock import patch

from nvbroadcast.video.perf_monitor import PerfMonitor


class PerfMonitorTests(unittest.TestCase):
    def test_format_status_reports_selected_gpu(self):
        monitor = PerfMonitor(gpu_index=2)
        monitor._fps = 17.4
        monitor._gpu_util = 55
        monitor._vram_used = 2048
        monitor._vram_total = 8192
        monitor._gpu_temp = 64

        status = monitor.format_status()

        self.assertIn("17 fps", status)
        self.assertIn("GPU 2 55%", status)
        self.assertIn("VRAM 2048MB/8192MB", status)
        self.assertIn("64°C", status)

    def test_poll_gpu_uses_selected_gpu_index(self):
        monitor = PerfMonitor(gpu_index=3)
        monitor._running = True
        commands = []

        def fake_run(cmd, capture_output, text, timeout):
            commands.append(cmd)
            return SimpleNamespace(stdout="12, 345, 6789, 55\n")

        def fake_sleep(_seconds):
            monitor._running = False

        with patch("nvbroadcast.video.perf_monitor.subprocess.run", side_effect=fake_run):
            with patch("nvbroadcast.video.perf_monitor.time.sleep", side_effect=fake_sleep):
                monitor._poll_gpu()

        self.assertEqual(len(commands), 1)
        self.assertIn("--id=3", commands[0])
        self.assertEqual(monitor.gpu_util, 12)
        self.assertEqual(monitor.vram_used_mb, 345)
        self.assertEqual(monitor.vram_total_mb, 6789)
        self.assertEqual(monitor.gpu_temp, 55)


    def test_fps_drops_to_zero_when_frames_stop(self):
        monitor = PerfMonitor()
        clock = [10.0]
        with patch(
            "nvbroadcast.video.perf_monitor.time.monotonic",
            side_effect=lambda: clock[0],
        ):
            monitor._last_fps_time = clock[0]
            for _ in range(30):
                clock[0] += 1 / 30
                monitor.tick()
            self.assertAlmostEqual(monitor.fps, 30.0, delta=1.0)
            clock[0] += PerfMonitor.STALE_AFTER_SECONDS + 0.1
            self.assertEqual(monitor.fps, 0.0)
            self.assertTrue(monitor.format_status().startswith("0 fps"))

    def test_rate_after_a_gap_is_not_averaged_over_the_gap(self):
        monitor = PerfMonitor()
        clock = [10.0]
        with patch(
            "nvbroadcast.video.perf_monitor.time.monotonic",
            side_effect=lambda: clock[0],
        ):
            monitor._last_fps_time = clock[0]
            for _ in range(30):
                clock[0] += 1 / 30
                monitor.tick()
            self.assertAlmostEqual(monitor.fps, 30.0, delta=1.0)

            clock[0] += 5.0
            monitor.tick()
            self.assertEqual(monitor.fps, 0.0)
            for _ in range(10):
                clock[0] += 1 / 20
                monitor.tick()
            self.assertAlmostEqual(monitor.fps, 20.0, delta=1.0)


if __name__ == "__main__":
    unittest.main()
