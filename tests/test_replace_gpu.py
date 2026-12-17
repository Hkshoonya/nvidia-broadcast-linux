"""GPU Replace cleanup: routing (runs everywhere) and CPU parity (needs CUDA)."""

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

from nvbroadcast.video.effects import PreparedFrame, VideoEffects

try:
    import cupy as cp
    cp.cuda.runtime.getDeviceCount()
    cp.zeros(1).sum()
    HAVE_CUDA = True
except Exception:
    cp = None
    HAVE_CUDA = False


def _replace_effects(width=1280, height=720):
    effects = VideoEffects(compositing="cpu")
    effects._cupy = object()  # eligibility only checks that CuPy loaded
    effects._compositing = "cupy"
    effects._use_fused_kernel = True
    effects._bg_mode = "replace"
    effects._bg_image = np.zeros((8, 8, 4), np.uint8)
    effects._remember_frame_size(width, height)
    return effects


class GpuReplaceRoutingTests(unittest.TestCase):
    def test_replace_with_image_at_hd_joins_the_gpu_matte_path(self):
        effects = _replace_effects()
        self.assertTrue(effects._gpu_replace_ready())
        self.assertTrue(effects._gpu_matte_eligible())

    def test_replace_stays_on_cpu_when_a_requirement_is_missing(self):
        cases = {
            "no background image": dict(_bg_image=None),
            "remove mode": dict(_bg_mode="remove"),
            "earlier failure": dict(_gpu_replace_failed=True),
        }
        for name, attrs in cases.items():
            with self.subTest(name):
                effects = _replace_effects()
                for key, value in attrs.items():
                    setattr(effects, key, value)
                self.assertFalse(effects._gpu_replace_ready())
                self.assertFalse(effects._gpu_matte_eligible())

    def test_frame_size_and_switches(self):
        self.assertFalse(_replace_effects(640, 360)._gpu_replace_ready())
        self.assertFalse(_replace_effects(1278, 720)._gpu_replace_ready())
        self.assertTrue(_replace_effects(1920, 1080)._gpu_replace_ready())
        with mock.patch.dict(os.environ, {"NVBROADCAST_GPU_REPLACE": "0"}):
            self.assertFalse(_replace_effects()._gpu_replace_ready())
        effects = _replace_effects()
        effects._learned_refiners["replace"] = SimpleNamespace(available=True)
        self.assertFalse(effects._gpu_replace_ready())

    def test_failure_switches_replace_back_to_cpu_once(self):
        effects = _replace_effects()
        with mock.patch("builtins.print") as printed:
            effects._disable_gpu_replace(RuntimeError("boom"))
            effects._disable_gpu_replace(RuntimeError("again"))
        printed.assert_called_once()
        self.assertFalse(effects._gpu_matte_eligible())

    def test_cpu_replace_ignores_state_left_by_the_gpu_path(self):
        effects = VideoEffects(compositing="cpu")
        effects._bg_mode = "replace"
        effects._stable_alpha = object()  # stands in for a CuPy array
        alpha = np.zeros((32, 32), np.float32)
        alpha[8:24, 8:24] = 1.0
        matte = effects._replacement_matte(alpha)
        self.assertIsInstance(matte, np.ndarray)
        self.assertIsInstance(effects._stable_alpha, np.ndarray)


class _DeviceArray:
    """Stands in for a CuPy array: any NumPy/OpenCV use would raise."""

    shape = (720, 1280)


class GpuReplacePipelineStageTests(unittest.TestCase):
    """The pipelined CPU stages must leave device-resident mattes alone."""

    def test_replacement_matte_stage_passes_a_device_matte_through(self):
        effects = _replace_effects()
        prepared = PreparedFrame(
            np.zeros((720, 1280, 4), np.uint8), _DeviceArray(), _DeviceArray(), 0, 1)
        with mock.patch.object(effects, "_replacement_matte_cached") as cpu_matte:
            self.assertIs(effects.prepare_replace_matte(prepared), prepared)
        cpu_matte.assert_not_called()

    def test_despill_thread_never_gets_a_device_matte(self):
        effects = _replace_effects()
        frame = np.zeros((720, 1280, 4), np.uint8)
        self.assertIsNone(effects._submit_replace_despill(frame, _DeviceArray()))
        self.assertIsNone(effects._despill_executor)


def _subject(h=720, w=1280):
    """A head-and-shoulders matte with a finger gap, a small hole and soft edges."""
    a = np.zeros((h, w), np.uint8)
    cv2.ellipse(a, (640, 300), (120, 150), 0, 0, 360, 255, -1)
    cv2.rectangle(a, (380, 430), (900, 720), 255, -1)
    for x in (300, 320, 340):  # raised hand: three fingers, two 4 px gaps
        cv2.rectangle(a, (x, 250), (x + 15, 440), 255, -1)
    cv2.circle(a, (640, 560), 4, 0, -1)  # small internal hole
    cv2.rectangle(a, (600, 600), (604, 660), 0, -1)  # narrow internal slit
    a = cv2.GaussianBlur(a, (5, 5), 0)
    rng = np.random.default_rng(3)
    noisy = a.astype(np.float32) / 255 + rng.normal(0, 0.01, a.shape).astype(np.float32)
    return np.clip(noisy, 0, 1).astype(np.float32)


def _frame(alpha):
    h, w = alpha.shape
    yy, xx = np.mgrid[0:h, 0:w]
    bg = np.stack([60 + 80 * xx / w, 90 + 40 * yy / h, 200 + 0 * xx], -1)
    fg = np.stack([40 + 0 * xx, 120 + 30 * np.sin(yy / 30.0), 180 + 0 * xx], -1)
    rgb = alpha[..., None] * fg + (1 - alpha[..., None]) * bg
    frame = np.empty((h, w, 4), np.uint8)
    frame[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    frame[..., 3] = 255
    return frame


@unittest.skipUnless(HAVE_CUDA, "needs CuPy with a CUDA device")
class GpuReplaceParityTests(unittest.TestCase):
    def setUp(self):
        from nvbroadcast.video import replace_gpu
        self.R = replace_gpu
        self.alpha = _subject()
        self.a8 = np.clip(self.alpha * 255, 0, 255).astype(np.uint8)

    def assertClose(self, cpu, gpu, mean=0.5, outliers=0.001):
        gpu = cp.asnumpy(gpu)
        self.assertEqual(cpu.shape, gpu.shape)
        diff = np.abs(cpu.astype(np.float32) - gpu.astype(np.float32))
        scale = 255.0 if cpu.dtype != np.uint8 else 1.0
        diff *= scale
        self.assertLess(diff.mean(), mean)
        self.assertLessEqual((diff > 16).mean(), outliers)

    def test_resize_and_blur_follow_cv2(self):
        a8 = self.a8
        small = cv2.resize(a8, (640, 360), interpolation=cv2.INTER_AREA)
        self.assertClose(small, self.R.area_down(cp, cp.asarray(a8), 2), mean=0.01)
        # cv2's SIMD uint8 path drops low bits early: off by one at most.
        self.assertClose(cv2.resize(small, (1280, 720), interpolation=cv2.INTER_LINEAR),
                         self.R.linear_resize(cp, cp.asarray(small), 720, 1280), mean=0.1,
                         outliers=0)
        for k in (3, 5, 7):
            self.assertClose(cv2.GaussianBlur(a8, (k, k), 0),
                             self.R.gaussian(cp, cp.asarray(a8), k), mean=0.05)
        ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.assertClose(cv2.morphologyEx(a8, cv2.MORPH_CLOSE, ellipse),
                         self.R.close(cp, cp.asarray(a8), 5), mean=0.0001)

    def test_gap_and_hole_masks_match(self):
        a8 = self.a8
        closed = cv2.morphologyEx(a8, cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        cpu = VideoEffects._preserve_narrow_exterior_gaps(a8, closed, 74, 0.025, 0.24)
        self.assertTrue(cpu.any())  # the finger gaps qualify
        gpu = self.R.preserve_narrow_exterior_gaps(cp, cp.asarray(a8), cp.asarray(closed),
                                                   74, 0.025, 0.24)
        np.testing.assert_array_equal(cpu, cp.asnumpy(gpu))

        cpu = VideoEffects._preserve_large_internal_holes(a8, 70, 0.00008, 0.018, 2.0, 0.0011)
        self.assertTrue(cpu.any())  # the slit qualifies
        gpu = self.R.preserve_large_internal_holes(cp, cp.asarray(a8), 70, 0.00008, 0.018, 2.0, 0.0011)
        np.testing.assert_array_equal(cpu, cp.asnumpy(gpu))

        cpu = VideoEffects._fill_small_internal_holes(a8, 72, 46, 160, 0.00014, 0.030)
        self.assertFalse(np.array_equal(cpu, a8))  # the small hole is filled
        gpu = self.R.fill_small_internal_holes(cp, cp.asarray(a8), 72, 46, 160, 0.00014, 0.030)
        np.testing.assert_array_equal(cpu, cp.asnumpy(gpu))

    def _effects(self, quality):
        effects = VideoEffects(compositing="cpu")
        effects._bg_mode = "replace"
        effects._quality = quality
        return effects

    def test_refine_matches_cpu_for_detail_and_fast_presets(self):
        for quality in ("ultra", "balanced"):
            with self.subTest(quality):
                fx = self._effects(quality)
                detail = quality in fx._DETAIL_QUALITY_PRESETS
                cpu = fx._refine_alpha_full(self.alpha, reference_shape=self.alpha.shape)
                gpu = self.R.refine_replace(
                    cp, cp.asarray(self.alpha), preserve_detail=detail,
                    dilate_size=fx._dilate_size,
                    softness_sizes=fx._edge_softness_sizes((3,) if detail else (5, 3, 3)),
                    tone_lut_u8=fx._refinement_tone_lut(True, detail))
                self.assertClose(cpu, gpu)

    def test_replacement_matte_and_edge_steps_match(self):
        fx = self._effects("ultra")
        frame = _frame(self.alpha)
        stable = self.alpha
        cpu = fx._replacement_matte_from_stable(self.alpha, stable, True,
                                                reference_shape=self.alpha.shape)
        gpu = self.R.replacement_matte_from_stable(
            cp, cp.asarray(self.alpha), cp.asarray(stable), preserve_detail=True,
            tone_lut_f32=fx._replacement_tone_lut)
        self.assertClose(cpu, gpu)

        cpu_edge = fx._edge_aware_replace_matte(frame, cpu)
        gpu_edge = self.R.edge_aware(cp, cp.asarray(frame), cp.asarray(cpu), preserve_detail=True)
        self.assertClose(cpu_edge, gpu_edge, mean=1.0, outliers=0.002)

    def test_edge_stabilization_matches(self):
        fx = self._effects("ultra")
        prev = np.clip(self.alpha * 255, 0, 255).astype(np.uint8)
        current = np.roll(self.alpha, 2, axis=1)
        fx._latest_final_matte_u8 = prev
        fx._latest_final_matte_size = (1280, 720)
        cpu = fx._stabilize_replace_matte_edges(current.copy())
        gpu = self.R.stabilize_edges(cp, cp.asarray(current), cp.asarray(prev))
        self.assertClose(cpu, gpu, mean=0.05)

    def test_despill_matches(self):
        fx = self._effects("ultra")
        frame = _frame(self.alpha)
        cpu = fx._despill_fringe(frame, self.alpha)
        self.assertFalse(np.array_equal(cpu, frame))  # some fringe is repaired
        gpu = self.R.despill(cp, cp.asarray(frame), cp.asarray(self.alpha))
        self.assertClose(cpu, gpu, mean=0.2, outliers=0.002)


if __name__ == "__main__":
    unittest.main()
