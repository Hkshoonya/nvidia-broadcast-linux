import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from nvbroadcast.video import effects
from nvbroadcast.video.effects import _RVMBackend

BASE = Path("/tmp/models/rvm_resnet50_fp32.onnx")
FP16 = Path("/tmp/models/rvm_resnet50_fp16.onnx")


def _session(dtype: str, provider: str = "CUDAExecutionProvider"):
    session = mock.Mock()
    session.get_providers.return_value = [provider, "CPUExecutionProvider"]
    session.get_inputs.return_value = [
        SimpleNamespace(name="src", type=f"tensor({dtype})"),
        SimpleNamespace(name="r1i", type=f"tensor({dtype})"),
        SimpleNamespace(name="downsample_ratio", type="tensor(float)"),
    ]
    np_dtype = np.float16 if dtype == "float16" else np.float32

    def run(names, feed):
        assert feed["src"].dtype == np_dtype, feed["src"].dtype
        for key in ("r1i", "r2i", "r3i", "r4i"):
            assert feed[key].dtype == np_dtype, (key, feed[key].dtype)
        h, w = feed["src"].shape[2:]
        state = np.ones((1, 4, h // 4, w // 4), np_dtype)
        return [np.full((1, 1, h, w), 0.5, np_dtype), state, state, state, state]

    session.run.side_effect = run
    return session


def _download(filename, url, sha256):
    return BASE if filename == BASE.name else FP16.with_name(filename)


class RvmFp16SelectionTests(unittest.TestCase):
    def _load(self, *, fast_fp16=True, env=None, providers=None, **kwargs):
        backend = _RVMBackend(0)
        sessions = []

        def create(path, gpu, use_tensorrt=False, cpu_only=False):
            dtype = "float16" if "fp16" in Path(path).name else "float"
            provider = "CPUExecutionProvider" if cpu_only else (
                providers.pop(0) if providers else "CUDAExecutionProvider")
            sessions.append((Path(path), cpu_only))
            return _session(dtype, provider)

        with mock.patch.object(effects, "_download_model", side_effect=_download), \
             mock.patch.object(effects, "_create_session", side_effect=create), \
             mock.patch.object(effects, "_gpu_has_fast_fp16", return_value=fast_fp16), \
             mock.patch.object(effects.ort, "get_available_providers",
                               return_value=["CUDAExecutionProvider", "CPUExecutionProvider"]), \
             mock.patch.dict(os.environ, env or {}, clear=False), \
             mock.patch("pathlib.Path.exists", return_value=False):
            backend.load("ultra", **kwargs)
        return backend, sessions

    def test_cuda_uses_fp16_export_and_keeps_fp32_base(self):
        backend, sessions = self._load()
        self.assertEqual(sessions, [(FP16, False)])
        self.assertEqual(backend._base_model_path, BASE)
        self.assertEqual(backend._cuda_model_path, FP16)
        self.assertIs(backend._io_dtype(), np.float16)

    def test_fp32_when_fp16_is_not_a_win_or_not_wanted(self):
        cases = {
            "slow fp16 gpu": dict(fast_fp16=False),
            "tensorrt": dict(use_tensorrt=True),
            "cpu only": dict(cpu_only=True),
            "env override": dict(env={"NVBROADCAST_RVM_FP32": "1"}),
        }
        for name, kwargs in cases.items():
            with self.subTest(name):
                backend, sessions = self._load(**kwargs)
                self.assertEqual(sessions[0][0], BASE)
                self.assertEqual(backend._cuda_model_path, BASE)

    def test_fp16_session_that_lands_on_cpu_is_rebuilt_as_fp32(self):
        backend, sessions = self._load(providers=["CPUExecutionProvider", "CUDAExecutionProvider"])
        self.assertEqual([path for path, _ in sessions], [FP16, BASE])
        self.assertEqual(backend._cuda_model_path, BASE)
        self.assertIs(backend._io_dtype(), np.float32)


class RvmFp16InferenceTests(unittest.TestCase):
    def _backend(self, dtype):
        backend = _RVMBackend(0)
        backend.session = _session(dtype)
        backend._quality = "performance"  # no backlight gamma estimate
        backend._downsample_ratio = np.array([0.375], np.float32)
        backend.reset_state(log=False)
        return backend

    def test_fp16_session_gets_fp16_inputs_and_returns_fp32_alpha(self):
        backend = self._backend("float16")
        frame = np.zeros((48, 64, 4), np.uint8)
        alpha = backend.infer(frame, 64, 48)
        self.assertEqual(alpha.dtype, np.float32)
        self.assertEqual(alpha.shape, (48, 64))
        self.assertEqual(backend._r1.dtype, np.float16)

    def test_recurrent_state_follows_a_session_swap(self):
        backend = self._backend("float16")
        frame = np.zeros((48, 64, 4), np.uint8)
        backend.infer(frame, 64, 48)
        backend.session = _session("float")  # e.g. recovery rebuilt FP32
        alpha = backend.infer(frame, 64, 48)
        self.assertEqual(backend._r1.dtype, np.float32)
        self.assertEqual(alpha.dtype, np.float32)


if __name__ == "__main__":
    unittest.main()


class RvmFp16ArenaTests(unittest.TestCase):
    def test_only_fp16_rvm_sessions_switch_to_power_of_two_arena(self):
        cuda = ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested",
                                          "gpu_mem_limit": 2 * 1024 ** 3})
        created = []

        def session(path, opts, providers):
            created.append((Path(path).name, providers))
            return mock.Mock()

        with mock.patch("nvbroadcast.core.platform.get_onnx_providers",
                        return_value=[cuda, "CPUExecutionProvider"]), \
             mock.patch.object(effects.ort, "InferenceSession", side_effect=session):
            effects._create_session(FP16, 0)
            effects._create_session(BASE, 0)
        fp16_cuda, base_cuda = created[0][1][0], created[1][1][0]
        self.assertEqual(fp16_cuda[1]["arena_extend_strategy"], "kNextPowerOfTwo")
        self.assertEqual(fp16_cuda[1]["gpu_mem_limit"], 2 * 1024 ** 3)
        self.assertEqual(base_cuda[1]["arena_extend_strategy"], "kSameAsRequested")
        self.assertEqual(cuda[1]["arena_extend_strategy"], "kSameAsRequested")  # not mutated
