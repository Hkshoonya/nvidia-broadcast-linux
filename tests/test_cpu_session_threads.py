import unittest
from unittest import mock

import nvbroadcast.video.effects as effects


class CpuSessionThreadTests(unittest.TestCase):
    def _session_options(self, **kwargs):
        with mock.patch.object(effects.ort, "InferenceSession") as session:
            effects._create_session("model.onnx", 0, **kwargs)
        return session.call_args.args[1]

    def test_cpu_session_keeps_runtime_default_without_override(self):
        with mock.patch.dict(effects.os.environ, {}, clear=True):
            opts = self._session_options(cpu_only=True)
        self.assertEqual(opts.intra_op_num_threads, 0)
        self.assertEqual(opts.inter_op_num_threads, 0)

    def test_explicit_cpu_override_configures_the_session(self):
        with mock.patch.dict(effects.os.environ, {"NVBROADCAST_CPU_THREADS": "4"}), \
             mock.patch.object(effects.os, "sched_getaffinity", create=True, return_value=set(range(8))):
            opts = self._session_options(cpu_only=True)
        self.assertEqual(opts.intra_op_num_threads, 4)
        self.assertEqual(opts.inter_op_num_threads, 1)

    def test_gpu_session_keeps_small_pool_with_cpu_override(self):
        with mock.patch.dict(effects.os.environ, {"NVBROADCAST_CPU_THREADS": "8"}), \
             mock.patch(
                 "nvbroadcast.core.platform.get_onnx_providers",
                 return_value=["CUDAExecutionProvider", "CPUExecutionProvider"],
             ):
            opts = self._session_options()
        self.assertEqual(opts.intra_op_num_threads, 2)

    def test_env_override_is_clamped_to_allowed_cpus(self):
        with mock.patch.object(effects.os, "cpu_count", return_value=24), \
             mock.patch.object(effects.os, "sched_getaffinity", create=True, return_value={2, 4, 7}), \
             mock.patch.dict(effects.os.environ, {"NVBROADCAST_CPU_THREADS": "12"}):
            self.assertEqual(effects._cpu_intra_op_threads(), 3)

    def test_logical_cpu_count_is_used_if_affinity_is_unavailable(self):
        with mock.patch.object(effects.os, "cpu_count", return_value=6), \
             mock.patch.object(effects.os, "sched_getaffinity", create=True, side_effect=OSError), \
             mock.patch.dict(effects.os.environ, {"NVBROADCAST_CPU_THREADS": "12"}):
            self.assertEqual(effects._cpu_intra_op_threads(), 6)

    def test_invalid_env_override_keeps_runtime_default(self):
        for value in ("", "zero", "0", "-2"):
            with self.subTest(value=value), \
                 mock.patch.dict(effects.os.environ, {"NVBROADCAST_CPU_THREADS": value}):
                self.assertIsNone(effects._cpu_intra_op_threads())


if __name__ == "__main__":
    unittest.main()
