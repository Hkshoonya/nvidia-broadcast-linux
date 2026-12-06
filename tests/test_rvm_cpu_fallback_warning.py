"""A GPU RVM session that ONNX Runtime moved to CPU must be reported."""

import contextlib
import io
import unittest
from unittest import mock

from nvbroadcast.video import effects


def _backend(providers, cpu_only=False):
    backend = effects._RVMBackend.__new__(effects._RVMBackend)
    backend.session = mock.Mock(get_providers=mock.Mock(return_value=providers))
    backend._cpu_only = cpu_only
    backend._cpu_fallback_logged = False
    backend._active_trt = False
    return backend


class RuntimeCpuFallbackWarningTests(unittest.TestCase):
    def _sync(self, backend, foreign=()):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), \
             mock.patch.object(effects, "foreign_cudnn_libraries", return_value=list(foreign)):
            backend._sync_runtime_provider_state()
            backend._sync_runtime_provider_state()
        return out.getvalue()

    def test_gpu_session_on_cpu_is_logged_once_with_the_cudnn_conflict(self):
        log = self._sync(_backend(["CPUExecutionProvider"]),
                         foreign=["/usr/lib/libcudnn_graph.so.9.28.1"])
        self.assertEqual(log.count("ONNX Runtime switched RVM to CPU"), 1)
        self.assertIn("second cuDNN build is loaded: /usr/lib/libcudnn_graph.so.9.28.1", log)

    def test_cuda_and_requested_cpu_sessions_stay_quiet(self):
        self.assertEqual(self._sync(_backend(["CUDAExecutionProvider", "CPUExecutionProvider"])), "")
        self.assertEqual(self._sync(_backend(["CPUExecutionProvider"], cpu_only=True)), "")


if __name__ == "__main__":
    unittest.main()
