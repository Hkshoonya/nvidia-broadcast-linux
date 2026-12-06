"""Hardware check: after the app's preload, cuDNN convolutions run on CUDA.

The runtime provider probe executes a single Mul, which never touches cuDNN,
so it passes even when every convolution fails and ONNX Runtime silently
retries RVM on CPU. This runs a real Conv (and the cached RVM model when it
is present) in a fresh process, exactly after preload_nvidia_runtime_libs().
"""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

try:
    import onnxruntime as _ort
    _HAS_CUDA_EP = "CUDAExecutionProvider" in _ort.get_available_providers()
except Exception:
    _HAS_CUDA_EP = False

_SRC = Path(__file__).resolve().parents[1] / "src"

_CHILD = r'''
import json, sys, tempfile
from nvbroadcast.core.platform import foreign_cudnn_libraries, preload_nvidia_runtime_libs
preload_nvidia_runtime_libs()
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

def conv_model():
    w = numpy_helper.from_array(np.random.rand(16, 3, 3, 3).astype(np.float32), "W")
    graph = helper.make_graph(
        [helper.make_node("Conv", ["x", "W"], ["y"], pads=[1, 1, 1, 1])], "conv",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 64, 64])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)], [w])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    return model.SerializeToString(), {"x": np.random.rand(1, 3, 64, 64).astype(np.float32)}

def rvm_feeds():
    zeros = np.zeros((1, 1, 1, 1), np.float32)
    return {"src": np.random.rand(1, 3, 288, 512).astype(np.float32),
            "r1i": zeros, "r2i": zeros, "r3i": zeros, "r4i": zeros,
            "downsample_ratio": np.array([0.5], np.float32)}

def run(model, feeds):
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = tempfile.mkdtemp() + "/ort"
    session = ort.InferenceSession(model, options, providers=["CUDAExecutionProvider"])
    session.run(None, feeds)
    events = json.load(open(session.end_profiling()))
    conv = sorted({e["args"].get("provider") for e in events
                   if e.get("cat") == "Node" and e["args"].get("op_name") == "Conv"} - {None})
    return {"providers": session.get_providers(), "conv_providers": conv}

result = {"conv": run(*conv_model())}
if len(sys.argv) > 1:
    result["rvm"] = run(sys.argv[1], rvm_feeds())
result["foreign_cudnn"] = foreign_cudnn_libraries()
print("RESULT=" + json.dumps(result))
'''


def _rvm_model():
    from nvbroadcast.core.model_download import model_cache_dir
    path = model_cache_dir() / "rvm_resnet50_fp32.onnx"
    return path if path.is_file() else None


@unittest.skipUnless(sys.platform.startswith("linux") and _HAS_CUDA_EP,
                     "requires ONNX Runtime with the CUDA execution provider")
class CudaConvolutionRuntimeTests(unittest.TestCase):
    def test_convolutions_stay_on_cuda_with_a_single_cudnn(self):
        args = [sys.executable, "-c", _CHILD]
        model = _rvm_model()
        if model is not None:
            args.append(str(model))
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(
            filter(None, [str(_SRC), os.environ.get("PYTHONPATH")])))
        proc = subprocess.run(args, capture_output=True, text=True, timeout=600,
                              cwd=Path(__file__).parent, env=env)
        lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULT=")]
        self.assertTrue(lines, proc.stdout[-4000:] + proc.stderr[-4000:])
        result = json.loads(lines[-1][len("RESULT="):])
        for name in ("conv", "rvm"):
            if name in result:
                self.assertEqual(result[name]["providers"][0], "CUDAExecutionProvider", result)
                self.assertEqual(result[name]["conv_providers"], ["CUDAExecutionProvider"], result)
        self.assertEqual(result["foreign_cudnn"], [], result)


if __name__ == "__main__":
    unittest.main()
