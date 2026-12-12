import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from nvbroadcast.video.effects import (
    EdgeRefiner,
    VideoEffects,
    _prepare_rvm_tensorrt_model,
    _RVMBackend,
)


def _tensor_dims(value_info) -> list[int | str]:
    dims = []
    for dim in value_info.type.tensor_type.shape.dim:
        if dim.HasField("dim_value"):
            dims.append(dim.dim_value)
        elif dim.HasField("dim_param"):
            dims.append(dim.dim_param)
        else:
            dims.append("?")
    return dims


class RvmBacklightTests(unittest.TestCase):
    @staticmethod
    def _backlit_frame() -> np.ndarray:
        frame = np.full((90, 160, 3), 45, dtype=np.uint8)
        frame[:, :48] = 250
        return frame

    def test_backlit_input_gets_inference_only_shadow_lift(self):
        gamma = _RVMBackend._target_inference_gamma(self._backlit_frame())

        self.assertGreaterEqual(gamma, 0.75)
        self.assertLess(gamma, 0.82)

    def test_uniform_lighting_does_not_trigger_shadow_lift(self):
        for level in (25, 128, 245):
            with self.subTest(level=level):
                frame = np.full((90, 160, 3), level, dtype=np.uint8)
                self.assertEqual(_RVMBackend._target_inference_gamma(frame), 1.0)

    def test_backlight_adaptation_releases_gradually(self):
        backend = _RVMBackend(0)
        first = backend._resolve_inference_gamma(self._backlit_frame())
        balanced = np.full((90, 160, 3), 128, dtype=np.uint8)
        released = backend._resolve_inference_gamma(balanced)

        self.assertGreater(released, first)
        self.assertLess(released, 1.0)

    def test_only_quality_presets_use_backlight_preprocessing(self):
        for quality in ("performance", "balanced"):
            with self.subTest(quality=quality):
                backend = _RVMBackend(0)
                backend._quality = quality
                self.assertEqual(
                    backend._resolve_inference_gamma(self._backlit_frame()), 1.0
                )

        for quality in ("quality", "ultra"):
            with self.subTest(quality=quality):
                backend = _RVMBackend(0)
                backend._quality = quality
                self.assertLess(
                    backend._resolve_inference_gamma(self._backlit_frame()), 1.0
                )

    def test_gamma_lift_does_not_modify_camera_pixels(self):
        frame = self._backlit_frame()
        original = frame.copy()

        lifted = _RVMBackend._apply_inference_gamma(frame, 0.8)

        self.assertTrue(np.array_equal(frame, original))
        self.assertGreater(int(lifted[40, 80, 0]), int(frame[40, 80, 0]))


class TensorrtRvmTests(unittest.TestCase):
    def test_prepare_rvm_tensorrt_model_decouples_recurrent_symbols(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_path = root / "dummy_rvm_trt.onnx"
            config_dir = root / "config"

            graph = helper.make_graph(
                nodes=[],
                name="dummy-rvm",
                inputs=[
                    helper.make_tensor_value_info("src", TensorProto.FLOAT, ["batch_size", 3, "height", "width"]),
                    helper.make_tensor_value_info("r1i", TensorProto.FLOAT, ["batch_size", "channels", "height", "width"]),
                    helper.make_tensor_value_info("r2i", TensorProto.FLOAT, ["batch_size", "channels", "height", "width"]),
                    helper.make_tensor_value_info("r3i", TensorProto.FLOAT, ["batch_size", "channels", "height", "width"]),
                    helper.make_tensor_value_info("r4i", TensorProto.FLOAT, ["batch_size", "channels", "height", "width"]),
                    helper.make_tensor_value_info("downsample_ratio", TensorProto.FLOAT, [1]),
                ],
                outputs=[
                    helper.make_tensor_value_info("fgr", TensorProto.FLOAT, ["batch_size", 3, "height", "width"]),
                    helper.make_tensor_value_info("pha", TensorProto.FLOAT, ["batch_size", 1, "height", "width"]),
                    helper.make_tensor_value_info("r1o", TensorProto.FLOAT, ["batch_size", 16, "height", "width"]),
                    helper.make_tensor_value_info("r2o", TensorProto.FLOAT, ["batch_size", 32, "height", "width"]),
                    helper.make_tensor_value_info("r3o", TensorProto.FLOAT, ["batch_size", 64, "height", "width"]),
                    helper.make_tensor_value_info("r4o", TensorProto.FLOAT, ["batch_size", 128, "height", "width"]),
                ],
            )
            model = helper.make_model(graph)
            onnx.save(model, model_path)

            with mock.patch("nvbroadcast.video.effects.CONFIG_DIR", config_dir):
                compat_path = _prepare_rvm_tensorrt_model(model_path)

            patched = onnx.load(str(compat_path))
            dims_by_name = {
                value_info.name: _tensor_dims(value_info)
                for value_info in list(patched.graph.input) + list(patched.graph.output)
            }

            self.assertEqual(dims_by_name["src"], ["batch_size", 3, "height", "width"])
            self.assertEqual(dims_by_name["r1i"], [1, 16, "r1i_h", "r1i_w"])
            self.assertEqual(dims_by_name["r4i"], [1, 128, "r4i_h", "r4i_w"])
            self.assertEqual(dims_by_name["r2o"], [1, 32, "r2o_h", "r2o_w"])
            self.assertEqual(dims_by_name["r4o"], [1, 128, "r4o_h", "r4o_w"])

    def test_prepare_rvm_tensorrt_model_staticizes_resize_path(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_path = root / "dummy_rvm_trt.onnx"
            config_dir = root / "config"

            roi = np.array([], dtype=np.float32)
            scales = np.array([1.0, 1.0, 0.5, 0.5], dtype=np.float32)
            rgb_sizes = np.array([1, 3, 480, 640], dtype=np.int64)
            alpha_sizes = np.array([1, 1, 480, 640], dtype=np.int64)

            nodes = [
                helper.make_node("Resize", ["src", "roi", "scales"], ["low"], name="Resize_3"),
                helper.make_node("Identity", ["r1i"], ["r1o"], name="R1"),
                helper.make_node("Identity", ["r2i"], ["r2o"], name="R2"),
                helper.make_node("Identity", ["r3i"], ["r3o"], name="R3"),
                helper.make_node("Identity", ["r4i"], ["r4o"], name="R4"),
                helper.make_node("Resize", ["low", "roi", "scales", "rgb_sizes"], ["fgr"], name="Resize_292"),
                helper.make_node("Resize", ["low", "roi", "scales", "alpha_sizes"], ["pha"], name="Resize_306"),
            ]
            graph = helper.make_graph(
                nodes=nodes,
                name="dummy-rvm-static",
                inputs=[
                    helper.make_tensor_value_info("src", TensorProto.FLOAT, ["batch_size", 3, "height", "width"]),
                    helper.make_tensor_value_info("r1i", TensorProto.FLOAT, ["batch_size", "channels", "height", "width"]),
                    helper.make_tensor_value_info("r2i", TensorProto.FLOAT, ["batch_size", "channels", "height", "width"]),
                    helper.make_tensor_value_info("r3i", TensorProto.FLOAT, ["batch_size", "channels", "height", "width"]),
                    helper.make_tensor_value_info("r4i", TensorProto.FLOAT, ["batch_size", "channels", "height", "width"]),
                    helper.make_tensor_value_info("downsample_ratio", TensorProto.FLOAT, [1]),
                ],
                outputs=[
                    helper.make_tensor_value_info("fgr", TensorProto.FLOAT, ["batch_size", 3, "height", "width"]),
                    helper.make_tensor_value_info("pha", TensorProto.FLOAT, ["batch_size", 1, "height", "width"]),
                    helper.make_tensor_value_info("r1o", TensorProto.FLOAT, ["batch_size", 16, "height", "width"]),
                    helper.make_tensor_value_info("r2o", TensorProto.FLOAT, ["batch_size", 32, "height", "width"]),
                    helper.make_tensor_value_info("r3o", TensorProto.FLOAT, ["batch_size", 64, "height", "width"]),
                    helper.make_tensor_value_info("r4o", TensorProto.FLOAT, ["batch_size", 128, "height", "width"]),
                ],
                initializer=[
                    numpy_helper.from_array(roi, name="roi"),
                    numpy_helper.from_array(scales, name="scales"),
                    numpy_helper.from_array(rgb_sizes, name="rgb_sizes"),
                    numpy_helper.from_array(alpha_sizes, name="alpha_sizes"),
                ],
            )
            model = helper.make_model(graph)
            onnx.save(model, model_path)

            recurrent_shapes = {
                "r1": (1, 16, 90, 120),
                "r2": (1, 32, 45, 60),
                "r3": (1, 64, 23, 30),
                "r4": (1, 128, 12, 15),
            }
            with mock.patch("nvbroadcast.video.effects.CONFIG_DIR", config_dir):
                compat_path = _prepare_rvm_tensorrt_model(
                    model_path,
                    infer_shape=(640, 480),
                    downsample_ratio=0.375,
                    recurrent_shapes=recurrent_shapes,
                )

            patched = onnx.load(str(compat_path))
            dims_by_name = {
                value_info.name: _tensor_dims(value_info)
                for value_info in list(patched.graph.input) + list(patched.graph.output)
            }
            self.assertEqual(dims_by_name["src"], [1, 3, 480, 640])
            self.assertEqual(dims_by_name["fgr"], [1, 3, 480, 640])
            self.assertEqual(dims_by_name["pha"], [1, 1, 480, 640])
            self.assertEqual(dims_by_name["r1i"], [1, 16, 90, 120])
            self.assertEqual(dims_by_name["r4o"], [1, 128, 12, 15])

            nodes_by_name = {node.name: node for node in patched.graph.node}
            self.assertEqual(nodes_by_name["Resize_3"].input[2], "nvb_static_resize3_scales")
            self.assertEqual(nodes_by_name["Resize_292"].input[3], "nvb_static_rgb_sizes")
            self.assertEqual(nodes_by_name["Resize_306"].input[3], "nvb_static_alpha_sizes")
            initializer_names = {init.name for init in patched.graph.initializer}
            self.assertIn("nvb_static_resize3_scales", initializer_names)
            self.assertIn("nvb_static_rgb_sizes", initializer_names)
            self.assertIn("nvb_static_alpha_sizes", initializer_names)

    def test_load_defers_trt_build_until_first_frame(self):
        backend = _RVMBackend(1)
        fake_session = mock.Mock()
        fake_session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        base_model = Path("/tmp/rvm.onnx")

        with mock.patch("nvbroadcast.video.effects._download_model", return_value=base_model), \
             mock.patch("nvbroadcast.video.effects._create_session", return_value=fake_session) as create_session, \
             mock.patch("pathlib.Path.exists", return_value=True):
            msg = backend.load("quality", use_tensorrt=True)

        self.assertIn("first frame", msg)
        self.assertTrue(backend._trt_requested)
        self.assertFalse(backend._active_trt)
        self.assertEqual(backend._trt_model_path, base_model.with_name("rvm_trt.onnx"))
        create_session.assert_called_once_with(
            base_model, 1, use_tensorrt=False, cpu_only=False
        )

    def test_cpu_mode_loads_rvm_with_only_the_cpu_provider(self):
        backend = _RVMBackend(1)
        fake_session = mock.Mock()
        fake_session.get_providers.return_value = ["CPUExecutionProvider"]
        base_model = Path("/tmp/rvm.onnx")

        with mock.patch(
            "nvbroadcast.video.effects._download_model", return_value=base_model
        ), mock.patch(
            "nvbroadcast.video.effects._create_session", return_value=fake_session
        ) as create_session:
            msg = backend.load("quality", use_tensorrt=True, cpu_only=True)

        self.assertTrue(backend._cpu_only)
        self.assertFalse(backend._trt_requested)
        self.assertIn("loaded on CPU", msg)
        self.assertNotIn("TensorRT", msg)
        create_session.assert_called_once_with(
            base_model, 1, use_tensorrt=False, cpu_only=True
        )
        with mock.patch("builtins.print") as print_mock:
            backend._sync_runtime_provider_state()
        print_mock.assert_not_called()

    def test_startup_cuda_allocation_failure_loads_cpu_and_defers_gpu_retry(self):
        for use_trt in (False, True):
            with self.subTest(use_trt=use_trt):
                backend = _RVMBackend(1)
                cpu = mock.Mock()
                cpu.get_providers.return_value = ["CPUExecutionProvider"]
                with mock.patch("nvbroadcast.video.effects._download_model", return_value=Path("/tmp/rvm.onnx")), \
                     mock.patch("nvbroadcast.video.effects._create_session", side_effect=[
                         RuntimeError("BFCArena::AllocateRawInternal Failed to allocate memory"), cpu
                     ]) as create:
                    message = backend.load("quality", use_tensorrt=use_trt)
                self.assertIs(backend.session, cpu)
                self.assertFalse(backend._cpu_only)  # Preserve requested GPU policy.
                self.assertTrue(backend._trt_disabled)
                self.assertIn("CPU fallback", message)
                self.assertEqual(create.call_count, 2)
                self.assertTrue(create.call_args.kwargs["cpu_only"])
                with mock.patch("nvbroadcast.video.effects._create_session") as retry:
                    backend._ensure_trt_state(np.zeros((1, 3, 4, 4), dtype=np.float32), 4, 4)
                retry.assert_not_called()
                with mock.patch("builtins.print") as print_mock:
                    backend._sync_runtime_provider_state()
                print_mock.assert_not_called()

    def test_startup_does_not_retry_cpu_or_invalid_model_errors(self):
        for cpu_only, error in [(True, "BFCArena::AllocateRawInternal"), (False, "Invalid model graph")]:
            with self.subTest(cpu_only=cpu_only):
                backend = _RVMBackend(0)
                with mock.patch("nvbroadcast.video.effects._download_model", return_value=Path("/tmp/rvm.onnx")), \
                     mock.patch("nvbroadcast.video.effects._create_session", side_effect=RuntimeError(error)) as create:
                    with self.assertRaisesRegex(RuntimeError, error):
                        backend.load("quality", cpu_only=cpu_only)
                create.assert_called_once()

    def test_rvm_backend_promotes_trt_once_per_resolution(self):
        backend = _RVMBackend(1)
        backend._base_model_path = Path("/tmp/base.onnx")
        backend._trt_model_path = Path("/tmp/base_trt.onnx")
        backend._trt_cache_path = "/tmp/trt-cache"
        backend._trt_requested = True
        backend._downsample_ratio = np.array([0.375], dtype=np.float32)

        warmup_outputs = [
            np.zeros((1, 3, 480, 640), dtype=np.float32),
            np.zeros((1, 1, 480, 640), dtype=np.float32),
            np.zeros((1, 16, 90, 120), dtype=np.float32),
            np.zeros((1, 32, 45, 60), dtype=np.float32),
            np.zeros((1, 64, 23, 30), dtype=np.float32),
            np.zeros((1, 128, 12, 15), dtype=np.float32),
        ]
        cuda_session = mock.Mock()
        cuda_session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        cuda_session.run.return_value = warmup_outputs
        trt_session = mock.Mock()
        trt_session.get_providers.return_value = [
            "TensorrtExecutionProvider",
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]
        backend.session = cuda_session

        with mock.patch("nvbroadcast.video.effects._prepare_rvm_tensorrt_model", return_value=Path("/tmp/static_trt.onnx")) as prep_model, \
             mock.patch("nvbroadcast.video.effects._create_session", return_value=trt_session) as create_session, \
             mock.patch("nvbroadcast.video.effects._release_session") as release_session:
            src = np.zeros((1, 3, 480, 640), dtype=np.float32)
            backend._ensure_trt_state(src, 640, 480)
            backend._ensure_trt_state(src, 640, 480)

        prep_model.assert_called_once()
        create_session.assert_called_once_with(
            Path("/tmp/static_trt.onnx"),
            1,
            use_tensorrt=True,
            trt_cache_path="/tmp/trt-cache",
        )
        self.assertEqual(release_session.call_count, 1)
        self.assertIs(backend.session, trt_session)
        self.assertTrue(backend._active_trt)
        self.assertEqual(backend._trt_seed_shape, (640, 480))
        self.assertEqual(backend._trt_session_shape, (640, 480))
        self.assertEqual(backend._r1.shape, (1, 16, 90, 120))
        self.assertEqual(backend._r4.shape, (1, 128, 12, 15))

    def test_set_tensorrt_requested_false_reloads_cuda_session(self):
        backend = _RVMBackend(1)
        backend._base_model_path = Path("/tmp/base.onnx")
        backend._trt_requested = True
        backend._active_trt = True
        trt_session = mock.Mock()
        trt_session.get_providers.return_value = [
            "TensorrtExecutionProvider",
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]
        cuda_session = mock.Mock()
        cuda_session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        backend.session = trt_session

        with mock.patch("nvbroadcast.video.effects._create_session", return_value=cuda_session) as create_session, \
             mock.patch("nvbroadcast.video.effects._release_session") as release_session:
            backend.set_tensorrt_requested(False)

        self.assertFalse(backend._trt_requested)
        self.assertTrue(backend._trt_disabled)
        self.assertFalse(backend._active_trt)
        self.assertEqual(backend._trt_session_shape, None)
        self.assertIs(backend.session, cuda_session)
        create_session.assert_called_once_with(Path("/tmp/base.onnx"), 1, use_tensorrt=False)
        release_session.assert_called_once_with(trt_session)

    def test_cpu_backend_ignores_tensorrt_reselection_without_recreating_session(self):
        backend = _RVMBackend(1)
        backend._cpu_only = True
        backend._base_model_path = Path("/tmp/base.onnx")
        cpu_session = mock.Mock()
        cpu_session.get_providers.return_value = ["CPUExecutionProvider"]
        backend.session = cpu_session

        with mock.patch("nvbroadcast.video.effects._create_session") as create_session, \
             mock.patch("nvbroadcast.video.effects._release_session") as release_session:
            backend.set_tensorrt_requested(False)
            backend.set_tensorrt_requested(True)

        self.assertFalse(backend._trt_requested)
        self.assertTrue(backend._trt_disabled)
        self.assertIs(backend.session, cpu_session)
        create_session.assert_not_called()
        release_session.assert_not_called()

    def test_sync_runtime_provider_state_marks_runtime_demote(self):
        backend = _RVMBackend(1)
        backend._active_trt = True
        backend.session = mock.Mock()
        backend.session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        with mock.patch("builtins.print") as print_mock:
            backend._sync_runtime_provider_state()

        self.assertFalse(backend._active_trt)
        self.assertTrue(backend._trt_disabled)
        self.assertIsNone(backend._trt_session_shape)
        print_mock.assert_called_once_with(
            "[NV Broadcast] TensorRT session demoted to CUDA at runtime", flush=True
        )

    def test_sync_runtime_provider_state_reports_cpu_fallback_once(self):
        for active_trt in (False, True):
            with self.subTest(active_trt=active_trt):
                backend = _RVMBackend(1)
                backend._active_trt = active_trt
                backend._trt_session_shape = (640, 480) if active_trt else None
                backend.session = mock.Mock()
                backend.session.get_providers.return_value = ["CPUExecutionProvider"]

                with mock.patch("builtins.print") as print_mock:
                    backend._sync_runtime_provider_state()
                    backend._sync_runtime_provider_state()

                self.assertFalse(backend._active_trt)
                self.assertIsNone(backend._trt_session_shape)
                if active_trt:
                    self.assertTrue(backend._trt_disabled)
                print_mock.assert_called_once()
                self.assertIn("using CPU inference", print_mock.call_args.args[0])

    def test_reload_prints_cpu_description_when_warmup_changes_provider(self):
        effects = VideoEffects()
        effects._last_frame_size = (12, 8)
        backend = _RVMBackend(0)
        backend.session = mock.Mock()
        backend.session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def warmup(*_args):
            backend.session.get_providers.return_value = ["CPUExecutionProvider"]
            backend._sync_runtime_provider_state()

        with (
            mock.patch.object(effects, "_build_backend", return_value=(backend, "RVM loaded on GPU")),
            mock.patch.object(backend, "infer", side_effect=warmup),
            mock.patch(
                "nvbroadcast.video.effects.threading.Thread",
                side_effect=lambda target, daemon: mock.Mock(start=target),
            ),
            mock.patch("builtins.print") as print_mock,
        ):
            effects._schedule_engine_reload(False, 720)

        self.assertIs(effects._backend, backend)
        self.assertIn("RVM loaded on CPU", print_mock.call_args.args[0])
        self.assertIn("CPU fallback", print_mock.call_args.args[0])

    def test_edge_refiner_reports_the_provider_used_at_startup(self):
        cpu_session = mock.Mock()
        cpu_session.get_providers.return_value = ["CPUExecutionProvider"]

        with (
            mock.patch("nvbroadcast.video.effects._download_model", return_value=Path("/tmp/base.onnx")),
            mock.patch("nvbroadcast.video.effects._create_session", return_value=cpu_session),
            mock.patch("builtins.print") as print_mock,
        ):
            EdgeRefiner(0).initialize()

        print_mock.assert_called_once()
        self.assertIn("Edge refiner initialized", print_mock.call_args.args[0])
        self.assertIn("CPU fallback", print_mock.call_args.args[0])

    def test_infer_tensorrt_error_reports_cpu_replacement_provider(self):
        backend = _RVMBackend(1)
        backend._active_trt = True
        backend._base_model_path = Path("/tmp/base.onnx")
        trt_session = mock.Mock()
        trt_session.run.side_effect = RuntimeError("TensorRT inference failed")
        backend.session = trt_session
        cpu_session = mock.Mock()
        cpu_session.get_providers.return_value = ["CPUExecutionProvider"]
        cpu_session.run.return_value = [
            np.zeros((1, 1, 8, 12), dtype=np.float32),
            *[np.zeros((1, 1, 1, 1), dtype=np.float32) for _ in range(4)],
        ]

        with mock.patch("nvbroadcast.video.effects._create_session", return_value=cpu_session), \
             mock.patch("nvbroadcast.video.effects._release_session"), \
             mock.patch("builtins.print") as print_mock:
            alpha = backend.infer(np.zeros((8, 12, 4), dtype=np.uint8), 12, 8)

        self.assertEqual(alpha.shape, (8, 12))
        self.assertIs(backend.session, cpu_session)
        inference_logs = [
            call.args[0] for call in print_mock.call_args_list if "inference" in call.args[0]
        ]
        self.assertEqual(
            inference_logs, ["[NV Broadcast] RVM is using CPU inference after GPU fallback"]
        )

    def test_expand_broadcast_error_is_treated_as_shape_transition(self):
        backend = _RVMBackend(1)
        exc = RuntimeError(
            "Expand_134: left operand cannot broadcast on dim 3 "
            "LeftShape: {1,128,12,15}, RightShape: {1,128,15,20}"
        )
        self.assertTrue(backend._is_shape_transition_error(exc))

    def test_bfc_arena_exhaustion_is_treated_as_cuda_runtime_error(self):
        backend = _RVMBackend(1)
        exc = RuntimeError(
            "BFCArena::AllocateRawInternal: Available memory of 10999040 "
            "is smaller than requested bytes of 17855232"
        )

        self.assertTrue(backend._is_cuda_runtime_error(exc))

    def test_infer_resets_proactively_when_input_shape_changes(self):
        backend = _RVMBackend(1)
        backend.session = mock.Mock()
        outputs = [
            np.zeros((1, 1, 480, 640), dtype=np.float32),
            np.zeros((1, 16, 90, 120), dtype=np.float32),
            np.zeros((1, 32, 45, 60), dtype=np.float32),
            np.zeros((1, 64, 23, 30), dtype=np.float32),
            np.zeros((1, 128, 12, 15), dtype=np.float32),
        ]
        backend.session.run.return_value = outputs
        backend.session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        backend._downsample_ratio = np.array([0.375], dtype=np.float32)
        backend._r1 = np.ones((1, 16, 112, 150), dtype=np.float32)
        backend._r2 = np.ones((1, 32, 56, 75), dtype=np.float32)
        backend._r3 = np.ones((1, 64, 28, 38), dtype=np.float32)
        backend._r4 = np.ones((1, 128, 14, 19), dtype=np.float32)
        backend._state_input_shape = (800, 600)
        frame = np.zeros((480, 640, 4), dtype=np.uint8)

        with mock.patch.object(backend, "reset_state", wraps=backend.reset_state) as reset_state:
            alpha = backend.infer(frame, 640, 480)

        self.assertEqual(alpha.shape, (480, 640))
        reset_state.assert_called_once()
        backend.session.run.assert_called_once()
        self.assertEqual(
            backend.session.run.call_args.args[0],
            ["pha", "r1o", "r2o", "r3o", "r4o"],
        )
        self.assertEqual(backend._state_input_shape, (640, 480))

    def test_infer_fetches_only_matte_and_preserves_recurrent_state_order(self):
        backend = _RVMBackend(0)
        backend.session = mock.Mock()
        backend.session.get_providers.return_value = ["CUDAExecutionProvider"]
        backend._downsample_ratio = np.array([0.5], dtype=np.float32)
        backend.reset_state(log=False)
        states = [np.full((1, i, 2, 3), i, dtype=np.float32) for i in range(1, 5)]
        matte = np.full((1, 1, 8, 12), 0.5, dtype=np.float32)
        backend.session.run.return_value = [matte, *states]
        frame = np.full((8, 12, 4), 80, dtype=np.uint8)

        for _ in range(2):
            result = backend.infer(frame, 12, 8)
            np.testing.assert_array_equal(result, matte[0, 0])
            for name, state in zip(("_r1", "_r2", "_r3", "_r4"), states):
                self.assertIs(getattr(backend, name), state)

        for call in backend.session.run.call_args_list:
            self.assertEqual(call.args[0], ["pha", "r1o", "r2o", "r3o", "r4o"])
        next_inputs = backend.session.run.call_args.args[1]
        for name, state in zip(("r1i", "r2i", "r3i", "r4i"), states):
            self.assertIs(next_inputs[name], state)

    def test_infer_generic_runtime_error_does_not_reset_state(self):
        backend = _RVMBackend(1)
        backend.session = mock.Mock()
        backend.session.run.side_effect = RuntimeError("cuda kernel launch failed")
        backend._downsample_ratio = np.array([0.375], dtype=np.float32)
        backend._r1 = np.zeros((1, 1, 1, 1), dtype=np.float32)
        backend._r2 = np.zeros((1, 1, 1, 1), dtype=np.float32)
        backend._r3 = np.zeros((1, 1, 1, 1), dtype=np.float32)
        backend._r4 = np.zeros((1, 1, 1, 1), dtype=np.float32)
        frame = np.zeros((360, 640, 4), dtype=np.uint8)

        with mock.patch.object(backend, "reset_state", wraps=backend.reset_state) as reset_state:
            with self.assertRaises(RuntimeError):
                backend.infer(frame, 640, 360)

        reset_state.assert_not_called()

    @mock.patch("nvbroadcast.video.effects._release_session")
    @mock.patch("nvbroadcast.video.effects._create_session")
    def test_infer_cuda_runtime_error_rebuilds_session_once(self, create_session, release_session):
        backend = _RVMBackend(1)
        original_session = mock.Mock()
        rebuilt_session = mock.Mock()
        rebuilt_session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        outputs = [
            np.zeros((1, 1, 360, 640), dtype=np.float32),
            np.zeros((1, 16, 68, 120), dtype=np.float32),
            np.zeros((1, 32, 34, 60), dtype=np.float32),
            np.zeros((1, 64, 17, 30), dtype=np.float32),
            np.zeros((1, 128, 9, 15), dtype=np.float32),
        ]
        original_session.run.side_effect = RuntimeError(
            "CUDA failure 400: invalid resource handle"
        )
        rebuilt_session.run.return_value = outputs

        backend.session = original_session
        backend._base_model_path = Path("/tmp/base.onnx")
        backend._downsample_ratio = np.array([0.375], dtype=np.float32)
        backend._r1 = np.zeros((1, 1, 1, 1), dtype=np.float32)
        backend._r2 = np.zeros((1, 1, 1, 1), dtype=np.float32)
        backend._r3 = np.zeros((1, 1, 1, 1), dtype=np.float32)
        backend._r4 = np.zeros((1, 1, 1, 1), dtype=np.float32)
        frame = np.zeros((360, 640, 4), dtype=np.uint8)

        def create_replacement(*_args, **_kwargs):
            self.assertIsNone(
                backend.session,
                "the exhausted CUDA session must be detached before replacement allocation",
            )
            return rebuilt_session

        create_session.side_effect = create_replacement

        with mock.patch.object(backend, "reset_state", wraps=backend.reset_state) as reset_state:
            alpha = backend.infer(frame, 640, 360)

        self.assertEqual(alpha.shape, (360, 640))
        self.assertIs(backend.session, rebuilt_session)
        self.assertEqual(
            rebuilt_session.run.call_args.args[0],
            ["pha", "r1o", "r2o", "r3o", "r4o"],
        )
        create_session.assert_called_once_with(Path("/tmp/base.onnx"), 1, use_tensorrt=False)
        release_session.assert_called_once_with(original_session)
        reset_state.assert_called_once()

    @mock.patch("nvbroadcast.video.effects._release_session")
    @mock.patch("nvbroadcast.video.effects._create_session")
    def test_cuda_recovery_falls_back_to_cpu_when_rebuild_fails(
        self,
        create_session,
        release_session,
    ):
        backend = _RVMBackend(1)
        original_session = mock.Mock()
        cpu_session = mock.Mock()
        cpu_session.get_providers.return_value = ["CPUExecutionProvider"]
        backend.session = original_session
        backend._base_model_path = Path("/tmp/base.onnx")
        create_session.side_effect = [
            RuntimeError("CUDA session allocation failed"),
            cpu_session,
        ]

        recovered = backend._recover_cuda_session(
            RuntimeError("BFCArena::AllocateRawInternal")
        )

        self.assertTrue(recovered)
        self.assertIs(backend.session, cpu_session)
        self.assertTrue(backend._trt_disabled)
        self.assertEqual(
            create_session.call_args_list,
            [
                mock.call(Path("/tmp/base.onnx"), 1, use_tensorrt=False),
                mock.call(Path("/tmp/base.onnx"), 1, cpu_only=True),
            ],
        )
        release_session.assert_called_once_with(original_session)

    def test_cuda_recovery_reports_cpu_when_ort_returns_cpu_without_raising(self):
        backend = _RVMBackend(1)
        backend._base_model_path = Path("/tmp/base.onnx")
        cpu_session = mock.Mock()
        cpu_session.get_providers.return_value = ["CPUExecutionProvider"]

        with mock.patch("nvbroadcast.video.effects._create_session", return_value=cpu_session), \
             mock.patch("builtins.print") as print_mock:
            self.assertTrue(backend._recover_cuda_session(RuntimeError("CUDA error")))
            backend._sync_runtime_provider_state()

        self.assertIs(backend.session, cpu_session)
        self.assertTrue(backend._trt_disabled)
        inference_logs = [
            call.args[0] for call in print_mock.call_args_list if "inference" in call.args[0]
        ]
        self.assertEqual(inference_logs, [
            "[NV Broadcast] CUDA recovery is using CPU inference "
            "after the original runtime failure (CUDA error)"
        ])

    def test_cpu_only_backend_never_recovers_allocation_failure_on_cuda(self):
        backend = _RVMBackend(1)
        backend._cpu_only = True
        backend._base_model_path = Path("/tmp/base.onnx")
        cpu_session = mock.Mock()
        backend.session = cpu_session

        with mock.patch("nvbroadcast.video.effects._create_session") as create_session, \
             mock.patch("nvbroadcast.video.effects._release_session") as release_session:
            recovered = backend._recover_cuda_session(
                RuntimeError("BFCArena::AllocateRawInternal")
            )

        self.assertFalse(recovered)
        self.assertIs(backend.session, cpu_session)
        create_session.assert_not_called()
        release_session.assert_not_called()

    def test_infer_shape_transition_error_resets_once_and_recovers(self):
        backend = _RVMBackend(1)
        outputs = [
            np.zeros((1, 1, 360, 640), dtype=np.float32),
            np.zeros((1, 16, 68, 120), dtype=np.float32),
            np.zeros((1, 32, 34, 60), dtype=np.float32),
            np.zeros((1, 64, 17, 30), dtype=np.float32),
            np.zeros((1, 128, 9, 15), dtype=np.float32),
        ]
        backend.session = mock.Mock()
        backend.session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        backend.session.run.side_effect = [
            RuntimeError("Got invalid dimensions for input: r1i"),
            outputs,
        ]
        backend._downsample_ratio = np.array([0.375], dtype=np.float32)
        backend._r1 = np.zeros((1, 1, 1, 1), dtype=np.float32)
        backend._r2 = np.zeros((1, 1, 1, 1), dtype=np.float32)
        backend._r3 = np.zeros((1, 1, 1, 1), dtype=np.float32)
        backend._r4 = np.zeros((1, 1, 1, 1), dtype=np.float32)
        frame = np.zeros((360, 640, 4), dtype=np.uint8)

        with mock.patch.object(backend, "reset_state", wraps=backend.reset_state) as reset_state:
            alpha = backend.infer(frame, 640, 360)

        self.assertEqual(alpha.shape, (360, 640))
        reset_state.assert_called_once()
        self.assertEqual(backend.session.run.call_count, 2)
        for call in backend.session.run.call_args_list:
            self.assertEqual(call.args[0], ["pha", "r1o", "r2o", "r3o", "r4o"])


if __name__ == "__main__":
    unittest.main()
