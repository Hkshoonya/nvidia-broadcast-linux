# NVIDIA Broadcast for Linux
# Copyright (c) 2026 doczeus (https://github.com/Hkshoonya)
# Licensed under GPL-3.0-or-later - see LICENSE file
# Original author: doczeus | AI Powered
#
"""Video effects with multi-model segmentation backend.

Supported models:
- RVM (RobustVideoMatting): Person-only matting with recurrent temporal state
- BiRefNet-lite: General object segmentation (chairs, desks, people — anything)
- RMBG-2.0: Best quality general segmentation (non-commercial license)
"""

import os
import platform as _platform
import json
from contextlib import nullcontext
import subprocess
import sys
import tempfile
import time

# Force CUDA device ordering to match nvidia-smi (PCI bus ID order) — Linux only
if _platform.system() != "Darwin":
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import threading
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
import cv2

from nvbroadcast.core.constants import CONFIG_DIR
from nvbroadcast.core.platform import (
    get_trt_cache_dir,
    preload_nvidia_runtime_libs,
    preload_tensorrt_runtime_libs,
)


def _preload_cuda_libs():
    """Pre-load pip-installed NVIDIA libs for ONNX Runtime CUDA + TensorRT.

    Skipped on macOS where CUDA is not available.
    """
    if _platform.system() == "Darwin":
        return
    try:
        preload_nvidia_runtime_libs()
        preload_tensorrt_runtime_libs()
    except Exception:
        pass


_preload_cuda_libs()
import onnxruntime as ort

from nvbroadcast.core.constants import COMPUTE_GPU_INDEX
from nvbroadcast.core.model_download import download_verified_model

_MODELS_DIR = Path(__file__).parent.parent.parent.parent / "models"
_RVM_MOBILE_SHA256 = "88d4531297118f595bf2fd60f6f566aec2e559393802d1f436c380f0cbbd2828"
_RVM_RESNET_SHA256 = "25db300fcb6ee27f941a1b52c97856e8d1f13c7f35817f81a612f89af0e8a85c"
# Official half-precision exports from the same RVM v1.0.0 release.
_RVM_MOBILE_FP16_SHA256 = "6a0d5ce6cc17702613be548559879b4521ed424cfe14ddc48d1acaa44d616f64"
_RVM_RESNET_FP16_SHA256 = "a9266f5046411d604bbff38e18c54bf8c70d85d93bbc400564697590f5712738"
_RVM_RELEASE = "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/"
_RVM_FP16_MODELS = {
    "rvm_mobilenetv3_fp32.onnx": ("rvm_mobilenetv3_fp16.onnx", _RVM_MOBILE_FP16_SHA256),
    "rvm_resnet50_fp32.onnx": ("rvm_resnet50_fp16.onnx", _RVM_RESNET_FP16_SHA256),
}
_LEARNED_REFINER_MODELS = {
    "replace": _MODELS_DIR / "edge_refiner_replace.onnx",
    "remove": _MODELS_DIR / "edge_refiner_remove.onnx",
}

# ─── Model Registry ─────────────────────────────────────────────────────────

MODELS = {
    "rvm": {
        "name": "RVM - Person Matting",
        "description": "Fast person-only matting with temporal consistency",
        "license": "GPL-3.0",
        "type": "recurrent",
        "skip_interval": 1,  # Every frame — RVM is fast and has temporal state
    },
    "isnet": {
        "name": "IS-Net - General Objects",
        "description": "Segments foreground objects with high edge precision",
        "license": "Apache 2.0",
        "type": "single_frame",
        "model": "isnet-general-use.onnx",
        "url": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx",
        "sha256": "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a",
        "input_size": 1024,
        "mean": [0.5, 0.5, 0.5],
        "std": [1.0, 1.0, 1.0],
        "skip_interval": 2,  # Run every 2nd frame to maintain ~30fps display
    },
    "birefnet": {
        "name": "BiRefNet - Best Quality",
        "description": "Highest quality edges (requires 8GB+ free VRAM)",
        "license": "MIT",
        "type": "single_frame",
        "model": "BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
        "url": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
        "sha256": "5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333",
        "input_size": 1024,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "skip_interval": 3,  # Heavy model, skip more frames
    },
}

QUALITY_PRESETS = {
    "performance": {
        "model": "rvm_mobilenetv3_fp32.onnx",
        "url": "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx",
        "sha256": _RVM_MOBILE_SHA256,
        "downsample": 0.25,
        "label": "Performance (fastest, good edges)",
    },
    "balanced": {
        "model": "rvm_mobilenetv3_fp32.onnx",
        "url": "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx",
        "sha256": _RVM_MOBILE_SHA256,
        "downsample": 0.5,
        "label": "Balanced (fast, better edges)",
    },
    "quality": {
        "model": "rvm_resnet50_fp32.onnx",
        "url": "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_resnet50_fp32.onnx",
        "sha256": _RVM_RESNET_SHA256,
        "downsample": 0.375,
        "label": "Quality (detailed edges)",
    },
    "ultra": {
        "model": "rvm_resnet50_fp32.onnx",
        "url": "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_resnet50_fp32.onnx",
        "sha256": _RVM_RESNET_SHA256,
        "downsample": 0.5,
        "label": "Ultra (best quality, sharpest edges)",
    },
}


# ─── Model Backends ──────────────────────────────────────────────────────────

def _cpu_intra_op_threads() -> int | None:
    """Return an explicit CPU video thread limit when one is requested."""
    try:
        requested = int(os.environ.get("NVBROADCAST_CPU_THREADS", ""))
    except ValueError:
        return None
    if requested < 1:
        return None

    cpus = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        try:
            cpus = len(os.sched_getaffinity(0)) or cpus
        except OSError:
            pass
    return min(requested, cpus)


def _create_session(model_path: str, gpu_index: int,
                    use_tensorrt: bool = False,
                    cpu_only: bool = False,
                    trt_cache_path: str | None = None) -> ort.InferenceSession:
    """Create an ONNX Runtime session.

    use_tensorrt=True enables TensorRT EP (Zeus/Killer modes) for 3-5x faster inference.
    First run builds the TRT engine (~30s), cached for instant subsequent loads.

    On macOS: uses CoreML EP (Apple Silicon) or CPU EP as fallback.
    """
    if cpu_only:
        providers = ["CPUExecutionProvider"]
    else:
        from nvbroadcast.core.platform import get_onnx_providers
        providers = get_onnx_providers(gpu_index, use_tensorrt, trt_cache_path=trt_cache_path)
        if Path(model_path).name in _RVM_FP16_NAMES:
            providers = _fp16_cuda_providers(providers)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3
    gpu_ep = any(
        (p[0] if isinstance(p, tuple) else p) in
        ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CoreMLExecutionProvider")
        for p in providers
    )
    try:
        if gpu_ep:
            # Inference runs on the GPU EP; only trivial CPU nodes remain, so
            # a full-core intra-op pool is pure spin-wait waste at video rates.
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
        elif (cpu_threads := _cpu_intra_op_threads()) is not None:
            opts.intra_op_num_threads = cpu_threads
            opts.inter_op_num_threads = 1
        # Live pipelines idle most of each frame budget; spinning workers
        # burn a core each while waiting for the next frame.
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    except Exception as exc:
        print(f"[NV Broadcast] ORT thread-pool tuning unavailable: {exc}", flush=True)
    return ort.InferenceSession(str(model_path), opts, providers=providers)


def _rvm_channel_map(model) -> dict[str, int]:
    """Infer recurrent tensor channel counts from the ONNX graph outputs."""
    channel_map: dict[str, int] = {}
    for value_info in model.graph.output:
        name = value_info.name
        if not (name.startswith("r") and name.endswith("o")):
            continue
        dims = value_info.type.tensor_type.shape.dim
        if len(dims) < 2 or not dims[1].HasField("dim_value"):
            continue
        channel_map[name[:2]] = int(dims[1].dim_value)
    return channel_map


def _set_tensor_shape(value_info, dims: list[int | str]) -> None:
    """Overwrite an ONNX tensor shape with concrete ints or symbolic names."""
    shape = value_info.type.tensor_type.shape.dim
    for dim, value in zip(shape, dims):
        dim.ClearField("dim_value")
        dim.ClearField("dim_param")
        if isinstance(value, int):
            dim.dim_value = value
        else:
            dim.dim_param = value


def _replace_initializer(model, name: str, array) -> None:
    """Insert or replace an ONNX initializer tensor."""
    from onnx import numpy_helper

    for idx, init in enumerate(model.graph.initializer):
        if init.name == name:
            del model.graph.initializer[idx]
            break
    model.graph.initializer.append(numpy_helper.from_array(array, name=name))


def _replace_node_input(node, index: int, value: str) -> None:
    """Set a node input slot, extending the input list if needed."""
    while len(node.input) <= index:
        node.input.append("")
    node.input[index] = value


def _safe_infer_shapes(model, compat_dir: Path):
    """Run ONNX shape inference out-of-process and fall back safely.

    Native ONNX shape inference can abort the interpreter on some local builds
    when operating on partially staticized graphs. The patched model is still
    useful without inferred internal value_info shapes, so keep that model and
    only enrich it when the native helper succeeds.
    """
    import onnx

    compat_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix="onnx-shape-in.",
        suffix=".onnx",
        dir=compat_dir,
        delete=False,
    ) as src_tmp, tempfile.NamedTemporaryFile(
        prefix="onnx-shape-out.",
        suffix=".onnx",
        dir=compat_dir,
        delete=False,
    ) as out_tmp:
        src_path = Path(src_tmp.name)
        out_path = Path(out_tmp.name)

    try:
        onnx.save(model, str(src_path))
        code = (
            "import onnx, sys\n"
            "model = onnx.load(sys.argv[1])\n"
            "model = onnx.shape_inference.infer_shapes(model)\n"
            "onnx.save(model, sys.argv[2])\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code, str(src_path), str(out_path)],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if result.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
            detail = (result.stderr or result.stdout or "").strip()
            if detail:
                print(f"[NV Broadcast] ONNX shape inference skipped: {detail[:240]}", flush=True)
            return model
        return onnx.load(str(out_path))
    except Exception as exc:
        print(f"[NV Broadcast] ONNX shape inference skipped: {exc}", flush=True)
        return model
    finally:
        for path in (src_path, out_path):
            try:
                if path.exists():
                    path.unlink()
            except OSError:
                pass


def _prepare_rvm_tensorrt_model(model_path: Path,
                                infer_shape: tuple[int, int] | None = None,
                                downsample_ratio: float | None = None,
                                recurrent_shapes: dict[str, tuple[int, ...]] | None = None) -> Path:
    """Create a TRT-safe RVM graph by decoupling recurrent state symbols.

    The upstream RVM ONNX export reuses the same symbolic height/width names for
    the full frame input and every recurrent state tensor. TensorRT interprets
    those shared names as equality constraints, which is incorrect and causes
    Zeus/Killer engine build failures. This patch keeps the graph math intact
    and only fixes the tensor metadata for TensorRT.

    When infer_shape is provided, the patch also freezes the input/output resize
    path for that exact frame size so TensorRT does not have to solve the RVM
    dynamic Resize graph on first inference.
    """
    compat_dir = CONFIG_DIR / "trt_models"
    suffix = "_dimfix_v2"
    if infer_shape is not None:
        infer_w, infer_h = infer_shape
        suffix += f"_{infer_w}x{infer_h}"
        if downsample_ratio is not None:
            suffix += f"_ds{int(round(downsample_ratio * 1000.0))}"
    compat_path = compat_dir / f"{model_path.stem}{suffix}{model_path.suffix}"
    try:
        compat_dir.mkdir(parents=True, exist_ok=True)
        if compat_path.exists() and compat_path.stat().st_mtime >= model_path.stat().st_mtime:
            return compat_path

        import onnx

        model = onnx.load(str(model_path))
        channel_map = _rvm_channel_map(model)

        for value_info in list(model.graph.input) + list(model.graph.output):
            name = value_info.name
            if not (name.startswith("r") and name.endswith(("i", "o"))):
                continue
            prefix = name[:2]
            channels = channel_map.get(prefix)
            if recurrent_shapes and prefix in recurrent_shapes:
                _, chan, rh, rw = recurrent_shapes[prefix]
                _set_tensor_shape(value_info, [1, chan, rh, rw])
                continue
            if channels is None:
                continue
            _set_tensor_shape(value_info, [1, channels, f"{name}_h", f"{name}_w"])

        if infer_shape is not None:
            infer_w, infer_h = infer_shape
            for value_info in list(model.graph.input) + list(model.graph.output):
                if value_info.name == "src":
                    _set_tensor_shape(value_info, [1, 3, infer_h, infer_w])
                elif value_info.name == "fgr":
                    _set_tensor_shape(value_info, [1, 3, infer_h, infer_w])
                elif value_info.name == "pha":
                    _set_tensor_shape(value_info, [1, 1, infer_h, infer_w])

            if downsample_ratio is not None:
                resize_scales = np.array(
                    [1.0, 1.0, downsample_ratio, downsample_ratio], dtype=np.float32
                )
                _replace_initializer(model, "nvb_static_resize3_scales", resize_scales)
                rgba_sizes = np.array([1, 4, infer_h, infer_w], dtype=np.int64)
                _replace_initializer(model, "nvb_static_rgb_sizes", rgba_sizes)
                _replace_initializer(model, "nvb_static_alpha_sizes", rgba_sizes)

                for node in model.graph.node:
                    if node.name == "Resize_3":
                        _replace_node_input(node, 2, "nvb_static_resize3_scales")
                    elif node.name == "Resize_292":
                        _replace_node_input(node, 3, "nvb_static_rgb_sizes")
                    elif node.name == "Resize_306":
                        _replace_node_input(node, 3, "nvb_static_alpha_sizes")

            model = _safe_infer_shapes(model, compat_dir)

        with tempfile.NamedTemporaryFile(
            prefix=compat_path.stem + ".",
            suffix=compat_path.suffix + ".tmp",
            dir=compat_dir,
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
        try:
            onnx.save(model, str(tmp_path))
            tmp_path.replace(compat_path)
        finally:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
        return compat_path
    except Exception as exc:
        print(f"[NV Broadcast] TensorRT RVM model patch failed, using original graph: {exc}", flush=True)
        return model_path


# ─── Fused CUDA Kernel (DocZeus/Killer modes) ──────────────────────────────────

_FUSED_COMPOSITE_KERNEL = r'''
__device__ __forceinline__ float clamp01(float value) {
    return fminf(fmaxf(value, 0.0f), 1.0f);
}

__device__ __forceinline__ float sample_clean_color(
    const unsigned char* clean, int clean_w, int clean_h,
    float source_x, float source_y, int channel
) {
    int x0 = (int)floorf(source_x);
    int y0 = (int)floorf(source_y);
    float tx = source_x - floorf(source_x);
    float ty = source_y - floorf(source_y);
    int x1 = x0 + 1;
    int y1 = y0 + 1;
    x0 = x0 < 0 ? 0 : (x0 >= clean_w ? clean_w - 1 : x0);
    x1 = x1 < 0 ? 0 : (x1 >= clean_w ? clean_w - 1 : x1);
    y0 = y0 < 0 ? 0 : (y0 >= clean_h ? clean_h - 1 : y0);
    y1 = y1 < 0 ? 0 : (y1 >= clean_h ? clean_h - 1 : y1);

    float v00 = clean[(y0 * clean_w + x0) * 4 + channel];
    float v01 = clean[(y0 * clean_w + x1) * 4 + channel];
    float v10 = clean[(y1 * clean_w + x0) * 4 + channel];
    float v11 = clean[(y1 * clean_w + x1) * 4 + channel];
    float top = v00 + (v01 - v00) * tx;
    float bottom = v10 + (v11 - v10) * tx;
    return top + (bottom - top) * ty;
}

extern "C" __global__ void fused_composite(
    const unsigned char* fg, const unsigned char* bg,
    const float* alpha, const unsigned char* clean_color,
    const unsigned char* face_mask,
    const float* vignette, unsigned char* output,
    int total_pixels, int frame_width,
    int clean_width, int clean_height, int clean_scale, int despill,
    float enhance_i, float vignette_i, float brightness,
    float contrast, float warmth
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pixels) return;

    int px = idx * 4;
    float a = alpha[idx];
    float ia = 1.0f - a;

    float fb = (float)fg[px];
    float fg_ = (float)fg[px+1];
    float fr = (float)fg[px+2];

    // Keep these thresholds and weights aligned with _despill_fringe_region.
    if (despill && a > 0.025f && a < 0.94f) {
        int x = idx % frame_width;
        int y = idx / frame_width;
        float source_x = ((x + 0.5f) / clean_scale) - 0.5f;
        float source_y = ((y + 0.5f) / clean_scale) - 0.5f;
        // The compact reference stores donor support in its alpha channel.
        // Unsupported cells have zero RGB, never a downsampled camera pixel.
        float support = sample_clean_color(
            clean_color, clean_width, clean_height, source_x, source_y, 3
        ) / 255.0f;
        if (support > 0.5f) {
            float cb = sample_clean_color(
                clean_color, clean_width, clean_height, source_x, source_y, 0) / support;
            float cg = sample_clean_color(
                clean_color, clean_width, clean_height, source_x, source_y, 1) / support;
            float cr = sample_clean_color(
                clean_color, clean_width, clean_height, source_x, source_y, 2) / support;
            float color_delta = (
                fabsf(fb - cb) + fabsf(fg_ - cg) + fabsf(fr - cr)
            ) / 3.0f;

            // Only pull a fringe toward the opaque donor when its color is
            // consistent with spill from the nearby physical camera background.
            // A dark hair strand against a white shirt can be much farther
            // from that background than the shirt is; repainting it is wrong.
            float camera_b = 0.0f, camera_g = 0.0f, camera_r = 0.0f;
            bool background_found = false;
            const int radii[5] = {1, 2, 4, 8, 16};
            for (int step = 0; step < 5 && !background_found; ++step) {
                int radius = radii[step];
                int candidates[4] = {
                    x >= radius ? idx - radius : -1,
                    x + radius < frame_width ? idx + radius : -1,
                    y >= radius ? idx - radius * frame_width : -1,
                    y + radius < total_pixels / frame_width
                        ? idx + radius * frame_width : -1
                };
                for (int direction = 0; direction < 4; ++direction) {
                    int candidate = candidates[direction];
                    if (candidate >= 0 && alpha[candidate] <= 0.025f) {
                        int camera_px = candidate * 4;
                        camera_b = (float)fg[camera_px];
                        camera_g = (float)fg[camera_px + 1];
                        camera_r = (float)fg[camera_px + 2];
                        background_found = true;
                        break;
                    }
                }
            }
            float source_background_delta = (
                fabsf(fb - camera_b) + fabsf(fg_ - camera_g)
                + fabsf(fr - camera_r));
            float donor_background_delta = (
                fabsf(cb - camera_b) + fabsf(cg - camera_g)
                + fabsf(cr - camera_r));
            bool plausible_spill = !background_found
                || source_background_delta <= donor_background_delta + 36.0f;
            if (color_delta > 10.0f && plausible_spill) {
                float source_mean = (fb + fg_ + fr) / 3.0f;
                float clean_mean = (cb + cg + cr) / 3.0f;
                float chroma_delta = (
                    fabsf((fb - source_mean) - (cb - clean_mean))
                    + fabsf((fg_ - source_mean) - (cg - clean_mean))
                    + fabsf((fr - source_mean) - (cr - clean_mean))
                ) / 3.0f;
                float tone_delta = fabsf(source_mean - clean_mean);
                float opacity_weight = clamp01((0.94f - a) / 0.915f);
                float chroma_weight = clamp01((chroma_delta - 5.0f) / 45.0f);
                float tone_weight = clamp01((tone_delta - 12.0f) / 90.0f);
                float blend = fminf(
                    clamp01(
                        0.62f * opacity_weight
                        + 0.68f * chroma_weight
                        + 0.55f * tone_weight
                    ),
                    0.92f
                );
                fb = fb * (1.0f - blend) + cb * blend;
                fg_ = fg_ * (1.0f - blend) + cg * blend;
                fr = fr * (1.0f - blend) + cr * blend;
            }
        }
    }

    // Alpha blend
    float b = fb * a + (float)bg[px] * ia;
    float g = fg_ * a + (float)bg[px+1] * ia;
    float r = fr * a + (float)bg[px+2] * ia;

    // Enhance on face region (brightness + contrast + warmth)
    if (enhance_i > 0.0f && face_mask != NULL) {
        float fm = (float)face_mask[idx] / 255.0f * enhance_i;
        if (fm > 0.01f) {
            float er = (r - 128.0f) * (1.0f + fm * contrast) + 128.0f + fm * brightness;
            float eg = (g - 128.0f) * (1.0f + fm * contrast) + 128.0f + fm * brightness;
            float eb = (b - 128.0f) * (1.0f + fm * contrast) + 128.0f + fm * brightness;
            er += fm * warmth;
            eg += fm * warmth * 0.3f;
            r = r * (1.0f - fm) + er * fm;
            g = g * (1.0f - fm) + eg * fm;
            b = b * (1.0f - fm) + eb * fm;
        }
    }

    // Vignette
    if (vignette != NULL && vignette_i > 0.0f) {
        float v = (1.0f - vignette_i) + vignette_i * vignette[idx];
        r *= v; g *= v; b *= v;
    }

    output[px]   = (unsigned char)fminf(fmaxf(b, 0.0f), 255.0f);
    output[px+1] = (unsigned char)fminf(fmaxf(g, 0.0f), 255.0f);
    output[px+2] = (unsigned char)fminf(fmaxf(r, 0.0f), 255.0f);
    output[px+3] = fg[px+3];
}
'''

_fused_kernel = None

_HOST_TEMPORAL_EMA_OPERATION = r'''
float w = bw;
if (a > emin && a < emax) w = ew;
if (a > fmin && a < fmax) w = fw;
if (cap_first) w = fminf(fmaxf(w, 0.0f), cap);
if (a < p - drop) w *= ds;
if (!cap_first) w = fminf(fmaxf(w, 0.0f), cap);
if (local_release) {
    w *= fminf(fmaxf(__fdiv_rn(0.24f - fabsf(a - p), 0.16f), 0.0f), 1.0f);
}
// CuPy enables flush-to-zero. Keep the final NumPy blend's separate rounded
// operations, including subnormal input/output values, without changing it.
float ip, left, right;
asm("sub.rn.f32 %0, 0f3f800000, %1;" : "=f"(ip) : "f"(w));
asm("mul.rn.f32 %0, %1, %2;" : "=f"(left) : "f"(w), "f"(p));
asm("mul.rn.f32 %0, %1, %2;" : "=f"(right) : "f"(ip), "f"(a));
asm("add.rn.f32 %0, %1, %2;" : "=f"(out) : "f"(left), "f"(right));
'''


def _get_fused_kernel():
    """Lazy-load the fused CUDA kernel."""
    global _fused_kernel
    if _fused_kernel is None:
        try:
            import cupy as cp
            _fused_kernel = cp.RawKernel(_FUSED_COMPOSITE_KERNEL, 'fused_composite')
        except Exception as e:
            print(f"[NV Broadcast] Fused CUDA kernel failed: {e}")
    return _fused_kernel


def _download_model(filename: str, url: str, sha256: str) -> Path:
    """Return a checksum-verified bundled or per-user cached model."""
    return download_verified_model(
        filename,
        url,
        sha256,
        bundled_dir=_MODELS_DIR,
    )


_RVM_FP16_NAMES = frozenset(name for name, _ in _RVM_FP16_MODELS.values())


def _fp16_cuda_providers(providers: list) -> list:
    """Power-of-two arena growth for the FP16 RVM export.

    With kSameAsRequested the FP16 ResNet50 graph at downsample 0.5
    fragments the 2 GB arena a little more every frame and fails after
    about 40 frames; power-of-two growth stays flat (about 500 MiB, less
    than the FP32 model's 780 MiB).
    """
    patched = []
    for provider in providers:
        if isinstance(provider, tuple) and provider[0] == "CUDAExecutionProvider":
            options = dict(provider[1])
            options["arena_extend_strategy"] = "kNextPowerOfTwo"
            provider = (provider[0], options)
        patched.append(provider)
    return patched


def _gpu_has_fast_fp16(gpu_index: int) -> bool:
    """Tensor-core GPUs (compute capability 7.0+) run RVM in FP16 faster.

    Pascal and older execute FP16 at a fraction of FP32 speed, so they keep
    the FP32 model.
    """
    try:
        import cupy as cp
        major = int(str(cp.cuda.Device(gpu_index).compute_capability)[:-1] or 0)
        return major >= 7
    except Exception:
        return False


def _session_io_dtype(session) -> type:
    """Element type the session expects for src and recurrent states."""
    try:
        for value in session.get_inputs():
            if value.name == "src":
                return np.float16 if "float16" in value.type else np.float32
    except Exception:
        pass
    return np.float32


def _get_device_name(session: ort.InferenceSession, gpu_index: int) -> str:
    """Get a human-readable device name from session."""
    active = session.get_providers()[0]
    if "CUDA" in active or "Tensorrt" in active:
        try:
            from nvbroadcast.core.gpu import detect_gpus
            gpus = detect_gpus()
            name = gpus[gpu_index].name if gpu_index < len(gpus) else f"GPU {gpu_index}"
            return f"GPU ({name})"
        except Exception:
            return "GPU"
    return "CPU"


def _release_session(session):
    """Force-release an ONNX Runtime session and its GPU memory."""
    if session is None:
        return
    del session
    import gc
    gc.collect()


class _RVMBackend:
    """RobustVideoMatting — person-only with recurrent temporal states."""

    _BACKLIGHT_QUALITY_PRESETS = frozenset({"quality", "ultra"})

    def __init__(self, gpu_index: int):
        self._gpu_index = gpu_index
        self._quality = "quality"
        self._cpu_only = False
        self.session = None
        self._r1 = self._r2 = self._r3 = self._r4 = None
        self._downsample_ratio = None
        self._state_input_shape = None
        self._active_trt = False
        self._base_model_path = None
        # CUDA sessions may use the FP16 export; CPU and TensorRT sessions
        # always build from the FP32 base model.
        self._cuda_model_path = None
        self._io_dtype_cache = (None, np.float32)
        self._trt_model_path = None
        self._trt_cache_path = None
        self._trt_requested = False
        self._trt_disabled = False
        self._trt_session_shape = None
        self._trt_seed_shape = None
        self._trt_fallback_logged = False
        self._reset_retry_logged = False
        self._runtime_demote_logged = False
        self._cpu_fallback_reported = False
        self._cuda_recovery_logged = False
        # IOBinding state: device-resident recurrent tensors + alpha buffer.
        # Invalidated on every reset/session swap; the numpy _r1.._r4 mirrors
        # stay untouched so the fallback path re-seeds from zeros cleanly.
        self._cupy = None
        self._iob_active = False
        self._iob_shape = None
        self._r_gpu_in = None
        self._r_gpu_out = None
        self._fgr_gpu = None
        self._pha_gpu = None
        self._inference_gamma = None

    def load(
        self,
        quality: str,
        use_tensorrt: bool = False,
        *,
        cpu_only: bool = False,
    ) -> str:
        preset = QUALITY_PRESETS[quality]
        self._quality = quality
        self._cpu_only = bool(cpu_only)
        base_model_path = _download_model(
            preset["model"], preset["url"], preset["sha256"]
        )
        self._base_model_path = base_model_path
        self._trt_requested = bool(use_tensorrt) and not self._cpu_only
        self._cuda_model_path = self._select_cuda_model(base_model_path)
        self._trt_disabled = False
        self._trt_session_shape = None
        self._trt_model_path = base_model_path
        self._trt_cache_path = None
        self._runtime_demote_logged = False
        self._cuda_recovery_logged = False
        self._invalidate_iobinding()

        if self._trt_requested:
            trt_path = base_model_path.with_name(
                base_model_path.stem + "_trt" + base_model_path.suffix
            )
            self._trt_model_path = trt_path if trt_path.exists() else base_model_path
            self._trt_cache_path = str(get_trt_cache_dir(self._gpu_index))
        try:
            self.session = _create_session(
                base_model_path if self._cpu_only else self._cuda_model_path,
                self._gpu_index,
                use_tensorrt=False,
                cpu_only=self._cpu_only,
            )
            if (self._cuda_model_path != base_model_path
                    and self.session.get_providers()[:1] != ["CUDAExecutionProvider"]):
                # FP16 only pays off on CUDA; anything else gets FP32.
                _release_session(self.session)
                self._cuda_model_path = base_model_path
                self.session = _create_session(
                    base_model_path, self._gpu_index, use_tensorrt=False)
        except Exception as exc:
            if self._cpu_only or not self._is_cuda_runtime_error(exc):
                raise
            # Startup can exhaust GPU memory before there is a session for
            # runtime recovery to repair. Keep the requested GPU policy so an
            # explicit mode selection can retry later, but load usable effects.
            self.session = _create_session(
                base_model_path, self._gpu_index, cpu_only=True,
            )
            print(f"[NV Broadcast] RVM GPU initialization failed; using CPU fallback: {exc}", flush=True)

        cpu_fallback = not self._cpu_only and self.session.get_providers() == ["CPUExecutionProvider"]
        self._trt_disabled = cpu_fallback
        self._cpu_fallback_reported = cpu_fallback

        active = self.session.get_providers()[0]
        self._active_trt = "TensorrtExecutionProvider" in active

        self._downsample_ratio = np.array([preset["downsample"]], dtype=np.float32)
        self._r1 = np.zeros((1, 1, 1, 1), dtype=np.float32)
        self._r2 = np.zeros((1, 1, 1, 1), dtype=np.float32)
        self._r3 = np.zeros((1, 1, 1, 1), dtype=np.float32)
        self._r4 = np.zeros((1, 1, 1, 1), dtype=np.float32)
        self._inference_gamma = None
        self._trt_seed_shape = None
        return self._session_description()

    def _select_cuda_model(self, base_model_path: Path) -> Path:
        """Pick the FP16 export for CUDA inference when it is a clear win."""
        fp16 = _RVM_FP16_MODELS.get(base_model_path.name)
        if (
            fp16 is None
            or self._cpu_only
            or self._trt_requested
            or os.getenv("NVBROADCAST_RVM_FP32") == "1"
            or "CUDAExecutionProvider" not in ort.get_available_providers()
            or not _gpu_has_fast_fp16(self._gpu_index)
        ):
            return base_model_path
        filename, sha256 = fp16
        try:
            return _download_model(filename, _RVM_RELEASE + filename, sha256)
        except Exception as exc:
            print(f"[NV Broadcast] FP16 RVM unavailable, using FP32: {exc}", flush=True)
            return base_model_path

    def _io_dtype(self) -> type:
        session = self.session
        cached_session, dtype = self._io_dtype_cache
        if cached_session is not session:
            dtype = _session_io_dtype(session)
            self._io_dtype_cache = (session, dtype)
        return dtype

    def _match_state_dtype(self, dtype) -> None:
        """Recurrent state follows the active session across FP16/FP32 swaps."""
        if self._r1 is not None and self._r1.dtype != dtype:
            self._r1, self._r2, self._r3, self._r4 = (
                r.astype(dtype) for r in (self._r1, self._r2, self._r3, self._r4))

    def _session_description(self) -> str:
        device = _get_device_name(self.session, self._gpu_index)
        msg = f"RVM loaded on {device} | {QUALITY_PRESETS[self._quality]['label']}"
        if not self._cpu_only and self.session.get_providers() == ["CPUExecutionProvider"]:
            msg += " [CPU fallback; select GPU mode to retry]"
        elif self._trt_requested and not self._trt_disabled and not self._active_trt:
            msg += " [TensorRT build on first frame]"
        return msg

    def _release_active_session(self) -> None:
        """Detach the active session before collecting its GPU allocations."""
        session = self.session
        self.session = None
        self._invalidate_iobinding()
        _release_session(session)

    def _fallback_to_cuda(self):
        """Recreate the session on CUDA after TRT runtime/build failure."""
        if self._base_model_path is None or self._cpu_only:
            return
        self._release_active_session()
        self.reset_state()
        self.session = _create_session(self._cuda_model_path or self._base_model_path, self._gpu_index, use_tensorrt=False)
        self._active_trt = False
        self._trt_disabled = True
        self._trt_session_shape = None
        if (not self._trt_fallback_logged
                and self.session.get_providers()[:1] == ["CUDAExecutionProvider"]):
            print("[NV Broadcast] TensorRT runtime failed during inference - falling back to CUDA", flush=True)
            self._trt_fallback_logged = True

    def set_tensorrt_requested(self, enabled: bool) -> None:
        """Update live TRT intent after a UI/profile mode change."""
        self._trt_requested = bool(enabled) and not self._cpu_only
        self._trt_disabled = not self._trt_requested
        self._runtime_demote_logged = False
        self._cpu_fallback_reported = False
        self._cuda_recovery_logged = False
        self._invalidate_iobinding()
        if self._cpu_only:
            self._active_trt = False
            self._trt_session_shape = None
            return
        if self._trt_requested:
            return
        self._active_trt = False
        self._trt_session_shape = None
        if self._base_model_path is None or self.session is None:
            return
        providers = self.session.get_providers()
        if providers and "CUDAExecutionProvider" in providers[0]:
            return
        self._release_active_session()
        self.reset_state()
        self.session = _create_session(self._cuda_model_path or self._base_model_path, self._gpu_index, use_tensorrt=False)

    def _sync_runtime_provider_state(self) -> None:
        """Report provider fallback and keep TensorRT flags aligned with the session."""
        if self.session is None:
            return
        providers = self.session.get_providers()
        if not providers:
            return
        active = providers[0]
        if active == "TensorrtExecutionProvider":
            return
        using_cpu = active == "CPUExecutionProvider"
        if using_cpu and not self._cpu_only and not self._cpu_fallback_reported:
            print("[NV Broadcast] RVM is using CPU inference after GPU fallback", flush=True)
            self._cpu_fallback_reported = True
        if not self._active_trt:
            return
        self._active_trt = False
        self._trt_disabled = True
        self._trt_session_shape = None
        if not using_cpu and not self._runtime_demote_logged:
            provider = "CUDA" if active == "CUDAExecutionProvider" else active
            print(f"[NV Broadcast] TensorRT session demoted to {provider} at runtime", flush=True)
            self._runtime_demote_logged = True

    @staticmethod
    def _is_shape_transition_error(exc: Exception) -> bool:
        """Return True for recoverable recurrent-state shape transitions only."""
        msg = str(exc).lower()
        tokens = (
            "invalid dimensions",
            "got invalid dimensions",
            "shape mismatch",
            "shape inference",
            "mismatch between",
            "dimension mismatch",
            "invalid rank",
            "invalid feed input name",
            "unexpected input data type",
            "tensor shape",
            "cannot broadcast",
            "left operand cannot broadcast",
            "r1i",
            "r2i",
            "r3i",
            "r4i",
        )
        return any(token in msg for token in tokens)

    @staticmethod
    def _is_cuda_runtime_error(exc: Exception) -> bool:
        """Return True for runtime CUDA/ORT failures that require session rebuild."""
        msg = str(exc).lower()
        tokens = (
            "cuda failure",
            "invalid resource handle",
            "cudaeventrecord",
            "cuda stream",
            "cuda_call",
            "cudnn",
            "cuda error",
            "bfcarena::allocaterawinternal",
            "cuda out of memory",
            "cudaerror_memoryallocation",
        )
        arena_exhausted = (
            "available memory of" in msg
            and "requested bytes of" in msg
        )
        return arena_exhausted or any(token in msg for token in tokens)

    def _recover_cuda_session(self, exc: Exception) -> bool:
        """Recreate the CUDA session after a runtime failure."""
        if self._base_model_path is None or self._cpu_only:
            return False
        try:
            self._release_active_session()
            self.reset_state()
            fallback_reason = f"the original runtime failure ({exc})"
            try:
                self.session = _create_session(
                    self._cuda_model_path or self._base_model_path,
                    self._gpu_index,
                    use_tensorrt=False,
                )
            except Exception as cuda_error:
                fallback_reason = f"a CUDA recreation error ({cuda_error})"
                self.session = _create_session(
                    self._base_model_path,
                    self._gpu_index,
                    cpu_only=True,
                )
            active = self.session.get_providers()[0]
            using_cpu = active == "CPUExecutionProvider"
            self._active_trt = False
            self._trt_disabled = using_cpu
            self._trt_session_shape = None
            if not self._cuda_recovery_logged:
                if using_cpu:
                    print(
                        "[NV Broadcast] CUDA recovery is using CPU inference "
                        f"after {fallback_reason}",
                        flush=True,
                    )
                    self._cpu_fallback_reported = True
                else:
                    provider = "CUDA" if active == "CUDAExecutionProvider" else active
                    print(
                        f"[NV Broadcast] Recreated {provider} inference session "
                        f"after runtime failure ({exc})",
                        flush=True,
                    )
                self._cuda_recovery_logged = True
            return True
        except Exception:
            return False

    def _ensure_trt_state(self, src: np.ndarray, infer_w: int, infer_h: int) -> None:
        """Seed TRT recurrent tensors with real feature-map shapes for this input."""
        if (not self._trt_requested or self._trt_disabled or
                self._base_model_path is None or self._trt_model_path is None):
            return
        if self._active_trt and self._trt_session_shape == (infer_w, infer_h):
            return

        warmup_inputs = {
            'src': src,
            'r1i': np.zeros((1, 1, 1, 1), dtype=np.float32),
            'r2i': np.zeros((1, 1, 1, 1), dtype=np.float32),
            'r3i': np.zeros((1, 1, 1, 1), dtype=np.float32),
            'r4i': np.zeros((1, 1, 1, 1), dtype=np.float32),
            'downsample_ratio': self._downsample_ratio,
        }
        warmup_session = self.session
        release_warmup = False
        if warmup_session is None or self._active_trt:
            warmup_session = _create_session(self._base_model_path, self._gpu_index, use_tensorrt=False)
            release_warmup = True
        try:
            outputs = warmup_session.run(None, warmup_inputs)
        finally:
            if release_warmup:
                _release_session(warmup_session)

        self._r1, self._r2 = outputs[2], outputs[3]
        self._r3, self._r4 = outputs[4], outputs[5]
        recurrent_shapes = {
            'r1': outputs[2].shape,
            'r2': outputs[3].shape,
            'r3': outputs[4].shape,
            'r4': outputs[5].shape,
        }
        static_model_path = _prepare_rvm_tensorrt_model(
            self._trt_model_path,
            infer_shape=(infer_w, infer_h),
            downsample_ratio=float(self._downsample_ratio[0]),
            recurrent_shapes=recurrent_shapes,
        )
        new_session = _create_session(
            static_model_path,
            self._gpu_index,
            use_tensorrt=True,
            trt_cache_path=self._trt_cache_path,
        )
        active = new_session.get_providers()[0]
        if "TensorrtExecutionProvider" not in active:
            _release_session(new_session)
            self._trt_disabled = True
            self._trt_session_shape = None
            self._active_trt = False
            if self.session is None or "CUDAExecutionProvider" not in self.session.get_providers()[0]:
                self.session = _create_session(self._cuda_model_path or self._base_model_path, self._gpu_index, use_tensorrt=False)
            return

        old_session = self.session
        self.session = new_session
        if old_session is not None and old_session is not new_session:
            _release_session(old_session)
        self._active_trt = True
        self._trt_session_shape = (infer_w, infer_h)
        self._trt_seed_shape = (infer_w, infer_h)

    # Max input resolution for preprocessing — above this, downsample first.
    # 720p is the sweet spot: fast preprocessing, model quality maintained.
    _MAX_INFER_HEIGHT = 720

    def _ensure_state_shape(self, infer_w: int, infer_h: int) -> None:
        """Reset recurrent state before inference when the active input shape changes."""
        shape = (infer_w, infer_h)
        if self._state_input_shape == shape:
            return
        previous = self._state_input_shape
        if previous is None:
            self._state_input_shape = shape
            return
        self.reset_state(log=True)
        self._state_input_shape = shape

    @staticmethod
    def _target_inference_gamma(rgb: np.ndarray) -> float:
        """Estimate a shadow lift for strongly backlit model input."""
        height, width = rgb.shape[:2]
        step = max(1, min(height // 90, width // 160))
        sample = np.ascontiguousarray(rgb[::step, ::step])
        gray = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY)
        histogram = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
        cumulative = np.cumsum(histogram)
        median = float(np.searchsorted(cumulative, cumulative[-1] * 0.50))
        highlight = float(np.searchsorted(cumulative, cumulative[-1] * 0.95))

        highlight_score = np.clip((highlight - 220.0) / 25.0, 0.0, 1.0)
        shadow_score = np.clip((110.0 - median) / 60.0, 0.0, 1.0)
        contrast_score = np.clip(((highlight - median) - 110.0) / 65.0, 0.0, 1.0)
        lift = np.sqrt(highlight_score * shadow_score * contrast_score)
        return float(1.0 - 0.25 * lift)

    def _resolve_inference_gamma(self, rgb: np.ndarray) -> float:
        """Smooth exposure adaptation so the model input cannot flicker."""
        if self._quality not in self._BACKLIGHT_QUALITY_PRESETS:
            self._inference_gamma = 1.0
            return 1.0

        target = self._target_inference_gamma(rgb)
        if self._inference_gamma is None:
            self._inference_gamma = target
        else:
            rate = 0.18 if target < self._inference_gamma else 0.08
            self._inference_gamma += (target - self._inference_gamma) * rate
        return float(self._inference_gamma)

    @staticmethod
    def _apply_inference_gamma(rgb: np.ndarray, gamma: float) -> np.ndarray:
        if gamma >= 0.995:
            return rgb
        values = np.arange(256, dtype=np.float32) * (1.0 / 255.0)
        lut = np.clip(np.power(values, gamma) * 255.0, 0, 255).astype(np.uint8)
        return cv2.LUT(rgb, lut)

    def infer(self, frame: np.ndarray, width: int, height: int) -> np.ndarray | None:
        # Pre-downsample large frames to reduce preprocessing + inference cost.
        # E.g. 1080p → 720p input saves ~50% time; alpha is upscaled back.
        if height > self._MAX_INFER_HEIGHT:
            scale = self._MAX_INFER_HEIGHT / height
            infer_w = int(width * scale) & ~1  # Even dimensions
            infer_h = self._MAX_INFER_HEIGHT & ~1
            small = cv2.resize(frame, (infer_w, infer_h), interpolation=cv2.INTER_AREA)
        else:
            small = frame
            infer_w, infer_h = width, height

        # Fast normalize: BGRA→RGB + /255 + HWC→NCHW
        rgb = cv2.cvtColor(small, cv2.COLOR_BGRA2RGB)
        gamma = self._resolve_inference_gamma(rgb)
        rgb = self._apply_inference_gamma(rgb, gamma)
        # HWC uint8 -> contiguous 1xCxHxW float32 in one pass; the same
        # float32 multiply as astype(float32) * (1/255), without the extra
        # temporary and ORT's copy of a transposed view.
        src = np.empty((1, 3, infer_h, infer_w), dtype=np.float32)
        np.multiply(rgb.transpose(2, 0, 1), np.float32(1.0 / 255.0),
                    out=src[0], dtype=np.float32)
        self._ensure_state_shape(infer_w, infer_h)
        src32 = src
        io_dtype = self._io_dtype()
        if io_dtype is not np.float32:
            src = src32.astype(io_dtype)
        self._match_state_dtype(io_dtype)

        inputs = {
            'src': src,
            'r1i': self._r1, 'r2i': self._r2,
            'r3i': self._r3, 'r4i': self._r4,
            'downsample_ratio': self._downsample_ratio,
        }
        # The camera frame supplies foreground color. Fetch only the matte
        # and recurrent states, avoiding an unused full-resolution RGB output.
        output_names = ['pha', 'r1o', 'r2o', 'r3o', 'r4o']
        try:
            if self._trt_requested and not self._trt_disabled:
                # TensorRT engines are built from the FP32 model.
                self._ensure_trt_state(src32, infer_w, infer_h)
                self._match_state_dtype(self._io_dtype())
                inputs['src'] = src32.astype(self._io_dtype(), copy=False)
                inputs['r1i'] = self._r1
                inputs['r2i'] = self._r2
                inputs['r3i'] = self._r3
                inputs['r4i'] = self._r4
            outputs = self.session.run(output_names, inputs)
        except Exception as exc:
            if self._active_trt:
                self._fallback_to_cuda()
                self._match_state_dtype(self._io_dtype())
                inputs['src'] = src32.astype(self._io_dtype(), copy=False)
                inputs['r1i'] = self._r1
                inputs['r2i'] = self._r2
                inputs['r3i'] = self._r3
                inputs['r4i'] = self._r4
                outputs = self.session.run(output_names, inputs)
            else:
                # Shape mismatch from resolution change — reset and retry
                if self._is_shape_transition_error(exc):
                    if not self._reset_retry_logged:
                        print(f"[NV Broadcast] RVM state reset after recoverable shape transition: {exc}", flush=True)
                        self._reset_retry_logged = True
                    self.reset_state()
                    self._match_state_dtype(self._io_dtype())
                    self._state_input_shape = (infer_w, infer_h)
                    inputs['r1i'] = self._r1
                    inputs['r2i'] = self._r2
                    inputs['r3i'] = self._r3
                    inputs['r4i'] = self._r4
                    outputs = self.session.run(output_names, inputs)
                elif self._is_cuda_runtime_error(exc) and self._recover_cuda_session(exc):
                    self._match_state_dtype(self._io_dtype())
                    inputs['src'] = src32.astype(self._io_dtype(), copy=False)
                    inputs['r1i'] = self._r1
                    inputs['r2i'] = self._r2
                    inputs['r3i'] = self._r3
                    inputs['r4i'] = self._r4
                    outputs = self.session.run(output_names, inputs)
                else:
                    raise

        self._sync_runtime_provider_state()
        alpha = outputs[0][0, 0]
        if alpha.dtype != np.float32:
            alpha = alpha.astype(np.float32)
        self._r1, self._r2 = outputs[1], outputs[2]
        self._r3, self._r4 = outputs[3], outputs[4]
        self._state_input_shape = (infer_w, infer_h)

        # Upscale to frame resolution if needed (low-res inference modes)
        if alpha.shape[0] != height or alpha.shape[1] != width:
            alpha = np.clip(alpha, 0, 1)
            alpha = cv2.resize(alpha, (width, height), interpolation=cv2.INTER_CUBIC)
            alpha = np.clip(alpha, 0, 1)
        # Always let _refine_alpha handle edge processing — it has the
        # improved pipeline (morph close, bilateral, matte hardening).
        self._lowres_refined = False

        return alpha

    def _preprocess_gpu(self, frame_gpu, infer_w: int, infer_h: int):
        """BGRA uint8 HxWx4 on device -> normalized RGB float32 1x3xh'xw'.

        Bilinear resize (vs INTER_AREA on CPU) is slightly more aliased at
        2/3 scale; RVM downsamples internally again and is robust to it.
        """
        cp = self._cupy
        h, w = frame_gpu.shape[:2]
        rgb_u8 = frame_gpu[..., 2::-1]
        # Backlit shadow lift, same estimator as the numpy infer() path: the
        # gamma target comes from a small strided sample downloaded to CPU
        # (identical histogram math; ~90KB, negligible next to inference)
        # and the lift itself is applied on device. Skipping this here would
        # silently lose backlit stabilization whenever the IOBinding path
        # is active.
        if self._quality in self._BACKLIGHT_QUALITY_PRESETS:
            step = max(1, min(h // 90, w // 160))
            sample = cp.asnumpy(cp.ascontiguousarray(rgb_u8[::step, ::step]))
            gamma = self._resolve_inference_gamma(sample)
        else:
            gamma = self._resolve_inference_gamma(None)
        rgb = rgb_u8.astype(cp.float32)
        if gamma < 0.995:
            rgb = cp.clip(cp.power(rgb * (1.0 / 255.0), gamma) * 255.0,
                          0.0, 255.0)
        if (h, w) != (infer_h, infer_w):
            from cupyx.scipy import ndimage as cndi
            rgb = cndi.zoom(
                rgb, (infer_h / h, infer_w / w, 1), order=1,
                mode="mirror", grid_mode=True)
        src = cp.ascontiguousarray(rgb.transpose(2, 0, 1))[cp.newaxis]
        return cp.ascontiguousarray(src * (1.0 / 255.0))

    def _seed_iobinding(self, src_gpu, infer_w: int, infer_h: int, run_options=None):
        """Warm-up run that seeds device-resident recurrent state.

        Runs the plain numpy path once with zero (1,1,1,1) states (RVM
        auto-shapes them), then copies the recurrent outputs into
        cupy-owned ping-pong buffers. Owning the buffers ourselves (instead
        of holding ORT-allocated OrtValues) keeps their lifetime out of
        ORT's arena, which recycles output allocations across runs.
        Returns the seed frame's alpha (numpy, at infer resolution).
        """
        cp = self._cupy
        io_dtype = self._io_dtype()
        inputs = {
            'src': cp.asnumpy(src_gpu).astype(io_dtype, copy=False),
            'r1i': np.zeros((1, 1, 1, 1), dtype=io_dtype),
            'r2i': np.zeros((1, 1, 1, 1), dtype=io_dtype),
            'r3i': np.zeros((1, 1, 1, 1), dtype=io_dtype),
            'r4i': np.zeros((1, 1, 1, 1), dtype=io_dtype),
            'downsample_ratio': self._downsample_ratio,
        }
        outputs = self.session.run(None, inputs, run_options)
        self._r_gpu_in = [cp.asarray(outputs[i]) for i in (2, 3, 4, 5)]
        self._r_gpu_out = [cp.empty_like(x) for x in self._r_gpu_in]
        self._fgr_gpu = cp.empty((1, 3, infer_h, infer_w), dtype=io_dtype)
        self._pha_gpu = cp.empty((1, 1, infer_h, infer_w), dtype=io_dtype)
        self._iob_shape = (infer_w, infer_h)
        self._iob_active = True
        self._state_input_shape = (infer_w, infer_h)
        return outputs[1][0, 0]

    def infer_gpu(self, frame_gpu, width: int, height: int, run_options=None):
        """Device-resident inference via IOBinding; returns a cupy alpha.

        Returns None when ineligible (TRT requested, non-CUDA session) so the
        caller can use the numpy path. Recurrent state stays on the GPU
        across frames — the numpy path round-trips it host<->device every
        single frame.
        """
        cp = self._cupy
        if cp is None or self.session is None:
            return None
        if self._trt_requested and not self._trt_disabled:
            return None
        providers = self.session.get_providers()
        if not providers or "CUDAExecutionProvider" not in providers[0]:
            return None

        if height > self._MAX_INFER_HEIGHT:
            scale = self._MAX_INFER_HEIGHT / height
            infer_w = int(width * scale) & ~1
            infer_h = self._MAX_INFER_HEIGHT & ~1
        else:
            infer_w, infer_h = width, height

        src_gpu = self._preprocess_gpu(frame_gpu, infer_w, infer_h)
        self._ensure_state_shape(infer_w, infer_h)
        io_dtype = self._io_dtype()
        if io_dtype is not np.float32:
            src_gpu = src_gpu.astype(io_dtype)

        if not self._iob_active or self._iob_shape != (infer_w, infer_h):
            alpha_small = cp.asarray(
                self._seed_iobinding(src_gpu, infer_w, infer_h, run_options))
        else:
            io = self.session.io_binding()
            io.bind_input(
                'src', device_type='cuda', device_id=self._gpu_index,
                element_type=io_dtype, shape=tuple(src_gpu.shape),
                buffer_ptr=src_gpu.data.ptr)
            for name, buf in zip(('r1i', 'r2i', 'r3i', 'r4i'), self._r_gpu_in):
                io.bind_input(
                    name, device_type='cuda', device_id=self._gpu_index,
                    element_type=io_dtype, shape=tuple(buf.shape),
                    buffer_ptr=buf.data.ptr)
            io.bind_cpu_input('downsample_ratio', self._downsample_ratio)
            io.bind_output(
                'fgr', device_type='cuda', device_id=self._gpu_index,
                element_type=io_dtype, shape=tuple(self._fgr_gpu.shape),
                buffer_ptr=self._fgr_gpu.data.ptr)
            io.bind_output(
                'pha', device_type='cuda', device_id=self._gpu_index,
                element_type=io_dtype, shape=(1, 1, infer_h, infer_w),
                buffer_ptr=self._pha_gpu.data.ptr)
            for name, buf in zip(('r1o', 'r2o', 'r3o', 'r4o'), self._r_gpu_out):
                io.bind_output(
                    name, device_type='cuda', device_id=self._gpu_index,
                    element_type=io_dtype, shape=tuple(buf.shape),
                    buffer_ptr=buf.data.ptr)
            # ORT executes on its EP-level stream, which does not wait for
            # cupy's null stream: without this fence it can read src_gpu
            # before _preprocess_gpu's kernels have written it, and RVM on
            # a blank frame emits a flat ~0.96 alpha — a one-frame "blur
            # off" flash on the vcam.
            cp.cuda.get_current_stream().synchronize()
            self.session.run_with_iobinding(io, run_options)
            # Same stream mismatch on the way out; fence before cupy (null
            # stream) reads the bound buffers.
            io.synchronize_outputs()
            # Frame N's recurrent outputs become frame N+1's inputs — no
            # D2H, no ORT-owned allocations: swap the cupy ping-pong pair.
            self._r_gpu_in, self._r_gpu_out = self._r_gpu_out, self._r_gpu_in
            alpha_small = self._pha_gpu[0, 0]

        if alpha_small.dtype != cp.float32:
            alpha_small = alpha_small.astype(cp.float32)
        if alpha_small.shape[0] != height or alpha_small.shape[1] != width:
            from cupyx.scipy import ndimage as cndi
            alpha_small = cp.clip(alpha_small, 0, 1)
            # order=1 (not cubic): the matte is refined and triple-blurred
            # immediately after, so linear upscale is indistinguishable.
            alpha = cndi.zoom(
                alpha_small, (height / alpha_small.shape[0],
                              width / alpha_small.shape[1]),
                order=1, mode="mirror", grid_mode=True)
            alpha = cp.clip(alpha, 0, 1).astype(cp.float32)
        else:
            alpha = alpha_small.astype(cp.float32, copy=True)

        self._lowres_refined = False
        return alpha

    def _invalidate_iobinding(self):
        """Drop device-resident IOBinding state; next GPU frame re-seeds."""
        self._iob_active = False
        self._iob_shape = None
        self._r_gpu_in = None
        self._r_gpu_out = None
        self._fgr_gpu = None
        self._pha_gpu = None

    def reset_state(self, log: bool = True):
        """Reset recurrent states for resolution change.
        Zero (1,1,1,1) tensors trigger RVM's built-in shape auto-detection.
        """
        self._r1 = np.zeros((1, 1, 1, 1), dtype=np.float32)
        self._r2 = np.zeros((1, 1, 1, 1), dtype=np.float32)
        self._r3 = np.zeros((1, 1, 1, 1), dtype=np.float32)
        self._r4 = np.zeros((1, 1, 1, 1), dtype=np.float32)
        self._state_input_shape = None
        self._inference_gamma = None
        self._trt_session_shape = None
        self._trt_seed_shape = None
        self._invalidate_iobinding()
        if log:
            print("[NV Broadcast] RVM recurrent states reset", flush=True)

    def cleanup(self):
        self._release_active_session()
        self._r1 = self._r2 = self._r3 = self._r4 = None
        self._state_input_shape = None
        self._inference_gamma = None
        self._trt_session_shape = None
        self._trt_seed_shape = None
        self._invalidate_iobinding()


class _SingleFrameBackend:
    """Backend for single-frame models (BiRefNet, RMBG-2.0, IS-Net).

    These models have no recurrent state — each frame is independent.
    Temporal smoothing (EMA) is applied to reduce flicker.
    """

    def __init__(self, gpu_index: int, model_key: str, *, cpu_only: bool = False):
        self._gpu_index = gpu_index
        self._model_key = model_key
        self._cpu_only = bool(cpu_only)
        self._info = MODELS[model_key]
        self.session = None
        self._model_path = None
        self._input_size = self._info["input_size"]
        self._input_size_current = self._input_size
        self._fixed_input_size = self._input_size
        self._mean = np.array(self._info["mean"], dtype=np.float32).reshape(1, 1, 3)
        self._std = np.array(self._info["std"], dtype=np.float32).reshape(1, 1, 3)
        self._prev_alpha = None
        self._ema_weight = 0.15  # Temporal smoothing for flicker reduction
        self._fallback_logged = False
        self._cpu_fallback_active = False

    def load(self, quality: str = "") -> str:
        self._model_path = _download_model(
            self._info["model"], self._info["url"], self._info["sha256"]
        )
        try:
            self.session = _create_session(
                self._model_path,
                self._gpu_index,
                cpu_only=self._cpu_only,
            )
            self._cpu_fallback_active = False
        except Exception as exc:
            if self._cpu_only:
                raise
            self.session = self._load_cpu_fallback(exc)
        input_shape = self.session.get_inputs()[0].shape
        if len(input_shape) >= 4 and isinstance(input_shape[2], int) and isinstance(input_shape[3], int):
            self._fixed_input_size = int(input_shape[2])
            self._input_size_current = self._fixed_input_size
        else:
            self._fixed_input_size = None
        device = _get_device_name(self.session, self._gpu_index)
        suffix = " [CPU fallback]" if self._cpu_fallback_active else ""
        return f"{self._info['name']} loaded on {device}{suffix}"

    def _load_cpu_fallback(self, exc: Exception) -> ort.InferenceSession:
        if self._model_path is None:
            raise exc
        session = _create_session(self._model_path, self._gpu_index, cpu_only=True)
        self._cpu_fallback_active = True
        if not self._fallback_logged:
            print(
                f"[NV Broadcast] {self._info['name']} GPU path unavailable, using CPU fallback: {exc}",
                flush=True,
            )
            self._fallback_logged = True
        return session

    def _fallback_to_cpu(self, exc: Exception) -> None:
        if self._cpu_fallback_active:
            raise exc
        _release_session(self.session)
        self.session = self._load_cpu_fallback(exc)
        self.reset_state()

    def _select_input_size(self, width: int, height: int) -> int:
        """Pick a square input size without upscaling far beyond the source frame."""
        if self._fixed_input_size is not None:
            return self._fixed_input_size
        longest = max(width, height)
        target = min(self._input_size_current, longest)
        target = max(512, target)
        target = int(np.ceil(target / 32.0) * 32)
        return min(target, self._input_size_current)

    @staticmethod
    def _candidate_input_sizes(start: int) -> list[int]:
        sizes = [start]
        for candidate in (896, 768, 640, 512):
            if candidate < start:
                sizes.append(candidate)
        deduped: list[int] = []
        for size in sizes:
            if size not in deduped:
                deduped.append(size)
        return deduped

    def infer(self, frame: np.ndarray, width: int, height: int) -> np.ndarray | None:
        # Preprocess: resize to model input, normalize with model-specific mean/std
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
        input_name = self.session.get_inputs()[0].name
        outputs = None
        last_error = None
        requested_size = self._select_input_size(width, height)

        for infer_size in self._candidate_input_sizes(requested_size):
            resized = cv2.resize(rgb, (infer_size, infer_size),
                                 interpolation=cv2.INTER_LINEAR)

            # Normalize: (pixel / 255 - mean) / std
            blob = resized.astype(np.float32) / 255.0
            blob = (blob - self._mean) / self._std
            blob = blob.transpose(2, 0, 1)  # HWC -> CHW
            blob = blob[np.newaxis, ...]  # Add batch dim: 1xCxHxW

            try:
                outputs = self.session.run(None, {input_name: blob})
                self._input_size_current = infer_size
                break
            except Exception as exc:
                if infer_size == requested_size and not self._cpu_fallback_active:
                    message = str(exc).lower()
                    if any(token in message for token in ("memory", "cuda", "cudnn", "bfcarena", "allocate")):
                        self._fallback_to_cpu(exc)
                        outputs = self.session.run(None, {input_name: blob})
                        self._input_size_current = infer_size
                        break
                last_error = exc
                continue

        if outputs is None:
            if not self._fallback_logged and last_error is not None:
                print(
                    f"[NV Broadcast] {self._info['name']} inference failed at <= {requested_size}px: {last_error}",
                    flush=True,
                )
                self._fallback_logged = True
            raise last_error

        # Get alpha from output (sigmoid already applied in most models)
        raw = outputs[0]
        if raw.ndim == 4:
            alpha_small = raw[0, 0]  # 1x1xHxW -> HxW
        elif raw.ndim == 3:
            alpha_small = raw[0]  # 1xHxW -> HxW
        else:
            alpha_small = raw

        # Sigmoid if output is logits (values outside 0-1)
        if alpha_small.min() < -0.1 or alpha_small.max() > 1.1:
            alpha_small = 1.0 / (1.0 + np.exp(-alpha_small))

        alpha_small = np.clip(alpha_small, 0, 1).astype(np.float32)

        # Resize back to frame size
        alpha = cv2.resize(alpha_small, (width, height), interpolation=cv2.INTER_LINEAR)

        # Light temporal smoothing at inference level — just enough to reduce
        # model noise, NOT enough to cause visible lag during movement.
        # Heavy flicker reduction is handled by bilateral filter + compositing layer.
        if self._prev_alpha is not None:
            dropping = alpha < self._prev_alpha
            diff = np.abs(alpha - self._prev_alpha).mean()
            # During motion, almost no smoothing. When still, light smoothing.
            motion_scale = max(0.0, 1.0 - diff * 8.0)
            weight = np.where(
                dropping, 0.02,
                0.12 * motion_scale,
            ).astype(np.float32)
            alpha = weight * self._prev_alpha + (1.0 - weight) * alpha
        self._prev_alpha = alpha

        return alpha

    def reset_state(self):
        self._prev_alpha = None

    def cleanup(self):
        _release_session(self.session)
        self.session = None
        self._prev_alpha = None


# ─── Edge Refinement (Zeus/Killer quality boost) ────────────────────────────

class EdgeRefiner:
    """Neural edge refinement using a second RVM pass at full 720p.

    Runs every Nth frame (configurable) to refine the coarse alpha from
    Zeus (480p) or Killer (360p) modes. Blends refined edges into the
    coarse alpha, keeping sharp interior/exterior from the fast pass.

    Cost: ~30ms per refinement frame. At skip=3 (default), adds ~10ms avg.
    """

    def __init__(self, gpu_index: int):
        self._gpu_index = gpu_index
        self._lock = threading.RLock()
        self._backend = None
        self._initialized = False
        self._skip = 2  # Refine every 2nd frame
        self._counter = 0
        self._cached_refined = None
        self._reset_interval = 30  # Reset recurrent state every N refines (~2s at skip=2, 30fps)

    def initialize(self, quality: str = "quality"):
        """Load same-quality RVM at full 720p for edge refinement.

        Uses the SAME model class as main inference but at full resolution.
        This ensures the refiner is at least as good as the main pass.
        """
        with self._lock:
            if self._initialized:
                return
            self._backend = _RVMBackend(self._gpu_index)
            description = self._backend.load(quality)  # Same model as main (resnet50 for quality)
            self._backend._MAX_INFER_HEIGHT = 720  # Always full resolution
            self._initialized = True
            print(f"[NV Broadcast] Edge refiner initialized (720p {quality}) | {description}")

    def refine(self, frame: np.ndarray, coarse_alpha: np.ndarray,
               width: int, height: int) -> np.ndarray:
        """Refine alpha using full-quality 720p inference.

        On refine frames: run 720p inference, use that alpha entirely.
        On skip frames: blend 80% cached refined + 20% coarse for tracking.
        This gives quality edges from the refiner + position updates from fast pass.
        """
        with self._lock:
            if not self._initialized or self._backend is None:
                return coarse_alpha

            self._counter += 1
            # Reset recurrent state periodically to prevent temporal divergence
            if self._counter % (self._skip * self._reset_interval) == 0:
                self._backend.reset_state()
            if self._counter % self._skip == 0 or self._cached_refined is None:
                try:
                    fine_alpha = self._backend.infer(frame, width, height)
                    if fine_alpha is not None:
                        self._cached_refined = fine_alpha
                        return fine_alpha
                except Exception:
                    pass

            if self._cached_refined is None:
                return coarse_alpha

            # Between refine frames: mostly use cached quality alpha,
            # but blend in coarse for position tracking on movement
            return (0.8 * self._cached_refined + 0.2 * coarse_alpha).astype(np.float32)

    def reset(self):
        with self._lock:
            if self._backend:
                self._backend.reset_state()
            self._cached_refined = None

    def cleanup(self):
        with self._lock:
            if self._backend:
                self._backend.cleanup()
                self._backend = None
            self._initialized = False
            self._cached_refined = None

    def set_gpu_index(self, gpu_index: int) -> bool:
        """Release old-device state before using a different GPU."""
        gpu_index = max(0, int(gpu_index))
        with self._lock:
            if gpu_index == self._gpu_index:
                return False
            if self._backend:
                self._backend.cleanup()
                self._backend = None
            self._initialized = False
            self._cached_refined = None
            self._counter = 0
            self._gpu_index = gpu_index
            return True


class _LearnedMatteRefiner:
    """Optional tiny learned post-refiner for replace/remove mattes.

    Loaded lazily from a locally trained ONNX file if present. This lets the
    runtime benefit from pseudo-label training without making the app depend on
    PyTorch or changing behavior when no trained model exists.
    """

    def __init__(
        self,
        gpu_index: int,
        variant: str,
        *,
        cpu_only: bool = False,
    ):
        self._gpu_index = gpu_index
        self._variant = variant
        self._cpu_only = bool(cpu_only)
        self._model_path = _LEARNED_REFINER_MODELS[variant]
        self._meta_path = self._model_path.with_suffix(".json")
        self._enabled = os.getenv("NVBROADCAST_ENABLE_LEARNED_REFINER", "").lower() in {"1", "true", "yes", "on"}
        self._session = None
        self._lock = threading.RLock()
        self._input_name = None
        self._output_name = None
        self._load_attempted = False
        self._failed = False
        self._target_size = 512
        self._input_channels = 4
        env_cap = os.getenv("NVBROADCAST_LEARNED_REFINER_MAX_SIZE", "").strip()
        try:
            self._runtime_target_size = max(128, int(env_cap)) if env_cap else 256
        except ValueError:
            self._runtime_target_size = 256

    @property
    def available(self) -> bool:
        return self._enabled and self._model_path.exists()

    def _ensure_session(self) -> bool:
        if self._failed:
            return False
        if self._session is not None:
            return True
        if not self.available:
            return False
        if self._load_attempted:
            return False

        self._load_attempted = True
        try:
            if self._meta_path.exists():
                try:
                    meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
                    self._target_size = int(meta.get("size", self._target_size))
                    self._input_channels = int(meta.get("input_channels", self._input_channels))
                    self._runtime_target_size = min(self._target_size, self._runtime_target_size)
                except Exception:
                    pass
            self._session = _create_session(
                str(self._model_path),
                self._gpu_index,
                use_tensorrt=False,
                cpu_only=self._cpu_only,
            )
            self._input_name = self._session.get_inputs()[0].name
            self._output_name = self._session.get_outputs()[0].name
            shape = self._session.get_inputs()[0].shape
            if len(shape) >= 2 and isinstance(shape[1], int):
                self._input_channels = shape[1]
            print(f"[NV Broadcast] Learned {self._variant} refiner loaded from {self._model_path.name}")
            return True
        except Exception as e:
            self._failed = True
            print(f"[NV Broadcast] Learned {self._variant} refiner unavailable: {e}")
            return False

    def _build_trimap(self, matte: np.ndarray) -> np.ndarray:
        fg_threshold = 0.97 if self._variant == "replace" else 0.98
        bg_threshold = 0.03 if self._variant == "replace" else 0.02
        radius = 3 if self._variant == "replace" else 2
        trimap = np.full(matte.shape, 0.5, dtype=np.float32)
        fg_seed = (matte >= fg_threshold).astype(np.uint8)
        bg_seed = (matte <= bg_threshold).astype(np.uint8)
        if radius > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
            fg_seed = cv2.erode(fg_seed, kernel, iterations=1)
            bg_seed = cv2.erode(bg_seed, kernel, iterations=1)
        trimap[bg_seed > 0] = 0.0
        trimap[fg_seed > 0] = 1.0
        return trimap

    def _build_band(self, matte: np.ndarray, trimap: np.ndarray) -> np.ndarray:
        coarse_band = (matte > 0.02) & (matte < 0.98)
        trimap_band = (trimap > 0.25) & (trimap < 0.75)
        band = coarse_band | trimap_band
        if band.any():
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            band = cv2.dilate(band.astype(np.uint8), kernel, iterations=1) > 0
        return band.astype(np.float32)

    def refine(self, frame: np.ndarray, matte: np.ndarray) -> np.ndarray:
        with self._lock:
            return self._refine_locked(frame, matte)

    def _refine_locked(self, frame: np.ndarray, matte: np.ndarray) -> np.ndarray:
        if not self._ensure_session():
            return matte

        transition = ((matte > 0.02) & (matte < 0.98)).astype(np.uint8)
        if transition.any():
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            band = cv2.dilate(transition, kernel, iterations=1) > 0
        else:
            return matte

        height, width = matte.shape[:2]
        ys, xs = np.where(band)
        if ys.size == 0 or xs.size == 0:
            return matte
        pad = 28 if self._variant == "replace" else 24
        x0 = max(0, int(xs.min()) - pad)
        y0 = max(0, int(ys.min()) - pad)
        x1 = min(width, int(xs.max()) + pad + 1)
        y1 = min(height, int(ys.max()) + pad + 1)

        frame_roi = frame[y0:y1, x0:x1]
        matte_roi = matte[y0:y1, x0:x1]
        band_roi = band[y0:y1, x0:x1]

        roi_h, roi_w = matte_roi.shape[:2]
        target_size = max(128, self._runtime_target_size)
        scale = min(1.0, float(target_size) / float(max(roi_h, roi_w)))
        if scale < 1.0:
            work_w = max(16, int(round(roi_w * scale)))
            work_h = max(16, int(round(roi_h * scale)))
            frame_work = cv2.resize(frame_roi, (work_w, work_h), interpolation=cv2.INTER_AREA)
            matte_work = cv2.resize(matte_roi, (work_w, work_h), interpolation=cv2.INTER_LINEAR)
        else:
            frame_work = frame_roi
            matte_work = matte_roi

        rgb = cv2.cvtColor(frame_work, cv2.COLOR_BGRA2RGB).astype(np.float32) * (1.0 / 255.0)
        channels = [rgb.transpose(2, 0, 1), matte_work[None, :, :]]
        if self._input_channels >= 6:
            trimap_work = self._build_trimap(matte_work)
            band_work = self._build_band(matte_work, trimap_work)
            channels.extend([trimap_work[None, :, :], band_work[None, :, :]])
        tensor = np.concatenate(channels, axis=0)[None, ...].astype(np.float32)

        try:
            output = self._session.run([self._output_name], {self._input_name: tensor})[0]
        except Exception as e:
            print(f"[NV Broadcast] Learned {self._variant} refiner failed: {e}")
            return matte

        refined = np.clip(output[0, 0], 0.0, 1.0).astype(np.float32)
        if refined.shape != matte_roi.shape:
            refined = cv2.resize(refined, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)

        max_delta = 0.12 if self._variant == "replace" else 0.10
        clipped = np.clip(refined, matte_roi - max_delta, matte_roi + max_delta)
        blend = 0.55 if self._variant == "replace" else 0.60
        result = matte.copy()
        result_roi = result[y0:y1, x0:x1]
        result_roi[band_roi] = matte_roi[band_roi] * (1.0 - blend) + clipped[band_roi] * blend
        result[result < 0.02] = 0.0
        result[result > 0.985] = 1.0
        return result.astype(np.float32)

    def cleanup(self):
        with self._lock:
            _release_session(self._session)
            self._session = None

    def set_cpu_only(self, cpu_only: bool) -> None:
        """Apply a provider-policy change before the next lazy load."""
        cpu_only = bool(cpu_only)
        with self._lock:
            if cpu_only == self._cpu_only:
                return
            _release_session(self._session)
            self._session = None
            self._cpu_only = cpu_only
            self._load_attempted = False
            self._failed = False

    def set_gpu_index(self, gpu_index: int) -> bool:
        """Release a loaded session before changing its target device."""
        gpu_index = max(0, int(gpu_index))
        with self._lock:
            if gpu_index == self._gpu_index:
                return False
            _release_session(self._session)
            self._session = None
            self._gpu_index = gpu_index
            self._load_attempted = False
            self._failed = False
            return True


# ─── Main VideoEffects Class ─────────────────────────────────────────────────

# uint8 -> float32 via the exact products float32(v) * float32(1/255); a
# table lookup returns bit-identical values to u8.astype(float32) * (1/255)
# without a full-frame cast plus multiply.
_U8_TO_UNIT_F32 = np.arange(256, dtype=np.float32) * np.float32(1.0 / 255.0)
_U8_TO_UNIT_F32.flags.writeable = False


def _u8_to_unit_float(values_u8: np.ndarray) -> np.ndarray:
    """Equivalent of ``values_u8.astype(np.float32) * (1.0 / 255.0)``."""
    if values_u8.dtype != np.uint8 or values_u8.ndim not in (2, 3) or values_u8.size == 0:
        return values_u8.astype(np.float32) * (1.0 / 255.0)
    return cv2.LUT(values_u8, _U8_TO_UNIT_F32)


def _unit_float_to_u8(alpha: np.ndarray) -> np.ndarray:
    """Equivalent of ``np.clip(alpha * 255, 0, 255).astype(np.uint8)``.

    The same multiply and clip, done on one temporary instead of two.
    """
    scaled = np.multiply(alpha, 255)
    np.clip(scaled, 0, 255, out=scaled)
    return scaled.astype(np.uint8)


class _InferredFrame(NamedTuple):
    """Raw model output awaiting VideoEffects.finish_alpha()."""

    frame: np.ndarray
    width: int
    height: int
    matte_version: int | None
    raw: tuple | None


class PreparedFrame(NamedTuple):
    """A camera frame paired with the alpha inferred for it (see prepare_alpha)."""

    frame: np.ndarray
    alpha: np.ndarray | None
    source_alpha: np.ndarray | None
    matte_version: int | None
    # Serial of the committed alpha when it was snapshotted (pipelines only):
    # later stages must not re-derive it after a newer frame has committed.
    alpha_serial: int | None = None
    # Alpha-only replacement matte, precomputed by prepare_replace_matte().
    replace_matte: np.ndarray | None = None


class VideoEffects:
    _DETAIL_QUALITY_PRESETS = frozenset({"quality", "ultra"})

    def __init__(self, gpu_index: int = COMPUTE_GPU_INDEX, edge_config=None,
                 compositing: str = "cpu"):
        self._gpu_index = gpu_index
        self._initialized = False
        self._lock = threading.RLock()
        # Only the capture thread's inline GPU inference uses these options.
        # Quit can request termination without acquiring the model lock.
        self._inline_gpu_run_options = ort.RunOptions()
        # Inference may run asynchronously with composition. Only device/cache
        # publication shares this lock; order is _lock -> this -> _state_lock.
        self._gpu_cache_lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._quality = "quality"
        self._model_type = "rvm"
        self._backend = None
        # CPU processing modes must govern inference as well as compositing.
        # Keeping this separate from the concrete ORT session lets a live mode
        # change build and warm the replacement before swapping it in.
        self._cpu_inference = compositing == "cpu"
        self._edge_config = edge_config
        self._use_tensorrt = False   # Zeus/Killer mode
        self._use_fused_kernel = False  # DocZeus/Killer mode
        self._requested_non_trt_infer_height = 720
        self._edge_refine_enabled = False  # Edge refinement toggle
        self._edge_refiner = EdgeRefiner(gpu_index)
        self._learned_refiners = {
            "replace": _LearnedMatteRefiner(
                gpu_index, "replace", cpu_only=self._cpu_inference
            ),
            "remove": _LearnedMatteRefiner(
                gpu_index, "remove", cpu_only=self._cpu_inference
            ),
        }
        self._compositing = "cpu"
        self._cupy = None  # Lazy-loaded cupy module
        self._temporal_gpu_kernels = {}
        self._temporal_gpu_failed_devices = set()
        # Effect state
        self._bg_removal_enabled = False
        self._bg_mode = "blur"
        self._bg_image = None
        self._bg_image_path = ""
        self._blur_sigma = 1.5 + 58.5 * (0.7 ** 1.5)
        self._blur_dim = 0.0
        self._blur_desaturate = 0.0
        self._intensity = 0.7
        self._frame_size = None
        self._resized_bg = None
        self._bg_resized = None  # Used by fused kernel path (_get_bg_image)
        self._green_bg = None
        self._frame_counter = 0
        self._cached_alpha = None
        # Keep the model's color-mixing confidence paired with its refined
        # matte. Sharpened opacity no longer describes camera RGB mixtures.
        self._cached_source_alpha = None
        self._pending_source_alpha = None
        self._prev_alpha = None  # Previous frame's alpha for temporal smoothing
        self._stable_alpha = None  # Pre-tightened alpha for replacement smoothing
        self._cached_replace_matte = None
        self._cached_replace_matte_source_serial = None
        self._latest_final_matte_u8 = None
        self._latest_final_matte_size = None
        self._matte_version = 0
        self._cached_alpha_serial = 0
        self._skip_interval = 1
        self._temporal_strength = 0.34  # EMA weight for temporal smoothing
        self._engine_reload_generation = 0
        self._engine_reload_in_progress = False
        self._engine_reload_target = None
        self._engine_reload_lock = threading.Lock()
        self._last_frame_size = None
        self._fused_face_mask = None
        self._fused_vignette = None
        self._fused_enhance_intensity = 0.0
        self._fused_vignette_intensity = 0.0
        self._fused_brightness = 0.0
        self._fused_contrast = 0.0
        self._fused_warmth = 0.0
        self._fused_bg_gpu = None
        self._fused_bg_source_id = None
        self._fused_bg_size = None
        self._fused_face_mask_gpu = None
        self._fused_face_mask_source_id = None
        self._fused_vignette_gpu = None
        self._fused_vignette_source_id = None
        self._fused_green_bg_gpu = None
        self._fused_green_bg_size = None
        self.last_output_composited = False
        # Whether the most recent composite already mirrored on-GPU
        self.last_output_mirrored = False
        # Enhance/vignette applied to the current returned output, not merely
        # overlay inputs offered before a possible fused-compositor fallback.
        self.last_output_face_overlay = (False, False)
        # GPU-resident matte pipeline state (blur mode + fused kernel only)
        self._prev_alpha_gpu = None
        self._latest_final_matte_u8_gpu = None
        self._gpu_morph_footprints = {}
        self._gpu_matte_warned = False
        self._gpu_infer_warned = False
        # Replace mode joins the device-resident matte path until a GPU
        # step fails once; then Replace stays on the CPU helpers.
        self._gpu_replace_failed = False
        # (frame, frame_gpu) from GPU inference, reused by _composite_fused
        self._pending_frame_gpu = None
        # Replace-mode fringe despill depends only on the camera frame and the
        # model's source alpha, so it overlaps the final-matte pass on a helper
        # thread. Both are pure functions of their inputs; output is unchanged.
        self._despill_executor = None
        self._despill_executor_lock = threading.Lock()
        # Serializes the replacement-matte history (_stable_alpha and the
        # replace cache) when it is computed on a pipeline stage thread.
        self._replace_matte_lock = threading.RLock()

        # A saved GPU preference can fall back to CPU in a new runtime. The
        # provider transition reads reload/cache state, so initialize it first.
        if compositing != "cpu":
            self.set_compositing(compositing)

        # Alpha refinement
        self._apply_edge_config(edge_config)
        self._refresh_temporal_strength()

    def reset_cached_mattes(self):
        with self._gpu_cache_lock:
            self._reset_cached_mattes_locked()

    def _reset_cached_mattes_locked(self):
        """Reset cached mattes after mode, resolution, or backend changes."""
        with self._state_lock:
            self._matte_version += 1
            self._cached_alpha = None
            self._cached_source_alpha = None
            self._pending_source_alpha = None
            self._prev_alpha = None
            self._prev_alpha_gpu = None
            self._stable_alpha = None
            self._cached_replace_matte = None
            self._cached_replace_matte_source_serial = None
            self._latest_final_matte_u8 = None
            self._latest_final_matte_u8_gpu = None
            self._latest_final_matte_size = None
        self._reset_fused_gpu_caches(clear_bg=False)

    def _reset_gpu_device_state(self) -> None:
        with self._gpu_cache_lock:
            self._reset_gpu_device_state_locked()

    def _reset_gpu_device_state_locked(self) -> None:
        """Drop every cached object that may belong to the selected GPU."""
        self.reset_cached_mattes()
        with self._state_lock:
            self._pending_frame_gpu = None
        self._gpu_morph_footprints = {}
        self._temporal_gpu_kernels = {}
        self._temporal_gpu_failed_devices = set()
        self._gpu_matte_warned = False
        self._gpu_infer_warned = False
        self._gpu_replace_failed = False
        self._reset_fused_gpu_caches(clear_bg=True)

    def _prepare_backend_handoff(self):
        with self._gpu_cache_lock:
            self._prepare_backend_handoff_locked()

    def _prepare_backend_handoff_locked(self):
        """Invalidate temporal state while keeping the last matte visible."""
        with self._state_lock:
            self._matte_version += 1
            self._pending_source_alpha = None
            self._prev_alpha = None
            self._prev_alpha_gpu = None
            self._stable_alpha = None
            self._cached_replace_matte = None
            self._cached_replace_matte_source_serial = None
            self._latest_final_matte_u8 = None
            self._latest_final_matte_u8_gpu = None
            self._latest_final_matte_size = None
        self._reset_fused_gpu_caches(clear_bg=False)

    def _matte_snapshot(self) -> tuple[np.ndarray | None, int]:
        """Return the current cached alpha and its generation."""
        with self._state_lock:
            return self._cached_alpha, self._matte_version

    def _matte_color_snapshot(self):
        """Read opacity and its source confidence together for CPU-frame paths."""
        with self._state_lock:
            return self._cached_alpha, self._cached_source_alpha, self._matte_version

    def latest_final_matte_u8(self, width: int, height: int) -> np.ndarray | None:
        """Return the most recent per-frame final matte, if it matches this frame size."""
        with self._gpu_cache_lock, self._state_lock:
            if self._latest_final_matte_size != (width, height):
                return None
            if self._latest_final_matte_u8 is None:
                # GPU matte path stores the u8 matte on-device; download only
                # when a CPU consumer (e.g. relighting) actually asks for it.
                if self._latest_final_matte_u8_gpu is None:
                    return None
                with self._cupy.cuda.Device(self._gpu_index):
                    self._latest_final_matte_u8 = self._cupy.asnumpy(
                        self._latest_final_matte_u8_gpu)
            return self._latest_final_matte_u8.copy()

    def _remember_frame_size(self, width: int, height: int) -> None:
        """Track the most recent live frame size for backend handoff warmup."""
        with self._state_lock:
            self._last_frame_size = (width, height)

    def set_fused_face_overlay(
        self,
        face_mask: np.ndarray | None,
        vignette: np.ndarray | None,
        enhance_intensity: float = 0.0,
        vignette_intensity: float = 0.0,
        brightness: float = 0.0,
        contrast: float = 0.0,
        warmth: float = 0.0,
    ) -> None:
        with self._gpu_cache_lock:
            self._set_fused_face_overlay_locked(
                face_mask, vignette, enhance_intensity, vignette_intensity,
                brightness, contrast, warmth)

    def _set_fused_face_overlay_locked(
        self, face_mask, vignette, enhance_intensity, vignette_intensity,
        brightness, contrast, warmth,
    ) -> None:
        """Provide optional face overlay inputs for the fused CUDA compositor."""
        self._fused_face_mask = face_mask
        self._fused_vignette = vignette
        self._fused_enhance_intensity = float(enhance_intensity)
        self._fused_vignette_intensity = float(vignette_intensity)
        self._fused_brightness = float(brightness)
        self._fused_contrast = float(contrast)
        self._fused_warmth = float(warmth)
        if face_mask is None:
            self._fused_face_mask_gpu = None
            self._fused_face_mask_source_id = None
        if vignette is None:
            self._fused_vignette_gpu = None
            self._fused_vignette_source_id = None

    def _reset_fused_gpu_caches(self, clear_bg: bool = True) -> None:
        with self._gpu_cache_lock:
            self._reset_fused_gpu_caches_locked(clear_bg)

    def _reset_fused_gpu_caches_locked(self, clear_bg: bool = True) -> None:
        self._fused_face_mask_gpu = None
        self._fused_face_mask_source_id = None
        self._fused_vignette_gpu = None
        self._fused_vignette_source_id = None
        if clear_bg:
            self._fused_bg_gpu = None
            self._fused_bg_source_id = None
            self._fused_bg_size = None
            self._fused_green_bg_gpu = None
            self._fused_green_bg_size = None

    def _commit_alpha(self, alpha: np.ndarray, matte_version: int) -> bool:
        with self._gpu_cache_lock:
            with self._state_lock:
                if matte_version != self._matte_version:
                    return False
            return self._commit_alpha_on_device(alpha, matte_version)

    def _commit_alpha_on_device(self, alpha: np.ndarray, matte_version: int) -> bool:
        """Store an alpha mask only if matte state has not been invalidated."""
        if self._alpha_is_degenerate(alpha):
            return False
        with self._state_lock:
            if matte_version != self._matte_version:
                return False
            pending = self._pending_source_alpha
            self._cached_source_alpha = (
                pending[1] if pending is not None and pending[0] is alpha else None
            )
            if pending is not None and pending[0] is alpha:
                self._pending_source_alpha = None
            self._cached_alpha = alpha
            self._cached_alpha_serial += 1
            return True

    def _alpha_is_degenerate(self, alpha) -> bool:
        """Reject a flat all-foreground matte (inference saw a blank frame).

        A constant high-alpha plane disables the background effect for one
        frame — a visible flash. A constant LOW plane is a legitimate empty
        scene and passes through. Keeping the previous matte for one
        inference is invisible; committing the degenerate one is not.
        """
        try:
            is_gpu = isinstance(alpha, getattr(self._cupy, "ndarray", ()))
            with self._gpu_cache_lock if is_gpu else nullcontext():
                context = self._cupy.cuda.Device(self._gpu_index) if is_gpu else nullcontext()
                with context:
                    lo = float(alpha.min())
                    if lo < 0.5:
                        return False
                    spread = float(alpha.max()) - lo
                    if spread > 0.005:
                        return False
        except Exception:
            return False
        now = time.monotonic()
        if now - getattr(self, "_degenerate_matte_logged", 0.0) > 30.0:
            self._degenerate_matte_logged = now
            print(f"[NV Broadcast] Rejected degenerate matte "
                  f"(flat alpha {lo:.3f})", flush=True)
        return True

    @property
    def available(self) -> bool:
        return self._initialized

    @property
    def enabled(self) -> bool:
        return self._bg_removal_enabled

    @enabled.setter
    def enabled(self, value: bool):
        if value != self._bg_removal_enabled:
            self.reset_cached_mattes()
        self._bg_removal_enabled = value
        if value and not self._initialized:
            self.initialize()

    @property
    def mode(self) -> str:
        return self._bg_mode

    @mode.setter
    def mode(self, value: str):
        if value in ("blur", "replace", "remove"):
            if value != self._bg_mode:
                self._bg_mode = value
                self._refresh_temporal_strength()
                self.reset_cached_mattes()

    @property
    def model_type(self) -> str:
        return self._model_type

    @property
    def quality(self) -> str:
        return self._quality

    @quality.setter
    def quality(self, value: str):
        with self._lock:
            if self._model_type != "rvm":
                return  # Quality presets only apply to RVM
            if value not in QUALITY_PRESETS or value == self._quality:
                return
            self._quality = value
            if self._initialized:
                # Every preset change can alter the model or recurrent tensor
                # dimensions. Rebuild the session instead of mutating a live
                # RVM session, whose CUDA arena retains the old allocation
                # pattern.
                self._schedule_engine_reload(
                    self._use_tensorrt,
                    self._resolve_max_infer_height(),
                )

    @property
    def intensity(self) -> float:
        return self._intensity

    @intensity.setter
    def intensity(self, value: float):
        self._intensity = max(0.0, min(1.0, value))
        # Sigma up to 60 with a perceptual curve: fine control at the low
        # end, and slider max fully abstracts a 1080p background (the
        # previous ksize-99 cap topped out around sigma 15, which still
        # left shapes recognizable). Large radii are computed on a
        # quarter-res image, so the top of the range costs less than the
        # old full-res kernel did.
        self._blur_sigma = 1.5 + 58.5 * (self._intensity ** 1.5)

    @property
    def blur_dim(self) -> float:
        return self._blur_dim

    @blur_dim.setter
    def blur_dim(self, value: float):
        """Darken the blurred background (0 = off, 1 = strong dim)."""
        self._blur_dim = max(0.0, min(1.0, value))

    @property
    def blur_desaturate(self) -> float:
        return self._blur_desaturate

    @blur_desaturate.setter
    def blur_desaturate(self, value: float):
        """Desaturate the blurred background (0 = full color, 1 = gray)."""
        self._blur_desaturate = max(0.0, min(1.0, value))

    def set_model(self, model_type: str):
        """Switch segmentation model."""
        if model_type not in MODELS or model_type == self._model_type:
            return
        self._model_type = model_type
        # Apply per-model frame skip interval
        model_info = MODELS[model_type]
        self._skip_interval = model_info.get("skip_interval", 1)
        self._refresh_temporal_strength()
        if self._initialized:
            self._cleanup_backend()
            self.initialize()

    def set_background_image(self, image_path: str) -> bool:
        if not image_path or not os.path.exists(image_path):
            self._bg_image = None
            self._bg_image_path = ""
            self._resized_bg = None
            self._bg_resized = None
            self._reset_fused_gpu_caches(clear_bg=True)
            with self._state_lock:
                self._stable_alpha = None
            return False

        # SVG support via librsvg (renders to raster at high quality)
        if image_path.lower().endswith('.svg') or image_path.lower().endswith('.svgz'):
            img = self._load_svg(image_path)
        else:
            img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)

        if img is None:
            return False
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
        elif img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        self._bg_image = img
        self._bg_image_path = image_path
        self._frame_size = None
        self._resized_bg = None
        self._bg_resized = None
        self._reset_fused_gpu_caches(clear_bg=True)
        with self._state_lock:
            self._stable_alpha = None
        return True

    @staticmethod
    def _load_svg(path: str) -> np.ndarray | None:
        """Render SVG to BGRA numpy array using GdkPixbuf."""
        try:
            import gi
            gi.require_version('GdkPixbuf', '2.0')
            from gi.repository import GdkPixbuf

            # Load SVG at high resolution
            pixbuf = GdkPixbuf.Pixbuf.new_from_file_at_scale(path, 1920, -1, True)
            if pixbuf is None:
                return None

            w = pixbuf.get_width()
            h = pixbuf.get_height()
            channels = pixbuf.get_n_channels()
            rowstride = pixbuf.get_rowstride()
            data = pixbuf.get_pixels()

            # GdkPixbuf gives RGBA, convert to BGRA for OpenCV
            img = np.frombuffer(data, dtype=np.uint8).reshape(h, rowstride // channels, channels)
            img = img[:h, :w, :].copy()
            if channels >= 3:
                img[:, :, [0, 2]] = img[:, :, [2, 0]]  # RGB → BGR
            if channels == 3:
                # Add alpha channel
                alpha = np.full((h, w, 1), 255, dtype=np.uint8)
                img = np.concatenate([img, alpha], axis=2)
            return img
        except Exception as e:
            print(f"[NV Broadcast] SVG load failed: {e}")
            return None

    def _build_backend(self):
        """Create and load a backend for the current model/settings."""
        if self._model_type == "rvm":
            backend = _RVMBackend(self._gpu_index)
            msg = backend.load(
                self._quality,
                use_tensorrt=self._use_tensorrt,
                cpu_only=self._cpu_inference,
            )
            if hasattr(backend, "_MAX_INFER_HEIGHT"):
                backend._MAX_INFER_HEIGHT = self._resolve_max_infer_height()
        else:
            backend = _SingleFrameBackend(
                self._gpu_index,
                self._model_type,
                cpu_only=self._cpu_inference,
            )
            msg = backend.load()
        return backend, msg

    def _resolve_max_infer_height(self) -> int:
        """Return the active RVM infer-height cap for the current engine mode."""
        if self._use_tensorrt and self._use_fused_kernel:
            return 360
        if self._use_tensorrt:
            return 480
        return self._requested_non_trt_infer_height

    def set_profile_infer_height(self, infer_h: int) -> None:
        """Update the non-TensorRT infer-height cap driven by the profile."""
        infer_h = int(infer_h) & ~1
        infer_h = max(240, min(720, infer_h))
        if infer_h == self._requested_non_trt_infer_height:
            return
        self._requested_non_trt_infer_height = infer_h
        if self._use_tensorrt:
            return
        if self._backend and hasattr(self._backend, "_MAX_INFER_HEIGHT"):
            changed = False
            old_h = infer_h
            with self._lock:
                backend = self._backend
                if backend is None or not hasattr(backend, "_MAX_INFER_HEIGHT"):
                    return
                old_h = backend._MAX_INFER_HEIGHT
                if old_h != infer_h:
                    backend._MAX_INFER_HEIGHT = infer_h
                    backend.reset_state()
                    changed = True
            if changed:
                self.reset_cached_mattes()
                print(f"[NV Broadcast] Inference resolution: {old_h}p → {infer_h}p")

    def initialize(self) -> bool:
        """Initialize the active model backend."""
        if self._initialized:
            return True

        try:
            backend, msg = self._build_backend()

            with self._lock:
                self._backend = backend
                self._initialized = True

            print(f"[NV Broadcast] {msg}")
            return True

        except Exception as e:
            print(f"[NV Broadcast] Failed to initialize model: {e}")
            return False

    def _schedule_engine_reload(self, use_tensorrt: bool, infer_h: int) -> None:
        """Reload the backend in the background and swap atomically when ready."""
        with self._lock:
            self._engine_reload_generation += 1
            generation = self._engine_reload_generation
            old_backend = self._backend
            self._engine_reload_in_progress = True
            target_policy = self._engine_policy(
                use_tensorrt,
                infer_h,
            )
            self._engine_reload_target = target_policy
        with self._state_lock:
            warm_size = self._last_frame_size
        warm_frame = None
        if warm_size is not None:
            warm_width, warm_height = warm_size
            warm_frame = np.zeros((warm_height, warm_width, 4), dtype=np.uint8)
            warm_frame[:, :, 3] = 255

        def _worker():
            with self._engine_reload_lock:
                with self._lock:
                    if generation != self._engine_reload_generation:
                        return
                backend = None
                try:
                    backend, msg = self._build_backend()
                    if hasattr(backend, '_MAX_INFER_HEIGHT'):
                        old_h = backend._MAX_INFER_HEIGHT
                        backend._MAX_INFER_HEIGHT = infer_h
                        if old_h != infer_h:
                            backend.reset_state()
                    else:
                        old_h = infer_h

                    if warm_frame is not None:
                        try:
                            backend.infer(warm_frame, warm_frame.shape[1], warm_frame.shape[0])
                        except Exception as warm_error:
                            raise RuntimeError(f"backend warmup failed: {warm_error}") from warm_error
                        if isinstance(backend, _RVMBackend):
                            msg = backend._session_description()

                    with self._lock:
                        if generation != self._engine_reload_generation:
                            backend.cleanup()
                            return
                        previous = self._backend
                        self._backend = backend
                        self._initialized = True
                        self._engine_reload_in_progress = False
                        self._engine_reload_target = None
                    self._prepare_backend_handoff()
                    if previous is not None and previous is not backend:
                        previous.cleanup()
                    print(f"[NV Broadcast] {msg}")
                    if hasattr(backend, '_MAX_INFER_HEIGHT') and old_h != infer_h:
                        print(f"[NV Broadcast] Inference resolution: {old_h}p → {infer_h}p")
                except Exception as e:
                    print(f"[NV Broadcast] Failed to reload model backend: {e}")
                    if backend is not None and backend is not old_backend:
                        try:
                            backend.cleanup()
                        except Exception:
                            pass
                    discarded_incompatible_backend = False
                    with self._lock:
                        if generation == self._engine_reload_generation:
                            self._engine_reload_in_progress = False
                            target_cpu_only = target_policy[3]
                            target_gpu_index = target_policy[5]
                            old_cpu_only = bool(
                                getattr(old_backend, "_cpu_only", target_cpu_only)
                            )
                            old_gpu_index = int(
                                getattr(old_backend, "_gpu_index", target_gpu_index)
                            )
                            old_is_compatible = (
                                old_cpu_only == target_cpu_only
                                and old_gpu_index == target_gpu_index
                            )
                            if old_backend is not None and old_is_compatible:
                                self._backend = old_backend
                                self._initialized = True
                            else:
                                if old_backend is not None:
                                    try:
                                        old_backend.cleanup()
                                    except Exception:
                                        pass
                                self._backend = None
                                self._initialized = False
                                discarded_incompatible_backend = True
                            self._engine_reload_target = None
                            if discarded_incompatible_backend:
                                self._reset_gpu_device_state()

        threading.Thread(target=_worker, daemon=True).start()

    def update_alpha(self, frame_data: bytes, width: int, height: int) -> None:
        """Run inference to update the cached alpha mask. Call from background thread."""
        if not self._bg_removal_enabled or not self._initialized:
            return
        self._remember_frame_size(width, height)
        _, matte_version = self._matte_snapshot()

        frame = np.frombuffer(frame_data, dtype=np.uint8).reshape(height, width, 4)
        if not frame.flags.writeable:
            frame = frame.copy()

        alpha = self._run_inference(frame, width, height, matte_version)
        if alpha is not None:
            self._commit_alpha(alpha, matte_version)

    def _temporal_smooth(self, alpha: np.ndarray, matte_version: int | None = None) -> np.ndarray:
        """Motion-adaptive temporal EMA to eliminate edge jitter.

        Still: strong smoothing eliminates flicker completely.
        Moving: light smoothing so edges track movement.
        Hair/edges: always get extra smoothing since they jitter most.
        """
        if self._cupy is not None and isinstance(alpha, self._cupy.ndarray):
            return self._temporal_smooth_gpu(alpha, matte_version)

        with self._state_lock:
            if matte_version is not None and matte_version != self._matte_version:
                return alpha
            prev = self._prev_alpha
        if prev is None or prev.shape != alpha.shape:
            with self._state_lock:
                if matte_version is not None and matte_version != self._matte_version:
                    return alpha
                self._prev_alpha = alpha.copy()
            return alpha

        if self._bg_mode == "remove":
            base_scale = 0.12
            edge_scale = 1.6
            fringe_scale = 2.2
            max_weight = 0.55
            fringe_min, fringe_max = 0.05, 0.22
            drop_scale = 0.12
        elif self._bg_mode == "replace":
            base_scale = 0.16
            edge_scale = 2.15
            fringe_scale = 3.15
            max_weight = 0.66
            fringe_min, fringe_max = 0.03, 0.26
            drop_scale = 0.2
        else:
            base_scale = 0.2
            edge_scale = 2.5
            fringe_scale = 3.5
            max_weight = 0.7
            fringe_min, fringe_max = 0.03, 0.30
            drop_scale = 0.2

        diff = np.subtract(alpha, prev)
        np.abs(diff, out=diff)
        global_motion = diff.mean()
        del diff
        result = self._temporal_smooth_region(
            alpha,
            prev,
            global_motion,
            base_scale,
            edge_scale,
            fringe_scale,
            max_weight,
            fringe_min,
            fringe_max,
            drop_scale,
        )

        with self._state_lock:
            if matte_version is not None and matte_version != self._matte_version:
                return alpha
            self._prev_alpha = result.copy()
        return result

    def _temporal_smooth_region(
        self,
        alpha: np.ndarray,
        prev: np.ndarray,
        global_motion: float,
        base_scale: float,
        edge_scale: float,
        fringe_scale: float,
        max_weight: float,
        fringe_min: float,
        fringe_max: float,
        drop_scale: float,
    ) -> np.ndarray:
        # Motion gate: inversely proportional to movement. Still -> 1.0, fast
        # motion -> 0.15 so there is always some anti-flicker stabilization.
        motion_gate = np.clip(1.0 - global_motion * 20.0, 0.15, 1.0)
        base_w = self._temporal_strength * motion_gate

        gpu_result = self._try_temporal_blend_gpu(
            alpha, prev, global_motion,
            (base_w * base_scale, base_w * edge_scale, base_w * fringe_scale),
            0.03, 0.97, fringe_min, fringe_max, max_weight, 0.05, drop_scale,
            local_release=self._bg_mode == "replace", cap_first=True,
        )
        if gpu_result is not None:
            return gpu_result

        # Three-tier smoothing weights:
        # Edge/transition (0.03-0.97): strongest — these jitter most
        # Core (>0.97): minimal — solid person
        # Background (<0.03): minimal — stable already
        edge_mask = (alpha > 0.03) & (alpha < 0.97)
        weight = np.full_like(alpha, base_w * base_scale, dtype=np.float32)
        weight[edge_mask] = base_w * edge_scale
        # Thin fringe (0.03-0.3): extra heavy smoothing — most jittery zone
        thin_fringe = (alpha > fringe_min) & (alpha < fringe_max)
        weight[thin_fringe] = base_w * fringe_scale
        # Cap weight to prevent ghosting
        np.clip(weight, 0, max_weight, out=weight)

        # Asymmetric: dropping alpha gets less smoothing to avoid ghost trails.
        dropping = alpha < prev - 0.05
        weight[dropping] *= drop_scale

        if self._bg_mode == "replace":
            # A moving finger occupies too little of the frame to trip the
            # global motion gate. Retain smoothing for small model jitter,
            # but release history where the local silhouette clearly moved.
            local_motion = np.abs(alpha - prev)
            weight *= np.clip((0.24 - local_motion) / 0.16, 0.0, 1.0)

        return weight * prev + (1.0 - weight) * alpha

    def _try_temporal_blend_gpu(
        self,
        alpha: np.ndarray,
        prev: np.ndarray,
        global_motion: float,
        weights: tuple[float, float, float],
        edge_min: float,
        edge_max: float,
        fringe_min: float,
        fringe_max: float,
        max_weight: float,
        drop_threshold: float,
        drop_scale: float,
        *,
        local_release: bool,
        cap_first: bool,
    ) -> np.ndarray | None:
        """Accelerate host Replace mattes without owning temporal history.

        Keep global reductions and scalar arithmetic on CPU. Only the pointwise
        blend runs on the selected GPU, returning an independent NumPy array so
        existing history, source pairing, and version checks retain ownership.
        """
        cp = self._cupy
        gpu_index = self._gpu_index
        if (
            self._bg_mode != "replace"
            or self._compositing != "cupy"
            or cp is None
            or gpu_index in self._temporal_gpu_failed_devices
            or not isinstance(alpha, np.ndarray)
            or not isinstance(prev, np.ndarray)
            or alpha.dtype != np.float32
            or prev.dtype != np.float32
            or alpha.ndim != 2
            or prev.shape != alpha.shape
            or alpha.size < 640 * 360
            or not np.isfinite(global_motion)
        ):
            return None
        if not np.isfinite(alpha).all() or not np.isfinite(prev).all():
            return None
        with np.errstate(over="ignore", invalid="ignore"):
            scalars = np.asarray(
                (*weights, edge_min, edge_max, fringe_min, fringe_max,
                 max_weight, drop_threshold, drop_scale),
                dtype=np.float32,
            )
        if not np.isfinite(scalars).all():
            return None

        try:
            with self._gpu_cache_lock:
                gpu_index = self._gpu_index
                if gpu_index in self._temporal_gpu_failed_devices:
                    return None
                with cp.cuda.Device(gpu_index):
                    kernel = self._temporal_gpu_kernels.get(gpu_index)
                    if kernel is None:
                        kernel = cp.ElementwiseKernel(
                            "float32 a, float32 p, float32 bw, float32 ew, float32 fw, "
                            "float32 emin, float32 emax, float32 fmin, float32 fmax, "
                            "float32 cap, float32 drop, float32 ds, "
                            "bool local_release, bool cap_first",
                            "float32 out",
                            _HOST_TEMPORAL_EMA_OPERATION,
                            "nvb_host_temporal_ema",
                            options=("--fmad=false",),
                        )
                        self._temporal_gpu_kernels[gpu_index] = kernel
                    result = kernel(
                        cp.asarray(alpha), cp.asarray(prev), *scalars,
                        local_release, cap_first,
                    )
                    return cp.asnumpy(result)
        except Exception as exc:
            self._temporal_gpu_failed_devices.add(gpu_index)
            print(f"[NV Broadcast] GPU temporal blend failed on GPU {gpu_index}; "
                  f"using CPU: {exc}", flush=True)
            return None

    def _temporal_smooth_gpu(self, alpha, matte_version: int | None = None):
        """GPU port of _temporal_smooth for the blur-mode matte pipeline.

        Mirrors the CPU math exactly but keeps everything device-resident
        (including the motion gate — no per-frame D2H sync).
        """
        cp = self._cupy
        with self._gpu_cache_lock, cp.cuda.Device(self._gpu_index):
            with self._state_lock:
                if matte_version is not None and matte_version != self._matte_version:
                    return alpha
                prev = self._prev_alpha_gpu
            if prev is None or prev.shape != alpha.shape:
                with self._state_lock:
                    if matte_version is not None and matte_version != self._matte_version:
                        return alpha
                    self._prev_alpha_gpu = alpha.copy()
                return alpha

            replace = self._bg_mode == "replace"
            if replace:
                base_scale = 0.16
                edge_scale = 2.15
                fringe_scale = 3.15
                max_weight = 0.66
                fringe_min, fringe_max = 0.03, 0.26
                drop_scale = 0.2
            else:
                base_scale = 0.2
                edge_scale = 2.5
                fringe_scale = 3.5
                max_weight = 0.7
                fringe_min, fringe_max = 0.03, 0.30
                drop_scale = 0.2

            diff = cp.abs(alpha - prev)
            motion_gate = cp.clip(1.0 - diff.mean() * 20.0, 0.15, 1.0)
            base_w = self._temporal_strength * motion_gate

            weight = cp.full(alpha.shape, base_scale, dtype=cp.float32) * base_w
            edge_mask = (alpha > 0.03) & (alpha < 0.97)
            weight[edge_mask] = base_w * edge_scale
            thin_fringe = (alpha > fringe_min) & (alpha < fringe_max)
            weight[thin_fringe] = base_w * fringe_scale
            weight = cp.clip(weight, 0, max_weight)
            dropping = alpha < prev - 0.05
            weight[dropping] *= drop_scale
            if replace:
                # Same local release as the CPU Replace path.
                weight *= cp.clip((0.24 - diff) / 0.16, 0.0, 1.0)

            result = weight * prev + (1.0 - weight) * alpha

            with self._state_lock:
                if matte_version is not None and matte_version != self._matte_version:
                    return alpha
                self._prev_alpha_gpu = result.copy()
            return result

    def _refresh_temporal_strength(self) -> None:
        """Tune temporal smoothing for the active model/engine/effect mode."""
        if self._model_type == "rvm":
            if self._use_tensorrt and self._use_fused_kernel:
                strength = 0.42  # Killer: fastest, needs extra stabilization
            elif self._use_tensorrt:
                strength = 0.39  # Zeus: low-res inference, still needs help
            elif self._use_fused_kernel:
                strength = 0.33  # DocZeus: quality path, keep edges tighter
            else:
                strength = 0.34
        else:
            strength = 0.20  # Single-frame models already have their own EMA

        if self._bg_mode == "remove":
            strength -= 0.07
        elif self._bg_mode == "replace":
            strength -= 0.02

        self._temporal_strength = float(np.clip(strength, 0.12, 0.45))

    @staticmethod
    def _fill_small_internal_holes(mask_u8: np.ndarray,
                                   binary_threshold: int,
                                   fill_cutoff: int,
                                   fill_value: int,
                                   max_area_ratio: float,
                                   max_span_ratio: float,
                                   reference_shape: tuple[int, int] | None = None) -> np.ndarray:
        """Fill only tiny interior holes while preserving real body gaps.

        Large openings like under-arm gaps or spaces between hair strands and
        shoulders are legitimate structure, not defects. Only fill compact hole
        components that are small relative to the frame and silhouette span.
        """
        _, binary = cv2.threshold(mask_u8, binary_threshold, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return mask_u8

        largest = max(contours, key=cv2.contourArea)
        interior = np.zeros_like(mask_u8)
        cv2.drawContours(interior, [largest], -1, 255, cv2.FILLED)

        holes = ((interior == 255) & (binary == 0)).astype(np.uint8)
        if not holes.any():
            return mask_u8

        h, w = mask_u8.shape[:2]
        ref_h, ref_w = reference_shape or (h, w)
        max_area = max(6, int(ref_h * ref_w * max_area_ratio))
        max_w = max(2, int(ref_w * max_span_ratio))
        max_h = max(2, int(ref_h * max_span_ratio))

        num, labels, stats, _centroids = cv2.connectedComponentsWithStats(holes, connectivity=8)
        filled = mask_u8.copy()
        for idx in range(1, num):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            span_w = int(stats[idx, cv2.CC_STAT_WIDTH])
            span_h = int(stats[idx, cv2.CC_STAT_HEIGHT])
            if area > max_area or span_w > max_w or span_h > max_h:
                continue
            x = int(stats[idx, cv2.CC_STAT_LEFT])
            y = int(stats[idx, cv2.CC_STAT_TOP])
            region = (slice(y, y + span_h), slice(x, x + span_w))
            component = labels[region] == idx
            component &= filled[region] < fill_cutoff
            filled[region][component] = fill_value
        return filled

    @staticmethod
    def _preserve_large_internal_holes(mask_u8: np.ndarray,
                                       binary_threshold: int,
                                       min_area_ratio: float,
                                       min_span_ratio: float,
                                       min_aspect_ratio: float = 1.0,
                                       max_area_ratio: float | None = None,
                                       reference_shape: tuple[int, int] | None = None) -> np.ndarray:
        """Return a mask of meaningful interior openings that should stay open.

        Replace mode should preserve narrow slit-like gaps, but broad blob-like
        interior holes are usually motion artifacts and should not be forced
        open against the final matte.
        """
        _, binary = cv2.threshold(mask_u8, binary_threshold, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return np.zeros_like(mask_u8, dtype=bool)

        largest = max(contours, key=cv2.contourArea)
        interior = np.zeros_like(mask_u8)
        cv2.drawContours(interior, [largest], -1, 255, cv2.FILLED)

        holes = ((interior == 255) & (binary == 0)).astype(np.uint8)
        if not holes.any():
            return np.zeros_like(mask_u8, dtype=bool)

        h, w = mask_u8.shape[:2]
        ref_h, ref_w = reference_shape or (h, w)
        min_area = max(6, int(ref_h * ref_w * min_area_ratio))
        min_w = max(3, int(ref_w * min_span_ratio))
        min_h = max(3, int(ref_h * min_span_ratio))
        max_area = None if max_area_ratio is None else max(8, int(ref_h * ref_w * max_area_ratio))

        preserve = np.zeros_like(mask_u8, dtype=bool)
        num, labels, stats, _centroids = cv2.connectedComponentsWithStats(holes, connectivity=8)
        for idx in range(1, num):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            span_w = int(stats[idx, cv2.CC_STAT_WIDTH])
            span_h = int(stats[idx, cv2.CC_STAT_HEIGHT])
            if area < min_area:
                continue
            if max_area is not None and area > max_area:
                continue
            if span_w < min_w and span_h < min_h:
                continue
            short_span = max(1, min(span_w, span_h))
            long_span = max(span_w, span_h)
            if float(long_span) / float(short_span) < min_aspect_ratio:
                continue
            x = int(stats[idx, cv2.CC_STAT_LEFT])
            y = int(stats[idx, cv2.CC_STAT_TOP])
            region = (slice(y, y + span_h), slice(x, x + span_w))
            preserve[region] |= labels[region] == idx
        return preserve

    @staticmethod
    def _preserve_narrow_exterior_gaps(original_u8: np.ndarray,
                                       closed_u8: np.ndarray,
                                       binary_threshold: int,
                                       min_span_ratio: float,
                                       max_span_ratio: float,
                                       min_aspect_ratio: float = 2.0,
                                       max_area_ratio: float | None = None,
                                       reference_shape: tuple[int, int] | None = None) -> np.ndarray:
        """Return narrow exterior channels that closing should not bridge.

        These are background slits connected to the outer background, such as
        spaces between fingers or between a raised arm and the torso. A generic
        morphological close tends to merge them; preserve only elongated added
        components that are bounded by foreground on opposing sides.
        """
        _, original = cv2.threshold(original_u8, binary_threshold, 255, cv2.THRESH_BINARY)
        _, closed = cv2.threshold(closed_u8, binary_threshold, 255, cv2.THRESH_BINARY)
        added = ((closed == 255) & (original == 0)).astype(np.uint8)
        if not added.any():
            return np.zeros_like(original_u8, dtype=bool)

        # Only protect channels connected to the camera background. Compact
        # enclosed holes may still be segmentation defects that need repair.
        exterior = np.pad(original, 1, constant_values=0)
        cv2.floodFill(exterior, None, (0, 0), 128)
        added &= (exterior[1:-1, 1:-1] == 128).astype(np.uint8)
        if not added.any():
            return np.zeros_like(original_u8, dtype=bool)

        h, w = original_u8.shape[:2]
        ref_h, ref_w = reference_shape or (h, w)
        # The close kernel bridges the same few pixels at every resolution.
        # A 20px finger gap must not stop qualifying on a 720p/1080p frame.
        min_long = max(3, min(6, int(max(ref_h, ref_w) * min_span_ratio)))
        max_short = max(2, min(12, int(min(ref_h, ref_w) * max_span_ratio)))
        max_area = None if max_area_ratio is None else max(8, int(ref_h * ref_w * max_area_ratio))

        preserve = np.zeros_like(original_u8, dtype=bool)
        crop_x, crop_y, crop_w, crop_h = cv2.boundingRect(added)
        added_roi = added[crop_y:crop_y + crop_h, crop_x:crop_x + crop_w]
        num, labels, stats, _centroids = cv2.connectedComponentsWithStats(added_roi, connectivity=8)
        for idx in range(1, num):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            span_w = int(stats[idx, cv2.CC_STAT_WIDTH])
            span_h = int(stats[idx, cv2.CC_STAT_HEIGHT])
            short_span = max(1, min(span_w, span_h))
            long_span = max(span_w, span_h)
            if max_area is not None and area > max_area:
                continue
            if long_span < min_long or short_span > max_short:
                continue
            if float(long_span) / float(short_span) < min_aspect_ratio:
                continue

            local_x = int(stats[idx, cv2.CC_STAT_LEFT])
            local_y = int(stats[idx, cv2.CC_STAT_TOP])
            x0 = crop_x + local_x
            y0 = crop_y + local_y
            x1 = min(w, x0 + span_w)
            y1 = min(h, y0 + span_h)
            if span_h >= span_w:
                left = original[max(0, y0 - 1):min(h, y1 + 1), max(0, x0 - 1):x0]
                right = original[max(0, y0 - 1):min(h, y1 + 1), x1:min(w, x1 + 1)]
                if not (left.any() and right.any()):
                    continue
            else:
                top = original[max(0, y0 - 1):y0, max(0, x0 - 1):min(w, x1 + 1)]
                bottom = original[y1:min(h, y1 + 1), max(0, x0 - 1):min(w, x1 + 1)]
                if not (top.any() and bottom.any()):
                    continue

            preserve[y0:y1, x0:x1] |= labels[
                local_y:local_y + span_h, local_x:local_x + span_w,
            ] == idx
        if preserve.any():
            # The close leaves the first pixel at an opening untouched, but
            # subsequent feathering can seal that mouth and turn the channel
            # into an apparent internal hole. Retain its immediate background
            # neighbors as well, without changing adjacent foreground/contact.
            preserve = cv2.dilate(
                preserve.astype(np.uint8), np.ones((3, 3), dtype=np.uint8),
            ).astype(bool) & (exterior[1:-1, 1:-1] == 128)
        return preserve

    def _replacement_matte(self, alpha: np.ndarray,
                           matte_version: int | None = None) -> np.ndarray:
        """Stabilize and slightly tighten the matte for image replacement.

        Blur mode can tolerate a softer edge because the source and destination
        backgrounds are visually similar. Replacement mode cannot; the fringe is
        immediately visible as a halo. This path keeps replacement mattes more
        stable without smearing motion.
        """
        preserve_detail = self._quality in self._DETAIL_QUALITY_PRESETS
        with self._state_lock:
            if matte_version is not None and matte_version != self._matte_version:
                return alpha
            prev = self._stable_alpha
        if prev is not None and not isinstance(prev, np.ndarray):
            prev = None  # left by the GPU Replace path

        stable = self._stabilized_replacement_alpha(alpha, prev, preserve_detail)
        matte = self._replacement_matte_from_stable(
            alpha,
            stable,
            preserve_detail,
            reference_shape=alpha.shape[:2],
        )

        with self._state_lock:
            if matte_version is not None and matte_version != self._matte_version:
                return alpha
            self._stable_alpha = stable.copy()
        return matte

    def _stabilized_replacement_alpha(
        self,
        alpha: np.ndarray,
        prev: np.ndarray | None,
        preserve_detail: bool,
    ) -> np.ndarray:
        if prev is None or prev.shape != alpha.shape:
            return alpha.copy()

        diff = np.subtract(alpha, prev)
        np.abs(diff, out=diff)
        global_motion = diff.mean()
        del diff
        motion_gate = np.clip(1.0 - global_motion * 18.0, 0.2, 1.0)

        # Keep replace-mode stabilization lighter than blur/remove so
        # narrow hair gaps and under-arm openings can reopen quickly.
        base_weight = 0.05 if preserve_detail else 0.07
        edge_weight = 0.11 if preserve_detail else 0.15
        fringe_weight = 0.16 if preserve_detail else 0.21
        gpu_result = self._try_temporal_blend_gpu(
            alpha, prev, global_motion,
            (base_weight * motion_gate, edge_weight * motion_gate,
             fringe_weight * motion_gate),
            0.02, 0.98, 0.02, 0.35, 0.24 if preserve_detail else 0.30,
            0.04, 0.10 if preserve_detail else 0.18,
            local_release=False, cap_first=False,
        )
        if gpu_result is not None:
            return gpu_result
        weight = np.full_like(alpha, base_weight * motion_gate, dtype=np.float32)
        edge_mask = (alpha > 0.02) & (alpha < 0.98)
        fringe_mask = (alpha > 0.02) & (alpha < 0.35)
        weight[edge_mask] = edge_weight * motion_gate
        weight[fringe_mask] = fringe_weight * motion_gate

        dropping = alpha < prev - 0.04
        weight[dropping] *= 0.10 if preserve_detail else 0.18
        np.clip(weight, 0.0, 0.24 if preserve_detail else 0.30, out=weight)

        return weight * prev + (1.0 - weight) * alpha

    def _replacement_matte_from_stable(
        self,
        alpha: np.ndarray,
        stable: np.ndarray,
        preserve_detail: bool,
        reference_shape: tuple[int, int] | None = None,
    ) -> np.ndarray:
        # Same float32 operations as clip((stable - 0.05) / 0.95, 0, 1) with
        # the 0.012/0.985 snaps, done in place. Clipped values are >= +0.0,
        # so multiplying by the keep-mask equals the masked zero assignment.
        matte = np.subtract(stable, 0.05)
        matte /= 0.95
        np.clip(matte, 0.0, 1.0, out=matte)
        np.multiply(matte, matte >= 0.012, out=matte)
        np.putmask(matte, matte > 0.985, 1.0)

        matte *= 255.0
        np.clip(matte, 0, 255, out=matte)
        matte_u8 = matte.astype(np.uint8)
        del matte
        original_matte_u8 = matte_u8
        work_mask = matte_u8
        work_scale = 1
        if max(matte_u8.shape[:2]) >= 960 or min(matte_u8.shape[:2]) >= 540:
            work_scale = 2
            sw = max(8, matte_u8.shape[1] // work_scale)
            sh = max(8, matte_u8.shape[0] // work_scale)
            work_mask = cv2.resize(matte_u8, (sw, sh), interpolation=cv2.INTER_AREA)
        work_reference_shape = reference_shape
        if reference_shape is not None and work_scale > 1:
            ref_h, ref_w = reference_shape
            work_reference_shape = (
                max(8, ref_h // work_scale),
                max(8, ref_w // work_scale),
            )

        preserve_holes_small = self._preserve_large_internal_holes(
            work_mask,
            binary_threshold=74,
            min_area_ratio=0.00008,
            min_span_ratio=0.018,
            min_aspect_ratio=2.0,
            max_area_ratio=0.0011,
            reference_shape=work_reference_shape,
        )
        work_mask = self._fill_small_internal_holes(
            work_mask,
            binary_threshold=78,
            fill_cutoff=58,
            fill_value=184,
            max_area_ratio=0.00012,
            max_span_ratio=0.028,
            reference_shape=work_reference_shape,
        )

        if min(work_mask.shape[:2]) >= 8 and not preserve_detail:
            work_mask = cv2.GaussianBlur(work_mask, (3, 3), 0)

        if work_scale > 1:
            matte_u8 = cv2.resize(work_mask, (matte_u8.shape[1], matte_u8.shape[0]), interpolation=cv2.INTER_LINEAR)
            preserve_holes = cv2.resize(
                preserve_holes_small.astype(np.uint8),
                (matte_u8.shape[1], matte_u8.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        else:
            matte_u8 = work_mask
            preserve_holes = preserve_holes_small

        preserve_slits = None
        if work_scale > 1 or (self._bg_mode == "replace" and not preserve_detail):
            # Downsampling or non-detail feathering can erase narrow exterior
            # channels that survived inference refinement. Detect their shape
            # with a local close, without applying that close to the matte.
            # Comparing against every resized fringe would join the channel
            # to the whole silhouette's interpolation rim instead.
            gap_probe = cv2.morphologyEx(
                original_matte_u8, cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            )
            preserve_slits = self._preserve_narrow_exterior_gaps(
                original_matte_u8, gap_probe,
                binary_threshold=74,
                min_span_ratio=0.025,
                max_span_ratio=0.24,
                reference_shape=reference_shape,
            )
        # Filtering has already quantized the matte to 256 values. Cache the
        # exact float32 tone curve instead of remapping full-frame masks.
        tone_lut = getattr(self, "_replacement_tone_lut", None)
        if tone_lut is None:
            tone_lut = np.arange(256, dtype=np.float32) * (1.0 / 255.0)
            mid = (tone_lut > 0.04) & (tone_lut < 0.55)
            tone_lut[mid] = np.clip((tone_lut[mid] - 0.05) / 0.95, 0.0, 1.0)
            fringe = (tone_lut > 0.0) & (tone_lut < 0.22)
            tone_lut[fringe] *= 0.72
            tone_lut.flags.writeable = False
            self._replacement_tone_lut = tone_lut
        matte = cv2.LUT(matte_u8, tone_lut)
        # LUT values are >= +0.0, so raising solid pixels to 0.995 equals a
        # plain elementwise maximum against a 0/0.995 floor.
        np.maximum(matte, (stable > 0.86) * np.float32(0.995), out=matte)
        if preserve_holes.any():
            matte[preserve_holes] = np.minimum(matte[preserve_holes], alpha[preserve_holes])
        if preserve_slits is not None and preserve_slits.any():
            matte[preserve_slits] = np.minimum(matte[preserve_slits], alpha[preserve_slits])
        # Zero sub-0.12 values; "+= 0.0" turns any -0.0 from a negative
        # source alpha into the +0.0 the masked assignment wrote.
        np.multiply(matte, ~(matte < 0.12), out=matte)
        matte += np.float32(0.0)
        return matte

    def _replacement_matte_cached(self, alpha: np.ndarray,
                                  matte_version: int | None = None,
                                  alpha_serial=None) -> np.ndarray:
        """Reuse the alpha-only replacement matte while the cached alpha is unchanged.

        ``alpha_serial`` is the committed serial captured with ``alpha``;
        without it the serial is looked up now, as the serial path always has.
        """
        with self._replace_matte_lock:
            return self._replacement_matte_cached_locked(
                alpha, matte_version, alpha_serial)

    def _replacement_matte_cached_locked(self, alpha: np.ndarray,
                                         matte_version: int | None = None,
                                         captured_serial=None) -> np.ndarray:
        with self._state_lock:
            alpha_serial = self._current_alpha_serial(alpha, captured_serial)
            if (
                alpha_serial is not None
                and isinstance(self._cached_replace_matte, np.ndarray)
                and self._cached_replace_matte_source_serial == alpha_serial
                and self._cached_replace_matte.shape == alpha.shape
            ):
                return self._cached_replace_matte.copy()

        matte = self._replacement_matte(alpha, matte_version)
        with self._state_lock:
            if matte_version is not None and matte_version != self._matte_version:
                return alpha
            alpha_serial = self._current_alpha_serial(alpha, captured_serial)
            self._cached_replace_matte = matte.copy()
            self._cached_replace_matte_source_serial = alpha_serial
        return matte

    def _current_alpha_serial(self, alpha, captured_serial=None):
        """Serial of ``alpha`` as the committed matte (caller holds _state_lock)."""
        if captured_serial is not None:
            return captured_serial
        return self._cached_alpha_serial if self._cached_alpha is alpha else None

    @staticmethod
    def _mask_roi_bounds(mask: np.ndarray, pad: int = 0) -> tuple[int, int, int, int] | None:
        rows = np.flatnonzero(mask.any(axis=1))
        cols = np.flatnonzero(mask.any(axis=0))
        if rows.size == 0 or cols.size == 0:
            return None
        h, w = mask.shape[:2]
        x0 = max(0, int(cols[0]) - pad)
        y0 = max(0, int(rows[0]) - pad)
        x1 = min(w, int(cols[-1]) + pad + 1)
        y1 = min(h, int(rows[-1]) + pad + 1)
        if x1 <= x0 or y1 <= y0:
            return None
        return x0, y0, x1, y1

    @staticmethod
    def _active_alpha_roi_bounds(
        alpha: np.ndarray,
        prev: np.ndarray | None = None,
        threshold: float = 0.03,
        pad: int = 64,
    ) -> tuple[int, int, int, int] | None:
        h, w = alpha.shape[:2]
        if max(h, w) < 640 and min(h, w) < 360:
            return None

        active = alpha > threshold
        if prev is not None and prev.shape == alpha.shape:
            active |= prev > threshold
        bounds = VideoEffects._mask_roi_bounds(active, pad=pad)
        if bounds is None:
            return None

        x0, y0, x1, y1 = bounds
        roi_w = x1 - x0
        roi_h = y1 - y0
        if roi_w < 8 or roi_h < 8:
            return None
        if roi_w * roi_h >= int(h * w * 0.88):
            return None
        return bounds

    @staticmethod
    def _scaled_roi_pad(shape: tuple[int, ...], ratio: float = 0.12) -> int:
        h, w = shape[:2]
        return max(48, min(96, int(round(min(h, w) * ratio))))

    @staticmethod
    def _edge_roi_pad(shape: tuple[int, ...]) -> int:
        h, w = shape[:2]
        return max(24, min(48, int(round(min(h, w) * 0.08))))

    def _edge_aware_replace_matte(self, frame: np.ndarray, matte: np.ndarray) -> np.ndarray:
        """Sharpen replace-mode transitions where the camera frame has a real edge.

        The model output is intentionally smoothed for stability, which leaves a
        soft halo around hair, glasses, and shoulders when compositing onto a
        very different background. Use the frame luminance gradient as a local
        confidence signal and only harden the transition band where the image
        itself supports a boundary.
        """
        if matte is None or min(matte.shape[:2]) < 8:
            return matte
        preserve_detail = self._quality in self._DETAIL_QUALITY_PRESETS

        h, w = matte.shape[:2]
        transition = (matte > 0.05) & (matte < 0.95)
        if not transition.any():
            return matte

        use_hd_roi = max(h, w) >= 960 or min(h, w) >= 540
        downsample = use_hd_roi
        if use_hd_roi:
            bounds = self._mask_roi_bounds(transition, pad=self._edge_roi_pad(matte.shape))
            if bounds is not None:
                x0, y0, x1, y1 = bounds
                roi_w = x1 - x0
                roi_h = y1 - y0
                roi_area = roi_w * roi_h
                if roi_w >= 8 and roi_h >= 8 and roi_area < int(h * w * 0.88):
                    refined_roi = self._edge_aware_replace_matte_region(
                        frame[y0:y1, x0:x1],
                        matte[y0:y1, x0:x1],
                        transition[y0:y1, x0:x1],
                        preserve_detail,
                        downsample=downsample,
                    )
                    result = matte.copy()
                    result[y0:y1, x0:x1] = refined_roi
                    return result.astype(np.float32, copy=False)

            # The edge-aware pass is only a local confidence signal for the
            # transition band. At HD sizes, quarter-resolution gradients
            # preserve that signal while cutting per-frame CPU work.
            return self._edge_aware_replace_matte_region(
                frame,
                matte,
                transition,
                preserve_detail,
                downsample=downsample,
            )
        else:
            return self._edge_aware_replace_matte_region(
                frame,
                matte,
                transition,
                preserve_detail,
                downsample=False,
            )

    @staticmethod
    def _edge_aware_replace_matte_region(
        frame: np.ndarray,
        matte: np.ndarray,
        transition: np.ndarray,
        preserve_detail: bool,
        downsample: bool,
    ) -> np.ndarray:
        h, w = matte.shape[:2]
        gray = _u8_to_unit_float(cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY))
        if downsample:
            sw = max(8, w // 4)
            sh = max(8, h // 4)
            gray_small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
            gx = cv2.Sobel(gray_small, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray_small, cv2.CV_32F, 0, 1, ksize=3)
            grad = cv2.magnitude(gx, gy)
            grad = cv2.GaussianBlur(grad, (3, 3), 0)
            edge_small = np.clip((grad - 0.03) / 0.20, 0.0, 1.0)
            edge_strength = cv2.resize(edge_small, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            grad = cv2.magnitude(gx, gy)
            grad = cv2.GaussianBlur(grad, (3, 3), 0)
            edge_strength = np.clip((grad - 0.03) / 0.20, 0.0, 1.0)

        # Only partial-opacity pixels can change here. Running logarithms,
        # exponentials and fringe correction over solid foreground/background
        # dominates this pass at HD sizes without changing those pixels.
        partial = (matte > 0.0) & (matte < 1.0)
        sparse = np.count_nonzero(partial) < matte.size // 2
        selection = partial if sparse else Ellipsis
        matte_values = matte[selection]
        edge_values = edge_strength[selection]
        focus = edge_values * transition[selection].astype(np.float32)
        if not focus.size:
            return matte
        if float(focus.max()) < 0.08:
            return matte

        eps = 1e-4
        clipped = np.clip(matte_values, eps, 1.0 - eps)
        logits = np.log(clipped / (1.0 - clipped))
        sharpen_gain = 1.95 if preserve_detail else 1.75
        sharpened = 1.0 / (1.0 + np.exp(-(logits * (1.0 + sharpen_gain * focus))))

        blend_cap = 0.88 if preserve_detail else 0.80
        blend = np.clip(focus * blend_cap, 0.0, blend_cap)
        result = matte_values * (1.0 - blend) + sharpened * blend

        supported_fine_fringe = (matte_values > 0.05) & (matte_values < 0.18) & (edge_values >= 0.10)
        result[supported_fine_fringe] = np.maximum(
            result[supported_fine_fringe],
            matte_values[supported_fine_fringe] * (0.52 if preserve_detail else 0.78),
        )
        if preserve_detail:
            thin_strong_edge_fringe = (matte_values > 0.05) & (matte_values < 0.16) & (edge_values >= 0.18)
            result[thin_strong_edge_fringe] *= 0.92

        weak_edge_fringe = (result > 0.0) & (result < 0.12) & (edge_values < 0.12)
        result[weak_edge_fringe] *= 0.74 if preserve_detail else 0.82
        result[(result < (0.05 if preserve_detail else 0.06)) & (edge_values < 0.10)] = 0.0
        result[result > 0.985] = 1.0
        if sparse:
            refined = matte.copy()
            refined[partial] = result
            return refined.astype(np.float32, copy=False)
        return result.astype(np.float32, copy=False)

    def _greenscreen_matte(self, frame: np.ndarray, alpha: np.ndarray,
                           matte_version: int | None = None) -> np.ndarray:
        """Build a tighter matte for green-screen output.

        Remove mode is effectively a chroma-key source. It should sacrifice a
        little feathering if needed to avoid a muddy dark halo against pure
        green. Start from the replace matte, then harden weak fringe regions
        more aggressively.
        """
        matte = self._replacement_matte(alpha, matte_version)
        matte = self._edge_aware_replace_matte(frame, matte)

        matte_u8 = np.clip(matte * 255.0, 0, 255).astype(np.uint8)
        if min(matte_u8.shape[:2]) >= 8:
            matte_u8 = cv2.GaussianBlur(matte_u8, (3, 3), 0)
        matte = matte_u8.astype(np.float32) * (1.0 / 255.0)

        soft = (matte > 0.0) & (matte < 0.55)
        matte[soft] = np.clip((matte[soft] - 0.08) / 0.92, 0.0, 1.0)

        weak = (matte > 0.0) & (matte < 0.22)
        matte[weak] *= 0.45
        matte[matte < 0.12] = 0.0
        matte[matte > 0.96] = 1.0
        return matte.astype(np.float32)

    def _apply_learned_refiner(self, variant: str, frame: np.ndarray, matte: np.ndarray) -> np.ndarray:
        refiner = self._learned_refiners.get(variant)
        if refiner is None or not refiner.available:
            return matte
        return refiner.refine(frame, matte)

    def _stabilize_replace_matte_edges(self, matte: np.ndarray) -> np.ndarray:
        """Damp final replace-edge shimmer after edge-aware sharpening."""
        h, w = matte.shape[:2]
        with self._state_lock:
            prev_u8 = self._latest_final_matte_u8
            prev_size = self._latest_final_matte_size
        if prev_u8 is None or prev_size != (w, h) or prev_u8.shape != matte.shape:
            return matte

        edge = ((matte > 0.02) & (matte < 0.98)) | ((prev_u8 > 5) & (prev_u8 < 250))
        bounds = self._mask_roi_bounds(edge, pad=self._scaled_roi_pad(matte.shape))
        if bounds is None:
            return matte

        x0, y0, x1, y1 = bounds
        matte_roi = matte[y0:y1, x0:x1]
        prev_roi_u8 = prev_u8[y0:y1, x0:x1]
        edge_roi = edge[y0:y1, x0:x1]
        edge_y, edge_x = np.nonzero(edge_roi)
        if edge_x.size == 0:
            return matte

        matte_values = matte_roi[edge_y, edge_x]
        prev_values = prev_roi_u8[edge_y, edge_x].astype(np.float32) * (1.0 / 255.0)
        diff = np.abs(matte_values - prev_values)
        small_change = diff < 0.24
        if not small_change.any():
            return matte

        edge_motion = float(diff.mean())
        motion_gate = float(np.clip(1.0 - edge_motion * 4.0, 0.25, 1.0))
        stable_y = edge_y[small_change]
        stable_x = edge_x[small_change]
        matte_stable = matte_values[small_change]
        prev_stable = prev_values[small_change]
        weight = np.full_like(matte_stable, 0.28 * motion_gate, dtype=np.float32)

        fringe = (
            ((matte_stable > 0.02) & (matte_stable < 0.35))
            | ((prev_stable > 0.02) & (prev_stable < 0.35))
        )
        weight[fringe] = 0.42 * motion_gate

        dropping = matte_stable < prev_stable - 0.04
        weight[dropping] *= 0.12

        matte_roi[stable_y, stable_x] = weight * prev_stable + (1.0 - weight) * matte_stable
        return matte

    def _replacement_matte_gpu(self, alpha, matte_version: int | None = None):
        """Device-resident _replacement_matte_cached (Replace on the GPU)."""
        with self._replace_matte_lock:
            return self._replacement_matte_gpu_locked(alpha, matte_version)

    def _replacement_matte_gpu_locked(self, alpha, matte_version: int | None = None):
        from nvbroadcast.video import replace_gpu
        cp = self._cupy
        with self._state_lock:
            if matte_version is not None and matte_version != self._matte_version:
                return alpha
            alpha_serial = self._cached_alpha_serial if self._cached_alpha is alpha else None
            cached = self._cached_replace_matte
            if (
                alpha_serial is not None
                and isinstance(cached, cp.ndarray)
                and self._cached_replace_matte_source_serial == alpha_serial
                and cached.shape == alpha.shape
            ):
                return cached.copy()
            prev = self._stable_alpha

        preserve_detail = self._quality in self._DETAIL_QUALITY_PRESETS
        if not isinstance(prev, cp.ndarray) or prev.shape != alpha.shape:
            stable = alpha.copy()
        else:
            # _stabilized_replacement_alpha, motion gate kept on the device.
            diff = cp.abs(alpha - prev)
            gate = cp.clip(1.0 - diff.mean() * 18.0, 0.2, 1.0)
            base_w, edge_w, fringe_w = (
                (0.05, 0.11, 0.16) if preserve_detail else (0.07, 0.15, 0.21))
            weight = cp.full(alpha.shape, base_w, dtype=cp.float32) * gate
            weight = cp.where((alpha > 0.02) & (alpha < 0.98), edge_w * gate, weight)
            weight = cp.where((alpha > 0.02) & (alpha < 0.35), fringe_w * gate, weight)
            weight = cp.where(alpha < prev - 0.04,
                              weight * (0.10 if preserve_detail else 0.18), weight)
            weight = cp.clip(weight, 0.0, 0.24 if preserve_detail else 0.30)
            stable = (weight * prev + (1.0 - weight) * alpha).astype(cp.float32)

        tone = getattr(self, "_replacement_tone_lut", None)
        if tone is None:
            # Builds and caches the CPU tone curve as a side effect.
            self._replacement_matte_from_stable(
                np.zeros((8, 8), np.float32), np.zeros((8, 8), np.float32), True)
            tone = self._replacement_tone_lut
        matte = replace_gpu.replacement_matte_from_stable(
            cp, alpha, stable, preserve_detail=preserve_detail, tone_lut_f32=tone)

        with self._state_lock:
            if matte_version is not None and matte_version != self._matte_version:
                return alpha
            self._stable_alpha = stable
            alpha_serial = self._cached_alpha_serial if self._cached_alpha is alpha else None
            self._cached_replace_matte = matte.copy()
            self._cached_replace_matte_source_serial = alpha_serial
        return matte

    def _final_matte_replace_gpu(self, fg_gpu, alpha, matte_version: int | None = None):
        """Replace-mode _final_matte with every step on the GPU."""
        from nvbroadcast.video import replace_gpu
        cp = self._cupy
        h, w = alpha.shape
        matte = self._replacement_matte_gpu(alpha, matte_version)
        matte = replace_gpu.edge_aware(
            cp, fg_gpu, matte,
            preserve_detail=self._quality in self._DETAIL_QUALITY_PRESETS)
        with self._state_lock:
            prev = (self._latest_final_matte_u8_gpu
                    if self._latest_final_matte_size == (w, h) else None)
        return replace_gpu.stabilize_edges(cp, matte, prev)

    def _frame_on_device(self, frame: np.ndarray):
        """The GPU copy of ``frame``, reusing the inference upload if any."""
        pending = self._pending_frame_gpu
        if pending is not None and pending[0] is frame:
            return pending[1]
        fg_gpu = self._cupy.asarray(frame)
        self._pending_frame_gpu = (frame, fg_gpu)
        return fg_gpu

    def _final_matte(self, frame: np.ndarray, alpha: np.ndarray,
                     matte_version: int | None = None,
                     source_alpha: np.ndarray | None = None,
                     replace_matte: np.ndarray | None = None) -> np.ndarray:
        cp = self._cupy
        if (self._bg_mode == "replace" and cp is not None
                and isinstance(alpha, cp.ndarray)):
            try:
                return self._final_matte_replace_gpu(
                    self._frame_on_device(frame), alpha, matte_version)
            except Exception as e:
                self._disable_gpu_replace(e)
                alpha = cp.asnumpy(alpha)
                if isinstance(source_alpha, cp.ndarray):
                    source_alpha = cp.asnumpy(source_alpha)
        if self._bg_mode == "replace":
            if replace_matte is not None and replace_matte.shape == alpha.shape:
                matte = replace_matte
            else:
                matte = self._replacement_matte_cached(alpha, matte_version)
            matte = self._edge_aware_replace_matte(frame, matte)
            matte = self._apply_learned_refiner("replace", frame, matte)
            return self._stabilize_replace_matte_edges(matte)
        if self._bg_mode == "remove":
            matte = self._greenscreen_matte(frame, alpha, matte_version)
            matte = self._apply_learned_refiner("remove", frame, matte)
            if source_alpha is not None:
                matte = self._restore_remove_exterior_gaps(matte, source_alpha)
            return matte
        return alpha

    def _restore_remove_exterior_gaps(
        self, matte: np.ndarray, source_alpha: np.ndarray,
    ) -> np.ndarray:
        """Reopen narrow camera-background channels after Remove's feathering."""
        source_is_u8 = source_alpha.dtype == np.uint8
        active_threshold = 6 if source_is_u8 else 0.025
        bounds = self._mask_roi_bounds(source_alpha > active_threshold, pad=20)
        if bounds is None:
            return matte
        roi_x0, roi_y0, roi_x1, roi_y1 = bounds
        source = source_alpha[roi_y0:roi_y1, roi_x0:roi_x1]
        source_u8 = source if source_is_u8 else cv2.multiply(
            source, 255, dtype=cv2.CV_8U)
        probe = cv2.morphologyEx(
            source_u8, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)),
        )
        slits = self._preserve_narrow_exterior_gaps(
            source_u8, probe, binary_threshold=70,
            min_span_ratio=0.025, max_span_ratio=0.24,
            reference_shape=source_alpha.shape,
        )
        if not slits.any():
            return matte

        # The Remove dilation can seal the first few pixels at a finger-gap
        # mouth. Extend only along each channel's long axis, and only through
        # camera-background pixels in the original inference mask.
        restored = np.zeros_like(slits)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            slits.astype(np.uint8), connectivity=8)
        for index in range(1, count):
            x, y, width, height, _area = stats[index]
            radius = 8
            x0, x1 = max(0, x - radius), min(slits.shape[1], x + width + radius)
            y0, y1 = max(0, y - radius), min(slits.shape[0], y + height + radius)
            component = (labels[y0:y1, x0:x1] == index).astype(np.uint8)
            kernel = np.ones((17, 1) if height >= width else (1, 17), np.uint8)
            restored[y0:y1, x0:x1] |= cv2.dilate(component, kernel).astype(bool)
        restored &= source <= active_threshold
        result = matte.copy()
        matte_roi = result[roi_y0:roi_y1, roi_x0:roi_x1]
        if source_is_u8:
            matte_roi[restored] = np.minimum(
                matte_roi[restored], source[restored] * (1.0 / 255.0))
        else:
            matte_roi[restored] = np.minimum(matte_roi[restored], source[restored])
        return result

    def composite_only(self, frame_data: bytes, width: int, height: int) -> bytes:
        """Composite current frame with cached alpha. Fast — no inference."""
        frame = np.frombuffer(frame_data, dtype=np.uint8).reshape(height, width, 4)
        result = self.composite_only_array(frame, width, height)
        if result is frame:
            return frame_data
        return result.tobytes()

    def composite_only_array(self, frame: np.ndarray, width: int, height: int,
                             mirror: bool = False) -> np.ndarray:
        """Composite current frame with cached alpha and return an ndarray."""
        self.last_output_mirrored = False
        self.last_output_composited = False
        self.last_output_face_overlay = (False, False)
        if not self._bg_removal_enabled or not self._initialized:
            return frame
        self._remember_frame_size(width, height)
        alpha, source_alpha, matte_version = self._matte_color_snapshot()
        if alpha is None:
            return frame

        if not frame.flags.writeable and self._bg_mode != "blur":
            frame = frame.copy()

        return self._composite_array(frame, alpha, width, height, matte_version,
                                     mirror=mirror, source_alpha=source_alpha)

    def _composite_array(self, frame: np.ndarray, alpha: np.ndarray,
                         width: int, height: int,
                         matte_version: int | None = None,
                         mirror: bool = False,
                         source_alpha: np.ndarray | None = None,
                         replace_matte: np.ndarray | None = None) -> np.ndarray:
        self.last_output_face_overlay = (False, False)
        cp = self._cupy
        if cp is not None and isinstance(alpha, cp.ndarray):
            with self._gpu_cache_lock:
                with self._state_lock:
                    if matte_version is not None and matte_version != self._matte_version:
                        return frame
                with cp.cuda.Device(self._gpu_index):
                    return self._composite_array_on_device(
                        frame, alpha, width, height, matte_version,
                        mirror=mirror, source_alpha=source_alpha,
                        replace_matte=replace_matte)
        return self._composite_array_on_device(
            frame, alpha, width, height, matte_version,
            mirror=mirror, source_alpha=source_alpha,
            replace_matte=replace_matte)

    def _composite_array_on_device(self, frame: np.ndarray, alpha: np.ndarray,
                                   width: int, height: int,
                                   matte_version: int | None = None,
                                   mirror: bool = False,
                                   source_alpha: np.ndarray | None = None,
                                   replace_matte: np.ndarray | None = None) -> np.ndarray:
        """Apply alpha mask to frame — shared by process_frame and composite_only."""
        self.last_output_mirrored = False
        self.last_output_face_overlay = (False, False)
        cp = self._cupy
        alpha_is_gpu = cp is not None and isinstance(alpha, cp.ndarray)
        # The GPU matte only helps the blur-mode fused path; any other route
        # (mode switched mid-flight, size mismatch) needs numpy semantics.
        if alpha_is_gpu and (
            (self._bg_mode != "blur" and not self._gpu_replace_ready())
            or self._compositing not in ("cupy", "gstreamer_gl")
            or not self._use_fused_kernel
            or alpha.shape[0] != height
            or alpha.shape[1] != width
        ):
            alpha = cp.asnumpy(alpha)
            alpha_is_gpu = False
        if not alpha_is_gpu and cp is not None and isinstance(source_alpha, cp.ndarray):
            source_alpha = cp.asnumpy(source_alpha)
        # Ensure alpha matches frame dimensions
        if alpha.shape[0] != height or alpha.shape[1] != width:
            alpha = cv2.resize(alpha, (width, height), interpolation=cv2.INTER_LINEAR)
        if source_alpha is not None and source_alpha.shape != (height, width):
            source_alpha = cv2.resize(
                source_alpha, (width, height), interpolation=cv2.INTER_LINEAR)

        # Replace cleanup reads only the frame and the model's source alpha,
        # never the final matte, so it can run while _final_matte works.
        despill_future = self._submit_replace_despill(frame, source_alpha)
        try:
            alpha = self._final_matte(frame, alpha, matte_version,
                                      source_alpha=source_alpha,
                                      replace_matte=replace_matte)
        finally:
            prepared_fg = self._replace_despill_result(despill_future)
        if alpha_is_gpu and not isinstance(alpha, cp.ndarray):
            # GPU Replace failed inside _final_matte and fell back to CPU.
            alpha_is_gpu = False
            if isinstance(source_alpha, cp.ndarray):
                source_alpha = cp.asnumpy(source_alpha)
        with self._state_lock:
            if matte_version is None or matte_version == self._matte_version:
                if alpha_is_gpu:
                    # Keep the u8 matte on-device; latest_final_matte_u8()
                    # downloads lazily if a CPU consumer asks.
                    self._latest_final_matte_u8_gpu = cp.clip(
                        alpha * 255.0, 0, 255).astype(cp.uint8)
                    self._latest_final_matte_u8 = None
                else:
                    self._latest_final_matte_u8 = _unit_float_to_u8(alpha)
                    self._latest_final_matte_u8_gpu = None
                self._latest_final_matte_size = (width, height)

        # Fused CUDA kernel path (DocZeus/Killer) — single GPU pass
        if (self._use_fused_kernel and self._cupy is not None
                and self._compositing in ("cupy", "gstreamer_gl")):
            result = self._composite_fused(
                frame, alpha, width, height, mirror=mirror,
                source_alpha=source_alpha, prepared_fg=prepared_fg)
            if result is not None:
                self.last_output_mirrored = mirror
                self.last_output_composited = True
                return result

        if alpha_is_gpu:
            # Fused path failed — the CPU compositors need a numpy matte.
            alpha = cp.asnumpy(alpha)
            if isinstance(source_alpha, cp.ndarray):
                source_alpha = cp.asnumpy(source_alpha)

        # Standard compositing path
        if self._bg_mode == "blur":
            result = self._apply_blur(frame, alpha)
        elif self._bg_mode == "remove":
            result = self._apply_green_screen(frame, alpha, width, height)
        else:
            result = self._apply_replace(frame, alpha, width, height,
                                         source_alpha=source_alpha,
                                         prepared_fg=prepared_fg)
        self.last_output_composited = True
        return result

    def _submit_replace_despill(self, frame: np.ndarray,
                                source_alpha: np.ndarray | None):
        """Start replace-mode fringe cleanup on the helper thread.

        Only the source-alpha variant is independent of the final matte; the
        rare fallback without a source alpha keeps the serial order. A
        device-resident source alpha is cleaned up on the GPU instead.
        """
        if (
            self._bg_mode != "replace"
            or self._bg_image is None
            or not isinstance(source_alpha, np.ndarray)
            or source_alpha.shape != frame.shape[:2]
        ):
            return None
        with self._despill_executor_lock:
            executor = self._despill_executor
            if executor is None:
                executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="nvb-despill")
                self._despill_executor = executor
        try:
            return (frame, source_alpha, executor.submit(
                self._prepare_replace_foreground, frame, source_alpha))
        except RuntimeError:
            # Executor shut down during cleanup: compositors run it inline.
            return None

    @staticmethod
    def _replace_despill_result(pending):
        """Return (frame, source_alpha, cleaned) or None to clean inline."""
        if pending is None:
            return None
        frame, source_alpha, future = pending
        try:
            return frame, source_alpha, future.result()
        except Exception:
            # Let the compositor repeat the cleanup inline so an error takes
            # the same reporting and fallback path as before.
            return None

    def _replace_foreground(self, frame: np.ndarray, source_alpha: np.ndarray,
                            prepared_fg=None) -> np.ndarray:
        """Despilled foreground, reusing the overlapped result when it matches."""
        if (
            prepared_fg is not None
            and prepared_fg[0] is frame
            and prepared_fg[1] is source_alpha
        ):
            return prepared_fg[2]
        return self._prepare_replace_foreground(frame, source_alpha)

    def _composite(self, frame: np.ndarray, alpha: np.ndarray,
                   width: int, height: int,
                   matte_version: int | None = None) -> bytes:
        """Compatibility wrapper for tests and older internal call sites."""
        return self._composite_array(frame, alpha, width, height, matte_version).tobytes()

    def process_frame(self, frame_data: bytes, width: int, height: int) -> bytes:
        frame = np.frombuffer(frame_data, dtype=np.uint8).reshape(height, width, 4)
        result = self.process_frame_array(frame, width, height)
        if result is frame:
            return frame_data
        return result.tobytes()

    def process_frame_array(self, frame: np.ndarray, width: int, height: int,
                            mirror: bool = False) -> np.ndarray:
        self.last_output_mirrored = False
        self.last_output_composited = False
        self.last_output_face_overlay = (False, False)
        prepared = self.prepare_alpha(frame, width, height)
        if prepared is None:
            return frame
        return self.composite_prepared(prepared, width, height, mirror=mirror)

    def prepare_alpha(self, frame: np.ndarray, width: int,
                      height: int) -> PreparedFrame | None:
        """Inference stage of process_frame_array for one frame.

        Returns None when background effects are inactive (pass the frame
        through), otherwise the frame paired with the alpha computed for it.
        Callers may run this for frame N+1 on a worker thread while
        composite_prepared() finishes frame N: each stage still sees frames
        in order, and every composite uses the matte of its own frame.
        Pipelines may instead run finish_alpha(infer_alpha(...)) as two
        consecutive stages; the result is the same.
        """
        frame = self._prepare_input_frame(frame, width, height)
        if frame is None:
            return None
        return self._prepare_alpha_serial(frame, width, height)

    def _prepare_input_frame(self, frame: np.ndarray, width: int,
                             height: int) -> np.ndarray | None:
        if not self._bg_removal_enabled or not self._initialized:
            return None

        self._remember_frame_size(width, height)
        # Blur mode never writes into the source frame (GPU path uploads
        # it, CPU path allocates its outputs), so skip the ~8MB copy.
        # Remove/replace run in-place fringe cleanup and need their own copy.
        if not frame.flags.writeable and self._bg_mode != "blur":
            frame = frame.copy()
        return frame

    def infer_alpha(self, frame: np.ndarray, width: int, height: int):
        """First pipeline half of prepare_alpha(): model inference only.

        Splits _run_inference() at the model boundary so refinement of this
        frame can overlap inference of the next one. With a skip interval the
        inference decision reads the previous frame's committed matte, so that
        cadence runs the whole serial stage here and finish_alpha() passes its
        result through.
        """
        frame = self._prepare_input_frame(frame, width, height)
        if frame is None:
            return None
        if self._skip_interval > 1:
            return self._prepare_alpha_serial(frame, width, height)
        self._frame_counter += 1
        _alpha, _source_alpha, matte_version = self._matte_color_snapshot()
        raw = self._infer_raw_alpha(frame, width, height)
        return _InferredFrame(frame, width, height, matte_version, raw)

    def finish_alpha(self, inferred) -> PreparedFrame | None:
        """Second half of prepare_alpha(): refine, smooth and commit the alpha."""
        if inferred is None or isinstance(inferred, PreparedFrame):
            return inferred
        frame, width, height, matte_version, raw = inferred
        alpha = None
        if raw is not None:
            alpha = self._finish_raw_alpha(raw, frame, width, height, matte_version)
        if alpha is not None:
            self._commit_alpha(alpha, matte_version)
        # Use the latest committed pair even when inference was rejected
        # or another worker completed between inference and this snapshot.
        with self._state_lock:
            alpha = self._cached_alpha
            source_alpha = self._cached_source_alpha
            matte_version = self._matte_version
            alpha_serial = self._cached_alpha_serial if alpha is not None else None
        return PreparedFrame(frame, alpha, source_alpha, matte_version, alpha_serial)

    def _prepare_alpha_serial(self, frame: np.ndarray, width: int,
                              height: int) -> PreparedFrame:
        self._frame_counter += 1
        alpha, source_alpha, matte_version = self._matte_color_snapshot()

        run_inference = (
            self._skip_interval <= 1
            or self._frame_counter % self._skip_interval == 0
            or alpha is None
        )
        if run_inference:
            alpha = self._run_inference(frame, width, height, matte_version)
            if alpha is not None:
                self._commit_alpha(alpha, matte_version)
            # Use the latest committed pair even when inference was rejected
            # or another worker completed between inference and this snapshot.
            alpha, source_alpha, matte_version = self._matte_color_snapshot()

        return PreparedFrame(frame, alpha, source_alpha, matte_version)

    def composite_prepared(self, prepared: PreparedFrame | None, width: int,
                           height: int, mirror: bool = False,
                           frame: np.ndarray | None = None) -> np.ndarray:
        """Composite stage of process_frame_array for a prepare_alpha() result.

        ``prepared`` is None when effects were inactive for this frame; the
        caller's ``frame`` then passes through unchanged.
        """
        self.last_output_mirrored = False
        self.last_output_composited = False
        self.last_output_face_overlay = (False, False)
        if prepared is None:
            return frame
        if prepared.alpha is None:
            return prepared.frame
        return self._composite_array(
            prepared.frame, prepared.alpha, width, height,
            prepared.matte_version, mirror=mirror,
            source_alpha=prepared.source_alpha,
            replace_matte=prepared.replace_matte)

    def prepare_replace_matte(self, prepared: PreparedFrame | None) -> PreparedFrame | None:
        """Optional middle stage: the alpha-only replacement matte.

        Replace mode's stabilized replacement matte depends on the alpha and
        its own history, never on the camera frame, so a pipeline can build
        it for frame N+1 while frame N composites. Frames still pass through
        in order, so the matte history advances exactly as in the serial path.
        """
        if (
            prepared is None
            or prepared.alpha is None
            or self._bg_mode != "replace"
            or not isinstance(prepared.alpha, np.ndarray)
            or prepared.alpha.shape != prepared.frame.shape[:2]
        ):
            return prepared
        matte = self._replacement_matte_cached(
            prepared.alpha, prepared.matte_version, prepared.alpha_serial)
        if matte is prepared.alpha:
            # Invalidated mid-flight; the compositor re-checks the version.
            return prepared
        return prepared._replace(replace_matte=matte)

    # ─── Device-resident frame path ──────────────────────────────────────
    #
    # cupy BGRA in -> cupy BGRA out, no CPU frame ever materialized. Blur
    # qualifies, and Replace with an image (see _gpu_replace_ready). Remove
    # runs CPU matte helpers that need the numpy frame anyway.
    # Every entry point returns None when the frame can't stay on-device;
    # the caller then falls back to the CPU path for that frame.

    def can_route_gpu_output(self) -> bool:
        """Check the capture route without waiting for model inference."""
        if (
            self._engine_reload_in_progress
            or not self._bg_removal_enabled
            or not self._initialized
            or not self._gpu_matte_eligible()
        ):
            return False
        # ONNX Runtime keeps provider names as session metadata. The local
        # reference keeps the session alive if the backend is swapped.
        session = getattr(self._backend, "session", None)
        try:
            providers = session.get_providers() if session is not None else ()
        except Exception:
            return False
        return (
            any(
                provider in ("CUDAExecutionProvider", "TensorrtExecutionProvider")
                for provider in providers
            )
            and _get_fused_kernel() is not None
        )

    def gpu_output_eligible(self) -> bool:
        """Recheck device-resident eligibility before compositing."""
        with self._lock:
            return self.can_route_gpu_output()

    def _store_final_matte_gpu(self, alpha, width: int, height: int,
                               matte_version: int | None):
        """Blur-mode matte bookkeeping (CPU consumers download lazily)."""
        cp = self._cupy
        with self._state_lock:
            if matte_version is None or matte_version == self._matte_version:
                if isinstance(alpha, cp.ndarray):
                    self._latest_final_matte_u8_gpu = cp.clip(
                        alpha * 255.0, 0, 255).astype(cp.uint8)
                    self._latest_final_matte_u8 = None
                else:
                    self._latest_final_matte_u8 = np.clip(
                        alpha * 255.0, 0, 255).astype(np.uint8)
                    self._latest_final_matte_u8_gpu = None
                self._latest_final_matte_size = (width, height)

    def composite_only_gpu(self, fg_gpu, width: int, height: int,
                           mirror: bool = False):
        """Device-resident composite with the cached alpha (no inference)."""
        self.last_output_mirrored = False
        self.last_output_face_overlay = (False, False)
        if not self.gpu_output_eligible():
            return None
        self._remember_frame_size(width, height)
        alpha, matte_version = self._matte_snapshot()
        if alpha is None or alpha.shape[0] != height or alpha.shape[1] != width:
            return None
        return self._composite_device_frame(
            fg_gpu, alpha, matte_version, width, height, mirror)

    def _composite_device_frame(self, fg_gpu, alpha, matte_version,
                                width: int, height: int, mirror: bool):
        """Final matte + fused composite for a device-resident frame."""
        cp = self._cupy
        try:
            with self._gpu_cache_lock, cp.cuda.Device(self._gpu_index):
                if self._bg_mode == "replace":
                    from nvbroadcast.video import replace_gpu
                    with self._state_lock:
                        source_alpha = (self._cached_source_alpha
                                        if self._cached_alpha is alpha else None)
                    final = self._final_matte_replace_gpu(fg_gpu, alpha, matte_version)
                    spill = source_alpha if isinstance(source_alpha, cp.ndarray) else alpha
                    fg_gpu = replace_gpu.despill(cp, fg_gpu, spill)
                else:
                    # blur mode: _final_matte is the identity, so the
                    # snapshot is already final.
                    final = alpha
                self._store_final_matte_gpu(final, width, height, matte_version)
                output_gpu = self._composite_fused_gpu(
                    fg_gpu, final, width, height, mirror=mirror)
                if output_gpu is not None:
                    self.last_output_mirrored = mirror
                return output_gpu
        except Exception as e:
            self.last_output_face_overlay = (False, False)
            if self._bg_mode == "replace":
                self._disable_gpu_replace(e)
            print(f"[NV Broadcast] GPU composite failed: {e}", flush=True)
            return None

    def cancel_inline_gpu_inference(self) -> None:
        """Request termination of a device-resident ORT run at final Quit."""
        self._inline_gpu_run_options.terminate = True

    def process_frame_gpu(self, fg_gpu, width: int, height: int,
                          mirror: bool = False):
        """Device-resident inline inference + composite (blur mode)."""
        run_options = self._inline_gpu_run_options
        if run_options.terminate:
            raise CancelledError
        self.last_output_mirrored = False
        self.last_output_face_overlay = (False, False)
        if not self.gpu_output_eligible():
            return None
        self._remember_frame_size(width, height)
        self._frame_counter += 1
        alpha, matte_version = self._matte_snapshot()

        run_inference = (
            self._skip_interval <= 1
            or self._frame_counter % self._skip_interval == 0
            or alpha is None
        )
        if run_inference:
            fresh = self._run_inference(None, width, height, matte_version,
                                        frame_gpu=fg_gpu)
            if run_options.terminate:
                raise CancelledError
            if fresh is not None:
                if self._commit_alpha(fresh, matte_version):
                    alpha = fresh
                else:
                    alpha, matte_version = self._matte_snapshot()
            else:
                alpha, matte_version = self._matte_snapshot()
        if run_options.terminate:
            raise CancelledError
        if alpha is None or alpha.shape[0] != height or alpha.shape[1] != width:
            return None
        return self._composite_device_frame(
            fg_gpu, alpha, matte_version, width, height, mirror)

    def _run_inference(self, frame: np.ndarray | None, width: int, height: int,
                       matte_version: int | None = None,
                       frame_gpu=None) -> np.ndarray | None:
        """Run the active backend's inference and refine the alpha.

        ``frame_gpu`` lets device-resident callers hand over an already
        uploaded BGRA frame; ``frame`` may then be None, which disables
        the CPU fallbacks (the caller handles fallback itself).
        """
        run_options = self._inline_gpu_run_options if frame_gpu is not None else None
        raw = self._infer_raw_alpha(
            frame, width, height, frame_gpu, run_options=run_options)
        if raw is None:
            return None
        return self._finish_raw_alpha(raw, frame, width, height, matte_version)

    def _infer_raw_alpha(self, frame: np.ndarray | None, width: int, height: int,
                         frame_gpu=None, *, run_options=None):
        """Model inference only; returns (backend, alpha, lowres_refined) or None."""
        with self._lock:
            if self._engine_reload_in_progress:
                return None
            backend = self._backend
            if backend is None:
                return None

        try:
            with self._lock:
                if self._engine_reload_in_progress:
                    return None
                if run_options is not None and run_options.terminate:
                    return None
                backend = self._backend
                if backend is None:
                    return None
                alpha = None
                if self._gpu_matte_eligible() and hasattr(backend, "infer_gpu"):
                    try:
                        cp = self._cupy
                        with cp.cuda.Device(self._gpu_index):
                            backend._cupy = cp
                            fg_gpu = (frame_gpu if frame_gpu is not None
                                      else cp.asarray(frame))
                            if run_options is None:
                                alpha = backend.infer_gpu(fg_gpu, width, height)
                            else:
                                alpha = backend.infer_gpu(
                                    fg_gpu, width, height, run_options)
                            if alpha is not None and frame is not None \
                                    and frame_gpu is None:
                                # Let the fused compositor reuse this upload.
                                self._pending_frame_gpu = (frame, fg_gpu)
                    except Exception as e:
                        if run_options is not None and run_options.terminate:
                            return None
                        if hasattr(backend, "_invalidate_iobinding"):
                            backend._invalidate_iobinding()
                        is_cuda_error = getattr(
                            backend,
                            "_is_cuda_runtime_error",
                            None,
                        )
                        recover_cuda = getattr(
                            backend,
                            "_recover_cuda_session",
                            None,
                        )
                        if (
                            callable(is_cuda_error)
                            and callable(recover_cuda)
                            and is_cuda_error(e)
                        ):
                            recover_cuda(e)
                        if not self._gpu_infer_warned:
                            self._gpu_infer_warned = True
                            print(f"[NV Broadcast] GPU-resident inference failed, "
                                  f"using standard path: {e}", flush=True)
                        alpha = None
                if run_options is not None and run_options.terminate:
                    return None
                if alpha is None:
                    if frame is None:
                        return None
                    alpha = self._infer_numpy_backend(backend, frame, width, height)
                if alpha is None:
                    return None
                # Read with the alpha it describes: a pipelined next frame
                # may run the backend again before this one is refined.
                return backend, alpha, getattr(backend, '_lowres_refined', False)
        except Exception as e:
            print(f"[NV Broadcast] Inference error: {e}")
            return None

    def _finish_raw_alpha(self, raw, frame: np.ndarray | None, width: int,
                          height: int, matte_version: int | None = None):
        """Refinement and temporal smoothing for an _infer_raw_alpha() result."""
        _backend, alpha, lowres_refined = raw
        try:
            if alpha is not None:
                if self._bg_mode == "remove":
                    # Only source-mask geometry is needed to reopen exterior
                    # channels; a compact byte mask avoids a second 720p
                    # float copy and repeated full-frame conversion.
                    source_alpha = cv2.multiply(alpha, 255, dtype=cv2.CV_8U)
                elif self._bg_mode == "replace":
                    cp = self._cupy
                    if cp is not None and isinstance(alpha, cp.ndarray):
                        # Stage workers may have another current device.
                        with cp.cuda.Device(self._gpu_index):
                            source_alpha = alpha.copy()
                    else:
                        source_alpha = alpha.copy()
                else:
                    source_alpha = None
                # Refine first, then temporal smooth on the FINAL output.
                # RVM's raw edges jitter 6-8% — smoothing the final result
                # directly stabilizes what the user sees.
                if not lowres_refined:
                    alpha = self._refine_alpha(alpha)
                # Edge refine: second pass at 720p for Zeus/Killer modes
                if self._edge_refine_enabled:
                    if frame is None:
                        return None
                    if not self._edge_refiner._initialized:
                        self._edge_refiner.initialize(self._quality)
                    raw_refined = self._edge_refiner.refine(frame, alpha, width, height)
                    alpha = self._refine_alpha(raw_refined)
                alpha = self._temporal_smooth(alpha, matte_version)
                if source_alpha is not None:
                    with self._state_lock:
                        if matte_version is None or matte_version == self._matte_version:
                            self._pending_source_alpha = (alpha, source_alpha)
            return alpha
        except Exception as e:
            print(f"[NV Broadcast] Inference error: {e}")
            return None

    def _infer_numpy_backend(self, backend, frame, width: int, height: int):
        """Bind RVM's reused CUDA stream on replacement capture threads."""
        cp = self._cupy
        is_cuda_error = getattr(backend, "_is_cuda_runtime_error", None)
        recover_cuda = getattr(backend, "_recover_cuda_session", None)
        previous_device = None
        try:
            for attempt in range(2):
                session = getattr(backend, "session", None)
                get_providers = getattr(session, "get_providers", None)
                if (cp is None or not callable(is_cuda_error)
                        or not callable(recover_cuda) or not callable(get_providers)):
                    return backend.infer(frame, width, height)
                providers = get_providers()
                if not providers or providers[0] not in (
                    "CUDAExecutionProvider", "TensorrtExecutionProvider",
                ):
                    return backend.infer(frame, width, height)
                try:
                    if previous_device is None:
                        previous_device = cp.cuda.runtime.getDevice()
                    cp.cuda.runtime.setDevice(self._gpu_index)
                except Exception as exc:
                    # Reuse RVM's recovery if selection fails before infer().
                    # A replacement CPU session must skip CUDA on the retry.
                    if attempt == 0 and is_cuda_error(exc) and recover_cuda(exc):
                        continue
                    raise
                # All of infer()'s shape/TRT/CUDA retries retain this binding.
                return backend.infer(frame, width, height)
        finally:
            if previous_device is not None:
                # Avoid Device.__enter__: it pushes CuPy's context stack even
                # when setDevice fails. Recovery may itself change the device.
                try:
                    cp.cuda.runtime.setDevice(previous_device)
                except Exception as exc:
                    session = getattr(backend, "session", None)
                    get_providers = getattr(session, "get_providers", None)
                    providers = get_providers() if callable(get_providers) else []
                    # A lost CUDA device must not defeat a working CPU fallback.
                    if not (is_cuda_error(exc) and providers
                            and providers[0] == "CPUExecutionProvider"):
                        raise

    # ─── Alpha Refinement ────────────────────────────────────────────────

    def _apply_edge_config(self, edge_config=None):
        if edge_config:
            self._dilate_size = edge_config.dilate_size
            self._blur_size = edge_config.blur_size
            self._sigmoid_strength = edge_config.sigmoid_strength
            self._sigmoid_midpoint = edge_config.sigmoid_midpoint
        else:
            # Match EdgeConfig and the shipped processing presets.
            self._dilate_size = 3
            self._blur_size = 5
            self._sigmoid_strength = 12.0
            self._sigmoid_midpoint = 0.5
        ds = self._dilate_size if self._dilate_size % 2 == 1 else self._dilate_size + 1
        self._dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ds, ds))
        bs = self._blur_size if self._blur_size % 2 == 1 else self._blur_size + 1
        self._blur_ksize = (bs, bs)

    def update_edge_params(self, dilate_size=None, blur_size=None,
                           sigmoid_strength=None, sigmoid_midpoint=None):
        if dilate_size is not None:
            self._dilate_size = int(dilate_size)
            ds = self._dilate_size if self._dilate_size % 2 == 1 else self._dilate_size + 1
            self._dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ds, ds))
        if blur_size is not None:
            self._blur_size = int(blur_size)
            bs = self._blur_size if self._blur_size % 2 == 1 else self._blur_size + 1
            self._blur_ksize = (bs, bs)
        if sigmoid_strength is not None:
            self._sigmoid_strength = float(sigmoid_strength)
        if sigmoid_midpoint is not None:
            self._sigmoid_midpoint = float(sigmoid_midpoint)

    def _edge_softness_sizes(self, baseline_sizes: tuple[int, ...]) -> tuple[int, ...]:
        """Scale an established Gaussian ladder around Softness's default 5.

        Scale radii rather than widths so the minimum setting (1) disables
        each pass, while 5 preserves the existing mode-specific kernels.
        """
        scale = max(0, self._blur_size - 1) / 4.0
        return tuple(max(1, round((size - 1) * scale) + 1) | 1
                     for size in baseline_sizes)

    def _gpu_matte_eligible(self) -> bool:
        """Whether the matte can stay device-resident through refinement.

        Blur, and Replace with an image (see _gpu_replace_ready). Remove
        still runs CPU-side matte helpers. Edge refine hands the matte to a
        CPU/ORT refiner mid-pipeline.
        """
        return (
            self._cupy is not None
            and self._compositing in ("cupy", "gstreamer_gl")
            and self._use_fused_kernel
            and (self._bg_mode == "blur" or self._gpu_replace_ready())
            and not self._edge_refine_enabled
        )

    def _gpu_replace_ready(self) -> bool:
        """Replace can run its matte cleanup on the GPU (replace_gpu.py).

        Needs a background image, no learned Replace refiner, an HD frame
        whose sides divide by 4 (the CPU helpers switch to half/quarter
        resolution work at HD), and no earlier GPU failure.
        NVBROADCAST_GPU_REPLACE=0 keeps Replace on the CPU.
        """
        if (
            self._bg_mode != "replace"
            or self._bg_image is None
            or self._gpu_replace_failed
            or os.environ.get("NVBROADCAST_GPU_REPLACE", "1") == "0"
        ):
            return False
        refiner = self._learned_refiners.get("replace")
        if refiner is not None and refiner.available:
            return False
        size = self._last_frame_size
        if size is None:
            return False
        w, h = size
        hd = max(h, w) >= 960 or min(h, w) >= 540
        return hd and w % 4 == 0 and h % 4 == 0

    def _disable_gpu_replace(self, exc: Exception) -> None:
        if not self._gpu_replace_failed:
            print(f"[NV Broadcast] GPU Replace cleanup failed, using CPU: {exc}",
                  flush=True)
        self._gpu_replace_failed = True

    def _refine_alpha(self, alpha: np.ndarray) -> np.ndarray:
        if self._gpu_matte_eligible():
            try:
                cp = self._cupy
                with self._gpu_cache_lock, cp.cuda.Device(self._gpu_index):
                    if not isinstance(alpha, cp.ndarray):
                        alpha_gpu = cp.asarray(alpha, dtype=cp.float32)
                    else:
                        alpha_gpu = alpha
                    return self._refine_alpha_full_gpu(alpha_gpu)
            except Exception as e:
                if self._bg_mode == "replace":
                    self._disable_gpu_replace(e)
                elif not self._gpu_matte_warned:
                    self._gpu_matte_warned = True
                    print(f"[NV Broadcast] GPU matte refine failed, "
                          f"using CPU path: {e}", flush=True)
        if self._cupy is not None and isinstance(alpha, self._cupy.ndarray):
            with self._gpu_cache_lock, self._cupy.cuda.Device(self._gpu_index):
                alpha = self._cupy.asnumpy(alpha)
        return self._refine_alpha_full(alpha, reference_shape=alpha.shape[:2])

    def _gpu_footprint(self, size: int):
        """Cached device-resident elliptical footprint for GPU morphology."""
        fp = self._gpu_morph_footprints.get(size)
        if fp is None:
            ell = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)) > 0
            fp = self._cupy.asarray(ell)
            self._gpu_morph_footprints[size] = fp
        return fp

    def _gpu_gaussian2d(self, x_f32, ksize: int):
        """cv2.GaussianBlur-parity Gaussian on a device float32 array."""
        from cupyx.scipy import ndimage as cndi
        sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8
        return cndi.gaussian_filter(
            x_f32, sigma=sigma, truncate=(ksize // 2) / sigma, mode="mirror")

    def _fill_small_internal_holes_gpu(self, a8, binary_threshold: int,
                                       fill_cutoff: int, fill_value: int,
                                       max_area_ratio: float,
                                       max_span_ratio: float):
        """GPU port of _fill_small_internal_holes.

        Semantic delta vs the CPU version: binary_fill_holes fills interior
        holes of every silhouette component, not just the largest external
        contour. For webcam scenes (one subject) this is equivalent; the
        area/span thresholds below are identical.
        """
        cp = self._cupy
        from cupyx.scipy import ndimage as cndi

        binary = a8 > binary_threshold
        holes = cndi.binary_fill_holes(binary) & ~binary
        if not bool(holes.any()):
            return a8

        labels, num = cndi.label(holes)
        if int(num) == 0:
            return a8

        h, w = a8.shape[:2]
        max_area = max(6, int(h * w * max_area_ratio))
        max_w = max(2, int(w * max_span_ratio))
        max_h = max(2, int(h * max_span_ratio))

        areas = cp.bincount(labels.ravel(), minlength=int(num) + 1)
        ys, xs = cp.nonzero(holes)
        # CuPy's indexed min/max reductions do not accept signed int64 data.
        # Frame coordinates and component labels fit safely in int32.
        ys = ys.astype(cp.int32, copy=False)
        xs = xs.astype(cp.int32, copy=False)
        lbl = labels[ys, xs].astype(cp.int32, copy=False)
        min_y = cp.full(int(num) + 1, h, dtype=cp.int32)
        max_y = cp.zeros(int(num) + 1, dtype=cp.int32)
        min_x = cp.full(int(num) + 1, w, dtype=cp.int32)
        max_x = cp.zeros(int(num) + 1, dtype=cp.int32)
        cp.minimum.at(min_y, lbl, ys)
        cp.maximum.at(max_y, lbl, ys)
        cp.minimum.at(min_x, lbl, xs)
        cp.maximum.at(max_x, lbl, xs)

        ok = (
            (areas <= max_area)
            & ((max_x - min_x + 1) <= max_w)
            & ((max_y - min_y + 1) <= max_h)
        )
        ok[0] = False

        fill_mask = ok[labels] & (a8 < fill_cutoff)
        result = a8.copy()
        result[fill_mask] = fill_value
        return result

    def _refine_alpha_full_gpu(self, alpha_gpu):
        """GPU port of the blur-mode branch of _refine_alpha_full.

        Op-for-op mirror of the CPU path using cupyx.scipy.ndimage; sigma and
        border modes are matched to cv2 semantics (mirror = BORDER_REFLECT_101,
        sigma derived from ksize the way cv2 does for sigma=0).
        """
        cp = self._cupy
        if self._bg_mode == "replace":
            from nvbroadcast.video import replace_gpu
            preserve_detail = self._quality in self._DETAIL_QUALITY_PRESETS
            return replace_gpu.refine_replace(
                cp, alpha_gpu.astype(cp.float32, copy=False),
                preserve_detail=preserve_detail,
                dilate_size=self._dilate_size,
                softness_sizes=self._edge_softness_sizes(
                    (3,) if preserve_detail else (5, 3, 3)),
                tone_lut_u8=self._refinement_tone_lut(True, preserve_detail),
            )
        from cupyx.scipy import ndimage as cndi

        a8 = cp.clip(alpha_gpu * 255, 0, 255).astype(cp.uint8)

        # 1. Small close: fill tiny holes in hair/fine detail
        a8 = cndi.grey_closing(a8, footprint=self._gpu_footprint(5))

        # 2. Do not broadly close Blur mattes. A 25x25 close at half
        # resolution bridges legitimate exterior gaps between hands and arms.

        # 3. Fill interior holes
        a8 = self._fill_small_internal_holes_gpu(
            a8, binary_threshold=30, fill_cutoff=100, fill_value=220,
            max_area_ratio=0.0007, max_span_ratio=0.07)

        # 4. Honor the live edge controls. The old fixed 7x7 two-pass
        # dilation exposed an inflated silhouette in Blur mode.
        if self._dilate_size > 0:
            a8 = cndi.grey_dilation(
                a8,
                footprint=self._gpu_footprint(self._dilate_kernel.shape[0]),
            )

        # 5. Apply the selected transition softness once.
        if self._blur_size > 1:
            a8 = cp.clip(
                self._gpu_gaussian2d(
                    a8.astype(cp.float32),
                    self._blur_ksize[0],
                ),
                0,
                255,
            ).astype(cp.uint8)
        t = a8.astype(cp.float32)

        # 6. Moderate sigmoid
        t = t * (1.0 / 255.0)
        sig = self._sigmoid_strength * 0.45
        mid = self._sigmoid_midpoint
        if sig > 0:
            t = 1.0 / (1.0 + cp.exp(-sig * (t - mid)))

        # 7. Core solidification + noise suppression
        core = t > 0.75
        t[core] = 1.0 - (1.0 - t[core]) ** 2.0
        t[t < 0.02] = 0.0

        # 8. Minimal final anti-aliasing (quantize first to match the CPU path)
        r = cp.clip(t * 255, 0, 255).astype(cp.uint8).astype(cp.float32)
        r = self._gpu_gaussian2d(r, 3)
        return (r * (1.0 / 255.0)).astype(cp.float32)

    def _refinement_tone_lut(self, is_replace: bool,
                             preserve_detail: bool) -> np.ndarray:
        """Cache the float32 tone curve after its existing uint8 quantization."""
        strength = self._sigmoid_strength
        midpoint = self._sigmoid_midpoint
        key = (is_replace, preserve_detail, strength, midpoint)
        cached = getattr(self, "_refinement_tone_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]

        # Spatial refinement has already reduced alpha to 256 possible values.
        # Use the same float32 arithmetic as the former per-pixel mapping.
        t = np.arange(256, dtype=np.float32) * (1.0 / 255.0)
        sig_scale = (0.42 if preserve_detail else 0.60) if is_replace else 0.45
        sig = strength * sig_scale
        if sig > 0:
            t = 1.0 / (1.0 + np.exp(-sig * (t - midpoint)))
        core_threshold = (0.82 if preserve_detail else 0.78) if is_replace else 0.75
        exponent = (1.8 if preserve_detail else 2.2) if is_replace else 2.0
        noise_threshold = (0.025 if preserve_detail else 0.03) if is_replace else 0.02
        core = t > core_threshold
        t[core] = 1.0 - (1.0 - t[core]) ** exponent
        t[t < noise_threshold] = 0.0
        lut = np.clip(t * 255, 0, 255).astype(np.uint8)
        self._refinement_tone_cache = (key, lut)
        return lut

    def _refine_alpha_full(
        self,
        alpha: np.ndarray,
        reference_shape: tuple[int, int] | None = None,
    ) -> np.ndarray:
        a8 = _unit_float_to_u8(alpha)
        original_a8 = a8
        is_replace = self._bg_mode == "replace"
        is_blur = self._bg_mode == "blur"
        preserve_detail = (
            is_replace and self._quality in self._DETAIL_QUALITY_PRESETS
        )
        preserve_holes = None
        preserve_slits = None
        restored_slits = None
        if is_replace:
            preserve_holes = self._preserve_large_internal_holes(
                a8,
                binary_threshold=70,
                min_area_ratio=0.00008,
                min_span_ratio=0.018,
                min_aspect_ratio=2.0,
                max_area_ratio=0.0011,
                reference_shape=reference_shape,
            )

        # 1. Small close: fill tiny holes in hair/fine detail
        close_sm_size = 3 if is_replace else 5
        close_sm = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (close_sm_size, close_sm_size)
        )
        a8 = cv2.morphologyEx(a8, cv2.MORPH_CLOSE, close_sm)

        if is_replace:
            preserve_slits = self._preserve_narrow_exterior_gaps(
                original_a8,
                a8,
                binary_threshold=70,
                min_span_ratio=0.025,
                max_span_ratio=0.24,
                min_aspect_ratio=2.0,
                max_area_ratio=None,
                reference_shape=reference_shape,
            )
        # 2. The former 25x25 half-resolution Remove close bridged raw RVM
        #    finger gaps. Keep half-resolution closing only for non-detail
        #    Replace; Remove and Blur leave exterior channels open.
        if is_replace and not preserve_detail:
            h, w = a8.shape[:2]
            small = cv2.resize(a8, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            close_size = 3
            close_lg = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (close_size, close_size)
            )
            closed_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, close_lg)
            if is_replace:
                # Balanced/Performance can close wider finger gaps here than
                # the first full-resolution close. Preserve this pass's own
                # exterior-channel evidence before it is lost on upsampling.
                half_slits = self._preserve_narrow_exterior_gaps(
                    small, closed_small,
                    binary_threshold=70,
                    min_span_ratio=0.025,
                    max_span_ratio=0.24,
                    reference_shape=(h // 2, w // 2),
                )
                if half_slits.any():
                    restored_slits = cv2.resize(
                        half_slits.astype(np.uint8), (w, h),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    # A half-resolution boundary cell can mix one foreground
                    # pixel with one gap pixel. Include that immediate margin
                    # only where the original full-resolution mask is low.
                    restored_slits = cv2.dilate(
                        restored_slits, np.ones((3, 3), dtype=np.uint8),
                    ).astype(bool)
                    # Recheck connectivity at full resolution: downsampling
                    # must not turn a closed segmentation hole into a channel.
                    _, original_binary = cv2.threshold(
                        original_a8, 70, 255, cv2.THRESH_BINARY,
                    )
                    exterior = np.pad(original_binary, 1, constant_values=0)
                    cv2.floodFill(exterior, None, (0, 0), 128)
                    restored_slits &= exterior[1:-1, 1:-1] == 128
                    preserve_slits |= restored_slits
            small = closed_small
            a8 = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

        # 3. Fill interior holes. Replacement mode is intentionally more
        #    conservative so we do not inflate the subject outline.
        threshold = 72 if is_replace else 30
        fill_cutoff = 46 if is_replace else 100
        fill_value = 160 if is_replace else 220
        a8 = self._fill_small_internal_holes(
            a8,
            binary_threshold=threshold,
            fill_cutoff=fill_cutoff,
            fill_value=fill_value,
            max_area_ratio=0.00014 if is_replace else 0.0007,
            max_span_ratio=0.030 if is_replace else 0.07,
            reference_shape=reference_shape,
        )

        if is_replace:
            # 4. The default Dilate=3 keeps replacement's existing narrow
            # outline. Adjusting it contracts/expands around that baseline;
            # do not add default expansion that would reintroduce halos.
            edge_offset = self._dilate_size - 3
            if edge_offset:
                size = (abs(edge_offset) + 1) | 1
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
                operation = cv2.dilate if edge_offset > 0 else cv2.erode
                a8 = operation(a8, kernel, iterations=1)

            # Keep the replacement ladder narrower than Remove's at every
            # setting, including its existing 3 or 5/3 kernels at Softness=5.
            softness_sizes = self._edge_softness_sizes(
                (3,) if preserve_detail else (5, 3, 3),
            )
            for size in softness_sizes[:1 if preserve_detail else 2]:
                if size > 1:
                    a8 = cv2.GaussianBlur(a8, (size, size), 0)

            # 5-6. Map sigmoid/core/noise values once per possible input byte.
            r_u8 = cv2.LUT(a8, self._refinement_tone_lut(is_replace, preserve_detail))
            # Quantization is monotonic, so preserve source openings directly
            # in uint8 before feathering. Cast source values to float32 first,
            # matching the old assignment into the float32 result array.
            if preserve_holes is not None and preserve_holes.any():
                source_u8 = np.clip(
                    alpha[preserve_holes].astype(np.float32) * 255, 0, 255,
                ).astype(np.uint8)
                r_u8[preserve_holes] = np.minimum(r_u8[preserve_holes], source_u8)
            if preserve_slits is not None and preserve_slits.any():
                source_u8 = np.clip(
                    alpha[preserve_slits].astype(np.float32) * 255, 0, 255,
                ).astype(np.uint8)
                r_u8[preserve_slits] = np.minimum(r_u8[preserve_slits], source_u8)

            # 7. Final feathering
            if not preserve_detail and softness_sizes[-1] > 1:
                size = softness_sizes[-1]
                r_u8 = cv2.GaussianBlur(r_u8, (size, size), 0)
            result = _u8_to_unit_float(r_u8)
            if restored_slits is not None:
                # Reopening a gap before feathering must not erase a thin
                # finger alongside it. Retain strongly opaque source evidence
                # only in the immediate foreground margin of these new gaps.
                supported_foreground = cv2.dilate(
                    restored_slits.astype(np.uint8), np.ones((3, 3), dtype=np.uint8),
                ).astype(bool) & (original_a8 >= 250)
                result[supported_foreground] = np.maximum(
                    result[supported_foreground], alpha[supported_foreground],
                )
            if preserve_holes is not None and preserve_holes.any():
                result[preserve_holes] = np.minimum(result[preserve_holes], alpha[preserve_holes])
            if preserve_slits is not None and preserve_slits.any():
                result[preserve_slits] = np.minimum(result[preserve_slits], alpha[preserve_slits])
        else:
            if is_blur:
                # Blur uses the live edge controls. A fixed wide dilation made
                # the matte visible as a separate outline around the subject.
                if self._dilate_size > 0:
                    a8 = cv2.dilate(a8, self._dilate_kernel, iterations=1)
                if self._blur_size > 1:
                    a8 = cv2.GaussianBlur(a8, self._blur_ksize, 0)
            else:
                # One pass keeps the Dilate control continuous without the
                # former two-pass expansion that bridged finger channels.
                if self._dilate_size > 0:
                    size = self._dilate_size | 1
                    dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
                    a8 = cv2.dilate(a8, dilate_k, iterations=1)
                softness_sizes = self._edge_softness_sizes((17, 11, 7, 11))
                for size in softness_sizes[:-1]:
                    if size > 1:
                        a8 = cv2.GaussianBlur(a8, (size, size), 0)

            # 6-7. Map sigmoid/core/noise values once per possible input byte.
            r_u8 = cv2.LUT(a8, self._refinement_tone_lut(is_replace, preserve_detail))

            # 8. Final feathering. Blur already applies the selected
            # softness above, so retain only a minimal anti-alias pass.
            final_size = 3 if is_blur else softness_sizes[-1]
            if final_size > 1:
                r_u8 = cv2.GaussianBlur(r_u8, (final_size, final_size), 0)
            result = _u8_to_unit_float(r_u8)

        return result

    # ─── Fused CUDA Kernel (DocZeus/Killer) ─────────────────────────────

    def _composite_fused(self, frame: np.ndarray, alpha: np.ndarray,
                         width: int, height: int,
                         mirror: bool = False,
                         source_alpha: np.ndarray | None = None,
                         prepared_fg=None) -> np.ndarray | None:
        self.last_output_face_overlay = (False, False)
        # Capture callbacks run on fresh GStreamer threads. A prior guarded
        # upload restores that thread's device; it does not select ours here.
        try:
            with self._gpu_cache_lock, self._cupy.cuda.Device(self._gpu_index):
                result = self._composite_fused_on_device(
                    frame, alpha, width, height, mirror=mirror,
                    source_alpha=source_alpha, prepared_fg=prepared_fg)
                if result is None:
                    self.last_output_face_overlay = (False, False)
                return result
        except Exception as e:
            self.last_output_face_overlay = (False, False)
            print(f"[NV Broadcast] Fused kernel error: {e}")
            return None

    def _composite_fused_on_device(self, frame: np.ndarray, alpha: np.ndarray,
                                   width: int, height: int,
                                   mirror: bool = False,
                                   source_alpha: np.ndarray | None = None,
                                   prepared_fg=None) -> np.ndarray | None:
        """Single-pass GPU composite: CPU frame in, CPU frame out."""
        kernel = _get_fused_kernel()
        if kernel is None:
            return None
        try:
            cp = self._cupy

            # Keep replace cleanup aligned with the standard path. Remove-mode
            # cleanup runs inside the fused GPU compositor so this path can
            # still reuse the frame upload performed for inference.
            device_array = getattr(cp, "ndarray", None)
            gpu_replace = (self._bg_mode == "replace" and self._bg_image is not None
                           and device_array is not None
                           and isinstance(alpha, device_array))
            if self._bg_mode == "replace" and self._bg_image is not None and not gpu_replace:
                frame = self._replace_foreground(
                    frame, alpha if source_alpha is None else source_alpha,
                    prepared_fg)
            pending = self._pending_frame_gpu
            self._pending_frame_gpu = None
            if pending is not None and pending[0] is frame:
                # Reuse the upload GPU inference already paid for this frame.
                fg_gpu = pending[1]
            else:
                fg_gpu = cp.asarray(frame)
            if gpu_replace:
                from nvbroadcast.video import replace_gpu
                spill_alpha = alpha if source_alpha is None else source_alpha
                fg_gpu = replace_gpu.despill(
                    cp, fg_gpu, cp.asarray(spill_alpha, dtype=cp.float32))

            output_gpu = self._composite_fused_gpu(
                fg_gpu, alpha, width, height, mirror=mirror, bg_frame=frame)
            if output_gpu is None:
                return None
            cp.cuda.Stream.null.synchronize()

            return cp.asnumpy(output_gpu)
        except Exception as e:
            print(f"[NV Broadcast] Fused kernel error: {e}")
            return None

    def _composite_fused_gpu(self, fg_gpu, alpha, width: int, height: int,
                             mirror: bool = False, bg_frame=None):
        """Device-resident core of the fused composite.

        Takes an already-uploaded BGRA foreground and returns the composited
        cupy array without any sync or download — callers that need a numpy
        frame go through _composite_fused. ``bg_frame`` is the CPU frame,
        needed only by replace mode's background builder.
        """
        self.last_output_face_overlay = (False, False)
        kernel = _get_fused_kernel()
        if kernel is None:
            return None
        cp = self._cupy
        total = width * height

        # Build background on-device from the already-uploaded frame so
        # blur/remove modes never touch the CPU or pay a second upload.
        if self._bg_mode == "blur":
            bg_gpu = self._gpu_blur_bgra(fg_gpu, self._blur_sigma)
        elif self._bg_mode == "remove":
            bg_gpu = self._gpu_green_bg(height, width)
        else:
            if bg_frame is None and self._bg_image is None:
                return None
            bg = self._get_bg_image(bg_frame, width, height)
            bg_source_id = id(bg)
            if (
                self._fused_bg_gpu is None
                or self._fused_bg_source_id != bg_source_id
                or self._fused_bg_size != (width, height)
            ):
                self._fused_bg_gpu = cp.asarray(bg)
                self._fused_bg_source_id = bg_source_id
                self._fused_bg_size = (width, height)
            bg_gpu = self._fused_bg_gpu

        alpha_gpu = cp.asarray(alpha, dtype=cp.float32)
        if self._bg_mode == "remove":
            clean_color_gpu, clean_scale = self._gpu_clean_color_reference(
                fg_gpu, alpha_gpu)
            despill = 1
        else:
            # RawKernel arguments cannot be None. The flag keeps this one-pixel
            # placeholder unread in blur and replace modes.
            clean_color_gpu = fg_gpu[:1, :1]
            clean_scale = 1
            despill = 0
        output_gpu = cp.empty_like(fg_gpu)

        face_mask = self._fused_face_mask
        vignette = self._fused_vignette
        if face_mask is not None and face_mask.shape[:2] == (height, width):
            face_mask_source_id = id(face_mask)
            if self._fused_face_mask_gpu is None or self._fused_face_mask_source_id != face_mask_source_id:
                self._fused_face_mask_gpu = cp.asarray(face_mask, dtype=cp.uint8)
                self._fused_face_mask_source_id = face_mask_source_id
            face_mask_gpu = self._fused_face_mask_gpu
        else:
            face_mask_gpu = cp.zeros((height, width), dtype=cp.uint8)
        if vignette is not None and vignette.shape[:2] == (height, width):
            vignette_source_id = id(vignette)
            if self._fused_vignette_gpu is None or self._fused_vignette_source_id != vignette_source_id:
                self._fused_vignette_gpu = cp.asarray(vignette, dtype=cp.float32)
                self._fused_vignette_source_id = vignette_source_id
            vignette_gpu = self._fused_vignette_gpu
        else:
            vignette_gpu = cp.ones((height, width), dtype=cp.float32)

        threads = 256
        blocks = (total + threads - 1) // threads
        kernel((blocks,), (threads,), (
            fg_gpu, bg_gpu, alpha_gpu, clean_color_gpu,
            face_mask_gpu, vignette_gpu, output_gpu,
            cp.int32(total),
            cp.int32(width),
            cp.int32(clean_color_gpu.shape[1]),
            cp.int32(clean_color_gpu.shape[0]),
            cp.int32(clean_scale),
            cp.int32(despill),
            cp.float32(self._fused_enhance_intensity),
            cp.float32(self._fused_vignette_intensity),
            cp.float32(self._fused_brightness),
            cp.float32(self._fused_contrast),
            cp.float32(self._fused_warmth),
        ))
        if mirror:
            # Horizontal flip on-device so the caller can skip cv2.flip.
            output_gpu = cp.ascontiguousarray(output_gpu[:, ::-1, :])
        self.last_output_face_overlay = (
            face_mask is not None and face_mask.shape[:2] == (height, width)
            and self._fused_enhance_intensity > 0.0,
            vignette is not None and vignette.shape[:2] == (height, width)
            and self._fused_vignette_intensity > 0.0,
        )
        return output_gpu

    def _gpu_clean_color_reference(self, fg_gpu, alpha_gpu):
        """Build a compact foreground-color reference entirely on-device."""
        cp = self._cupy
        from cupyx.scipy import ndimage as cndi

        height, width = alpha_gpu.shape
        # Match the CPU reference's half-resolution donor search. At 8:1,
        # bright clothing can wash a dark edge into the wrong color at 720p.
        work_scale = 2
        work_scale = max(1, min(work_scale, height, width))
        small_height = max(1, height // work_scale)
        small_width = max(1, width // work_scale)

        # Ignore only an incomplete trailing block on unusual frame sizes. The
        # compositor clamps those edge pixels to the nearest reference sample.
        ref_height = small_height * work_scale
        ref_width = small_width * work_scale
        fg_small = fg_gpu[:ref_height, :ref_width].reshape(
            small_height, work_scale, small_width, work_scale, 4
        ).mean(axis=(1, 3), dtype=cp.float32)
        alpha_small = alpha_gpu[:ref_height, :ref_width].reshape(
            small_height, work_scale, small_width, work_scale
        ).mean(axis=(1, 3), dtype=cp.float32)

        solid = (alpha_small > 0.94).astype(cp.float32)
        weighted = fg_small * solid[:, :, cp.newaxis]
        sigma = 2.0
        weighted_sum = cndi.gaussian_filter(
            weighted, sigma=(sigma, sigma, 0), truncate=2.5, mode="mirror")
        weights = cndi.gaussian_filter(
            solid, sigma=sigma, truncate=2.5, mode="mirror")
        weights_3d = weights[:, :, cp.newaxis]
        supported = weights > 0.001
        clean = weighted_sum / cp.maximum(weights_3d, 0.001)
        # Premultiply by binary support so bilinear interpolation cannot mix
        # an unsupported cell's camera background into a supported donor.
        clean = cp.where(supported[:, :, cp.newaxis], clean, 0)
        clean[:, :, 3] = supported.astype(cp.float32) * 255.0
        return cp.clip(clean, 0, 255).astype(cp.uint8), work_scale

    def _gpu_blur_bgra(self, frame_gpu, sigma: float):
        """Background blur for a uint8 BGRA frame on GPU.

        Small sigmas blur at full resolution. Large sigmas blur a
        quarter-resolution copy with sigma/4 and scale back up — visually
        equivalent to the huge full-res kernel, much cheaper, and the
        resampling softens residual detail the way real lens bokeh does.
        Filter in float32 — filtering uint8 directly rounds per separable
        pass and causes visible banding. mode='mirror' matches cv2's
        BORDER_REFLECT_101.
        """
        cp = self._cupy
        from cupyx.scipy import ndimage as cndi
        f = frame_gpu.astype(cp.float32)
        h, w = f.shape[:2]
        if sigma > 8.0 and h % 4 == 0 and w % 4 == 0:
            small = f.reshape(h // 4, 4, w // 4, 4, 4).mean(axis=(1, 3))
            small = cndi.gaussian_filter(
                small, sigma=(sigma / 4.0, sigma / 4.0, 0),
                truncate=3.0, mode="mirror")
            blurred = cndi.zoom(small, (4, 4, 1), order=1,
                                mode="mirror", grid_mode=True)
        else:
            blurred = cndi.gaussian_filter(
                f, sigma=(sigma, sigma, 0), truncate=3.0, mode="mirror")
        if self._blur_desaturate > 0.0:
            # BGRA luma (Rec.601): pull channels toward gray so the
            # foreground pops, portrait-mode style.
            luma = (0.114 * blurred[:, :, 0] + 0.587 * blurred[:, :, 1]
                    + 0.299 * blurred[:, :, 2])[..., cp.newaxis]
            d = self._blur_desaturate
            blurred[:, :, :3] = blurred[:, :, :3] * (1.0 - d) + luma * d
        if self._blur_dim > 0.0:
            blurred[:, :, :3] *= 1.0 - self._blur_dim * 0.6
        bg = cp.clip(blurred, 0, 255).astype(cp.uint8)
        bg[:, :, 3] = 255
        return bg

    def _tone_blurred_background_cpu(self, blurred: np.ndarray) -> np.ndarray:
        """Apply dim and desaturation to a writeable BGRA blur result."""
        color = blurred[:, :, :3]
        dim_scale = 1.0 - self._blur_dim * 0.6
        if self._blur_desaturate > 0.0:
            gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
            gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            desaturate = self._blur_desaturate
            color = cv2.addWeighted(
                color,
                (1.0 - desaturate) * dim_scale,
                gray_bgr,
                desaturate * dim_scale,
                0.0,
            )
        elif dim_scale < 1.0:
            color = cv2.convertScaleAbs(color, alpha=dim_scale)
        blurred[:, :, :3] = color
        blurred[:, :, 3] = 255
        return blurred

    def _blur_background_cpu(self, frame: np.ndarray) -> np.ndarray:
        """CPU twin of _gpu_blur_bgra for the non-CUDA compositing paths."""
        sigma = self._blur_sigma
        h, w = frame.shape[:2]
        if sigma > 8.0 and h % 4 == 0 and w % 4 == 0:
            small = cv2.resize(frame, (w // 4, h // 4),
                               interpolation=cv2.INTER_AREA)
            small = cv2.GaussianBlur(small, (0, 0), sigma / 4.0)
            # Dim and desaturation are linear, so applying them before
            # upscaling preserves the result without full-frame float arrays.
            small = self._tone_blurred_background_cpu(small)
            blurred = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            blurred = cv2.GaussianBlur(frame, (0, 0), max(sigma, 0.1))
            blurred = self._tone_blurred_background_cpu(blurred)
        blurred[:, :, 3] = 255
        return blurred

    def _gpu_green_bg(self, height: int, width: int):
        """Cached device-resident green-screen background for remove mode."""
        cp = self._cupy
        if (self._fused_green_bg_gpu is None
                or self._fused_green_bg_size != (width, height)):
            bg = cp.zeros((height, width, 4), dtype=cp.uint8)
            bg[:, :, 1] = 255
            bg[:, :, 3] = 255
            self._fused_green_bg_gpu = bg
            self._fused_green_bg_size = (width, height)
        return self._fused_green_bg_gpu

    def _get_bg_image(self, frame: np.ndarray, width: int, height: int) -> np.ndarray:
        """Get background image resized to match frame."""
        if self._bg_image is None:
            bg = np.full_like(frame, 128)
            bg[:, :, 3] = 255
            return bg
        if self._resized_bg is None or self._frame_size != (width, height):
            self._resized_bg = self._resize_bg(self._bg_image, width, height)
            self._frame_size = (width, height)
        return self._resized_bg

    # ─── Compositing ─────────────────────────────────────────────────────

    def set_engine_mode(self, use_tensorrt: bool, use_fused_kernel: bool,
                        quality: str | None = None,
                        profile_infer_height: int | None = None):
        """Set inference/compositing engine.

        Zeus/Killer modes use aggressive 480p/360p pre-downsampling for faster inference.
        DocZeus/Killer modes use a fused CUDA kernel for single-pass compositing.
        """
        reload_backend = False
        changed = False
        old_h = None
        with self._lock:
            if (
                quality is not None
                and self._model_type == "rvm"
                and quality in QUALITY_PRESETS
            ):
                self._quality = quality
            if profile_infer_height is not None:
                infer_h = int(profile_infer_height) & ~1
                self._requested_non_trt_infer_height = max(
                    240,
                    min(720, infer_h),
                )
            self._use_tensorrt = use_tensorrt
            self._use_fused_kernel = use_fused_kernel
            self._refresh_temporal_strength()

            backend = self._backend
            new_h = self._resolve_max_infer_height()
            desired_policy = self._engine_policy(use_tensorrt, new_h)
            if self._engine_reload_in_progress:
                if self._engine_reload_target != desired_policy:
                    self._schedule_engine_reload(use_tensorrt, new_h)
                return
            if backend is None:
                if self._bg_removal_enabled:
                    self._schedule_engine_reload(use_tensorrt, new_h)
                return
            current_cpu_only = bool(
                getattr(backend, "_cpu_only", self._cpu_inference)
            )
            if current_cpu_only != self._cpu_inference:
                self._schedule_engine_reload(use_tensorrt, new_h)
                return
            # The requested policy survives an ONNX runtime CPU fallback.
            # An explicit GPU mode selection must inspect the actual session
            # so it can recover once GPU memory becomes available again.
            session = getattr(backend, "session", None)
            if (
                not self._cpu_inference
                and session is not None
                and session.get_providers() == ["CPUExecutionProvider"]
            ):
                self._schedule_engine_reload(use_tensorrt, new_h)
                return
            if not hasattr(backend, '_MAX_INFER_HEIGHT'):
                return
            current_trt = bool(getattr(backend, "_trt_requested", False))
            current_quality = getattr(backend, "_quality", self._quality)
            reload_backend = (
                current_trt != bool(use_tensorrt)
                or current_quality != self._quality
            )
            if reload_backend:
                self._schedule_engine_reload(use_tensorrt, new_h)
                return
            if hasattr(backend, "set_tensorrt_requested"):
                backend.set_tensorrt_requested(use_tensorrt)
            old_h = backend._MAX_INFER_HEIGHT
            backend._MAX_INFER_HEIGHT = new_h
            # Only reset recurrent states if resolution actually changed.
            if old_h != new_h:
                backend.reset_state()
                changed = True
        if changed:
            self.reset_cached_mattes()
            print(f"[NV Broadcast] Inference resolution: {old_h}p → {new_h}p")

    def set_compositing(self, backend: str):
        """Switch compositing and inference providers as one transition."""
        cupy_module = self._cupy
        if backend in ("cupy", "gstreamer_gl") and cupy_module is None:
            try:
                import cupy
                cupy_module = cupy
                print("[NV Broadcast] CuPy GPU compositing enabled")
            except ImportError:
                if backend == "cupy":
                    print("[NV Broadcast] CuPy not installed, falling back to CPU")
                    backend = "cpu"

        # Inference reads the compositor policy while holding this same lock.
        # Establish the reload barrier before exposing a CPU/GPU policy change,
        # so a CPU session cannot enter the CUDA IOBinding path in between the
        # compositor update and the caller's subsequent engine-mode update.
        with self._lock:
            old_cpu_inference = self._cpu_inference
            self._compositing = backend
            self._cupy = cupy_module
            # Explicit reselection can retry a repaired device/runtime. Matte
            # resets happen during normal use and must not repeat failed attempts.
            self._temporal_gpu_kernels = {}
            self._temporal_gpu_failed_devices = set()
            self._cpu_inference = self._compositing == "cpu"
            for refiner in self._learned_refiners.values():
                refiner.set_cpu_only(self._cpu_inference)
            if self._cpu_inference:
                # Premium edge refinement is GPU-only.
                self._edge_refine_enabled = False
                self._edge_refiner.cleanup()

            provider_changed = old_cpu_inference != self._cpu_inference
            backend_missing = self._backend is None
            if provider_changed and (
                self._initialized
                or self._engine_reload_in_progress
                or (
                    getattr(self, "_bg_removal_enabled", False)
                    and backend_missing
                )
            ):
                # Callers apply compositor and engine settings consecutively.
                # Cancel any older worker and bar inference now, but defer the
                # build until set_engine_mode() has the final TRT/quality policy.
                self._engine_reload_generation += 1
                self._engine_reload_in_progress = True
                self._engine_reload_target = None
            elif (
                getattr(self, "_bg_removal_enabled", False)
                and backend_missing
                and not self._engine_reload_in_progress
            ):
                # Same-policy explicit reselection after a failed load can use
                # the already-final engine settings immediately.
                self._schedule_engine_reload(
                    self._use_tensorrt,
                    self._resolve_max_infer_height(),
                )

    def _engine_policy(
        self,
        use_tensorrt: bool,
        infer_h: int,
    ) -> tuple[bool, int, str, bool, str, int]:
        """Return the backend policy represented by a pending reload."""
        return (
            bool(use_tensorrt) and not self._cpu_inference,
            int(infer_h),
            self._quality,
            self._cpu_inference,
            self._model_type,
            self._gpu_index,
        )

    def set_gpu_index(self, gpu_index: int) -> bool:
        """Move every video inference component to a new GPU safely."""
        gpu_index = max(0, int(gpu_index))
        with self._lock:
            if gpu_index == self._gpu_index:
                if (
                    self._bg_removal_enabled
                    and self._backend is None
                    and not self._engine_reload_in_progress
                ):
                    self._schedule_engine_reload(
                        self._use_tensorrt,
                        self._resolve_max_infer_height(),
                    )
                    return True
                return False
            should_reload = (
                self._initialized
                or self._engine_reload_in_progress
                or (self._bg_removal_enabled and self._backend is None)
            )
            # No callback can pass gpu_output_eligible() while this lock is
            # held. Clear old-device arrays before publishing the new index;
            # _schedule_engine_reload then keeps inference barred until swap.
            with self._gpu_cache_lock:
                self._reset_gpu_device_state()
                self._gpu_index = gpu_index
            self._edge_refiner.set_gpu_index(gpu_index)
            for refiner in self._learned_refiners.values():
                refiner.set_gpu_index(gpu_index)
            if should_reload:
                self._schedule_engine_reload(
                    self._use_tensorrt,
                    self._resolve_max_infer_height(),
                )
        return True

    def _blend(self, fg: np.ndarray, bg: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        """Alpha blend using the compositing backend selected by the user."""
        if (
            self._compositing in ("cupy", "gstreamer_gl")
            and self._cupy is not None
        ):
            return self._blend_cupy(fg, bg, alpha)
        return self._blend_cpu(fg, bg, alpha)

    @staticmethod
    def _blend_cpu(fg: np.ndarray, bg: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        """CPU blend using cv2 SIMD-optimized operations."""
        a8 = (np.clip(alpha, 0, 1) * 255).astype(np.uint8)
        a4 = cv2.merge([a8, a8, a8, a8])
        ia4 = cv2.bitwise_not(a4)
        fg_part = cv2.multiply(fg, a4, scale=1.0 / 255.0, dtype=cv2.CV_8U)
        bg_part = cv2.multiply(bg, ia4, scale=1.0 / 255.0, dtype=cv2.CV_8U)
        return cv2.add(fg_part, bg_part)

    def _blend_cupy(self, fg: np.ndarray, bg: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        try:
            with self._gpu_cache_lock, self._cupy.cuda.Device(self._gpu_index):
                return self._blend_cupy_on_device(fg, bg, alpha)
        except Exception as e:
            if self._frame_counter <= 2:
                print(f"[NV Broadcast] CuPy blend failed, falling back to CPU: {e}")
            self._compositing = "cpu"
            return self._blend_cpu(fg, bg, alpha)

    def _blend_cupy_on_device(self, fg: np.ndarray, bg: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        """GPU blend using CuPy CUDA arrays — near-zero CPU usage."""
        try:
            cp = self._cupy
            fg_gpu = cp.asarray(fg)
            bg_gpu = cp.asarray(bg)
            a_gpu = cp.asarray(alpha, dtype=cp.float32)[:, :, cp.newaxis]
            result = (fg_gpu.astype(cp.float32) * a_gpu +
                      bg_gpu.astype(cp.float32) * (1.0 - a_gpu))
            return cp.asnumpy(result.astype(cp.uint8))
        except Exception as e:
            # Fallback to CPU if CuPy fails (missing nvrtc, OOM, etc.)
            if self._frame_counter <= 2:
                print(f"[NV Broadcast] CuPy blend failed, falling back to CPU: {e}")
            self._compositing = "cpu"
            return self._blend_cpu(fg, bg, alpha)

    def _apply_blur(self, frame: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        return self._blend(frame, self._blur_background_cpu(frame), alpha)

    def _apply_green_screen(self, frame: np.ndarray, alpha: np.ndarray,
                            width: int, height: int) -> np.ndarray:
        if self._green_bg is None or self._green_bg.shape[:2] != (height, width):
            self._green_bg = np.zeros((height, width, 4), dtype=np.uint8)
            self._green_bg[:, :, 1] = 255
            self._green_bg[:, :, 3] = 255
        frame = self._prepare_greenscreen_foreground(frame, alpha)
        return self._blend(frame, self._green_bg, alpha)

    def _clean_color_reference(self, fg: np.ndarray, alpha: np.ndarray,
                               solid_threshold: float = 0.88,
                               sample_y: np.ndarray | None = None,
                               sample_x: np.ndarray | None = None):
        """Estimate donor colors; sampled Remove calls also return support."""
        if (sample_y is None) != (sample_x is None):
            raise ValueError("sample_y and sample_x must be supplied together")
        if self._bg_mode == "replace":
            return self._nearest_foreground_color(fg, alpha, solid_threshold)
        # Create a "clean color" reference by blurring only solid person pixels.
        # Process at half resolution for speed (32ms → ~4ms).
        h, w = fg.shape[:2]
        hw, hh = max(1, w // 2), max(1, h // 2)
        fg_small = cv2.resize(fg, (hw, hh), interpolation=cv2.INTER_AREA)
        alpha_small = cv2.resize(alpha, (hw, hh), interpolation=cv2.INTER_AREA)
        solid_2d = (alpha_small > solid_threshold).astype(np.float32)
        solid_3d = solid_2d[:, :, np.newaxis]
        weighted_fg = fg_small.astype(np.float32) * solid_3d
        weighted_sum = cv2.GaussianBlur(weighted_fg, (11, 11), 0)
        wt_2d = cv2.GaussianBlur(solid_2d, (11, 11), 0)
        wt = np.maximum(wt_2d[:, :, np.newaxis], 0.001)
        clean_small = (weighted_sum / wt).astype(np.uint8)
        if sample_y is None or sample_x is None:
            return cv2.resize(clean_small, (w, h), interpolation=cv2.INTER_LINEAR)

        # The two Remove passes only consume fringe pixels. Sample those
        # directly instead of expanding two float32 arrays to full frame size.
        supported_small = wt_2d > 0.001
        clean_small[~supported_small] = 0
        clean_small[:, :, 3] = supported_small.astype(np.uint8) * 255
        reference = clean_small.astype(np.float32)
        samples = np.empty((sample_y.size, 4), dtype=np.float32)
        for start in range(0, sample_y.size, 16000):
            end = min(start + 16000, sample_y.size)
            map_x = (
                (sample_x[start:end].astype(np.float32) + 0.5) * (hw / w) - 0.5
            )[:, None]
            map_y = (
                (sample_y[start:end].astype(np.float32) + 0.5) * (hh / h) - 0.5
            )[:, None]
            samples[start:end] = cv2.remap(
                reference, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )[:, 0]
        support = samples[:, 3] / 255.0
        np.divide(samples[:, :3], np.maximum(support[:, None], 0.001),
                  out=samples[:, :3])
        samples[:, 3] = fg[sample_y, sample_x, 3]
        return np.clip(samples, 0, 255).astype(np.uint8), support > 0.5

    @staticmethod
    def _nearest_foreground_color(fg: np.ndarray, alpha: np.ndarray,
                                  solid_threshold: float) -> np.ndarray:
        """Borrow only nearby opaque colors without averaging across clothing."""
        solid = alpha > solid_threshold
        if not solid.any():
            return fg
        fringe = (alpha > 0.025) & ~solid
        if not fringe.any():
            return fg
        h, w = alpha.shape
        regions = [(0, 0, h, w)]
        pad = 0
        if h * w > 256 * 1024:
            # Large subject bounds include lots of opaque interior. Restrict
            # distance transforms to edge tiles with enough surrounding pixels
            # to preserve the same bounded donor search across tile seams.
            tile, pad = 128, 12
            tiled = np.pad(fringe, ((0, -h % tile), (0, -w % tile)))
            occupied = tiled.reshape(
                tiled.shape[0] // tile, tile, tiled.shape[1] // tile, tile,
            ).any(axis=(1, 3))
            regions = [
                (int(ty) * tile, int(tx) * tile,
                 min((int(ty) + 1) * tile, h), min((int(tx) + 1) * tile, w))
                for ty, tx in zip(*np.nonzero(occupied))
            ]
        # Select donors at full resolution: downsampling can erase a narrow
        # dark border beside white fabric and repaint the border white.
        # The nearest solid pixel to any fringe must be on the solid boundary.
        # Label only that boundary, avoiding a palette entry per interior pixel.
        result = None
        kernel = np.ones((3, 3), dtype=np.uint8)
        for y0, x0, y1, x1 in regions:
            top, left = max(0, y0 - pad), max(0, x0 - pad)
            bottom, right = min(h, y1 + pad), min(w, x1 + pad)
            # Only fringe pixels consume the reference. Keep the same tile
            # boundary and donor padding, while trimming unused solid interior.
            fx, fy, fw, fh = cv2.boundingRect(fringe[y0:y1, x0:x1].astype(np.uint8))
            y0, x0 = y0 + fy, x0 + fx
            y1, x1 = y0 + fh, x0 + fw
            top, left = max(top, y0 - 12), max(left, x0 - 12)
            bottom, right = min(bottom, y1 + 12), min(right, x1 + 12)
            solid_roi = solid[top:bottom, left:right]
            if not solid_roi.any():
                continue
            neighbors = cv2.dilate(
                (~solid_roi).astype(np.uint8), kernel,
                borderType=cv2.BORDER_CONSTANT, borderValue=0,
            )
            donors = solid_roi & (neighbors != 0)
            distance, labels = cv2.distanceTransformWithLabels(
                (~donors).astype(np.uint8), cv2.DIST_L2, 5,
                labelType=cv2.DIST_LABEL_PIXEL,
            )
            center = (slice(y0 - top, y1 - top), slice(x0 - left, x1 - left))
            center_labels = labels[center]
            # Keep padded donors available but only write this tile's center.
            # Adjacent tiles may resolve equally close donors differently.
            nearby = fringe[y0:y1, x0:x1] & (distance[center] <= 10.0) & (center_labels > 0)
            if not nearby.any():
                continue
            palette = np.empty((int(labels.max()) + 1, fg.shape[2]), dtype=fg.dtype)
            palette[labels[donors]] = fg[top:bottom, left:right][donors]
            if result is None:
                result = fg.copy()
            result[y0:y1, x0:x1][nearby] = palette[center_labels[nearby]]
        return fg if result is None else result

    @staticmethod
    def _plausible_camera_spill(
        fg: np.ndarray, alpha: np.ndarray, fringe_y: np.ndarray,
        fringe_x: np.ndarray, source: np.ndarray, donor: np.ndarray,
    ) -> np.ndarray:
        """Reject cleanup when the fringe is farther from camera BG than its donor.

        Alpha alone cannot tell a real dark strand from a dark camera edge.
        Under an ordinary background-color mixture, a contaminated fringe
        moves *toward* the nearby physical background. Preserve it if the
        proposed donor already resembles that background more closely.
        """
        count = fringe_y.size
        camera = np.zeros((count, 3), dtype=np.float32)
        found = np.zeros(count, dtype=bool)
        height, width = alpha.shape
        for radius in (1, 2, 4, 8, 16):
            for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                yy = fringe_y + dy * radius
                xx = fringe_x + dx * radius
                eligible = (~found) & (yy >= 0) & (yy < height) & (xx >= 0) & (xx < width)
                if not eligible.any():
                    continue
                positions = np.flatnonzero(eligible)
                background = alpha[yy[positions], xx[positions]] <= 0.025
                positions = positions[background]
                camera[positions] = fg[yy[positions], xx[positions], :3]
                found[positions] = True
            if found.all():
                break
        source_delta = np.abs(source - camera).sum(axis=1)
        donor_delta = np.abs(donor - camera).sum(axis=1)
        return (~found) | (source_delta <= donor_delta + 36.0)

    def _despill_fringe(self, fg: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        """Remove webcam background color bleeding into hair/edge fringe.

        Fringe pixels are a blend of person + webcam background. The lower
        the alpha, the more contaminated. Strategy: pull fringe pixel colors
        toward nearby solid person pixels.
        """
        # Soft matte pixels contain a mix of subject and the physical camera
        # background. Include near-solid boundary pixels as well: edge-aware
        # matte refinement can raise a strongly colored spill pixel above the
        # old 0.35 cutoff even though its RGB value is still contaminated.
        fringe = (alpha > 0.025) & (alpha < 0.94)
        if not fringe.any() or not (alpha <= 0.025).any():
            return fg
        h, w = alpha.shape[:2]
        active = alpha > 0.025
        bounds = self._mask_roi_bounds(active, pad=self._edge_roi_pad(alpha.shape))
        if bounds is not None:
            x0, y0, x1, y1 = bounds
            if self._bg_mode == "remove" and w % 2 == 0 and h % 2 == 0:
                # Remove samples solid-color donors at half resolution. Keep
                # a cropped CPU ROI on the same 2x2 camera grid as the fused
                # GPU path; an odd ROI origin can lose donor support entirely
                # at a soft edge and turn the two compositors different colors.
                x0 &= ~1
                y0 &= ~1
                x1 = min(w, (x1 + 1) & ~1)
                y1 = min(h, (y1 + 1) & ~1)
            roi_area = (x1 - x0) * (y1 - y0)
            if roi_area < int(h * w * 0.92):
                fg_roi = fg[y0:y1, x0:x1]
                cleaned = self._despill_fringe_region(
                    fg_roi,
                    alpha[y0:y1, x0:x1],
                    fringe[y0:y1, x0:x1],
                )
                if cleaned is fg_roi:
                    return fg
                result = fg.copy()
                result[y0:y1, x0:x1] = cleaned
                return result
        return self._despill_fringe_region(fg, alpha, fringe)

    def _despill_fringe_region(
        self,
        fg: np.ndarray,
        alpha: np.ndarray,
        fringe: np.ndarray,
    ) -> np.ndarray:
        fringe = fringe.copy()
        fringe_y, fringe_x = np.nonzero(fringe)
        if fringe_x.size == 0:
            return fg

        if self._bg_mode == "remove":
            clean_colors, supported = self._clean_color_reference(
                fg, alpha, solid_threshold=0.94,
                sample_y=fringe_y, sample_x=fringe_x)
            fringe_y, fringe_x = fringe_y[supported], fringe_x[supported]
            clean_colors = clean_colors[supported, :3].astype(np.float32)
            if fringe_x.size == 0:
                return fg
        else:
            clean_color = self._clean_color_reference(fg, alpha, solid_threshold=0.94)
            clean_colors = clean_color[fringe_y, fringe_x, :3].astype(np.float32)

        source_colors = fg[fringe_y, fringe_x, :3].astype(np.float32)
        color_delta = np.mean(np.abs(source_colors - clean_colors), axis=1)
        contaminated = color_delta > 10.0
        if self._bg_mode == "remove" and contaminated.any():
            candidates = np.flatnonzero(contaminated)
            contaminated[candidates] &= self._plausible_camera_spill(
                fg, alpha, fringe_y[candidates], fringe_x[candidates],
                source_colors[candidates], clean_colors[candidates])
        if not contaminated.any():
            return fg

        fringe_y = fringe_y[contaminated]
        fringe_x = fringe_x[contaminated]
        source_colors = source_colors[contaminated]
        clean_colors = clean_colors[contaminated]
        result = fg.copy()

        # Low-alpha pixels are mostly the old background and need broad color
        # reconstruction. Chroma/tone disagreement catches saturated spill
        # (for example a red sunlit object) even when matte refinement raised
        # the boundary alpha close to solid.
        source_mean = source_colors.mean(axis=1, keepdims=True)
        clean_mean = clean_colors.mean(axis=1, keepdims=True)
        chroma_delta = np.mean(
            np.abs(
                (source_colors - source_mean)
                - (clean_colors - clean_mean)
            ),
            axis=1,
        )
        tone_delta = np.abs(source_mean[:, 0] - clean_mean[:, 0])
        opacity_weight = np.clip(
            (0.94 - alpha[fringe_y, fringe_x]) / 0.915,
            0.0,
            1.0,
        )
        chroma_weight = np.clip((chroma_delta - 5.0) / 45.0, 0.0, 1.0)
        tone_weight = np.clip((tone_delta - 12.0) / 90.0, 0.0, 1.0)
        blend = np.clip(
            0.62 * opacity_weight
            + 0.68 * chroma_weight
            + 0.55 * tone_weight,
            0.0,
            0.92,
        )
        blend = blend[:, np.newaxis].astype(np.float32)
        repaired = np.clip(
            source_colors * (1.0 - blend) + clean_colors * blend,
            0,
            255,
        ).astype(np.uint8)
        result[fringe_y, fringe_x, :3] = repaired
        return result

    def _prepare_greenscreen_foreground(self, fg: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        """Clean fringe colors more aggressively for green-screen output."""
        result = self._despill_fringe(fg, alpha)
        fringe = (alpha > 0.02) & (alpha < 0.55)
        if not fringe.any():
            return result

        if self._bg_mode == "remove":
            fringe_y, fringe_x = np.nonzero(fringe)
            clean_colors, supported = self._clean_color_reference(
                result, alpha, solid_threshold=0.9,
                sample_y=fringe_y, sample_x=fringe_x)
            source = result[fringe_y, fringe_x, :3].astype(np.float32)
            delta = np.mean(np.abs(source - clean_colors[:, :3]), axis=1)
            repair = supported & (delta > 6.0)
            if repair.any():
                candidates = np.flatnonzero(repair)
                repair[candidates] &= self._plausible_camera_spill(
                    fg, alpha, fringe_y[candidates], fringe_x[candidates],
                    source[candidates],
                    clean_colors[candidates, :3].astype(np.float32))
            if not repair.any():
                return result
            fringe_y, fringe_x = fringe_y[repair], fringe_x[repair]
            source = source[repair]
            clean = clean_colors[repair, :3].astype(np.float32)
            blend = np.clip((0.55 - alpha[fringe_y, fringe_x]) / 0.50,
                            0.0, 1.0) * 0.78
            luma = source @ np.array([0.114, 0.587, 0.299], np.float32)
            clean_luma = clean @ np.array([0.114, 0.587, 0.299], np.float32)
            dark_halo = luma + 10.0 < clean_luma
            blend[dark_halo] = np.maximum(blend[dark_halo], 0.88)
            repaired = np.clip(
                source * (1.0 - blend[:, None]) + clean * blend[:, None],
                0, 255,
            ).astype(np.uint8)
            output = result.copy()
            output[fringe_y, fringe_x, :3] = repaired
            return output

        clean_color = self._clean_color_reference(result, alpha, solid_threshold=0.9)
        color_delta = np.mean(
            np.abs(
                result[:, :, :3].astype(np.int16) - clean_color[:, :, :3].astype(np.int16)
            ),
            axis=2,
        )
        contamination = color_delta > 6.0
        fringe &= contamination
        if not fringe.any():
            return result

        result_f = result.astype(np.float32)
        clean_f = clean_color.astype(np.float32)
        alpha_f = alpha.astype(np.float32)
        luma = cv2.cvtColor(result[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
        clean_luma = cv2.cvtColor(clean_color[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)

        blend = np.clip((0.55 - alpha_f) / 0.50, 0.0, 1.0) * 0.78
        dark_halo = fringe & (luma + 10.0 < clean_luma)
        blend[dark_halo] = np.maximum(blend[dark_halo], 0.88)

        blend_4ch = blend[:, :, np.newaxis]
        fringe_4ch = fringe[:, :, np.newaxis]
        repaired = np.clip(result_f * (1.0 - blend_4ch) + clean_f * blend_4ch, 0, 255)

        return np.where(fringe_4ch, repaired.astype(np.uint8), result)

    def _prepare_replace_foreground(self, fg: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        """Clean replace-mode foreground fringe before blending."""
        return self._despill_fringe(fg, alpha)

    def _apply_replace(self, frame: np.ndarray, alpha: np.ndarray,
                       width: int, height: int,
                       source_alpha: np.ndarray | None = None,
                       prepared_fg=None) -> np.ndarray:
        if self._bg_image is None:
            return self._apply_blur(frame, alpha)
        if self._frame_size != (width, height):
            self._resized_bg = self._resize_bg(self._bg_image, width, height)
            self._frame_size = (width, height)
        frame = self._replace_foreground(
            frame, alpha if source_alpha is None else source_alpha, prepared_fg)
        return self._blend(frame, self._resized_bg, alpha)

    def _resize_bg(self, bg: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
        bg_h, bg_w = bg.shape[:2]
        scale = max(target_w / bg_w, target_h / bg_h)
        new_w, new_h = int(bg_w * scale), int(bg_h * scale)
        resized = cv2.resize(bg, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        x = (new_w - target_w) // 2
        y = (new_h - target_h) // 2
        cropped = resized[y:y + target_h, x:x + target_w]
        if cropped.shape[2] == 3:
            cropped = cv2.cvtColor(cropped, cv2.COLOR_BGR2BGRA)
        return cropped

    # ─── Lifecycle ───────────────────────────────────────────────────────

    def _cleanup_backend(self):
        with self._lock:
            self._engine_reload_generation += 1
            if self._backend:
                self._backend.cleanup()
            self._backend = None
            self._initialized = False
            self._engine_reload_in_progress = False
            self._engine_reload_target = None
        self.reset_cached_mattes()
        with self._state_lock:
            self._last_frame_size = None

    def cleanup(self):
        self._cleanup_backend()
        self._edge_refiner.cleanup()
        for refiner in self._learned_refiners.values():
            refiner.cleanup()
        with self._despill_executor_lock:
            executor, self._despill_executor = self._despill_executor, None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
