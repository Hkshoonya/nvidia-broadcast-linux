# NVIDIA Broadcast for Linux
# Copyright (c) 2026 doczeus (https://github.com/Hkshoonya)
# Licensed under GPL-3.0 - see LICENSE file
# Original author: doczeus | AI Powered
#
"""Device-resident Replace-mode matte cleanup (CuPy).

GPU mirrors of the CPU Replace helpers in ``effects.py``: matte refinement,
the replacement matte, edge-aware sharpening, final edge stabilisation and
fringe despill. Thresholds, kernels and the order of operations follow the
CPU code; the known differences are listed per function. Every function
takes and returns CuPy arrays and never downloads a full frame; a few
scalar reductions and per-component statistics (a few dozen numbers) are
read back to decide which components to keep.

All functions assume a 2D float32 or uint8 matte whose height and width
are multiples of 4 (the caller checks this).
"""

from __future__ import annotations

import cv2
import numpy as np

_EIGHT = np.ones((3, 3), dtype=bool)
_FOUR = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)

_LINEAR_RESIZE = r'''
// cv2.resize INTER_LINEAR: half-pixel centres, negative coordinates clamp
// to the first sample, edges replicate.
int oy = i / ow;
int ox = i - oy * ow;
float fy = (oy + 0.5f) * sy - 0.5f;
float fx = (ox + 0.5f) * sx - 0.5f;
if (fy < 0.0f) fy = 0.0f;
if (fx < 0.0f) fx = 0.0f;
int y0 = (int)fy;
int x0 = (int)fx;
float wy = fy - y0;
float wx = fx - x0;
if (y0 >= ih - 1) { y0 = ih - 1; wy = 0.0f; }
if (x0 >= iw - 1) { x0 = iw - 1; wx = 0.0f; }
int y1 = y0 + (wy > 0.0f ? 1 : 0);
int x1 = x0 + (wx > 0.0f ? 1 : 0);
float top = src[y0 * iw + x0] * (1.0f - wx) + src[y0 * iw + x1] * wx;
float bottom = src[y1 * iw + x0] * (1.0f - wx) + src[y1 * iw + x1] * wx;
out = top * (1.0f - wy) + bottom * wy;
'''

_EDGE_AWARE = r'''
if (!(m > 0.0f && m < 1.0f)) {
    out = m;
} else {
    float focus = e * t;
    float c = fminf(fmaxf(m, 1e-4f), 1.0f - 1e-4f);
    float logit = logf(c / (1.0f - c));
    float sharpened = 1.0f / (1.0f + expf(-(logit * (1.0f + gain * focus))));
    float blend = fminf(fmaxf(focus * cap, 0.0f), cap);
    float r = m * (1.0f - blend) + sharpened * blend;
    if (m > 0.05f && m < 0.18f && e >= 0.10f) r = fmaxf(r, m * keep);
    if (detail && m > 0.05f && m < 0.16f && e >= 0.18f) r *= 0.92f;
    if (r > 0.0f && r < 0.12f && e < 0.12f) r *= weak;
    if (r < floor_v && e < 0.10f) r = 0.0f;
    if (r > 0.985f) r = 1.0f;
    out = r;
}
'''

_EDGE_STABILIZE = r'''
float pf = (float)p * (1.0f / 255.0f);
bool edge = (m > 0.02f && m < 0.98f) || (p > 5 && p < 250);
float diff = fabsf(m - pf);
if (!edge || !(diff < 0.24f)) {
    out = m;
} else {
    float gate = fminf(fmaxf(1.0f - (motion_sum / fmaxf(motion_n, 1.0f)) * 4.0f, 0.25f), 1.0f);
    float w = 0.28f * gate;
    if ((m > 0.02f && m < 0.35f) || (pf > 0.02f && pf < 0.35f)) w = 0.42f * gate;
    if (m < pf - 0.04f) w *= 0.12f;
    out = w * pf + (1.0f - w) * m;
}
'''

_DESPILL = r'''
// Replace-mode _despill_fringe_region for one pixel. fg/clean are BGRA u8.
float a_ = alpha;
bool fringe = a_ > 0.025f && a_ < 0.94f;
out0 = f0; out1 = f1; out2 = f2;
if (fringe) {
    float s0 = f0, s1 = f1, s2 = f2;
    float c0 = k0, c1 = k1, c2 = k2;
    float delta = (fabsf(s0 - c0) + fabsf(s1 - c1) + fabsf(s2 - c2)) / 3.0f;
    if (delta > 10.0f) {
        float sm = (s0 + s1 + s2) / 3.0f;
        float cm = (c0 + c1 + c2) / 3.0f;
        float chroma = (fabsf((s0 - sm) - (c0 - cm)) + fabsf((s1 - sm) - (c1 - cm))
                        + fabsf((s2 - sm) - (c2 - cm))) / 3.0f;
        float tone = fabsf(sm - cm);
        float ow = fminf(fmaxf((0.94f - a_) / 0.915f, 0.0f), 1.0f);
        float cw = fminf(fmaxf((chroma - 5.0f) / 45.0f, 0.0f), 1.0f);
        float tw = fminf(fmaxf((tone - 12.0f) / 90.0f, 0.0f), 1.0f);
        float b = fminf(fmaxf(0.62f * ow + 0.68f * cw + 0.55f * tw, 0.0f), 0.92f);
        out0 = (unsigned char)fminf(fmaxf(s0 * (1.0f - b) + c0 * b, 0.0f), 255.0f);
        out1 = (unsigned char)fminf(fmaxf(s1 * (1.0f - b) + c1 * b, 0.0f), 255.0f);
        out2 = (unsigned char)fminf(fmaxf(s2 * (1.0f - b) + c2 * b, 0.0f), 255.0f);
    }
}
'''

_kernels: dict = {}
_footprints: dict = {}


def _kernel(cp, name: str):
    key = (name, cp.cuda.Device().id)
    kernel = _kernels.get(key)
    if kernel is not None:
        return kernel
    if name == "resize":
        kernel = cp.ElementwiseKernel(
            "raw float32 src, int32 ih, int32 iw, int32 ow, float32 sy, float32 sx",
            "float32 out", _LINEAR_RESIZE, "nvb_resize_linear")
    elif name == "edge_aware":
        kernel = cp.ElementwiseKernel(
            "float32 m, float32 e, float32 t, float32 gain, float32 cap, "
            "float32 keep, bool detail, float32 weak, float32 floor_v",
            "float32 out", _EDGE_AWARE, "nvb_edge_aware_replace")
    elif name == "edge_stabilize":
        kernel = cp.ElementwiseKernel(
            "float32 m, uint8 p, raw float32 motion_sum, raw float32 motion_n",
            "float32 out",
            _EDGE_STABILIZE.replace("motion_sum", "motion_sum[0]")
            .replace("motion_n", "motion_n[0]"),
            "nvb_edge_stabilize_replace")
    elif name == "despill":
        kernel = cp.ElementwiseKernel(
            "uint8 f0, uint8 f1, uint8 f2, uint8 k0, uint8 k1, uint8 k2, float32 alpha",
            "uint8 out0, uint8 out1, uint8 out2", _DESPILL, "nvb_despill_replace")
    else:
        raise KeyError(name)
    _kernels[key] = kernel
    return kernel


def _footprint(cp, size: int, shape: str = "ellipse"):
    key = (size, shape, cp.cuda.Device().id)
    fp = _footprints.get(key)
    if fp is None:
        if shape == "ellipse":
            fp = cp.asarray(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)) > 0)
        else:
            fp = cp.ones((size, size), dtype=bool)
        _footprints[key] = fp
    return fp


# ─── Resampling and filters with cv2 semantics ──────────────────────────


def to_u8(cp, x):
    """``np.clip(x, 0, 255).astype(np.uint8)``: truncation, as the CPU code."""
    return cp.clip(x, 0, 255).astype(cp.uint8)


def round_u8(cp, x):
    """Saturating round half up, as cv2's fixed-point uint8 filters write."""
    return cp.clip(cp.floor(x + 0.5), 0, 255).astype(cp.uint8)


def area_down(cp, x, factor: int):
    """cv2.resize INTER_AREA by an integer factor (block mean)."""
    h, w = x.shape
    out = x.astype(cp.float32).reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3))
    return round_u8(cp, out) if x.dtype == cp.uint8 else out


def linear_resize(cp, x, out_h: int, out_w: int):
    """cv2.resize INTER_LINEAR for float32 or uint8 2D arrays."""
    src = cp.ascontiguousarray(x, dtype=cp.float32)
    ih, iw = src.shape
    out = cp.empty((out_h, out_w), dtype=cp.float32)
    _kernel(cp, "resize")(src, np.int32(ih), np.int32(iw), np.int32(out_w),
                          np.float32(ih / out_h), np.float32(iw / out_w), out)
    return round_u8(cp, out) if x.dtype == cp.uint8 else out


def gaussian(cp, x, ksize: int):
    """cv2.GaussianBlur(x, (k, k), 0): cv2's own kernel, BORDER_REFLECT_101."""
    from cupyx.scipy import ndimage as cndi
    if ksize <= 1:
        return x
    k = cp.asarray(cv2.getGaussianKernel(ksize, 0).ravel().astype(np.float32))
    f = x.astype(cp.float32)
    f = cndi.correlate1d(f, k, axis=0, mode="mirror")
    f = cndi.correlate1d(f, k, axis=1, mode="mirror")
    return round_u8(cp, f) if x.dtype == cp.uint8 else f


def close(cp, a8, size: int):
    """cv2.morphologyEx(MORPH_CLOSE, ellipse(size)); borders never win."""
    from cupyx.scipy import ndimage as cndi
    fp = _footprint(cp, size)
    return cndi.grey_erosion(cndi.grey_dilation(a8, footprint=fp), footprint=fp)


def dilate(cp, a8, size: int, shape: str = "ellipse"):
    from cupyx.scipy import ndimage as cndi
    return cndi.grey_dilation(a8, footprint=_footprint(cp, size, shape))


def erode(cp, a8, size: int, shape: str = "ellipse"):
    from cupyx.scipy import ndimage as cndi
    return cndi.grey_erosion(a8, footprint=_footprint(cp, size, shape))


def dilate_mask(cp, mask):
    """3x3 binary dilation with a zero border (cv2.dilate, ones((3, 3)))."""
    from cupyx.scipy import ndimage as cndi
    return cndi.binary_dilation(mask, structure=cp.asarray(_EIGHT))


def exterior_background(cp, binary):
    """Background 4-connected to the frame border, like a padded floodFill."""
    from cupyx.scipy import ndimage as cndi
    padded = cp.pad(~binary, 1, constant_values=True)
    labels, _ = cndi.label(padded, structure=cp.asarray(_FOUR))
    return (labels == labels[0, 0])[1:-1, 1:-1]


# ─── Connected components ────────────────────────────────────────────────


def _component_stats(cp, labels, count: int, mask):
    """Return host arrays (area, left, top, width, height) indexed by label."""
    ys, xs = cp.nonzero(mask)
    ys = ys.astype(cp.int32, copy=False)
    xs = xs.astype(cp.int32, copy=False)
    lbl = labels[ys, xs].astype(cp.int32, copy=False)
    h, w = mask.shape
    area = cp.bincount(lbl, minlength=count + 1)
    min_y = cp.full(count + 1, h, dtype=cp.int32)
    max_y = cp.full(count + 1, -1, dtype=cp.int32)
    min_x = cp.full(count + 1, w, dtype=cp.int32)
    max_x = cp.full(count + 1, -1, dtype=cp.int32)
    cp.minimum.at(min_y, lbl, ys)
    cp.maximum.at(max_y, lbl, ys)
    cp.minimum.at(min_x, lbl, xs)
    cp.maximum.at(max_x, lbl, xs)
    stats = cp.stack([area.astype(cp.int32), min_x, min_y,
                      max_x - min_x + 1, max_y - min_y + 1])
    return cp.asnumpy(stats)


def largest_component_holes(cp, binary):
    """Background pixels enclosed by the largest foreground component.

    CPU: cv2.findContours(RETR_EXTERNAL) + drawContours(largest, FILLED).
    The largest contour there is picked by polygon area; here by pixel
    count, which only differs for near-equal components.
    """
    from cupyx.scipy import ndimage as cndi
    labels, count = cndi.label(binary, structure=cp.asarray(_EIGHT))
    count = int(count)
    if count == 0:
        return None
    if count == 1:
        largest = binary
    else:
        areas = cp.bincount(labels.ravel(), minlength=count + 1)
        areas[0] = 0
        largest = labels == cp.argmax(areas)
    return cndi.binary_fill_holes(largest) & ~binary


def fill_small_internal_holes(cp, a8, binary_threshold, fill_cutoff, fill_value,
                              max_area_ratio, max_span_ratio, reference_shape=None):
    """GPU mirror of VideoEffects._fill_small_internal_holes."""
    from cupyx.scipy import ndimage as cndi
    holes = largest_component_holes(cp, a8 > binary_threshold)
    if holes is None or not bool(holes.any()):
        return a8
    h, w = a8.shape
    ref_h, ref_w = reference_shape or (h, w)
    max_area = max(6, int(ref_h * ref_w * max_area_ratio))
    max_w = max(2, int(ref_w * max_span_ratio))
    max_h = max(2, int(ref_h * max_span_ratio))
    labels, count = cndi.label(holes, structure=cp.asarray(_EIGHT))
    count = int(count)
    area, _x, _y, span_w, span_h = _component_stats(cp, labels, count, holes)
    keep = (area <= max_area) & (span_w <= max_w) & (span_h <= max_h)
    keep[0] = False
    if not keep.any():
        return a8
    fill = cp.asarray(keep)[labels] & (a8 < fill_cutoff)
    return cp.where(fill, cp.uint8(fill_value), a8)


def preserve_large_internal_holes(cp, a8, binary_threshold, min_area_ratio,
                                  min_span_ratio, min_aspect_ratio=1.0,
                                  max_area_ratio=None, reference_shape=None):
    """GPU mirror of VideoEffects._preserve_large_internal_holes."""
    from cupyx.scipy import ndimage as cndi
    holes = largest_component_holes(cp, a8 > binary_threshold)
    if holes is None or not bool(holes.any()):
        return None
    h, w = a8.shape
    ref_h, ref_w = reference_shape or (h, w)
    min_area = max(6, int(ref_h * ref_w * min_area_ratio))
    min_w = max(3, int(ref_w * min_span_ratio))
    min_h = max(3, int(ref_h * min_span_ratio))
    max_area = None if max_area_ratio is None else max(8, int(ref_h * ref_w * max_area_ratio))
    labels, count = cndi.label(holes, structure=cp.asarray(_EIGHT))
    count = int(count)
    area, _x, _y, span_w, span_h = _component_stats(cp, labels, count, holes)
    short = np.maximum(1, np.minimum(span_w, span_h))
    long_ = np.maximum(span_w, span_h)
    keep = area >= min_area
    if max_area is not None:
        keep &= area <= max_area
    keep &= ~((span_w < min_w) & (span_h < min_h))
    keep &= long_.astype(np.float64) / short >= min_aspect_ratio
    keep[0] = False
    if not keep.any():
        return None
    return cp.asarray(keep)[labels]


def preserve_narrow_exterior_gaps(cp, original_u8, closed_u8, binary_threshold,
                                  min_span_ratio, max_span_ratio,
                                  min_aspect_ratio=2.0, max_area_ratio=None,
                                  reference_shape=None, return_exterior=False):
    """GPU mirror of VideoEffects._preserve_narrow_exterior_gaps."""
    from cupyx.scipy import ndimage as cndi
    original = original_u8 > binary_threshold
    added = (closed_u8 > binary_threshold) & ~original
    exterior = None
    result = None
    if bool(added.any()):
        exterior = exterior_background(cp, original)
        added &= exterior
    if exterior is not None and bool(added.any()):
        h, w = original.shape
        ref_h, ref_w = reference_shape or (h, w)
        min_long = max(3, min(6, int(max(ref_h, ref_w) * min_span_ratio)))
        max_short = max(2, min(12, int(min(ref_h, ref_w) * max_span_ratio)))
        max_area = None if max_area_ratio is None else max(8, int(ref_h * ref_w * max_area_ratio))
        labels, count = cndi.label(added, structure=cp.asarray(_EIGHT))
        count = int(count)
        area, x0, y0, span_w, span_h = _component_stats(cp, labels, count, added)
        short = np.maximum(1, np.minimum(span_w, span_h))
        long_ = np.maximum(span_w, span_h)
        keep = (long_ >= min_long) & (short <= max_short)
        if max_area is not None:
            keep &= area <= max_area
        keep &= long_.astype(np.float64) / short >= min_aspect_ratio
        keep[0] = False
        if keep.any():
            keep &= _bounded_on_both_sides(cp, original, x0, y0, span_w, span_h, keep)
        if keep.any():
            preserve = cp.asarray(keep)[labels]
            result = dilate_mask(cp, preserve) & exterior
    if return_exterior:
        return result, exterior
    return result


def _bounded_on_both_sides(cp, original, x0, y0, span_w, span_h, keep):
    """Foreground on both long sides of each candidate channel (host bool)."""
    h, w = original.shape
    idx = np.flatnonzero(keep)
    x0, y0 = x0[idx].astype(np.int64), y0[idx].astype(np.int64)
    x1 = np.minimum(w, x0 + span_w[idx])
    y1 = np.minimum(h, y0 + span_h[idx])
    vertical = span_h[idx] >= span_w[idx]
    orig_i = original.astype(cp.int32)
    col_sum = cp.concatenate([cp.zeros((1, w), cp.int32), cp.cumsum(orig_i, axis=0)])
    row_sum = cp.concatenate([cp.zeros((h, 1), cp.int32), cp.cumsum(orig_i, axis=1)], axis=1)
    ra, rb = np.maximum(0, y0 - 1), np.minimum(h, y1 + 1)
    ca, cb = np.maximum(0, x0 - 1), np.minimum(w, x1 + 1)

    def col_any(col, valid):
        c = np.clip(col, 0, w - 1)
        got = cp.asnumpy(col_sum[cp.asarray(rb), cp.asarray(c)]
                         - col_sum[cp.asarray(ra), cp.asarray(c)])
        return valid & (got > 0)

    def row_any(row, valid):
        r = np.clip(row, 0, h - 1)
        got = cp.asnumpy(row_sum[cp.asarray(r), cp.asarray(cb)]
                         - row_sum[cp.asarray(r), cp.asarray(ca)])
        return valid & (got > 0)

    sides_v = col_any(x0 - 1, x0 >= 1) & col_any(x1, x1 < w)
    sides_h = row_any(y0 - 1, y0 >= 1) & row_any(y1, y1 < h)
    ok = np.where(vertical, sides_v, sides_h)
    out = np.zeros_like(keep)
    out[idx] = ok
    return out


# ─── Replace pipeline stages ─────────────────────────────────────────────


def refine_replace(cp, alpha, *, preserve_detail, dilate_size, softness_sizes,
                   tone_lut_u8):
    """GPU mirror of the Replace branch of VideoEffects._refine_alpha_full."""
    h, w = alpha.shape
    a8 = to_u8(cp, alpha * 255)
    original_a8 = a8
    preserve_holes = preserve_large_internal_holes(
        cp, a8, 70, 0.00008, 0.018, 2.0, 0.0011, reference_shape=(h, w))
    a8 = close(cp, a8, 3)
    preserve_slits = preserve_narrow_exterior_gaps(
        cp, original_a8, a8, 70, 0.025, 0.24, 2.0, None, reference_shape=(h, w))
    restored_slits = None
    if not preserve_detail:
        small = area_down(cp, a8, 2)
        closed_small = close(cp, small, 3)
        half_slits = preserve_narrow_exterior_gaps(
            cp, small, closed_small, 70, 0.025, 0.24, reference_shape=(h // 2, w // 2))
        if half_slits is not None:
            restored = cp.repeat(cp.repeat(half_slits, 2, axis=0), 2, axis=1)
            restored = dilate_mask(cp, restored)
            restored &= exterior_background(cp, original_a8 > 70)
            restored_slits = restored
            preserve_slits = restored if preserve_slits is None else (preserve_slits | restored)
        a8 = linear_resize(cp, closed_small, h, w)

    a8 = fill_small_internal_holes(cp, a8, 72, 46, 160, 0.00014, 0.030, reference_shape=(h, w))

    edge_offset = dilate_size - 3
    if edge_offset:
        size = (abs(edge_offset) + 1) | 1
        a8 = dilate(cp, a8, size) if edge_offset > 0 else erode(cp, a8, size)
    for size in softness_sizes[:1 if preserve_detail else 2]:
        if size > 1:
            a8 = gaussian(cp, a8, size)

    r_u8 = cp.asarray(tone_lut_u8)[a8]
    source_u8 = to_u8(cp, alpha * 255)
    if preserve_holes is not None:
        r_u8 = cp.where(preserve_holes, cp.minimum(r_u8, source_u8), r_u8)
    if preserve_slits is not None:
        r_u8 = cp.where(preserve_slits, cp.minimum(r_u8, source_u8), r_u8)
    if not preserve_detail and softness_sizes[-1] > 1:
        r_u8 = gaussian(cp, r_u8, softness_sizes[-1])
    result = r_u8.astype(cp.float32) * (1.0 / 255.0)
    if restored_slits is not None:
        supported = dilate_mask(cp, restored_slits) & (original_a8 >= 250)
        result = cp.where(supported, cp.maximum(result, alpha), result)
    if preserve_holes is not None:
        result = cp.where(preserve_holes, cp.minimum(result, alpha), result)
    if preserve_slits is not None:
        result = cp.where(preserve_slits, cp.minimum(result, alpha), result)
    return result.astype(cp.float32, copy=False)


def replacement_matte_from_stable(cp, alpha, stable, *, preserve_detail, tone_lut_f32):
    """GPU mirror of VideoEffects._replacement_matte_from_stable (HD frames)."""
    h, w = alpha.shape
    matte = cp.clip((stable - 0.05) / 0.95, 0.0, 1.0)
    matte = cp.where(matte < 0.012, 0.0, matte)
    matte = cp.where(matte > 0.985, 1.0, matte).astype(cp.float32)
    matte_u8 = to_u8(cp, matte * 255.0)
    original = matte_u8
    half = (h // 2, w // 2)
    work = area_down(cp, matte_u8, 2)
    holes_small = preserve_large_internal_holes(
        cp, work, 74, 0.00008, 0.018, 2.0, 0.0011, reference_shape=half)
    work = fill_small_internal_holes(cp, work, 78, 58, 184, 0.00012, 0.028, reference_shape=half)
    if not preserve_detail:
        work = gaussian(cp, work, 3)
    matte_u8 = linear_resize(cp, work, h, w)
    holes = None
    if holes_small is not None:
        holes = cp.repeat(cp.repeat(holes_small, 2, axis=0), 2, axis=1)
    slits = preserve_narrow_exterior_gaps(
        cp, original, close(cp, original, 5), 74, 0.025, 0.24,
        reference_shape=(h, w))
    out = cp.asarray(tone_lut_f32)[matte_u8]
    out = cp.where(stable > 0.86, cp.maximum(out, 0.995), out)
    if holes is not None:
        out = cp.where(holes, cp.minimum(out, alpha), out)
    if slits is not None:
        out = cp.where(slits, cp.minimum(out, alpha), out)
    return cp.where(out < 0.12, 0.0, out).astype(cp.float32)


def edge_aware(cp, frame_bgra, matte, *, preserve_detail):
    """GPU mirror of VideoEffects._edge_aware_replace_matte (HD frames).

    The CPU version measures gradients inside a padded crop around the
    transition band; this one measures them on the whole frame, so the
    quarter-resolution sampling grid can differ by a few pixels.
    """
    from cupyx.scipy import ndimage as cndi
    transition = (matte > 0.05) & (matte < 0.95)
    h, w = matte.shape
    b = frame_bgra[..., 0].astype(cp.float32)
    g = frame_bgra[..., 1].astype(cp.float32)
    r = frame_bgra[..., 2].astype(cp.float32)
    gray = round_u8(cp, 0.114 * b + 0.587 * g + 0.299 * r).astype(cp.float32) * (1.0 / 255.0)
    small = area_down(cp, gray, 4)
    gx = cndi.correlate1d(cndi.correlate1d(small, cp.asarray([1, 2, 1], cp.float32), 0, mode="mirror"),
                          cp.asarray([-1, 0, 1], cp.float32), 1, mode="mirror")
    gy = cndi.correlate1d(cndi.correlate1d(small, cp.asarray([1, 2, 1], cp.float32), 1, mode="mirror"),
                          cp.asarray([-1, 0, 1], cp.float32), 0, mode="mirror")
    grad = gaussian(cp, cp.sqrt(gx * gx + gy * gy), 3)
    edge_small = cp.clip((grad - 0.03) / 0.20, 0.0, 1.0).astype(cp.float32)
    edge = linear_resize(cp, edge_small, h, w)
    partial = (matte > 0.0) & (matte < 1.0)
    focus = cp.where(partial & transition, edge, 0.0)
    if float(focus.max()) < 0.08:
        return matte
    out = cp.empty_like(matte)
    _kernel(cp, "edge_aware")(
        matte, edge, transition.astype(cp.float32),
        np.float32(1.95 if preserve_detail else 1.75),
        np.float32(0.88 if preserve_detail else 0.80),
        np.float32(0.52 if preserve_detail else 0.78),
        bool(preserve_detail),
        np.float32(0.74 if preserve_detail else 0.82),
        np.float32(0.05 if preserve_detail else 0.06),
        out)
    return out


def stabilize_edges(cp, matte, prev_u8):
    """GPU mirror of VideoEffects._stabilize_replace_matte_edges."""
    if prev_u8 is None or prev_u8.shape != matte.shape:
        return matte
    prev_f = prev_u8.astype(cp.float32) * (1.0 / 255.0)
    edge = ((matte > 0.02) & (matte < 0.98)) | ((prev_u8 > 5) & (prev_u8 < 250))
    diff = cp.abs(matte - prev_f)
    motion_sum = cp.sum(cp.where(edge, diff, 0.0), dtype=cp.float32).reshape(1)
    motion_n = cp.count_nonzero(edge).astype(cp.float32).reshape(1)
    out = cp.empty_like(matte)
    _kernel(cp, "edge_stabilize")(matte, prev_u8, motion_sum, motion_n, out)
    return out


def nearest_foreground_color(cp, fg, alpha, solid_threshold):
    """GPU mirror of VideoEffects._nearest_foreground_color.

    Exact Euclidean distance (CPU: cv2's 5x5 approximation) and one pass
    over the whole frame instead of 128 px tiles; donors and the 10 px
    reach are the same.
    """
    from cupyx.scipy import ndimage as cndi
    solid = alpha > solid_threshold
    fringe = (alpha > 0.025) & ~solid
    neighbors = cndi.binary_dilation(~solid, structure=cp.asarray(_EIGHT), border_value=0)
    donors = solid & neighbors
    if not bool(donors.any()):
        return fg
    distance, (iy, ix) = cndi.distance_transform_edt(~donors, return_indices=True)
    nearby = fringe & (distance <= 10.0)
    picked = fg[iy, ix]
    return cp.where(nearby[..., None], picked, fg)


def despill(cp, fg, alpha):
    """GPU mirror of the Replace path of VideoEffects._despill_fringe."""
    fringe = (alpha > 0.025) & (alpha < 0.94)
    if not bool(fringe.any()) or not bool((alpha <= 0.025).any()):
        return fg
    clean = nearest_foreground_color(cp, fg, alpha, 0.94)
    out = fg.copy()
    o0, o1, o2 = out[..., 0], out[..., 1], out[..., 2]
    r0, r1, r2 = _kernel(cp, "despill")(
        fg[..., 0], fg[..., 1], fg[..., 2],
        clean[..., 0], clean[..., 1], clean[..., 2],
        alpha.astype(cp.float32, copy=False))
    o0[...] = r0
    o1[...] = r1
    o2[...] = r2
    return out
