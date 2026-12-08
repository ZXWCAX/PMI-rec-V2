# -*- coding: utf-8 -*-
"""Compute a safe downscaling factor from the drawing's stroke and character sizes."""

import os

import cv2
import numpy as np


def estimate_drawing_features(img_bgr):
    """Return the thinnest stroke width and the smallest candidate character
    height, both in original-image pixels."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

    # Estimate stroke width only on the distance-transform ridge, so edge
    # pixels cannot push the result too small.
    dist = cv2.distanceTransform(bw, cv2.DIST_L2, 3)
    local_max = cv2.dilate(dist, np.ones((3, 3), dtype=np.uint8))
    ridge = (dist > 0) & (np.abs(dist - local_max) < 1e-6)
    stroke_widths = 2 * dist[ridge]
    w_min = (
        float(np.percentile(stroke_widths, 5))
        if len(stroke_widths) else float("inf")
    )

    # Connected components only estimate candidate character heights; no OCR here.
    _, _, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    x, y, w, h, area = (
        stats[:, 0], stats[:, 1], stats[:, 2], stats[:, 3], stats[:, 4]
    )
    aspect = w / np.maximum(h, 1)
    candidates = h[
        (area >= 20) & (area <= 8000)
        & (w <= 300) & (h <= 300)
        & (aspect > 0.3) & (aspect < 3.0)
    ]
    c_min = float(np.percentile(candidates, 5)) if len(candidates) else float("inf")
    return w_min, c_min


def ensure_min_long_side(scale, image_shape, min_long_side=1024):
    """If the scaled long side is still too small, raise it to the given size
    while keeping the original aspect ratio."""
    height, width = image_shape[:2]
    if scale <= 0:
        raise ValueError("scale 必须大于 0")
    out_w = max(1, int(round(width * scale)))
    out_h = max(1, int(round(height * scale)))

    if min_long_side is not None and max(out_w, out_h) < min_long_side:
        if min_long_side <= 0:
            raise ValueError("min_long_side 必须大于 0，或设为 None")
        # Recompute from the original long side to avoid compounding rounding error.
        scale = min_long_side / float(max(width, height))
        out_w = max(1, int(round(width * scale)))
        out_h = max(1, int(round(height * scale)))
    return scale, (out_w, out_h)


def analyze(img_bgr, redundancy=2.0, min_scale=0.25, max_scale=1.0,
            min_long_side=1024):
    """
    Compute the safe scaling factor.

    After scaling, the thinnest stroke must be >= 2.5*redundancy px and the
    smallest candidate character height >= 12*redundancy px.
    min_scale/max_scale are applied first, then the min_long_side guard; the
    size guard may raise the factor so the working image never falls below
    the model's tile size.
    """
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("输入图像为空")
    if redundancy <= 0:
        raise ValueError("redundancy 必须大于 0")
    if not 0 < min_scale <= max_scale:
        raise ValueError("缩放上下限必须满足 0 < min_scale <= max_scale")

    height, width = img_bgr.shape[:2]
    w_min, c_min = estimate_drawing_features(img_bgr)
    stroke_requirement = 2.5 * redundancy
    text_requirement = 12.0 * redundancy

    # Safe factor = pixels required after scaling / original pixels.
    s_stroke = (
        min(max_scale, stroke_requirement / w_min)
        if np.isfinite(w_min) and w_min > 0 else max_scale
    )
    s_text = (
        min(max_scale, text_requirement / c_min)
        if np.isfinite(c_min) and c_min > 0 else max_scale
    )
    safe_scale = min(s_stroke, s_text, max_scale)
    scale = min(max(safe_scale, min_scale), max_scale)

    scale, (out_w, out_h) = ensure_min_long_side(
        scale, img_bgr.shape, min_long_side
    )
    return (
        (width, height),
        (w_min, c_min),
        (s_stroke, s_text),
        scale,
        (out_w, out_h),
    )


def main():
    image_path = r"2023-2024-1-225.png"
    redundancy = 2.0
    min_scale = 0.25
    max_scale = 1.0

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"读不到图片: {image_path}")

    original, features, constraints, scale, output = analyze(
        img, redundancy, min_scale, max_scale
    )
    w_min, c_min = features
    print(f"Original size       : {original[0]} x {original[1]} px")
    print(f"Thinnest stroke     : {w_min:.2f} px")
    print(f"Smallest char height: {c_min:.1f} px")
    print(f"Stroke constraint   : {constraints[0]:.3f}")
    print(f"Char constraint     : {constraints[1]:.3f}")
    print(f"Applied scale       : {scale:.3f}")
    print(f"Scaled size         : {output[0]} x {output[1]} px")
    if scale > min(constraints):
        print("Warning: final scale exceeds the stroke/character safety recommendation; check small-target detection.")

    resized = cv2.resize(img, output, interpolation=cv2.INTER_AREA)
    out_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "drawing_scaled.png"
    )
    cv2.imwrite(out_path, resized)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
