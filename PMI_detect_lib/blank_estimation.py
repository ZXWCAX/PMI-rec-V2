# -*- coding: utf-8 -*-
"""Run Blank estimation on DSU crops and map predicted coordinates back to
the original image's OBBs."""

import json
import math
from pathlib import Path
import re
import time

import cv2
import numpy as np

from .vlm_pmi import parse_json_response


BLANK_ESTIMATION_PROMPT = "<image>[Blank estimation]"
BLANK_COORD_MAX = 1000.0
LINE_RE = re.compile(
    r"<VAL>(?:<(?P<type>[A-Za-z\-]+)>)?(?P<val>[\d.]+)</VAL>\s*"
    r"<POS>(?P<x>\d+(?:\.\d+)?)\s+(?P<y>\d+(?:\.\d+)?)</POS>"
)


def _extract_type(value):
    match = re.search(r"<(?P<type>[A-Za-z\-]+)>", value)
    return match.group("type") if match else None


def _display_value(value, value_type=None):
    text = str(value).strip()
    if value_type and not _extract_type(text):
        return f"<{value_type}>{text}"
    return text


def _position(value):
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        x, y = value[0], value[1]
    elif isinstance(value, dict):
        x, y = value.get("x"), value.get("y")
    else:
        return None
    try:
        x, y = float(x), float(y)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    return x, y


def parse_blank_annotations(response):
    """Parse a JSON array or <VAL>/<POS> text into unified annotation dicts."""
    annotations = []
    value = None
    try:
        value = parse_json_response(response)
    except (TypeError, ValueError):
        pass

    if isinstance(value, dict):
        for key in ("results", "items", "data", "annotations"):
            if isinstance(value.get(key), list):
                value = value[key]
                break
        if isinstance(value, dict) and ("value" in value or "val" in value):
            value = [value]
    if isinstance(value, list):
        for item in value:
            if not isinstance(item, dict):
                continue
            raw_value = item.get("value", item.get("val", ""))
            position = _position(item.get("pos", item.get("position")))
            if position is None or not str(raw_value).strip():
                continue
            raw_text = str(raw_value).strip()
            value_type = _extract_type(raw_text) or item.get("type")
            annotations.append({
                "value": _display_value(raw_text, value_type),
                "type": value_type,
                "position": [position[0], position[1]],
            })
    if annotations:
        return annotations

    for match in LINE_RE.finditer(str(response)):
        value_type = match.group("type")
        annotations.append({
            "value": _display_value(match.group("val"), value_type),
            "type": value_type,
            "position": [float(match.group("x")), float(match.group("y"))],
        })
    return annotations


def _fallback_candidates(fallback_shapes):
    candidates = []
    for shape in fallback_shapes or []:
        candidates.append({
            "box_index": shape.get("box_index"),
            "label": shape.get("label"),
            "polygon": np.asarray(shape.get("polygon"), dtype=np.float32).tolist(),
        })
    return candidates


def find_best_pmi(crop, image_x, image_y, fallback_shapes=None):
    """Match within the crop's OBBs first: containing polygons win, then
    compare box distances."""
    candidates = list(crop.get("obbs") or [])
    source = "crop"
    if not candidates:
        candidates = _fallback_candidates(fallback_shapes)
        source = "fallback"
    best = None
    best_rank = None
    point = (float(image_x), float(image_y))
    for candidate in candidates:
        polygon = np.asarray(candidate.get("polygon"), dtype=np.float32)
        if polygon.ndim != 2 or polygon.shape[0] < 3 or polygon.shape[1] != 2:
            continue
        signed_distance = float(cv2.pointPolygonTest(polygon, point, True))
        center = polygon.mean(axis=0)
        center_distance = float(np.linalg.norm(center - np.asarray(point)))
        x, y, width, height = cv2.boundingRect(polygon.astype(np.int32))
        diagonal = max(1.0, math.hypot(width, height))
        normalized_center_distance = center_distance / diagonal
        area = abs(float(cv2.contourArea(polygon)))
        if signed_distance >= 0:
            rank = (0, normalized_center_distance, area)
        else:
            rank = (1, -signed_distance / diagonal, normalized_center_distance)
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best = {
                "box_index": candidate.get("box_index"),
                "label": candidate.get("label"),
                "polygon": polygon.astype(np.float32).tolist(),
                "signed_distance": round(signed_distance, 4),
                "center_distance": round(center_distance, 4),
                "candidate_source": source,
            }
    return best


def _write_results(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(payload, output, ensure_ascii=False, indent=2)
        output.write("\n")
    temporary.replace(path)


def run_blank_estimation(
    crops,
    recognizer,
    fallback_shapes=None,
    output_path=None,
    coord_max=BLANK_COORD_MAX,
    continue_on_error=True,
):
    """Predict every DSU crop with the shared recognizer; speculative decoding
    is not enabled for Blank estimation."""
    if recognizer is None:
        raise ValueError("Blank estimation 需要共享的 PMIVLMRecognizer")
    coord_max = float(coord_max)
    if coord_max <= 0:
        raise ValueError("coord_max 必须大于 0")

    results = []
    fatal_error = None
    started = time.perf_counter()
    total = len(crops)
    for number, crop in enumerate(crops, start=1):
        crop_started = time.perf_counter()
        result = {
            "block_id": crop.get("block_id"),
            "crop_path": crop.get("path"),
            "bbox": list(crop.get("bbox") or ()),
            "offset": list(crop.get("offset") or (0, 0)),
            "size": list(crop.get("size") or (0, 0)),
            "obbs": crop.get("obbs") or [],
            "mode": "Blank estimation",
            "status": "pending",
            "response": None,
            "annotations": [],
            "error": None,
        }
        response = None
        try:
            if not crop.get("path"):
                raise ValueError("切块没有图片路径")
            response, timing = recognizer.predict_with_stats(
                crop["path"], prompt=BLANK_ESTIMATION_PROMPT,
            )
            result["timing"] = timing
            result["response"] = response
            annotations = parse_blank_annotations(response)
            width, height = crop.get("size") or (0, 0)
            if width < 1 or height < 1:
                bbox = crop.get("bbox") or (0, 0, 0, 0)
                width, height = bbox[2] - bbox[0], bbox[3] - bbox[1]
            if width < 1 or height < 1:
                raise ValueError("切块尺寸无效")
            offset_x, offset_y = crop.get("offset") or (0, 0)
            for annotation in annotations:
                norm_x, norm_y = annotation["position"]
                local_x = min(max(norm_x / coord_max, 0.0), 1.0) * (width - 1)
                local_y = min(max(norm_y / coord_max, 0.0), 1.0) * (height - 1)
                image_x = float(offset_x + local_x)
                image_y = float(offset_y + local_y)
                annotation["crop_position"] = [round(local_x, 4), round(local_y, 4)]
                annotation["image_position"] = [round(image_x, 4), round(image_y, 4)]
                annotation["match"] = find_best_pmi(
                    crop, image_x, image_y, fallback_shapes=fallback_shapes,
                )
            result["annotations"] = annotations
            result["status"] = "success"
        except Exception as exc:
            result["status"] = "error"
            result["error"] = f"{type(exc).__name__}: {exc}"
            result["response"] = response
            if not continue_on_error and fatal_error is None:
                fatal_error = result["error"]
        result["elapsed_seconds"] = round(time.perf_counter() - crop_started, 3)
        results.append(result)
        print(
            f"[Blank {number}/{total}] block {crop.get('block_id')}: "
            f"{result['status']}, {len(result['annotations'])} annotations"
            + (f", {result['error']}" if result["error"] else "")
        )
        if fatal_error is not None:
            break

    annotation_count = sum(len(item["annotations"]) for item in results)
    matched_count = sum(
        annotation.get("match") is not None
        for item in results for annotation in item["annotations"]
    )
    payload = {
        "mode": "Blank estimation",
        "prompt": BLANK_ESTIMATION_PROMPT,
        "coordinate_max": coord_max,
        "coordinate_mapping": (
            "crop_position = position / coordinate_max * (crop_size - 1); "
            "image_position = crop_offset + crop_position"
        ),
        "total_crops": total,
        "completed_crops": len(results),
        "succeeded": sum(item["status"] == "success" for item in results),
        "failed": sum(item["status"] == "error" for item in results),
        "annotation_count": annotation_count,
        "matched_count": matched_count,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "results": results,
    }
    if output_path is not None:
        _write_results(output_path, payload)
        payload["output_path"] = str(output_path)
    if fatal_error is not None:
        raise RuntimeError(f"Blank estimation 失败：{fatal_error}")
    return payload


__all__ = [
    "BLANK_COORD_MAX",
    "BLANK_ESTIMATION_PROMPT",
    "parse_blank_annotations",
    "find_best_pmi",
    "run_blank_estimation",
]
