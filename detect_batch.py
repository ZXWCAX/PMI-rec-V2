#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""detect_batch: batch PMI detection on drawings + GT evaluation.

Differences from detect.py:
- All models (OBB, orientation x2, VLM, speculative decoding backend) load once upfront;
- Point it at a drawing folder and a GT folder (LabelMe-style JSON files named
  after the drawings) and it processes every drawing in turn;
- Nothing is kept except the HTML output (crops and patch images go to a temp
  directory that is deleted afterwards);
- Evaluation rule: a predicted box whose center falls inside a GT polygon hits
  that GT; the PMI text / PMI-analysis is then compared with the GT text;
- The four recognition modes are tested separately: PMI, PMI-Analysis,
  PMI-patch, PMI-Analysis-patch;
- The speculative decoding switch is kept; backends are created by the shared
  factory and can be swapped via register_speculative_backend;
- Recognition time is collected for every drawing with detailed VLM stage stats;
- Blank estimation only measures how often predicted points land inside any
  OBB; it is not compared against GT text.

Usage: edit the "run parameters" section at the top of this file and run it
directly in PyCharm. Accuracy and timing are written to
detect_batch_results.json next to the HTML output.
"""

import base64
import contextlib
import difflib
import html as html_mod
import io
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import PMI_detect_lib
from PMI_detect_lib.auto_scale_drawing import (
    analyze as analyze_drawing_scale,
    ensure_min_long_side,
)


# ---------------------------------------------------------------------------
# Class names and tiling config (keep in sync with detect.py)
# ---------------------------------------------------------------------------

CLASS_NAMES = [
    "PMI_Line",
    "PMI_Line_group",
    "PMI_PMI_Line_zero_base",
    "PMI_Circle_diam",
    "PMI_Circle_radius",
    "PMI_Circle_screw",
    "PMI_Angle",
    "PMI_FCF",
    "PMI_FCF_base",
    "PMI_Chamfer",
    "PMI_Rough",
    "PMI_ex",
    "PMI_ex_Muti",
    "PMI_ex_Visual_scale",
    "PMI_ex_Others",
]

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

AUTO_SCALE = True
RESIZE_SCALE = 1.0
REDUNDANCY = 0.2
MIN_RESIZE_SCALE = 0.1
MAX_RESIZE_SCALE = 1.0
TILE_SIZE = 1024
TILE_OVERLAP = 0.20
MODEL_INPUT_SIZE = 1024
MERGE_WORKERS = 4

BLOCK_SKIP_LABELS = PMI_detect_lib.DEFAULT_SKIP_LABELS
BLOCK_MERGE_ORPHANS = False
BLOCK_DILATE_SIZE = 15
BLOCK_COLOR_SEED = 0

ROTATION_DEGREES_4 = {0: 0, 1: 180, 2: 270, 3: 90}
ROTATION_DEGREES_2 = {0: 0, 1: 180}

# The four recognition modes are combinations of analysis + use_patch.
MODES = {
    "PMI": {"analysis": False, "use_patch": False},
    "PMI-Analysis": {"analysis": True, "use_patch": False},
    "PMI-patch": {"analysis": False, "use_patch": True},
    "PMI-Analysis-patch": {"analysis": True, "use_patch": True},
}


# ---------------------------------------------------------------------------
# GT loading and text comparison
# ---------------------------------------------------------------------------

def load_gt_shapes(gt_path):
    """Load a GT JSON and return its shapes; None when the file is missing."""
    gt_path = Path(gt_path)
    if not gt_path.is_file():
        return None
    data = json.loads(gt_path.read_text(encoding="utf-8"))
    return list(data.get("shapes") or [])


def _norm_lines(lines):
    """Strip line ends and drop empty lines."""
    if isinstance(lines, str):
        lines = lines.splitlines()
    return [str(item).strip() for item in (lines or []) if str(item).strip()]


def raw_texts_equal(pred_text, gt_analysis):
    """PMI mode: compare the raw prediction with the GT Raw text."""
    gt_raw = _norm_lines(gt_analysis.get("Raw text"))
    pred_raw = _norm_lines(str(pred_text or ""))
    if pred_raw == gt_raw:
        return True
    return "".join(pred_raw) == "".join(gt_raw)


def raw_texts_fuzzy(pred_text, gt_analysis, threshold=0.9):
    gt = "\n".join(_norm_lines(gt_analysis.get("Raw text")))
    pred = "\n".join(_norm_lines(str(pred_text or "")))
    if not gt and not pred:
        return True
    return difflib.SequenceMatcher(None, pred, gt).ratio() >= threshold


def _squash(text):
    """Remove every whitespace character."""
    return "".join(str(text).split())


def raw_texts_equal_nospace(pred_text, gt_analysis):
    """Raw text comparison ignoring all whitespace."""
    gt_raw = _norm_lines(gt_analysis.get("Raw text"))
    pred_raw = _norm_lines(str(pred_text or ""))
    return _squash("".join(pred_raw)) == _squash("".join(gt_raw))


def analysis_raw_equal_nospace(pred_response, gt_analysis):
    if not isinstance(pred_response, dict):
        return False
    gt_raw = _norm_lines(gt_analysis.get("Raw text"))
    pred_raw = _norm_lines(pred_response.get("Raw text"))
    return _squash("".join(pred_raw)) == _squash("".join(gt_raw))


def _canon(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def analysis_desc_equal(pred_response, gt_analysis):
    """PMI-Analysis mode: deep-compare the Description field."""
    if not isinstance(pred_response, dict):
        return False
    return _canon(pred_response.get("Description")) == _canon(
        gt_analysis.get("Description")
    )


def analysis_raw_equal(pred_response, gt_analysis):
    if not isinstance(pred_response, dict):
        return False
    gt_raw = _norm_lines(gt_analysis.get("Raw text"))
    pred_raw = _norm_lines(pred_response.get("Raw text"))
    if pred_raw == gt_raw:
        return True
    return "".join(pred_raw) == "".join(gt_raw)


# ---------------------------------------------------------------------------
# GT matching evaluation
# ---------------------------------------------------------------------------

def _pixel_polygon(box, width, height):
    rotate_box = (
        (float(box[0]) * width, float(box[1]) * height),
        (float(box[2]) * width, float(box[3]) * height),
        float(box[6]),
    )
    return cv2.boxPoints(rotate_box).astype(np.float32)


def evaluate_against_gt(boxes, class_names, detection_records, gt_shapes,
                        image_shape, analysis):
    """A prediction hits a GT when its center lies inside the GT polygon.

    Returns (matches, extras, metrics):
    - matches: one entry per GT {gt_index, label, status, gt_text, pred_text,
      pred_index, confidence, hit}
    - extras: predictions whose center is not inside any GT
    - metrics: aggregated counters
    """
    height, width = image_shape[:2]
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 7)

    preds = []
    for rec in detection_records:
        if rec.get("detected_class") == "PMI_Line_group":
            continue
        if rec.get("status") not in ("success", "error"):
            continue
        idx = int(rec.get("index", -1))
        if idx < 0 or idx >= len(boxes):
            continue
        box = boxes[idx]
        preds.append({
            "index": idx,
            "label": str(rec.get("detected_class")),
            "confidence": rec.get("confidence"),
            "center": (float(box[0]) * width, float(box[1]) * height),
            "polygon": _pixel_polygon(box, width, height),
            "response": rec.get("response"),
            "status": rec.get("status"),
        })

    matches = []
    matched_pred_indices = set()
    counts = {
        "gt_total": len(gt_shapes), "hit": 0, "miss": 0, "match": 0,
        "label_mismatch": 0, "text_mismatch": 0, "fuzzy_extra": 0,
        "no_space_extra": 0, "desc_match": 0, "pred_error": 0,
    }
    per_label = {}

    for gt_index, shape in enumerate(gt_shapes):
        label = str(shape.get("label"))
        poly = np.asarray(shape.get("points"), dtype=np.float32)
        gt_analysis = shape.get("PMI-analysis") or {}
        gt_text = "\n".join(_norm_lines(gt_analysis.get("Raw text")))
        if poly.ndim != 2 or poly.shape[0] < 3:
            continue

        inside = [
            p for p in preds
            if cv2.pointPolygonTest(poly, p["center"], False) >= 0
        ]
        # Prefer matching labels, then higher confidence.
        inside.sort(key=lambda p: (p["label"] != label, -(p["confidence"] or 0)))
        chosen = inside[0] if inside else None

        entry = {
            "gt_index": gt_index,
            "label": label,
            "gt_polygon": poly.tolist(),
            "gt_text": gt_text,
            "gt_analysis": gt_analysis,
            "pred_index": None,
            "pred_label": None,
            "pred_text": None,
            "pred_polygon": None,
            "confidence": None,
            "hit": bool(chosen),
            "status": "miss",
        }

        label_stat = per_label.setdefault(label, {"total": 0, "match": 0})
        label_stat["total"] += 1

        if chosen is None:
            counts["miss"] += 1
            matches.append(entry)
            continue

        counts["hit"] += 1
        matched_pred_indices.add(chosen["index"])
        entry["pred_index"] = chosen["index"]
        entry["pred_label"] = chosen["label"]
        entry["confidence"] = chosen["confidence"]
        entry["pred_polygon"] = chosen["polygon"].tolist()
        if chosen["status"] == "error":
            entry["status"] = "pred_error"
            entry["pred_text"] = f"[识别错误] {chosen['response'] or ''}"
            counts["pred_error"] += 1
            matches.append(entry)
            continue

        if analysis:
            entry["pred_text"] = json.dumps(
                chosen["response"], ensure_ascii=False,
            )
            desc_ok = analysis_desc_equal(chosen["response"], gt_analysis)
            text_ok = analysis_raw_equal(chosen["response"], gt_analysis)
            if desc_ok:
                counts["desc_match"] += 1
        else:
            entry["pred_text"] = str(chosen["response"] or "")
            text_ok = raw_texts_equal(entry["pred_text"], gt_analysis)
            desc_ok = False

        if chosen["label"] != label:
            entry["status"] = "label_mismatch"
            counts["label_mismatch"] += 1
        elif text_ok:
            entry["status"] = "match"
            counts["match"] += 1
            label_stat["match"] += 1
        else:
            entry["status"] = "text_mismatch"
            counts["text_mismatch"] += 1
            if raw_texts_fuzzy(entry["pred_text"], gt_analysis):
                counts["fuzzy_extra"] += 1
                entry["status"] = "text_mismatch_fuzzy"
            no_space_ok = (
                analysis_raw_equal_nospace(chosen["response"], gt_analysis)
                if analysis
                else raw_texts_equal_nospace(
                    entry["pred_text"], gt_analysis,
                )
            )
            if no_space_ok:
                counts["no_space_extra"] += 1
                entry["status"] = "text_mismatch_nospace"
        matches.append(entry)

    extras = [
        dict(p, polygon=p["polygon"].tolist())
        for p in preds if p["index"] not in matched_pred_indices
    ]

    gt_total = max(1, counts["gt_total"])
    hit = max(1, counts["hit"])
    metrics = {
        **counts,
        "pred_total": len(preds),
        "extra": len(extras),
        "accuracy": counts["match"] / gt_total,
        "accuracy_on_hit": counts["match"] / hit,
        "hit_rate": counts["hit"] / gt_total,
        "fuzzy_accuracy": (counts["match"] + counts["fuzzy_extra"]) / gt_total,
        "accuracy_no_space": (
            counts["match"] + counts["no_space_extra"]
        ) / gt_total,
        "per_label": per_label,
    }
    return matches, extras, metrics


# ---------------------------------------------------------------------------
# Blank estimation: only check whether predicted points land inside an OBB
# ---------------------------------------------------------------------------

def blank_point_accuracy(blank_payload, boxes, image_shape,
                         gt_shapes=None):
    """Two point-placement metrics (avoids inflated "inside any big box" scores):
    - matched_obb_*: the point lies inside the OBB that Blank estimation itself
      matched (the find_best_pmi result);
    - gt_blank_*: the point lies inside a GT box flagged "blank dimension": true
      (the true placement accuracy; requires a GT file).
    """
    total = matched_in = gt_in = 0
    blank_gt_boxes = []
    for shape in gt_shapes or []:
        if not shape.get("blank dimension"):
            continue
        poly = np.asarray(shape.get("points"), dtype=np.float32)
        if poly.ndim == 2 and poly.shape[0] >= 3:
            gt_analysis = shape.get("PMI-analysis") or {}
            gt_text = "\n".join(
                line.strip() for line in
                (gt_analysis.get("Raw text") or []) if line.strip()
            )
            blank_gt_boxes.append({
                "polygon": poly,
                "gt_label": shape.get("label"),
                "gt_text": gt_text,
                "hit": False,
            })
    points_detail = []
    for result in (blank_payload or {}).get("results", []):
        for ann in result.get("annotations", []):
            pos = ann.get("image_position")
            if not pos:
                continue
            total += 1
            point = (float(pos[0]), float(pos[1]))
            match = ann.get("match")
            in_matched = False
            if match and match.get("polygon"):
                poly = np.asarray(match["polygon"], dtype=np.float32)
                in_matched = cv2.pointPolygonTest(poly, point, False) >= 0
                if in_matched:
                    matched_in += 1
            hit_box = -1
            for bi, box in enumerate(blank_gt_boxes):
                inside = cv2.pointPolygonTest(
                    box["polygon"], point, False,
                ) >= 0
                if inside:
                    box["hit"] = True
                    if hit_box < 0:
                        hit_box = bi
            if hit_box >= 0:
                gt_in += 1
            points_detail.append({
                "value": ann.get("value"),
                "position": [round(point[0], 2), round(point[1], 2)],
                "predicted_correct": hit_box >= 0,
                "hit_gt_blank_box": hit_box,
                "hit_gt_blank_text": (
                    blank_gt_boxes[hit_box]["gt_text"]
                    if hit_box >= 0 else None
                ),
                "in_matched_obb": in_matched,
            })
    gt_hit = sum(1 for box in blank_gt_boxes if box["hit"])
    return {
        # Primary metric: correct predictions / total predictions.
        "predicted_correct": gt_in,
        "predicted_total": total,
        "predicted_correct_rate": (gt_in / total) if total else None,
        # GT blank-box recall: hit boxes / total blank boxes.
        "gt_blank_box_hit": gt_hit,
        "gt_blank_box_total": len(blank_gt_boxes),
        "gt_blank_box_recall": (gt_hit / len(blank_gt_boxes))
        if blank_gt_boxes else None,
        # Reference: fraction of points inside the matched OBB.
        "matched_obb_inside": matched_in,
        "matched_obb_accuracy": (matched_in / total) if total else None,
        "points": points_detail,
        "gt_blank_boxes": [
            {
                "index": bi,
                "label": box["gt_label"],
                "gt_text": box["gt_text"],
                "hit": box["hit"],
            }
            for bi, box in enumerate(blank_gt_boxes)
        ],
    }


# ---------------------------------------------------------------------------
# HTML output: reuses detect.py's implementation
# (blank_estimation_html.write_blank_estimation_html) unchanged.
# GT comparison only goes to the console and detect_batch_results.json.
# ---------------------------------------------------------------------------

def write_eval_html(image_path, boxes, detection_records, blank_payload, out_path):
    """Per-drawing per-mode HTML, identical to detect.py's 09.blank_estimation.html."""
    PMI_detect_lib.write_blank_estimation_html(
        image_path,
        boxes,
        CLASS_NAMES,
        detection_records,
        blank_payload or {"results": []},
        out_path,
    )
    return Path(out_path)


# ---------------------------------------------------------------------------
# Summary index HTML
# ---------------------------------------------------------------------------

def write_index_html(rows, overall, blank_overall, spec_per_mode, out_path):
    def pct(value, digits=2):
        return "—" if value is None else f"{value * 100:.{digits}f}%"

    def seconds(value):
        return "—" if value is None else f"{value:.2f}s"

    body_rows = []
    for row in rows:
        if row["mode"] == "Blank estimation":
            mode_cell = '<td data-en="Blank estimation" data-zh="毛坯估计"></td>'
        else:
            mode_cell = f'<td>{html_mod.escape(row["mode"])}</td>'
        body_rows.append(
            "<tr>"
            f'<td>{html_mod.escape(row["drawing"])}</td>'
            + mode_cell +
            f'<td><a href="{html_mod.escape(row["html"])}">Open</a></td>'
            f'<td>{row["gt_total"]}</td>'
            f'<td>{row["hit"]} ({pct(row["hit_rate"], 1)})</td>'
            f'<td>{row["match"]}</td>'
            f'<td>{pct(row["accuracy"])}</td>'
            f'<td>{pct(row["accuracy_no_space"])}</td>'
            f'<td>{pct(row["accuracy_on_hit"])}</td>'
            f'<td>{row["fuzzy_extra"]}</td>'
            f'<td>{row["extra"]}</td>'
            f'<td>{row["blank_accuracy"]}</td>'
            f'<td>{seconds(row["vlm_seconds"])}</td>'
            "</tr>"
        )
    head_cells = [
        ("Mode", "模式"), ("Drawings", "图纸数"), ("GT total", "GT 总数"),
        ("Text matches", "文本匹配"), ("Accuracy", "准确率"),
        ("Acc. no-space", "忽略空格准确率"),
        ("Acc. incl. fuzzy", "含近似准确率"),
        ("Center hit rate", "中心命中率"),
        ("Blank points (correct/total)", "毛坯预测对/总"),
        ("Avg VLM time", "平均 VLM 耗时"),
    ]
    spec_col_count = 0
    if spec_per_mode:
        head_cells += [
            ("Spec. type", "推测类型"), ("Heads", "启用头"),
            ("Proposed", "候选"), ("Accepted", "接受"),
            ("Acceptance", "接受率"), ("Fallback", "回退"),
            ("Draft s", "草稿s"), ("Verify s", "验证s"),
            ("Rollback s", "回滚s"),
        ]
        spec_col_count = 9
    overall_head = "<tr>" + "".join(
        f'<th data-en="{en}" data-zh="{zh}"></th>' for en, zh in head_cells
    ) + "</tr>"

    def spec_cells_of(st):
        rate = st["rate"]
        heads = (
            f'{st["active_heads"]}/{st["available_heads"]}'
            if st.get("active_heads") else "—"
        )
        return (
            f'<td>{html_mod.escape(str(st["method"]))}</td>'
            f'<td>{heads}</td>'
            f'<td>{st["proposed"]}</td>'
            f'<td>{st["accepted"]}</td>'
            f'<td>{(rate or 0.0) * 100:.1f}%</td>'
            f'<td>{st["fallback_requests"]}</td>'
            f'<td>{st["draft_seconds"]:.1f}</td>'
            f'<td>{st["verification_seconds"]:.1f}</td>'
            f'<td>{st["rollback_seconds"]:.1f}</td>'
        )

    blank_spec_cells = '<td>—</td>' * spec_col_count
    overall_rows = []
    for mode, m in overall.items():
        blank_rate = (
            m["blank_correct"] / m["blank_total"] if m["blank_total"] else 0.0
        )
        spec_cells = (
            spec_cells_of(spec_per_mode[mode]) if spec_per_mode else ""
        )
        overall_rows.append(
            "<tr>"
            f"<td>{html_mod.escape(mode)}</td>"
            f'<td>{m["drawings"]}</td><td>{m["gt_total"]}</td>'
            f'<td>{m["match"]}</td>'
            f'<td>{pct(m["accuracy"])}</td>'
            f'<td>{pct(m["accuracy_no_space"])}</td>'
            f'<td>{pct(m["fuzzy_accuracy"])}</td>'
            f'<td>{pct(m["hit_rate"], 1)}</td>'
            f'<td>{m["blank_correct"]}/{m["blank_total"]} '
            f'({blank_rate * 100:.1f}%)</td>'
            f'<td>{m["avg_vlm_seconds"]:.2f}s</td>'
            + spec_cells +
            "</tr>"
        )
    if blank_overall and blank_overall["drawings"]:
        bo = blank_overall
        point_rate = bo["correct"] / bo["total"] if bo["total"] else 0.0
        box_recall = bo["hit"] / bo["gt_boxes"] if bo["gt_boxes"] else 0.0
        overall_rows.append(
            "<tr>"
            '<td data-en="Blank estimation" data-zh="毛坯估计"></td>'
            f'<td>{bo["drawings"]}</td><td>{bo["gt_boxes"]}</td>'
            f'<td>{bo["hit"]}</td>'
            f'<td>{point_rate * 100:.2f}%</td>'
            '<td>—</td><td>—</td>'
            f'<td>{box_recall * 100:.1f}%</td>'
            f'<td>{bo["correct"]}/{bo["total"]}</td>'
            '<td>—</td>'
            + blank_spec_cells +
            "</tr>"
        )
    text = INDEX_TEMPLATE.replace("%%ROWS%%", "".join(body_rows)) \
        .replace("%%OVERALL_HEAD%%", overall_head) \
        .replace("%%OVERALL%%", "".join(overall_rows))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return out_path


INDEX_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>detect_batch summary</title>
<style>
  body { font-family: "Microsoft YaHei", sans-serif; margin: 24px; background: #f5f5f5; }
  h1 { font-size: 20px; } table { border-collapse: collapse; background: #fff;
    box-shadow: 0 1px 4px rgba(0,0,0,0.2); margin-bottom: 24px; }
  th, td { border: 1px solid #ddd; padding: 6px 10px; font-size: 13px; text-align: left; }
  th { background: #2d2d2d; color: #fff; }
  tr:nth-child(even) { background: #fafafa; }
  td a { color: #1565c0; }
  #langsel { float: right; background: #fff; border: 1px solid #555;
    border-radius: 4px; height: 26px; padding: 0 6px; }
</style>
</head>
<body>
<select id="langsel"><option value="en">EN</option><option value="zh">中文</option></select>
<h1 data-en="Overall accuracy by mode" data-zh="各模式总体准确率"></h1>
<div style="overflow-x:auto"><table>
%%OVERALL_HEAD%%
%%OVERALL%%
</table></div>
<h1 data-en="Per-drawing details" data-zh="逐图纸明细"></h1>
<table>
<tr><th data-en="Drawing" data-zh="图纸"></th><th data-en="Mode" data-zh="模式"></th>
<th>HTML</th><th>GT</th><th data-en="Center hits" data-zh="中心命中"></th>
<th data-en="Text matches" data-zh="文本匹配"></th><th data-en="Accuracy" data-zh="准确率"></th>
<th data-en="Acc. no-space" data-zh="忽略空格准确率"></th>
<th data-en="Acc. on hit" data-zh="命中条件准确率"></th><th data-en="Fuzzy" data-zh="近似"></th>
<th data-en="False pos." data-zh="误检"></th>
<th data-en="Blank points (correct/total)" data-zh="毛坯预测对/总"></th>
<th data-en="VLM time" data-zh="VLM 耗时"></th></tr>
%%ROWS%%
</table>
<script>
var LANGS = { en: 'en', zh: 'zh-CN' };
var lang = 'en';
function applyLang() {
  document.documentElement.lang = LANGS[lang];
  var nodes = document.querySelectorAll('[data-en]');
  for (var i = 0; i < nodes.length; i++) {
    nodes[i].textContent = nodes[i].getAttribute('data-' + lang);
  }
  document.getElementById('langsel').value = lang;
}
document.getElementById('langsel').addEventListener('change', function () {
  lang = this.value;
  applyLang();
});
applyLang();
</script>
</body>
</html>
"""


def write_results_json(report, out_path):
    """Write the accuracy/timing report JSON next to the HTML output."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_name(out_path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")
    temporary.replace(out_path)
    return out_path


class _PrefixStdout:
    """Prefix every print during batch inference with a yellow drawing tag.

    write() may receive arbitrary fragments; the prefix is only inserted at the
    start of a line so line breaks stay intact.
    """

    def __init__(self, prefix, stream=None):
        self.prefix = prefix
        self.stream = stream if stream is not None else sys.stdout
        self._at_line_start = True

    def write(self, text):
        if not text:
            return 0
        parts = text.split("\n")
        out = []
        for index, part in enumerate(parts):
            if index > 0:
                out.append("\n")
                self._at_line_start = True
            if part:
                if self._at_line_start:
                    out.append(self.prefix)
                    self._at_line_start = False
                out.append(part)
        self.stream.write("".join(out))
        self.stream.flush()
        return len(text)

    def flush(self):
        self.stream.flush()


# ---------------------------------------------------------------------------
# VLM statistics aggregation
# ---------------------------------------------------------------------------

_TIMING_KEYS = (
    "processor_seconds", "chat_template_seconds", "device_transfer_seconds",
    "generate_seconds", "prefill_seconds", "decode_seconds",
    "draft_seconds", "verification_seconds", "rollback_seconds",
    "output_decode_seconds", "postprocess_seconds", "total_seconds",
)
_COUNT_KEYS = (
    "input_tokens", "generated_tokens", "proposed_draft_tokens",
    "accepted_draft_tokens", "proposed_medusa_tokens", "accepted_medusa_tokens",
    "verification_cycles", "target_forward_calls", "replay_forward_calls",
)


def new_vlm_agg():
    return {
        "drawings": 0, "requests": 0, "generated_tokens": 0,
        "seconds": 0.0, "prefill_seconds": 0.0, "decode_seconds": 0.0,
        "draft_seconds": 0.0, "verification_seconds": 0.0,
        "rollback_seconds": 0.0, "proposed": 0, "accepted": 0,
        "fallback_requests": 0,
    }


def merge_vlm_timing(agg, timing_summary, prediction_seconds):
    if not timing_summary:
        return
    agg["drawings"] += 1
    agg["requests"] += timing_summary.get("requests_with_timing") or 0
    agg["generated_tokens"] += timing_summary.get("generated_tokens") or 0
    for key in ("prefill_seconds", "decode_seconds", "draft_seconds",
                "verification_seconds", "rollback_seconds"):
        agg[key] += timing_summary.get(key) or 0.0
    agg["seconds"] += prediction_seconds or 0.0
    agg["proposed"] += (
        timing_summary.get("proposed_draft_tokens")
        or timing_summary.get("proposed_medusa_tokens") or 0
    )
    agg["accepted"] += (
        timing_summary.get("accepted_draft_tokens")
        or timing_summary.get("accepted_medusa_tokens") or 0
    )
    agg["fallback_requests"] += timing_summary.get("fallback_requests") or 0


def format_vlm_timing(summary, prediction_seconds):
    ts = summary.get("timing_summary")
    if not ts:
        return f"VLM prediction took {prediction_seconds:.2f}s (no requests)"
    text = (
        f'VLM prediction took {prediction_seconds:.2f}s, {summary.get("prediction_requests")} requests'
        f' (patch pages {summary.get("patch_pages")}, single {summary.get("single_predictions")}),'
        f' generated {ts.get("generated_tokens")} tokens,'
        f' generate {ts.get("generate_seconds", 0):.2f}s'
        f' (prefill {ts.get("prefill_seconds", 0):.2f}s + decode {ts.get("decode_seconds", 0):.2f}s),'
        f' processor {ts.get("processor_seconds", 0):.2f}s,'
        f' detokenize {ts.get("output_decode_seconds", 0):.2f}s,'
        f' speed {ts.get("tokens_per_second") or 0:.2f} token/s'
    )
    if ts.get("medusa_requests") or ts.get("speculative_requests"):
        proposed = ts.get("proposed_draft_tokens") or ts.get("proposed_medusa_tokens") or 0
        accepted = ts.get("accepted_draft_tokens") or ts.get("accepted_medusa_tokens") or 0
        rate = accepted / proposed if proposed else 0
        text += (
            f'; speculative: proposed {proposed}, accepted {accepted} ({rate:.1%}),'
            f' draft {ts.get("draft_seconds", 0):.2f}s,'
            f' verify {ts.get("verification_seconds", 0):.2f}s,'
            f' rollback {ts.get("rollback_seconds", 0):.2f}s,'
            f' fallbacks {ts.get("fallback_requests")}'
        )
    return text


# ---------------------------------------------------------------------------
# Per-drawing processing
# ---------------------------------------------------------------------------

def process_drawing(img_path, gt_shapes, models, recognizer, modes,
                    blank_enabled, html_dir, drawing_progress=""):
    """Detect one drawing and evaluate it in every mode; writes only HTML."""
    stem = Path(img_path).stem
    pmi_obb_detect, zero4, zero2 = models
    drawing_started = time.perf_counter()

    temp_dir = Path(tempfile.mkdtemp(prefix=f"detect_batch_{stem}_"))
    cut_dir = temp_dir / "cuts"
    try:
        # ---------- 0. Load and scale ----------
        raw_img = pmi_obb_detect.read_img(str(img_path))
        if raw_img is None:
            raise FileNotFoundError(f"读不到图片: {img_path}")
        if raw_img.ndim == 2:
            raw_img = cv2.cvtColor(raw_img, cv2.COLOR_GRAY2BGR)

        if AUTO_SCALE:
            _, features, constraints, resize_scale, output = analyze_drawing_scale(
                raw_img,
                redundancy=REDUNDANCY,
                min_scale=MIN_RESIZE_SCALE,
                max_scale=MAX_RESIZE_SCALE,
                min_long_side=MODEL_INPUT_SIZE,
            )
        else:
            resize_scale, output = ensure_min_long_side(
                RESIZE_SCALE, raw_img.shape, MODEL_INPUT_SIZE,
            )

        # ---------- 1. OBB detection (no debug images) ----------
        inner_img, _, _ = pmi_obb_detect.drawing_segment(raw_img)
        class_pmi_labels = [
            i for i, name in enumerate(CLASS_NAMES) if name != "PMI_Line_group"
        ]
        class_line_group_label = [CLASS_NAMES.index("PMI_Line_group")]
        detect_started = time.perf_counter()
        boxes, _ = pmi_obb_detect.detect_large_image(
            inner_img,
            raw_img.shape,
            CLASS_NAMES,
            [class_pmi_labels],
            [class_line_group_label],
            tile_size=TILE_SIZE,
            overlap=TILE_OVERLAP,
            resize_scale=resize_scale,
            input_shape=(MODEL_INPUT_SIZE, MODEL_INPUT_SIZE),
            box_draw=False,
            merge_workers=MERGE_WORKERS,
        )
        detect_seconds = time.perf_counter() - detect_started

        # ---------- 2. Crop + orientation correction (all inside the temp dir) ----------
        cut_started = time.perf_counter()
        detection_records = pmi_obb_detect.boxes_show(
            raw_img,
            boxes,
            CLASS_NAMES,
            raw_pic_show=False,
            box_pic_cut=True,
            box_cut_path=str(cut_dir),
        )
        image_files = [
            rec["image"] for rec in detection_records
            if rec.get("image") and rec.get("detected_class") != "PMI_Line_group"
        ]
        for image_path in image_files:
            class_idx, _ = zero4.predict(img_file=image_path, input_size=(224, 224))
            zero4.rotate_image_ccw(image_path, ROTATION_DEGREES_4[class_idx]).save(image_path)
        for image_path in image_files:
            class_idx, _ = zero2.predict(img_file=image_path, input_size=(160, 80))
            zero2.rotate_image_ccw(image_path, ROTATION_DEGREES_2[class_idx]).save(image_path)
        rotate_seconds = time.perf_counter() - cut_started

        # ---------- 3. DSU block crops + blank estimation (mode-independent, run once) ----------
        blank_acc = None
        blank_payload = None
        if blank_enabled:
            block_result = PMI_detect_lib.process_pmi_blocks(
                inner_img,
                boxes,
                CLASS_NAMES,
                image_name=stem,
                color_output_path=None,
                render_output_path=None,
                crop_output_dir=str(temp_dir / "blocks"),
                skip_labels=BLOCK_SKIP_LABELS,
                merge_orphans=BLOCK_MERGE_ORPHANS,
                dilate_size=BLOCK_DILATE_SIZE,
                color_seed=BLOCK_COLOR_SEED,
            )
            blank_payload = PMI_detect_lib.run_blank_estimation(
                block_result["crops"],
                recognizer,
                output_path=None,
                continue_on_error=True,
            )
            blank_acc = blank_point_accuracy(
                blank_payload, boxes, raw_img.shape, gt_shapes,
            )

        # ---------- 4. Recognize and evaluate in each of the four modes ----------
        results = {}
        for mode_index, mode_name in enumerate(modes, start=1):
            print(f"  ----- Mode {mode_index}/{len(modes)}: {mode_name} recognition start -----")
            cfg = MODES[mode_name]
            for rec in detection_records:
                if rec.get("detected_class") == "PMI_Line_group":
                    continue
                rec["status"] = "pending"
                rec["response"] = None
                rec["error"] = None

            yellow = "\033[33m"
            reset = "\033[0m"
            prefix = f"{yellow}[{drawing_progress}]{reset} "
            with contextlib.redirect_stdout(_PrefixStdout(prefix)):
                summary = PMI_detect_lib.run_pmi_batch(
                    detection_records,
                    recognizer=recognizer,
                    output_path=None,          # do not save the JSON
                    continue_on_error=True,
                    recognize=True,
                    analysis=cfg["analysis"],
                    use_patch=cfg["use_patch"],
                    max_workers=WORKERS,
                    patch_output_dir=None,     # do not save patch images
                    patch_max_size=PATCH_SIZE,
                )
            prediction_seconds = summary.get("prediction_elapsed_seconds") or 0.0

            if gt_shapes is not None:
                matches, extras, metrics = evaluate_against_gt(
                    boxes, CLASS_NAMES, detection_records, gt_shapes,
                    raw_img.shape, cfg["analysis"],
                )
            else:
                matches, extras, metrics = [], [], None

            timing_text = (
                f'detect {detect_seconds:.2f}s + rotate {rotate_seconds:.2f}s; '
                + format_vlm_timing(summary, prediction_seconds)
                + (f"; no GT file, evaluation skipped" if gt_shapes is None else "")
            )
            html_path = html_dir / f"{stem}_{mode_name}.html"
            write_eval_html(
                img_path, boxes, detection_records, blank_payload, html_path,
            )
            results[mode_name] = {
                "metrics": metrics, "summary": summary,
                "prediction_seconds": prediction_seconds,
                "html": html_path.name,
                "timing_text": timing_text,
                "blank_acc": blank_acc,
            }

        total_seconds = time.perf_counter() - drawing_started
        for mode_result in results.values():
            mode_result["detect_seconds"] = detect_seconds
            mode_result["rotate_seconds"] = rotate_seconds
            mode_result["drawing_total_seconds"] = total_seconds
        if blank_acc and blank_acc["predicted_total"]:
            blank_text = (
                f"blank: predicted {blank_acc['predicted_correct']}/"
                f"{blank_acc['predicted_total']} correct"
                f" ({(blank_acc['predicted_correct_rate'] or 0) * 100:.1f}%)"
                + (
                    f"; GT blank box hits {blank_acc['gt_blank_box_hit']}/"
                    f"{blank_acc['gt_blank_box_total']}"
                    if blank_acc["gt_blank_box_total"] else ""
                )
            )
        else:
            blank_text = "blank estimation disabled"
        print(
            f"[{stem}] done: detect {detect_seconds:.2f}s, rotate {rotate_seconds:.2f}s, "
            f"{blank_text}, total {total_seconds:.2f}s"
        )
        return results
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Run parameters (edit here and run this file directly in PyCharm;
# switch the speculative backend via SPECULATIVE_METHOD after registering it)
# ---------------------------------------------------------------------------

DRAWING_DIR = "test-100/img"          # drawing image folder
GT_DIR = "test-100/gt"                 # GT JSON folder (named after the drawings)
HTML_DIR = "results_batch"               # HTML and JSON output directory
MODE = "all"                             # all or PMI / PMI-Analysis / PMI-patch / PMI-Analysis-patch

MODEL_PATH = "model/Qwen3.5-2b-PMI"
OBB_MODEL = "model/1.PMI_OBB_v3.6.onnx"
ZERO4_MODEL = "model/2-1.PMI_zero_V1.2_n.onnx"
ZERO2_MODEL = "model/2-2.LCnet-2_V1.0.onnx"
DEVICE = "cpu"                           # cpu / cuda
MAX_NEW_TOKENS = 10240
WORKERS = 1                              # VLM concurrency; keep 1 for Medusa
PATCH_SIZE = 1024

# Speculative decoding: none=off; medusa / jetspec / eagle3 / dspark.
# The last three are auto-registered by PMI_detect_lib/__init__.py; switching
# only needs the method name plus its checkpoint. Backend-specific options are
# documented at the top of each *_runtime.py (e.g. dspark accepts
# {"confidence_threshold": 0.5} to enable confidence truncation).
SPECULATIVE_METHOD = "dspark"
SPECULATIVE_CHECKPOINT = "model/Qwen3.5-2b-PMI/dspark_final.pt"
# active_heads / draft_top_k are Medusa-only; other backends ignore them.
SPECULATIVE_OPTIONS = {"active_heads": 8, "draft_top_k": 0}
# Medusa-only adaptive head pruning: disable deep heads whose sliding-window
# acceptance rate drops too low, reducing partial rejections and replays.
ADAPTIVE_HEADS = False           # True=enable; medusa only
ADAPTIVE_WINDOW = 32             # verification cycles per evaluation window
ADAPTIVE_THRESHOLD = 0.3         # prune a head below this acceptance rate
ADAPTIVE_MIN_HEADS = 1           # minimum number of heads to keep
ADAPTIVE_PROBE_EVERY = 4         # re-enable one head every N windows as a probe

BLANK_ESTIMATION_ENABLED = True          # blank estimation: point-inside-OBB accuracy only


def main():
    drawing_dir = Path(DRAWING_DIR)
    gt_dir = Path(GT_DIR)
    html_dir = Path(HTML_DIR)
    html_dir.mkdir(parents=True, exist_ok=True)
    modes = list(MODES) if MODE == "all" else [MODE]
    speculative_options = dict(SPECULATIVE_OPTIONS)
    # Adaptive pruning is Medusa-only; do not inject these keys for other backends.
    if ADAPTIVE_HEADS and str(SPECULATIVE_METHOD).strip().lower() == "medusa":
        speculative_options.setdefault("adaptive_heads", True)
        speculative_options.setdefault("adaptive_window", ADAPTIVE_WINDOW)
        speculative_options.setdefault("adaptive_threshold", ADAPTIVE_THRESHOLD)
        speculative_options.setdefault("adaptive_min_heads", ADAPTIVE_MIN_HEADS)
        speculative_options.setdefault(
            "adaptive_probe_every", ADAPTIVE_PROBE_EVERY,
        )

    drawings = sorted(
        path for path in drawing_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not drawings:
        raise SystemExit(f"图纸文件夹中没有图片：{drawing_dir}")
    print(f"{len(drawings)} drawings; modes: {', '.join(modes)}")

    providers = (
        ["CUDAExecutionProvider"] if DEVICE == "cuda"
        else ["CPUExecutionProvider"]
    )

    # ---------- Load every model once upfront ----------
    print("Loading detection models...")
    pmi_obb_detect = PMI_detect_lib.ObbDetect(OBB_MODEL, providers)
    zero4 = PMI_detect_lib.zero_Detect(ZERO4_MODEL, providers)
    zero2 = PMI_detect_lib.zero_Detect(ZERO2_MODEL, providers)
    print(f"Loading VLM: {MODEL_PATH} (speculative decoding: {SPECULATIVE_METHOD})")
    recognizer = PMI_detect_lib.PMIVLMRecognizer(
        model_path=MODEL_PATH,
        max_new_tokens=MAX_NEW_TOKENS,
        speculative_method=SPECULATIVE_METHOD,
        speculative_checkpoint=SPECULATIVE_CHECKPOINT,
        speculative_options=speculative_options,
    ).load()
    # Static speculative decoding info (None when disabled).
    spec_static = None
    if (recognizer.speculative_enabled
            and recognizer.speculative_decoder is not None):
        spec_static = {
            "method": recognizer.speculative_method,
            "active_heads": getattr(
                recognizer.speculative_decoder, "active_heads", None,
            ),
            "available_heads": getattr(
                recognizer.speculative_decoder, "available_heads", None,
            ),
        }
        print(
            f"Speculative decoding enabled: {spec_static['method']}"
            + (
                f", heads {spec_static['active_heads']}/"
                f"{spec_static['available_heads']}"
                if spec_static["active_heads"] else ""
            )
            + (", adaptive head pruning on" if speculative_options.get("adaptive_heads")
               else "")
        )

    rows = []
    report_rows = []
    overall = {mode: {
        "drawings": 0, "gt_total": 0, "match": 0, "fuzzy_extra": 0,
        "hit": 0, "vlm_seconds_total": 0.0,
        "blank_correct": 0, "blank_total": 0, "no_space_extra": 0,
    } for mode in modes}
    vlm_agg = {mode: new_vlm_agg() for mode in modes}
    blank_enabled = BLANK_ESTIMATION_ENABLED
    models = (pmi_obb_detect, zero4, zero2)
    # Blank estimation is accumulated as a fifth, independent task across drawings.
    blank_overall = {
        "drawings": 0, "gt_boxes": 0, "hit": 0, "correct": 0, "total": 0,
    }

    def refresh_outputs():
        """Rewrite index.html and detect_batch_results.json from current totals."""
        for mode in modes:
            agg = overall[mode]
            gt_total = max(1, agg["gt_total"])
            agg["accuracy"] = agg["match"] / gt_total
            agg["fuzzy_accuracy"] = (
                agg["match"] + agg["fuzzy_extra"]
            ) / gt_total
            agg["accuracy_no_space"] = (
                agg["match"] + agg["no_space_extra"]
            ) / gt_total
            agg["hit_rate"] = agg["hit"] / gt_total
            agg["avg_vlm_seconds"] = (
                agg["vlm_seconds_total"] / max(1, agg["drawings"])
            )
        report = {
            "config": {
                "drawing_dir": str(drawing_dir),
                "gt_dir": str(gt_dir),
                "html_dir": str(html_dir),
                "modes": modes,
                "model_path": MODEL_PATH,
                "obb_model": OBB_MODEL,
                "zero4_model": ZERO4_MODEL,
                "zero2_model": ZERO2_MODEL,
                "device": DEVICE,
                "max_new_tokens": MAX_NEW_TOKENS,
                "workers": WORKERS,
                "patch_size": PATCH_SIZE,
                "speculative_method": SPECULATIVE_METHOD,
                "speculative_checkpoint": SPECULATIVE_CHECKPOINT,
                "speculative_options": SPECULATIVE_OPTIONS,
                "blank_estimation_enabled": BLANK_ESTIMATION_ENABLED,
            },
            "overall": {
                mode: {**overall[mode], "vlm": vlm_agg[mode]}
                for mode in modes
            },
            "blank_overall": dict(blank_overall),
            "drawings": report_rows,
        }
        json_path = write_results_json(
            report, html_dir / "detect_batch_results.json",
        )
        spec_per_mode = None
        if spec_static:
            spec_per_mode = {}
            for mode in modes:
                va = vlm_agg[mode]
                spec_per_mode[mode] = {
                    **spec_static,
                    "proposed": va["proposed"],
                    "accepted": va["accepted"],
                    "rate": (va["accepted"] / va["proposed"])
                    if va["proposed"] else None,
                    "fallback_requests": va["fallback_requests"],
                    "draft_seconds": va["draft_seconds"],
                    "verification_seconds": va["verification_seconds"],
                    "rollback_seconds": va["rollback_seconds"],
                }
        index_path = write_index_html(
            rows, overall, blank_overall, spec_per_mode,
            html_dir / "index.html",
        )
        return index_path, json_path

    for drawing_index, img_path in enumerate(drawings, start=1):
        stem = img_path.stem
        print(
            f"===== Drawing {drawing_index}/{len(drawings)}: {stem} "
            f"(GT: {'yes' if (gt_dir / f'{stem}.json').is_file() else 'no'}) ====="
        )
        gt_shapes = load_gt_shapes(gt_dir / f"{stem}.json")
        if gt_shapes is None:
            print(f"[{stem}] Warning: GT file not found; detecting without evaluation.")
        try:
            results = process_drawing(
                img_path, gt_shapes, models, recognizer, modes,
                blank_enabled, html_dir,
                drawing_progress=f"{drawing_index}/{len(drawings)} {stem}",
            )
        except Exception as exc:
            print(f"[{stem}] processing failed: {type(exc).__name__}: {exc}")
            refresh_outputs()
            continue

        blank_acc = None
        for mode_name, result in results.items():
            metrics = result["metrics"]
            blank_acc = result["blank_acc"]
            vlm_seconds = result["prediction_seconds"]
            merge_vlm_timing(
                vlm_agg[mode_name],
                result["summary"].get("timing_summary"),
                vlm_seconds,
            )
            if metrics:
                print(
                    f"  [{stem} | {mode_name}] GT {metrics['gt_total']}, "
                    f"hits {metrics['hit']}, text matches {metrics['match']} -> "
                    f"accuracy {metrics['accuracy'] * 100:.2f}%"
                    f" (no-space {metrics['accuracy_no_space'] * 100:.2f}%,"
                    f" on-hit {metrics['accuracy_on_hit'] * 100:.2f}%),"
                    f" fuzzy {metrics['fuzzy_extra']}, false pos {metrics['extra']};"
                    f" VLM {vlm_seconds:.2f}s"
                )
                agg = overall[mode_name]
                agg["drawings"] += 1
                agg["gt_total"] += metrics["gt_total"]
                agg["match"] += metrics["match"]
                agg["fuzzy_extra"] += metrics["fuzzy_extra"]
                agg["no_space_extra"] += metrics["no_space_extra"]
                agg["hit"] += metrics["hit"]
                agg["vlm_seconds_total"] += vlm_seconds
                if blank_acc and blank_acc.get("gt_blank_box_total"):
                    agg["blank_correct"] += blank_acc["predicted_correct"]
                    agg["blank_total"] += blank_acc["predicted_total"]
                rows.append({
                    "drawing": stem, "mode": mode_name,
                    "html": result["html"],
                    "gt_total": metrics["gt_total"], "hit": metrics["hit"],
                    "hit_rate": metrics["hit_rate"], "match": metrics["match"],
                    "accuracy": metrics["accuracy"],
                    "accuracy_no_space": metrics["accuracy_no_space"],
                    "accuracy_on_hit": metrics["accuracy_on_hit"],
                    "fuzzy_extra": metrics["fuzzy_extra"],
                    "extra": metrics["extra"],
                    "blank_accuracy": "—",
                    "vlm_seconds": vlm_seconds,
                })
                report_rows.append({
                    "drawing": stem,
                    "mode": mode_name,
                    "html": result["html"],
                    "accuracy": metrics,
                    "blank_point_accuracy": blank_acc,
                    "timing": {
                        "detect_seconds": result["detect_seconds"],
                        "rotate_seconds": result["rotate_seconds"],
                        "vlm_prediction_seconds": vlm_seconds,
                        "drawing_total_seconds": result["drawing_total_seconds"],
                    },
                    "vlm": {
                        "prediction_requests": result["summary"].get("prediction_requests"),
                        "patch_pages": result["summary"].get("patch_pages"),
                        "single_predictions": result["summary"].get("single_predictions"),
                        "timing_summary": result["summary"].get("timing_summary"),
                        "speculative_method": result["summary"].get("speculative_method"),
                        "speculative_loaded": result["summary"].get("speculative_loaded"),
                    },
                })
            else:
                print(f"  [{stem} | {mode_name}] no GT, VLM {vlm_seconds:.2f}s")

        # ---------- Blank estimation: a fifth, independent row ----------
        if blank_acc and blank_acc["gt_blank_box_total"]:
            bo = blank_overall
            bo["drawings"] += 1
            bo["gt_boxes"] += blank_acc["gt_blank_box_total"]
            bo["hit"] += blank_acc["gt_blank_box_hit"]
            bo["correct"] += blank_acc["predicted_correct"]
            bo["total"] += blank_acc["predicted_total"]
            point_rate = (
                blank_acc["predicted_correct"] / blank_acc["predicted_total"]
                if blank_acc["predicted_total"] else 0.0
            )
            print(
                f"  [{stem} | Blank estimation] predicted "
                f"{blank_acc['predicted_correct']}/"
                f"{blank_acc['predicted_total']} correct"
                f" ({point_rate * 100:.2f}%); GT blank box hits "
                f"{blank_acc['gt_blank_box_hit']}/"
                f"{blank_acc['gt_blank_box_total']}"
            )
            rows.append({
                "drawing": stem,
                "mode": "Blank estimation",
                "html": results[modes[0]]["html"],
                "gt_total": blank_acc["gt_blank_box_total"],
                "hit": blank_acc["gt_blank_box_hit"],
                "hit_rate": (
                    blank_acc["gt_blank_box_hit"]
                    / blank_acc["gt_blank_box_total"]
                ),
                "match": blank_acc["predicted_correct"],
                "accuracy": point_rate,
                "accuracy_no_space": None,
                "accuracy_on_hit": None,
                "fuzzy_extra": "—",
                "extra": (
                    blank_acc["predicted_total"]
                    - blank_acc["predicted_correct"]
                ),
                "blank_accuracy": (
                    f'{blank_acc["predicted_correct"]}/'
                    f'{blank_acc["predicted_total"]}'
                ),
                "vlm_seconds": None,
            })

        refresh_outputs()

    # ---------- Overall summary (derived fields already computed by refresh_outputs) ----------
    index_path, json_path = refresh_outputs()
    for mode in modes:
        agg = overall[mode]
        va = vlm_agg[mode]
        proposed = va["proposed"]
        print(
            f"\n== {mode} == drawings {agg['drawings']}, GT {agg['gt_total']}, "
            f"text matches {agg['match']}, accuracy {agg['accuracy'] * 100:.2f}%"
            f" (incl. fuzzy {agg['fuzzy_accuracy'] * 100:.2f}%),"
            f" center hits {agg['hit_rate'] * 100:.1f}%"
        )
        if va["requests"]:
            print(
                f"   VLM: {va['requests']} requests, {va['generated_tokens']} tokens, "
                f"generate {va['generate_seconds']:.1f}s"
                f" (prefill {va['prefill_seconds']:.1f}s + decode {va['decode_seconds']:.1f}s),"
                f" draft {va['draft_seconds']:.1f}s, verify {va['verification_seconds']:.1f}s,"
                f" rollback {va['rollback_seconds']:.1f}s,"
                f" acceptance "
                f"{(va['accepted'] / proposed) if proposed else 0:.1%},"
                f" fallbacks {va['fallback_requests']}"
            )

    # ---------- Speculative decoding totals (only when enabled) ----------
    if spec_static:
        proposed = sum(vlm_agg[m]["proposed"] for m in modes)
        accepted = sum(vlm_agg[m]["accepted"] for m in modes)
        rate = accepted / proposed if proposed else 0.0
        heads_text = (
            f", active heads {spec_static['active_heads']}/"
            f"{spec_static['available_heads']}"
            if spec_static["active_heads"] else ""
        )
        print(
            f"== Speculative decoding == type {spec_static['method']}{heads_text}, "
            f"proposed {proposed}, accepted {accepted}, acceptance {rate:.1%}, "
            f"fallbacks {sum(vlm_agg[m]['fallback_requests'] for m in modes)}; "
            f"draft {sum(vlm_agg[m]['draft_seconds'] for m in modes):.1f}s, "
            f"verify {sum(vlm_agg[m]['verification_seconds'] for m in modes):.1f}s, "
            f"rollback {sum(vlm_agg[m]['rollback_seconds'] for m in modes):.1f}s"
        )

    print(f"\nSummary page: {index_path}")
    print(f"Results JSON: {json_path}")


if __name__ == "__main__":
    main()
