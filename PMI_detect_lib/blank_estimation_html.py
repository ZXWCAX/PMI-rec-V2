# -*- coding: utf-8 -*-
"""Build a self-contained HTML page with Blank estimation green highlights
and red star markers."""

import base64
import html as html_mod
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


Image.MAX_IMAGE_PIXELS = None
PALETTE = [
    (230, 25, 75), (60, 180, 75), (255, 200, 25), (0, 130, 200),
    (245, 130, 48), (145, 30, 180), (70, 200, 200), (240, 50, 230),
    (190, 220, 40), (250, 150, 150), (0, 128, 128), (200, 160, 255),
    (170, 110, 40), (255, 240, 170), (150, 30, 30),
]


def _class_rgb(label, class_names):
    try:
        index = list(class_names).index(label)
    except ValueError:
        return 128, 128, 128
    return PALETTE[index % len(PALETTE)]


def _fill(rgb):
    return f"rgba({rgb[0]},{rgb[1]},{rgb[2]},0.28)"


def _stroke(rgb):
    return f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"


def _raw_text_of(pmi):
    if isinstance(pmi, dict):
        raw = pmi.get("Raw text")
        if isinstance(raw, list):
            return [str(value) for value in raw]
        if isinstance(raw, str):
            return [raw]
    return []


def _image_base64(image_path):
    with Image.open(image_path) as opened:
        image_width, image_height = opened.size
        image_format = (opened.format or "PNG").upper()
        image_format = "JPEG" if image_format in ("JPG", "JPEG") else "PNG"
        image = opened.convert("RGB") if image_format == "JPEG" else opened.copy()
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    mime = "image/jpeg" if image_format == "JPEG" else "image/png"
    return encoded, mime, image_width, image_height


def _response_to_pmi(record):
    """Extract the reference HTML's PMI-analysis content from
    detection_record.response only."""
    response = record.get("response")
    mode = str(record.get("mode") or "")

    # Real pmi_results.json Analysis / Analysis-patch responses already arrive
    # as {"Raw text": [...], "Description": {...}}; keep the whole dict as-is.
    if isinstance(response, dict):
        return response
    if response is None:
        return {}
    text = str(response).strip()
    if not text:
        return {}
    if mode in ("PMI-Analysis", "PMI-Analysis-patch"):
        # The normal pipeline passes a dict; this branch only tolerates legacy
        # results hand-assembled into a JSON string.
        try:
            parsed = json.loads(text)
        except (TypeError, ValueError):
            parsed = None
        if isinstance(parsed, dict):
            return parsed
    # Plain PMI / PMI-patch text is shown as a Raw text list, keeping inner blank lines.
    return {"Raw text": text.splitlines()}


def _pmi_items(boxes, class_names, detection_records, image_width, image_height):
    records = {
        int(record.get("index", index)): record
        for index, record in enumerate(detection_records or [])
    }
    items = []
    polygon_tags = []
    box_to_item = {}
    for box_index, box in enumerate(np.asarray(boxes).reshape(-1, 7)):
        class_id = int(box[5])
        label = str(class_names[class_id])
        if label == "PMI_Line_group":
            continue
        rotated = (
            (float(box[0] * image_width), float(box[1] * image_height)),
            (float(box[2] * image_width), float(box[3] * image_height)),
            float(box[6]),
        )
        polygon = cv2.boxPoints(rotated)
        points = [[float(x), float(y)] for x, y in polygon]
        record = records.get(box_index, {})
        pmi = _response_to_pmi(record)
        mode = str(record.get("mode") or "")
        show_analysis = mode in ("PMI-Analysis", "PMI-Analysis-patch")
        item_index = len(items)
        items.append({
            "box_index": box_index,
            "label": label,
            "raw": _raw_text_of(pmi),
            "pmi": pmi,
            "show_analysis": show_analysis,
            "status": record.get("status"),
        })
        box_to_item[box_index] = item_index
        rgb = _class_rgb(label, class_names)
        coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        polygon_tags.append(
            f'<polygon id="poly-{item_index}" data-idx="{item_index}" '
            f'points="{coords}" fill="{_fill(rgb)}" stroke="{_stroke(rgb)}" '
            f'stroke-width="6"/>'
        )
    return items, polygon_tags, box_to_item


def _blank_overlays(blank_payload, box_to_item, image_width, image_height):
    blank_items = []
    groups = {}
    for crop_result in (blank_payload or {}).get("results", []):
        for annotation in crop_result.get("annotations", []):
            match = annotation.get("match")
            box_index = match.get("box_index") if match else None
            item_index = box_to_item.get(box_index, -1)
            blank_index = len(blank_items)
            blank_items.append({
                "value": annotation.get("value", ""),
                "block_id": crop_result.get("block_id"),
                "crop_path": crop_result.get("crop_path"),
                "crop_position": annotation.get("crop_position"),
                "image_position": annotation.get("image_position"),
                "box_index": box_index,
                "item_index": item_index,
                "match_label": match.get("label") if match else None,
            })
            if not match:
                continue
            polygon = np.asarray(match.get("polygon"), dtype=np.float32)
            if polygon.ndim != 2 or polygon.shape[0] < 3:
                continue
            key = box_index if box_index is not None else f"polygon-{blank_index}"
            if key not in groups:
                groups[key] = {"polygon": polygon, "labels": []}
            groups[key]["labels"].append(annotation.get("value", ""))

    max_side = max(image_width, image_height)
    font_size = max(18, min(48, int(round(max_side / 150.0))))
    stroke_width = max(6, min(14, int(round(max_side / 600.0))))
    tags = []
    for group in groups.values():
        polygon = group["polygon"]
        coords = " ".join(f"{float(x):.2f},{float(y):.2f}" for x, y in polygon)
        tags.append(
            f'<polygon class="blank-polygon" points="{coords}" '
            f'fill="rgba(0,200,83,0.12)" stroke="#00c853" '
            f'stroke-width="{stroke_width}"/>'
        )
        min_x, min_y = polygon.min(axis=0)
        label_x = min(max(0.0, float(min_x)), max(0.0, image_width - 100))
        base_y = float(min_y) - stroke_width - 8
        for stack, value in enumerate(group["labels"]):
            label_y = max(font_size + 4.0, base_y - stack * (font_size + 7))
            tags.append(
                f'<text class="blank-label" x="{label_x:.2f}" y="{label_y:.2f}" '
                f'font-size="{font_size}" font-weight="700" '
                f'font-family="Microsoft YaHei,Arial,sans-serif" '
                f'stroke="white" stroke-width="5" paint-order="stroke fill" '
                f'stroke-linejoin="round">'
                f'<tspan fill="#e53935">★</tspan>'
                f'<tspan fill="#087f23"> {html_mod.escape(str(value))}</tspan></text>'
            )
    return blank_items, tags


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>%%TITLE%%</title>
<style>
  html, body { height: 100%; margin: 0; font-family: "Microsoft YaHei", sans-serif; }
  body { display: flex; background: #1e1e1e; overflow: hidden; }
  #main { flex: 1; display: flex; flex-direction: column; min-width: 0; }
  #toolbar { height: 36px; line-height: 36px; padding: 0 12px; background: #2d2d2d;
    color: #ddd; font-size: 13px; user-select: none; }
  #toolbar b { color: #fff; } #zoominfo { color: #7fd4ff; margin-left: 16px; }
  #ctrlhint { float: right; color: #999; }
  #viewport { flex: 1; overflow: hidden; position: relative; cursor: grab; background: #111; }
  #viewport.grabbing { cursor: grabbing; } #canvas { transform-origin: 0 0; }
  svg { display: block; } polygon { cursor: pointer; transition: filter 0.1s; }
  polygon:hover { filter: brightness(1.35); }
  polygon.active { stroke-width: 14; filter: brightness(1.5) saturate(1.4); }
  .blank-polygon, .blank-label { pointer-events: none; }
  #tip { display: none; position: fixed; z-index: 99; max-width: 520px; max-height: 65vh;
    overflow: auto; background: rgba(255,255,255,0.97); border: 1px solid #888;
    border-radius: 6px; padding: 10px 12px; font-size: 14px; line-height: 1.5;
    box-shadow: 0 4px 18px rgba(0,0,0,0.6); color: #222; }
  #tip pre { margin: 6px 0 0; font-size: 12px; background: #f4f4f4; padding: 6px;
    border-radius: 4px; white-space: pre-wrap; word-break: break-all; max-height: 30vh; overflow: auto; }
  #sidebar { width: 370px; background: #252526; color: #ddd; display: flex;
    flex-direction: column; border-left: 1px solid #111; }
  .sidehead { padding: 8px 12px; font-size: 14px; background: #2d2d2d;
    border-bottom: 1px solid #111; user-select: none; }
  #blankentries { list-style: none; margin: 0; padding: 6px; overflow-y: auto; max-height: 35%; }
  #entries { list-style: none; margin: 0; padding: 6px; overflow-y: auto; flex: 1; }
  #entries li, #blankentries li { padding: 6px 8px; margin-bottom: 4px; border-radius: 5px;
    background: #2f2f31; font-size: 13px; cursor: pointer; line-height: 1.5; }
  #entries li:hover, #blankentries li:hover { background: #3a3a3d; }
  #entries li.active, #blankentries li.active { background: #094771; color: #fff; }
  #blankentries li { border-left: 5px solid #00c853; }
  #blankentries .star { color: #ff5252; font-size: 18px; font-weight: 700; margin-right: 4px; }
  #blankentries .blank-value { color: #69f0ae; font-weight: 700; }
  #blankentries .meta, #entries .raw { display: block; margin-top: 2px; color: #aaa;
    word-break: break-all; font-size: 12px; }
  #entries .raw { color: #9cdcfe; font-size: 13px; }
  #entries .idx { color: #888; margin-right: 6px; }
  #entries .chip { display: inline-block; width: 12px; height: 12px; border-radius: 3px;
    margin-right: 6px; vertical-align: -1px; }
</style>
</head>
<body>
<div id="main">
  <div id="toolbar"><b>%%TITLE%%</b><span id="mainhint"></span>
    <span id="zoominfo">100%</span>
    <select id="langsel" style="margin-left:14px;background:#3a3a3d;color:#ddd;border:1px solid #555;border-radius:4px;height:24px;">
      <option value="en">EN</option><option value="zh">中文</option>
    </select>
    <span id="ctrlhint"></span>
  </div>
  <div id="viewport"><div id="canvas">%%SVG%%</div></div>
</div>
<aside id="sidebar">
  <div id="blanksidehead" class="sidehead"></div>
  <ul id="blankentries">%%BLANKENTRIES%%</ul>
  <div id="sidehead" class="sidehead"></div>
  <ul id="entries">%%ENTRIES%%</ul>
</aside>
<div id="tip"></div>
<script>
var ITEMS = %%ITEMS%%;
var BLANK_ITEMS = %%BLANKITEMS%%;
var LANGS = {
  en: {
    mainhint: ' (%%COUNT%% PMI items · %%BLANKCOUNT%% Blank estimations · click a rectangle to view PMI-analysis)',
    ctrl: 'Ctrl+wheel: zoom · drag: pan · double-click: reset (fit window)',
    blankhead: 'Blank estimation (%%BLANKCOUNT%%)',
    sidehead: 'PMI entries (%%COUNT%%)',
    noraw: '(No Raw text)',
    nopmi: '(No PMI-analysis content)',
    match: 'Match',
    unmatched: 'Unmatched',
    block: 'DSU block',
    imagePosition: 'Image position'
  },
  zh: {
    mainhint: '（%%COUNT%% 个 PMI 项 · %%BLANKCOUNT%% 条毛坯估计 · 点击矩形框查看 PMI-analysis）',
    ctrl: 'Ctrl+滚轮 缩放 · 拖拽平移 · 双击复位（适配窗口）',
    blankhead: 'Blank estimation（%%BLANKCOUNT%%）',
    sidehead: 'PMI 条目列表（%%COUNT%%）',
    noraw: '(无 Raw text)',
    nopmi: '(无 PMI-analysis 内容)',
    match: '匹配',
    unmatched: '未匹配',
    block: 'DSU 块',
    imagePosition: '原图坐标'
  }
};
var lang = 'en';
var tipState = null;
function applyLang() {
  var L = LANGS[lang];
  document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
  document.getElementById('mainhint').textContent = L.mainhint
    .replace('%%COUNT%%', ITEMS.length).replace('%%BLANKCOUNT%%', BLANK_ITEMS.length);
  document.getElementById('ctrlhint').textContent = L.ctrl;
  document.getElementById('blanksidehead').textContent = L.blankhead
    .replace('%%BLANKCOUNT%%', BLANK_ITEMS.length);
  document.getElementById('sidehead').textContent = L.sidehead
    .replace('%%COUNT%%', ITEMS.length);
  var nr = document.querySelectorAll('.noraw');
  for (var i = 0; i < nr.length; i++) nr[i].textContent = L.noraw;
  var metas = document.querySelectorAll('.blank-meta');
  for (var j = 0; j < metas.length; j++) {
    var meta = metas[j];
    var label = meta.getAttribute('data-label') || L.unmatched;
    meta.textContent = L.block + ' ' + (meta.getAttribute('data-block') || '—') +
      ' · ' + label + ' · ' + L.imagePosition + ' ' + meta.getAttribute('data-position');
  }
  document.getElementById('langsel').value = lang;
  if (tipState) renderTip();
}
document.getElementById('langsel').addEventListener('change', function () {
  lang = this.value;
  applyLang();
});
var tip = document.getElementById('tip');
var viewport = document.getElementById('viewport');
var canvas = document.getElementById('canvas');
var zoominfo = document.getElementById('zoominfo');
var IMG_W = %%IMGW%%, IMG_H = %%IMGH%%;
var scale = 1, tx = 0, ty = 0, fitScale = 1;
var dragging = false, moved = false, sx = 0, sy = 0, stx = 0, sty = 0;
var suppressClick = false;
function applyView() {
  canvas.style.transform = 'translate(' + tx + 'px,' + ty + 'px) scale(' + scale + ')';
  zoominfo.textContent = Math.round(scale / fitScale * 100) + '%';
}
function fitView() {
  var vw = viewport.clientWidth, vh = viewport.clientHeight;
  fitScale = Math.min(vw / IMG_W, vh / IMG_H); scale = fitScale;
  tx = (vw - IMG_W * scale) / 2; ty = (vh - IMG_H * scale) / 2; applyView();
}
window.addEventListener('resize', fitView);
function escapeHtml(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }
function clampTip(x, y, w, h) {
  if (x + w > window.innerWidth) x = x - w - 20;
  if (y + h > window.innerHeight) y = y - h - 20;
  return [Math.max(4, x), Math.max(42, y)];
}
function clearActive() {
  var active = document.querySelectorAll('.active');
  for (var i = 0; i < active.length; i++) active[i].classList.remove('active');
}
function select(idx) {
  clearActive();
  var poly = document.getElementById('poly-' + idx);
  var li = document.getElementById('entry-' + idx);
  if (poly) poly.classList.add('active');
  if (li) { li.classList.add('active'); li.scrollIntoView({block: 'nearest'}); }
}
function centerOn(poly) {
  var bb = poly.getBBox(), cx = bb.x + bb.width / 2, cy = bb.y + bb.height / 2;
  var vw = viewport.clientWidth, vh = viewport.clientHeight;
  var want = Math.min(vw * 0.45 / Math.max(bb.width, 1), vh * 0.45 / Math.max(bb.height, 1));
  scale = Math.max(fitScale, Math.min(want, fitScale * 12));
  tx = vw / 2 - cx * scale; ty = vh / 2 - cy * scale; applyView();
  return [cx * scale + tx, cy * scale + ty, bb];
}
function renderTip() {
  if (!tipState) return;
  var L = LANGS[lang];
  var item = tipState.item;
  if (tipState.kind === 'blank') {
    tip.innerHTML = '<div style="font-size:20px;"><span style="color:#e53935;">★</span> ' +
      '<b style="color:#087f23;">' + escapeHtml(item.value) + '</b></div>' +
      '<div style="margin-top:6px;">' + escapeHtml(L.match) + '：' +
      escapeHtml(item.match_label || L.unmatched) + '　' + escapeHtml(L.block) + '：' +
      escapeHtml(item.block_id) + '</div>' +
      '<pre>' + escapeHtml(JSON.stringify(item, null, 2)) + '</pre>';
  } else {
    var raw = item.raw && item.raw.length ? item.raw.join('\\n') : L.noraw;
    var analysisHtml = '';
    if (item.show_analysis) {
      var hasPmi = item.pmi && Object.keys(item.pmi).length > 0;
      var pmiJson = hasPmi ? JSON.stringify(item.pmi, null, 2) : L.nopmi;
      analysisHtml = '<pre>' + escapeHtml(pmiJson) + '</pre>';
    }
    // PMI / PMI-patch shows plain text only; no wrapped Raw text JSON.
    tip.innerHTML = '<b>[' + escapeHtml(item.label) + ']</b>' +
      '<div style="margin-top:4px;color:#0b6cad;white-space:pre-wrap;">' + escapeHtml(raw) + '</div>' +
      analysisHtml;
  }
  tip.style.display = 'block';
  var pos = clampTip(tipState.x + 16, tipState.y + 16, tip.offsetWidth, tip.offsetHeight);
  tip.style.left = pos[0] + 'px'; tip.style.top = pos[1] + 'px';
}
function showTip(clientX, clientY, item) {
  tipState = {kind: 'pmi', item: item, x: clientX, y: clientY};
  renderTip();
}
function showBlankTip(clientX, clientY, item) {
  tipState = {kind: 'blank', item: item, x: clientX, y: clientY};
  renderTip();
}
function hideTip() {
  tip.style.display = 'none';
  tipState = null;
}
function jumpTo(idx) {
  select(idx); var poly = document.getElementById('poly-' + idx); if (!poly) return;
  var view = centerOn(poly);
  showTip(view[0] + view[2].width * scale / 2 + 12, view[1], ITEMS[idx]);
}
function jumpToBlank(idx) {
  var item = BLANK_ITEMS[idx];
  var li = document.getElementById('blank-entry-' + idx);
  if (li) { clearActive(); li.classList.add('active'); }
  if (item.item_index < 0) { showBlankTip(window.innerWidth - 400, 60, item); return; }
  var poly = document.getElementById('poly-' + item.item_index); if (!poly) return;
  select(item.item_index); if (li) li.classList.add('active');
  var view = centerOn(poly);
  showBlankTip(view[0] + view[2].width * scale / 2 + 12, view[1], item);
}
viewport.addEventListener('wheel', function(e) {
  if (!e.ctrlKey) return; e.preventDefault();
  var rect = viewport.getBoundingClientRect();
  var mx = e.clientX - rect.left, my = e.clientY - rect.top;
  var factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
  var ns = Math.min(fitScale * 40, Math.max(fitScale * 0.2, scale * factor));
  tx = mx - (mx - tx) * ns / scale; ty = my - (my - ty) * ns / scale; scale = ns; applyView();
}, {passive: false});
viewport.addEventListener('mousedown', function(e) {
  dragging = true; moved = false; sx = e.clientX; sy = e.clientY; stx = tx; sty = ty;
  viewport.classList.add('grabbing');
});
window.addEventListener('mousemove', function(e) {
  if (!dragging) return;
  if (!moved && Math.abs(e.clientX - sx) + Math.abs(e.clientY - sy) < 4) return;
  moved = true; tx = stx + e.clientX - sx; ty = sty + e.clientY - sy; applyView();
});
window.addEventListener('mouseup', function() {
  if (dragging && moved) suppressClick = true; dragging = false; viewport.classList.remove('grabbing');
});
viewport.addEventListener('dblclick', fitView);
document.addEventListener('click', function(e) {
  if (suppressClick) { suppressClick = false; return; }
  var target = e.target;
  if (target && target.closest && target.closest('#tip')) return;
  var blank = target && target.closest ? target.closest('li.blank-entry') : null;
  if (blank) { jumpToBlank(parseInt(blank.getAttribute('data-blank-idx'), 10)); return; }
  var poly = target && target.closest ? target.closest('polygon[data-idx]') : null;
  if (poly) { var idx = parseInt(poly.getAttribute('data-idx'), 10); select(idx); showTip(e.clientX, e.clientY, ITEMS[idx]); return; }
  var li = target && target.closest ? target.closest('li.entry') : null;
  if (li) { jumpTo(parseInt(li.getAttribute('data-idx'), 10)); return; }
  hideTip(); clearActive();
});
applyLang();
fitView();
</script>
</body>
</html>
"""


def write_blank_estimation_html(
    image_path,
    boxes,
    class_names,
    detection_records,
    blank_payload,
    output_path,
):
    """Write a single-file HTML with the original image, PMI details, green
    match boxes and red ★ blank values."""
    image_path = Path(image_path)
    encoded, mime, image_width, image_height = _image_base64(image_path)
    items, polygon_tags, box_to_item = _pmi_items(
        boxes, class_names, detection_records, image_width, image_height,
    )
    blank_items, blank_tags = _blank_overlays(
        blank_payload, box_to_item, image_width, image_height,
    )

    entries = []
    for index, item in enumerate(items):
        rgb = _class_rgb(item["label"], class_names)
        raw = "<br>".join(html_mod.escape(value) for value in item["raw"])
        raw_display = raw or '<i class="noraw"></i>'
        entries.append(
            f'<li class="entry" id="entry-{index}" data-idx="{index}">'
            f'<span class="idx">#{index + 1}</span>'
            f'<span class="chip" style="background:{_fill(rgb)};border:2px solid {_stroke(rgb)};"></span>'
            f'{html_mod.escape(item["label"])}<span class="raw">{raw_display}</span></li>'
        )
    blank_entries = []
    for index, item in enumerate(blank_items):
        position = json.dumps(item["image_position"], ensure_ascii=False)
        block_id = "" if item["block_id"] is None else str(item["block_id"])
        match_label = item["match_label"] or ""
        blank_entries.append(
            f'<li class="blank-entry" id="blank-entry-{index}" data-blank-idx="{index}">'
            f'<span class="star">★</span><span class="blank-value">'
            f'{html_mod.escape(str(item["value"]))}</span>'
            f'<span class="meta blank-meta" data-block="{html_mod.escape(block_id)}" '
            f'data-label="{html_mod.escape(match_label)}" '
            f'data-position="{html_mod.escape(position)}"></span></li>'
        )

    svg = (
        f'<svg viewBox="0 0 {image_width} {image_height}" width="{image_width}" '
        f'height="{image_height}" xmlns="http://www.w3.org/2000/svg">'
        f'<image href="data:{mime};base64,{encoded}" width="{image_width}" height="{image_height}"/>'
        + "".join(polygon_tags) + "".join(blank_tags) + "</svg>"
    )
    items_js = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    blank_js = json.dumps(blank_items, ensure_ascii=False).replace("</", "<\\/")
    title = html_mod.escape(image_path.name + " · Blank estimation")
    html_text = (
        HTML_TEMPLATE.replace("%%TITLE%%", title)
        .replace("%%COUNT%%", str(len(items)))
        .replace("%%BLANKCOUNT%%", str(len(blank_items)))
        .replace("%%IMGW%%", str(image_width))
        .replace("%%IMGH%%", str(image_height))
        .replace("%%SVG%%", svg)
        .replace("%%ENTRIES%%", "".join(entries))
        .replace("%%BLANKENTRIES%%", "".join(blank_entries))
        .replace("%%ITEMS%%", items_js)
        .replace("%%BLANKITEMS%%", blank_js)
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_text, encoding="utf-8")
    return {
        "output_path": str(output_path),
        "pmi_count": len(items),
        "blank_count": len(blank_items),
        "highlight_count": sum(
            annotation.get("match") is not None
            for result in (blank_payload or {}).get("results", [])
            for annotation in result.get("annotations", [])
        ),
    }


__all__ = ["write_blank_estimation_html"]
