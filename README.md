# PMI-rec-V2

**English** | [简体中文](README.zh-CN.md)

An automatic **PMI (Product and Manufacturing Information) recognition pipeline for mechanical engineering drawings**, built on **oriented object detection (OBB) + orientation correction + a vision-language model (VLM)**.

Given a large-format engineering drawing (PNG/JPG, etc.), the pipeline automatically performs: frame segmentation → adaptive scaling → tiled detection → rotated-box merging → orientation correction → structured VLM recognition, with optional **blank dimension estimation**, and finally produces structured JSON plus an interactive highlighted HTML page.

## Demo

![demo](2023-2024-1-2187-demo.png)

*Interactive HTML result page: the drawing with highlighted detection boxes on the left (click a box to view its PMI-Analysis details), blank estimations and the full PMI entry list on the right, with zoom, pan and EN/中文 switching.*

## Features

- **Tiled detection on large drawings**: automatically derives a safe downscale factor from stroke width / smallest character size, runs inference on 1024×1024 tiles with overlap, and merges rotated boxes (OBB) across tiles with multiple worker processes — small targets on huge drawings are not lost.
- **15-class PMI rotated-box detection**: linear dimensions, diameter / radius, screw threads, angles, feature control frames (FCF), datum symbols, chamfers, surface roughness, welding / other annotations, etc. (see the class table below).
- **Two-stage orientation correction**: 4-class coarse correction (0°/90°/180°/270°) followed by 2-class fine correction (0°/180°), so every crop fed to the VLM is upright.
- **Structured VLM recognition**: powered by a fine-tuned Qwen vision-language model, with four prompt modes:
  - `PMI`: outputs the raw annotation text;
  - `PMI-Analysis`: outputs structured JSON (raw text + semantic description, e.g. FCF type, tolerance value, datum letters);
  - `PMI-patch` / `PMI-Analysis-patch`: packs small crops onto patch pages at original resolution for batched recognition, greatly reducing the number of requests.
- **Pluggable speculative decoding acceleration**: Medusa built in, with JetSpec / EAGLE3 / DSpark draft-head backends auto-registered — switching only requires a method name and a checkpoint path. Supports Medusa adaptive head pruning, draft top-K restriction, etc., with full draft / verification / rollback timing and acceptance-rate statistics.
- **Blank dimension estimation**: DSU (pic_dsu) block cutting plus VLM inference of blank annotation point positions, exported as an interactive linked HTML page.
- **Batch evaluation tool**: `detect_batch.py` evaluates a whole drawing folder against LabelMe-style GT in all four modes (center-hit, exact / no-space / fuzzy text matching, false-positive counts, per-stage VLM timing), and writes a summary `index.html` plus `detect_batch_results.json`.

## Pipeline

```
Raw drawing
  │
  ├─ 0. Load models (OBB / orientation ×2 / VLM; batch mode shares one instance)
  │
  ├─ 1. Frame segmentation (drawing_segment) → 01.segment_line / 02.segment_inner / 03.segment_outer
  │     Adaptive scaling (stroke / character constraints) → 04.resize_image (tile-grid preview)
  │     Tiled OBB inference + cross-tile merging → 05.cut_detect_show (optional debug)
  │     Box export + local crops                 → 06 result preview / results/outputs/
  │
  ├─ 1.1 (optional) DSU block rendering and transparent crops → 07.colorLabelImg / 08.rendered / results/cut_draw/
  │
  ├─ 2. Orientation correction: 4-class coarse → 2-class fine (crops rewritten in place)
  │
  ├─ 3. VLM batch recognition (patch packing + concurrent singles, optional speculative decoding)
  │     → results/pmi_results.json
  │
  └─ 4. (optional) Blank dimension estimation + PMI matching
        → results/blank_estimation_results.json
        → results/09.blank_estimation.html (interactive page)
```

## Repository Layout

```
PMI-rec-V2/
├── detect.py                      # Full pipeline for a single drawing (run directly in PyCharm)
├── detect_batch.py                # Batch detection + GT evaluation (four-mode comparison)
├── PMI_detect_lib/                # Core library
│   ├── __init__.py                # Unified exports; auto-registers jetspec/eagle3/dspark backends
│   ├── pmi_OBB_detect.pyd/.so     # OBB detection (compiled module, Windows/Linux)
│   ├── pic_dsu.pyd/.so            # DSU block cutting (compiled module, Windows/Linux)
│   ├── pmi_zero_detect.py         # Orientation correction (4-class / 2-class ONNX inference)
│   ├── auto_scale_drawing.py      # Stroke / character aware adaptive scaling
│   ├── vlm_pmi.py                 # VLM recognizer, patch packing, batch scheduling, timing stats
│   ├── speculative_decoding.py    # Speculative-decoding backend abstraction and registry factory
│   ├── medusa_runtime.py          # Medusa speculative-decoding runtime
│   ├── jetspec_runtime.py         # JetSpec draft-head runtime
│   ├── eagle3_runtime.py          # EAGLE3 draft-head runtime
│   ├── dspark_runtime.py          # DSpark draft-head runtime
│   ├── blank_estimation.py        # Blank dimension estimation
│   └── blank_estimation_html.py   # Interactive HTML result page generation
├── model/
│   └── models.txt                 # Model download link (Hugging Face collection)
└── 2023-2024-1-2187-demo.png      # Demo screenshot
```

## Requirements

- Python 3.9+ (`.pyd` is the Windows build, `.so` the Linux build — either one works)
- Dependencies: `opencv-python`, `numpy`, `Pillow`, `onnxruntime` (use `onnxruntime-gpu` for GPU inference), `torch`, `transformers`

```bash
pip install opencv-python numpy Pillow onnxruntime torch transformers
```

## Model Download

Model files are not included in the repository. Download them from the Hugging Face collection and place them under `model/`:

**<https://huggingface.co/collections/ZXWCAX/pmi-rec-v2>**

Required files (matching the default paths in the code):

| Path | Description |
| --- | --- |
| `model/1.PMI_OBB_v3.6.onnx` | PMI rotated-box detection model (15 classes, 1024×1024 input) |
| `model/2-1.PMI_zero_V1.2_n.onnx` | Orientation model, 4-class (0°/90°/180°/270°), 224×224 input |
| `model/2-2.LCnet-2_V1.0.onnx` | Orientation model, 2-class (0°/180°), 160×80 input |
| `model/Qwen3.5-2b-PMI/` | Fine-tuned Qwen VLM (PMI recognition) |
| `model/Qwen3.5-2b-PMI/*_final.pt` | Speculative-decoding draft-head checkpoints (e.g. `dspark_final.pt`) |

## Quick Start

### Single drawing

Edit the run parameters at the top of `detect.py`, then run it directly in PyCharm:

```python
providers = ["CPUExecutionProvider"]     # or ["CUDAExecutionProvider"]
raw_img_path = "test-100/img/2023-2024-1-62.png"
```

Common switches:

| Parameter | Description |
| --- | --- |
| `AUTO_SCALE` / `RESIZE_SCALE` | Automatic / manual scaling (auto mode derives a safe scale from stroke and character sizes) |
| `TILE_SIZE` / `TILE_OVERLAP` | Tile side length and overlap ratio (`MODEL_INPUT_SIZE` must match the ONNX input) |
| `SAVE_TILE_DEBUG` | Whether to export per-tile debug images |
| `ENABLE_VLM_PMI` | Master VLM switch; when off, only detection info is exported |
| `VLM_USE_ANALYSIS` | `False` = PMI raw-text mode; `True` = PMI-Analysis structured mode |
| `VLM_USE_PATCH` / `VLM_PATCH_MAX_SIZE` | Batch small crops on patch pages at original resolution |
| `VLM_SPECULATIVE_METHOD` | Speculative backend: `none` / `medusa` / `jetspec` / `eagle3` / `dspark` |
| `VLM_SPECULATIVE_CHECKPOINT` | Draft-head checkpoint for the selected backend |
| `VLM_MAX_WORKERS` | VLM concurrency; keep `1` with speculative decoding (requests are lock-guarded) |
| `ENABLE_BLANK_ESTIMATION` | Blank dimension estimation switch |

Output goes to `results/`:

```
results/
├── 01.segment_line.jpg            # Frame segmentation contour
├── 02.segment_inner.jpg           # Inner frame region (detection input)
├── 03.segment_outer.jpg           # Outer frame region
├── 04.resize_image.jpg            # Tile-grid preview
├── 05.cut_detect_show/            # Per-tile debug images (optional)
├── 06.*.jpg                       # Full-image detection preview
├── 07.colorLabelImg.png           # DSU color labels (when blank estimation is on)
├── 08.rendered.png                # DSU rendering
├── 09.blank_estimation.html       # Interactive result page (when blank estimation is on)
├── outputs/                       # Orientation-corrected detection crops (foldered by class)
├── cut_draw/                      # DSU transparent-background block crops
├── pmi_results.json               # All detections + VLM recognition results
└── blank_estimation_results.json  # Blank dimension estimation results
```

### Batch evaluation

Edit the "run parameters" section at the top of `detect_batch.py` and run it directly:

```python
DRAWING_DIR = "test-100/img"     # drawing image folder
GT_DIR      = "test-100/gt"      # LabelMe-style GT JSONs (named after the drawings)
HTML_DIR    = "results_batch"
MODE        = "all"              # all / PMI / PMI-Analysis / PMI-patch / PMI-Analysis-patch
DEVICE      = "cpu"              # cpu / cuda
```

Evaluation rule: a predicted box hits a GT when its center falls inside the GT polygon; the recognized text is then compared (exact / no-space / fuzzy tiers). Output:

- `results_batch/<drawing>_<mode>.html`: per-drawing, per-mode visualization pages;
- `results_batch/index.html`: overall accuracy summary table (EN/中文 switchable, with speculative-decoding stats);
- `results_batch/detect_batch_results.json`: full metrics and per-request timings.

### Standalone VLM recognition from the command line

```bash
python PMI_detect_lib/vlm_pmi.py \
    --image-dir "results/outputs" \
    --output "results/pmi_results.json" \
    --workers 4
# add --analysis for PMI-Analysis; add --no-patch to disable patch packing
```

Or call it on a single image in code:

```python
from PMI_detect_lib import predict_pmi

response = predict_pmi("results/outputs/12.PMI_ex_Muti/0.png")
print(response)
```

## Detection Classes

| Class | Meaning |
| --- | --- |
| `PMI_Line` | Linear dimension |
| `PMI_Line_group` | Dimension-line group (recorded only, never sent to the VLM) |
| `PMI_PMI_Line_zero_base` | Zero-baseline dimension |
| `PMI_Circle_diam` / `PMI_Circle_radius` / `PMI_Circle_screw` | Diameter / radius / screw thread |
| `PMI_Angle` | Angle |
| `PMI_FCF` / `PMI_FCF_base` | Feature control frame / datum symbol |
| `PMI_Chamfer` | Chamfer |
| `PMI_Rough` | Surface roughness |
| `PMI_ex` / `PMI_ex_Muti` | Single / multi-instance compound annotation (countersinks, square holes, etc.) |
| `PMI_ex_Visual_scale` / `PMI_ex_Others` | Visual-scale annotation / others |

The second-level symbol recognizer covers another 28 subclasses (tolerance types, roughness symbols, diameter / countersink / square-hole modifiers, etc.).

## Speculative Decoding Backends

All backends implement the unified `SpeculativeDecoder.generate` interface and register through `register_speculative_backend`, so switching is non-invasive:

| Backend | `VLM_SPECULATIVE_METHOD` | Notes |
| --- | --- | --- |
| Medusa | `"medusa"` | Built in; supports `active_heads` (first N heads), `draft_top_k`, adaptive head pruning |
| JetSpec | `"jetspec"` | Auto-registered; pair with `jetspec_final.pt` |
| EAGLE3 | `"eagle3"` | Auto-registered; accepts options such as `{"ttt_steps": 8}` |
| DSpark | `"dspark"` | Auto-registered; accepts `{"confidence_threshold": 0.5}` for confidence-based truncation |

Backend-specific options go into `VLM_BACKEND_OPTIONS`; see the header docs of each `*_runtime.py`. At the end of a run, the pipeline prints proposed / accepted draft tokens, acceptance rate, fallback count, and draft / verification / rollback timings.

## Notes

- `PMI_Line_group` boxes are only recorded — never cropped or sent to the VLM.
- Patch packing always keeps the original crop resolution; oversized crops automatically fall back to single-image prediction.
- Speculative-decoding requests are lock-guarded — keep `VLM_MAX_WORKERS` at `1`.
- The `test-100/` and `results_batch/` directories are managed with Git LFS.
