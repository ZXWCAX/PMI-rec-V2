import os

import cv2

import PMI_detect_lib
from PMI_detect_lib.auto_scale_drawing import (
    analyze as analyze_drawing_scale,
    ensure_min_long_side,
)
from PMI_detect_lib.pic_dsu import DEFAULT_SKIP_LABELS, process_pmi_blocks
from PMI_detect_lib.blank_estimation import BLANK_COORD_MAX, run_blank_estimation
from PMI_detect_lib.blank_estimation_html import write_blank_estimation_html


class_names = [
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

symbol_class_names_2 = {
    0: "PMI_Allowance_1",
    1: "PMI_Allowance_up",
    2: "PMI_Allowance_2",
    3: "PMI_FCF_Straight",
    4: "PMI_FCF_Flat",
    5: "PMI_FCF_Round",
    6: "PMI_FCF_Cylindricity",
    7: "PMI_FCF_Line_profile",
    8: "PMI_FCF_Surface_profile",
    9: "PMI_FCF_Parallelism",
    10: "PMI_FCF_Perpendicularity",
    11: "PMI_FCF_Inclination",
    12: "PMI_FCF_Location",
    13: "PMI_FCF_Concentricity",
    14: "PMI_FCF_Symmetry",
    15: "PMI_FCF_Roundness_runout",
    16: "PMI_FCF_Full_runout",
    17: "PMI_FCF_index",
    18: "PMI_FCF_base",
    19: "PMI_Rough_index",
    20: "PMI_Rough_ex",
    21: "PMI_Rough_Waste",
    22: "PMI_Rough_No_waste",
    23: "PMI_symbol_diam",
    24: "PMI_symbol_sink",
    25: "PMI_symbol_Vertical_countersink",
    26: "PMI_symbol_Angled_countersink",
    27: "PMI_symbol_Square",
}

# Large-drawing scaling and tiling.
AUTO_SCALE = True        # True=derive scale from stroke/character size; False=use RESIZE_SCALE.
RESIZE_SCALE = 1.0       # Only used when AUTO_SCALE=False.
REDUNDANCY = 0.2         # Larger safety margin -> less downscaling.
MIN_RESIZE_SCALE = 0.1   # Lower bound of the auto scale; raise it (e.g. 0.5) to shrink less.
MAX_RESIZE_SCALE = 1.0   # Upper bound of the auto scale; 1.0 means never upscale.
TILE_SIZE = 1024         # Tile side length in pixels of the scaled working image.
TILE_OVERLAP = 0.20      # Overlap ratio between adjacent tiles.
MODEL_INPUT_SIZE = 1024  # Must match the ONNX input; equal to TILE_SIZE avoids rescaling.
TILE_PREVIEW_MAX_SIDE = None  # None=save the tile grid at working size; set e.g. 4096 to compress.
SAVE_TILE_DEBUG = True   # Whether to export the per-tile detection images of step 05.
MERGE_WORKERS = 4        # Tile-merge processes; 1=serial, 2-4 recommended.
RESULT_PREVIEW_MAX_SIDE = None  # Max long side of the step-06 result image; None=original size.

# DSU block cutting reuses the OBB boxes directly, without reading detection_records or JSON.
CUT_DRAW_OUTPUT_PATH = "results/cut_draw/"
BLOCK_SKIP_LABELS = DEFAULT_SKIP_LABELS  # PMI_ex_Others and PMI_Line_group are not assigned.
BLOCK_MERGE_ORPHANS = False  # False=drop unassigned pixels; True=merge them as id=20000.
BLOCK_DILATE_SIZE = 15       # Mask dilation kernel before exporting transparent crops.
BLOCK_COLOR_SEED = 0         # Fixed colors and block IDs for reproducible runs.

# The VLM consumes orientation-corrected detection crops, not the step-05 debug images.
ENABLE_VLM_PMI = True          # Master VLM switch; False only exports detection info.
VLM_USE_ANALYSIS = True        # False=PMI; True=PMI-Analysis; both support speculative decoding.
VLM_USE_PATCH = True           # True=batch small crops on patch pages; oversized crops stay single.
VLM_PATCH_MAX_SIZE = 1024      # Patch square canvas side; e.g. 512, 768, 1024.
VLM_MAX_WORKERS = 1            # Keep 1 for speculative decoding; requests are lock-guarded.
VLM_MODEL_PATH = "model/Qwen3.5-2b-PMI"

# Speculative decoding backend: none=off; medusa=built-in; jetspec/eagle3/dspark
# are auto-registered by PMI_detect_lib, just switch the method and checkpoint.
VLM_SPECULATIVE_METHOD = "dspark"
VLM_SPECULATIVE_CHECKPOINT = "model/Qwen3.5-2b-PMI/dspark_final.pt"
# Medusa-only options (ignored by other backends):
# active_heads: 0=all heads in the checkpoint; N=use only the first N heads.
VLM_MEDUSA_ACTIVE_HEADS = 4
# draft_top_k: 0=draft over the full vocabulary; K=restrict drafts to the top-K tokens.
VLM_MEDUSA_DRAFT_TOP_K = 0
# Medusa-only adaptive head pruning: disable deep heads whose sliding-window
# acceptance rate drops below the threshold (greedy semantics unchanged).
VLM_MEDUSA_ADAPTIVE_HEADS = False
VLM_MEDUSA_ADAPTIVE_WINDOW = 32       # Verification cycles per evaluation window.
VLM_MEDUSA_ADAPTIVE_THRESHOLD = 0.3   # Prune a head when its acceptance rate falls below this.
VLM_MEDUSA_ADAPTIVE_MIN_HEADS = 1     # Minimum number of heads to keep.
VLM_MEDUSA_ADAPTIVE_PROBE_EVERY = 4   # Re-enable one head every N windows as a probe.
# Options for jetspec/eagle3/dspark, e.g. {"max_draft_tokens": 6},
# {"ttt_steps": 8} for eagle3, {"confidence_threshold": 0.5} for dspark;
# see the header docs of the corresponding *_runtime.py.
VLM_BACKEND_OPTIONS = {}


def build_speculative_options():
    """Assemble the options dict for the selected speculative backend."""
    options = dict(VLM_BACKEND_OPTIONS)
    if str(VLM_SPECULATIVE_METHOD).strip().lower() == "medusa":
        options.setdefault("active_heads", VLM_MEDUSA_ACTIVE_HEADS)
        options.setdefault("draft_top_k", VLM_MEDUSA_DRAFT_TOP_K)
        if VLM_MEDUSA_ADAPTIVE_HEADS:
            options.setdefault("adaptive_heads", True)
            options.setdefault("adaptive_window", VLM_MEDUSA_ADAPTIVE_WINDOW)
            options.setdefault("adaptive_threshold", VLM_MEDUSA_ADAPTIVE_THRESHOLD)
            options.setdefault("adaptive_min_heads", VLM_MEDUSA_ADAPTIVE_MIN_HEADS)
            options.setdefault("adaptive_probe_every", VLM_MEDUSA_ADAPTIVE_PROBE_EVERY)
    return options


VLM_SPECULATIVE_OPTIONS = build_speculative_options()
VLM_MAX_NEW_TOKENS = 10240
VLM_OUTPUT_PATH = "results/pmi_results.json"
VLM_CONTINUE_ON_ERROR = True   # True=record failures and continue; False=cancel on first failure.

# Run Blank estimation on every DSU block crop, sharing the VLM instance with PMI.
ENABLE_BLANK_ESTIMATION = False
BLANK_COORDINATE_MAX = BLANK_COORD_MAX
BLANK_OUTPUT_PATH = "results/blank_estimation_results.json"
BLANK_HTML_OUTPUT_PATH = "results/09.blank_estimation.html"
BLANK_CONTINUE_ON_ERROR = True


def clear_folder(folder_path):
    if not os.path.exists(folder_path):
        return
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        if os.path.isfile(file_path):
            os.remove(file_path)
        elif os.path.isdir(file_path):
            clear_folder(file_path)
            os.rmdir(file_path)


def print_speculative_stats(summary):
    """Print draft/verification/rollback stats when speculative decoding ran."""
    timing = summary.get("timing_summary")
    if not timing or not timing.get("speculative_requests"):
        return
    proposed = timing.get("proposed_draft_tokens") or 0
    accepted = timing.get("accepted_draft_tokens") or 0
    rate = accepted / proposed if proposed else 0.0
    print(
        f"Speculative decoding {summary.get('speculative_method')}: proposed {proposed}, "
        f"accepted {accepted} ({rate:.1%}), "
        f"fallbacks {timing.get('fallback_requests', 0)}; "
        f"draft {timing.get('draft_seconds', 0.0):.2f}s, "
        f"verify {timing.get('verification_seconds', 0.0):.2f}s, "
        f"rollback {timing.get('rollback_seconds', 0.0):.2f}s"
    )


if __name__ == "__main__":
    os.makedirs("results/", exist_ok=True)
    clear_folder("results/")
    os.makedirs(CUT_DRAW_OUTPUT_PATH, exist_ok=True)
    clear_folder(CUT_DRAW_OUTPUT_PATH)

    providers = ["CPUExecutionProvider"]
    # providers = ["CUDAExecutionProvider"]
    raw_img_path = "test-100/img/2023-2024-1-62.png"

    # 0. Instantiate detection and orientation models; no OCR model is loaded.
    pmi_obb_detect = PMI_detect_lib.ObbDetect(
        "model/1.PMI_OBB_v3.6.onnx", providers
    )
    print(
        "\033[33m 1.PMI-OBB available providers:",
        pmi_obb_detect.onnx_session.get_providers(),
        "\033[0m",
    )

    pmi_zero_detect_4 = PMI_detect_lib.zero_Detect(
        "model/2-1.PMI_zero_V1.2_n.onnx", providers
    )
    print(
        "\033[34m 2.1.PMI-ORI-4 available providers:",
        pmi_zero_detect_4.session.get_providers(),
        "\033[0m",
    )

    pmi_zero_detect_2 = PMI_detect_lib.zero_Detect(
        "model/2-2.LCnet-2_V1.0.onnx", providers
    )
    print(
        "\033[34m 2.2.PMI-ORI-2 available providers:",
        pmi_zero_detect_2.session.get_providers(),
        "\033[0m",
    )

    # 1. Streaming tiled OBB detection on large drawings.
    raw_img = pmi_obb_detect.read_img(raw_img_path)
    if raw_img is None:
        raise FileNotFoundError(f"读不到图片: {raw_img_path}")

    if AUTO_SCALE:
        original, features, constraints, resize_scale, output = analyze_drawing_scale(
            raw_img,
            redundancy=REDUNDANCY,
            min_scale=MIN_RESIZE_SCALE,
            max_scale=MAX_RESIZE_SCALE,
            min_long_side=MODEL_INPUT_SIZE,
        )
        print(f"Auto scale: thinnest stroke {features[0]:.2f} px, smallest char {features[1]:.1f} px")
        print(
            f"stroke constraint {constraints[0]:.3f}, char constraint {constraints[1]:.3f}, "
            f"applied scale {resize_scale:.3f}"
        )
        print(f"Working size: {output[0]} x {output[1]} px")
        base_scale = min(
            max(min(constraints), MIN_RESIZE_SCALE), MAX_RESIZE_SCALE
        )
        if resize_scale > base_scale + 1e-6:
            print(
                f"Min working size guard: {base_scale:.3f} -> {resize_scale:.3f}, "
                f"long side raised to {MODEL_INPUT_SIZE} px"
            )
        if resize_scale > min(constraints) + 1e-6:
            print("Warning: final scale exceeds the stroke/character safety recommendation; check small-target detection.")
    else:
        resize_scale, output = ensure_min_long_side(
            RESIZE_SCALE, raw_img.shape, MODEL_INPUT_SIZE
        )
        print(
            f"Manual scale: applied scale {resize_scale:.3f}, "
            f"working size {output[0]} x {output[1]} px"
        )

    inner_img, outer_img, contour = pmi_obb_detect.drawing_segment(raw_img)

    show_img = raw_img.copy()
    cv2.drawContours(show_img, [contour], -1, (0, 0, 255), 15)
    cv2.imwrite("results/01.segment_line.jpg", show_img)
    cv2.imwrite("results/02.segment_inner.jpg", inner_img)
    cv2.imwrite("results/03.segment_outer.jpg", outer_img)

    class_pmi_labels = [
        i for i, name in enumerate(class_names) if name != "PMI_Line_group"
    ]
    class_line_group_label = [class_names.index("PMI_Line_group")]
    labels_class = [class_pmi_labels]
    labels_areas = [class_line_group_label]

    # 04: export the actual tile grid; oversized drawings only compress the preview.
    tile_preview = pmi_obb_detect.draw_tile_grid(
        inner_img,
        tile_size=TILE_SIZE,
        overlap=TILE_OVERLAP,
        resize_scale=resize_scale,
        max_side=TILE_PREVIEW_MAX_SIDE,
    )
    cv2.imwrite("results/04.resize_image.jpg", tile_preview)

    boxes, output_areas = pmi_obb_detect.detect_large_image(
        inner_img,
        raw_img.shape,
        class_names,
        labels_class,
        labels_areas,
        tile_size=TILE_SIZE,
        overlap=TILE_OVERLAP,
        resize_scale=resize_scale,
        input_shape=(MODEL_INPUT_SIZE, MODEL_INPUT_SIZE),
        box_draw=SAVE_TILE_DEBUG,
        box_draw_path="results/05.cut_detect_show/",
        merge_workers=MERGE_WORKERS,
    )

    print("Exporting detection boxes, local crops and result preview...")
    detection_records = pmi_obb_detect.boxes_show(
        raw_img,
        boxes,
        class_names,
        raw_pic_show=True,
        raw_pic_show_path="results/",
        box_pic_cut=True,
        box_cut_path="results/outputs/",
        raw_preview_max_side=RESULT_PREVIEW_MAX_SIDE,
    )
    print("\033[33m 1.PMI-OBB Detection OK!\033[0m")

    # 1.1 Build DSU rendering and block crops from 02.segment_inner and the OBB boxes.
    block_crops = []
    block_shapes = []
    if ENABLE_BLANK_ESTIMATION:
        print("Generating 07.colorLabelImg, 08.rendered and results/cut_draw transparent crops...")
        block_result = process_pmi_blocks(
            inner_img,
            boxes,
            class_names,
            image_name=os.path.splitext(os.path.basename(raw_img_path))[0],
            color_output_path="results/07.colorLabelImg.png",
            render_output_path="results/08.rendered.png",
            crop_output_dir=CUT_DRAW_OUTPUT_PATH,
            skip_labels=BLOCK_SKIP_LABELS,
            merge_orphans=BLOCK_MERGE_ORPHANS,
            dilate_size=BLOCK_DILATE_SIZE,
            color_seed=BLOCK_COLOR_SEED,
        )
        assigned_shapes = sum(
            block_id >= 0 for block_id in block_result["shape_to_block"]
        )
        print(
            f"DSU block cutting done: {len(block_result['shapes'])} OBBs processed, "
            f"{assigned_shapes} matched to blocks, {len(block_result['crops'])} transparent crops exported."
        )
        block_crops = block_result["crops"]
        block_shapes = block_result["shapes"]
        del block_result
    else:
        print("Blank estimation disabled; skipping DSU block cutting.")

    # 2.1 PMI orientation correction (4-class).
    image_files = PMI_detect_lib.get_all_images_in_folder("results/outputs/")
    rotation_degrees_4 = {0: 0, 1: 180, 2: 270, 3: 90}
    for image_path in image_files:
        class_idx, _ = pmi_zero_detect_4.predict(
            img_file=image_path, input_size=(224, 224)
        )
        corrected_img = pmi_zero_detect_4.rotate_image_ccw(
            image_path, rotation_degrees_4[class_idx]
        )
        corrected_img.save(image_path)

    print("\033[34m 2.1.PMI-ORI-4 Detection OK!\033[0m")

    # 2.2 PMI orientation correction (2-class).
    image_files = PMI_detect_lib.get_all_images_in_folder("results/outputs/")
    rotation_degrees_2 = {0: 0, 1: 180}
    for image_path in image_files:
        class_idx, _ = pmi_zero_detect_2.predict(
            img_file=image_path, input_size=(160, 80)
        )
        corrected_img = pmi_zero_detect_2.rotate_image_ccw(
            image_path, rotation_degrees_2[class_idx]
        )
        corrected_img.save(image_path)

    print("\033[34m 2.2.PMI-ORI-2 Detection OK!\033[0m")
    print("Detection and orientation correction done.")

    # 3. Write all detections into one JSON; only non-group boxes go through the VLM.
    # Patch pages and oversized single images are predicted concurrently.
    print(f"Building JSON records for {len(detection_records)} detection boxes.")
    shared_recognizer = None
    if ENABLE_VLM_PMI or ENABLE_BLANK_ESTIMATION:
        shared_recognizer = PMI_detect_lib.PMIVLMRecognizer(
            model_path=VLM_MODEL_PATH,
            max_new_tokens=VLM_MAX_NEW_TOKENS,
            speculative_method=(
                VLM_SPECULATIVE_METHOD if ENABLE_VLM_PMI else "none"
            ),
            speculative_checkpoint=(
                VLM_SPECULATIVE_CHECKPOINT if ENABLE_VLM_PMI else None
            ),
            speculative_options=(
                VLM_SPECULATIVE_OPTIONS if ENABLE_VLM_PMI else {}
            ),
        )
    summary = PMI_detect_lib.run_pmi_batch(
        detection_records,
        recognizer=shared_recognizer,
        model_path=VLM_MODEL_PATH,
        output_path=VLM_OUTPUT_PATH,
        max_new_tokens=VLM_MAX_NEW_TOKENS,
        continue_on_error=VLM_CONTINUE_ON_ERROR,
        recognize=ENABLE_VLM_PMI,
        analysis=VLM_USE_ANALYSIS,
        use_patch=VLM_USE_PATCH,
        max_workers=VLM_MAX_WORKERS,
        patch_max_size=VLM_PATCH_MAX_SIZE,
        speculative_method=VLM_SPECULATIVE_METHOD,
        speculative_checkpoint=VLM_SPECULATIVE_CHECKPOINT,
        speculative_options=VLM_SPECULATIVE_OPTIONS,
    )
    if ENABLE_VLM_PMI:
        print(
            f"VLM-{summary['mode']} done: {summary['succeeded']} succeeded, "
            f"{summary['failed']} failed, {summary['prediction_requests']} requests in total."
        )
        print_speculative_stats(summary)
    else:
        print("VLM disabled; exporting detection info only.")
    print(f"Full detection and recognition results: {summary['output_path']}")

    # 4. Run Blank estimation on all DSU crops, then match PMI and export the HTML.
    if ENABLE_BLANK_ESTIMATION:
        print(f"Running Blank estimation on {len(block_crops)} block crops...")
        blank_summary = run_blank_estimation(
            block_crops,
            shared_recognizer,
            fallback_shapes=block_shapes,
            output_path=BLANK_OUTPUT_PATH,
            coord_max=BLANK_COORDINATE_MAX,
            continue_on_error=BLANK_CONTINUE_ON_ERROR,
        )
        blank_html_summary = write_blank_estimation_html(
            raw_img_path,
            boxes,
            class_names,
            detection_records,
            blank_summary,
            BLANK_HTML_OUTPUT_PATH,
        )
        print(
            f"Blank estimation done: {blank_summary['succeeded']} succeeded, "
            f"{blank_summary['failed']} failed, {blank_summary['annotation_count']} annotations, "
            f"{blank_summary['matched_count']} PMI matched."
        )
        print(f"Blank estimation results: {BLANK_OUTPUT_PATH}")
        print(f"Interactive highlight page: {blank_html_summary['output_path']}")
