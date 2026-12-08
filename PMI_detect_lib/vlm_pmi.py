# -*- coding: utf-8 -*-
"""
Batch PMI / PMI-Analysis recognition with a Qwen VLM.

Two mutually exclusive recognition modes:
- PMI: [PMI] for single images, [PMI-patch] for patch pages.
- PMI-Analysis: [PMI-Analysis] for single images, [PMI-Analysis-patch] for
  patch pages; the response is stored as the parsed JSON value.

With patching enabled, small crops that fit the given square canvas are packed
at original resolution, with their index written in the black strip below each
image; crops that do not fit are still predicted one by one. The model loads
once and patch pages / single-image tasks run concurrently on a thread pool.

Single-image usage:
    from PMI_detect_lib import predict_pmi
    response = predict_pmi("results/outputs/12.PMI_ex_Muti/0.png")

Batch usage:
    summary = run_pmi_batch(
        detection_records,
        output_path="results/pmi_results.json",
        analysis=False,
        use_patch=True,
        max_workers=4,
    )

Command line:
    python PMI_detect_lib/vlm_pmi.py --image-dir "results/outputs" \
        --output "results/pmi_results.json" --workers 4
    # add --analysis for PMI-Analysis; add --no-patch to disable patching.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import threading
import time


DEFAULT_MODEL_PATH = "./Qwen-4b-PMI"
DEFAULT_MAX_NEW_TOKENS = 10240
PMI_PROMPT = "<image>[PMI]"
PMI_ANALYSIS_PROMPT = "<image>[PMI-Analysis]"
PMI_PATCH_PROMPT = "<image>[PMI-patch]"
PMI_ANALYSIS_PATCH_PROMPT = "<image>[PMI-Analysis-patch]"
PROMPT_BY_MODE = {
    "PMI": PMI_PROMPT,
    "PMI-Analysis": PMI_ANALYSIS_PROMPT,
    "PMI-patch": PMI_PATCH_PROMPT,
    "PMI-Analysis-patch": PMI_ANALYSIS_PATCH_PROMPT,
}
SPECULATIVE_PROMPTS = frozenset(PROMPT_BY_MODE.values())
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

PATCH_CANVAS_MAX = 1024
PATCH_NUM_STRIP_H = 20
PATCH_GAP = 4
PATCH_MARGIN = 2
GREEN = "\033[32m"
COLOR_RESET = "\033[0m"


def _speculative_runtime():
    """Unified backend entry point; works both as a package import and when
    this file is run directly."""
    try:
        from . import speculative_decoding
    except ImportError:
        import speculative_decoding
    return speculative_decoding


def is_speculative_prompt(prompt):
    """The four built-in PMI prompts share the same backend; custom prompts
    fall back to plain greedy decoding."""
    return prompt in SPECULATIVE_PROMPTS


__all__ = [
    "DEFAULT_MODEL_PATH", "DEFAULT_MAX_NEW_TOKENS",
    "PMI_PROMPT", "PMI_ANALYSIS_PROMPT",
    "PMI_PATCH_PROMPT", "PMI_ANALYSIS_PATCH_PROMPT",
    "PROMPT_BY_MODE", "SPECULATIVE_PROMPTS", "is_speculative_prompt",
    "PMIVLMRecognizer", "predict_pmi", "run_pmi_batch",
    "strip_thinking", "parse_json_response",
]


def strip_thinking(response: str) -> str:
    """Remove any thinking content and keep the final answer."""
    end_tags = [
        "<|end_of_thinking|>", "<|/thought|>", "<|end_of_thought|>",
    ]
    for tag in end_tags:
        if tag in response:
            return response.rsplit(tag, 1)[-1].strip()

    lines = [line.strip() for line in response.splitlines() if line.strip()]
    if not lines:
        return response.strip()
    if lines[0].startswith("[") or lines[0].startswith("{"):
        return response.strip()

    answer_lines = []
    for line in reversed(lines):
        if re.search(r"<[^>]+>|[\u4e00-\u9fff]|\d", line):
            answer_lines.append(line)
        elif answer_lines:
            break
    if answer_lines:
        return "\n".join(reversed(answer_lines))
    return response.strip()


def parse_json_response(response):
    """Parse the JSON in a model answer, tolerating code fences, indented JSON
    and surrounding prose."""
    if not isinstance(response, str):
        raise TypeError("模型回答必须是字符串")

    # Never run strip_thinking on multi-line JSON first; it might keep only
    # the lines containing digits.
    candidates = [response.strip()]
    fenced = re.search(
        r"```(?:json)?\s*(.*?)\s*```", response,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fenced:
        candidates.insert(0, fenced.group(1).strip())
    cleaned = strip_thinking(response).strip()
    if cleaned not in candidates:
        candidates.append(cleaned)

    direct_error = None
    decoder = json.JSONDecoder()
    for text in candidates:
        if not text:
            continue
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            direct_error = exc
        for start, char in enumerate(text):
            if char not in "[{":
                continue
            try:
                value, _ = decoder.raw_decode(text[start:])
                return value
            except json.JSONDecodeError:
                continue
    message = "空回答" if direct_error is None else direct_error.msg
    raise ValueError(f"模型回答不是有效 JSON: {message}")


class PMIVLMRecognizer:
    """Local Qwen VLM recognizer; one model instance shared across all tasks."""

    def __init__(self, model_path=DEFAULT_MODEL_PATH,
                 max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
                 torch_dtype="bfloat16", device_map="auto",
                 use_medusa=False, medusa_checkpoint=None, medusa_draft_top_k=0,
                 medusa_active_heads=0, speculative_method=None,
                 speculative_checkpoint=None, speculative_options=None):
        self.model_path = os.fspath(model_path)
        self.max_new_tokens = int(max_new_tokens)
        self.torch_dtype = torch_dtype
        self.device_map = device_map

        # The legacy use_medusa arguments still work; new code should prefer
        # the generic method/options.
        method = speculative_method or ("medusa" if use_medusa else "none")
        normalized_method = str(method).strip().lower().replace("_", "").replace("-", "")
        self.speculative_method = normalized_method
        self.speculative_enabled = normalized_method not in ("", "none", "greedy")
        checkpoint = (
            speculative_checkpoint if speculative_checkpoint is not None
            else medusa_checkpoint
        )
        self.speculative_checkpoint = (
            os.fspath(checkpoint) if checkpoint else None
        )
        self.speculative_options = dict(speculative_options or {})
        if normalized_method == "medusa":
            self.speculative_options.setdefault("draft_top_k", medusa_draft_top_k)
            self.speculative_options.setdefault("active_heads", medusa_active_heads)
        self.use_medusa = self.speculative_enabled and normalized_method == "medusa"
        self.medusa_checkpoint = self.speculative_checkpoint
        self.medusa_draft_top_k = int(self.speculative_options.get("draft_top_k", 0))
        self.medusa_active_heads = int(self.speculative_options.get("active_heads", 0))

        self.processor = None
        self.model = None
        self.speculative_decoder = None
        self.speculative_load_error = None
        self.speculative_runtime_error = None
        self._speculative_load_attempted = False
        self._generate_lock = threading.RLock()
        self._torch = None

    @property
    def medusa_heads(self):
        return getattr(self.speculative_decoder, "heads", None)

    @property
    def medusa_metadata(self):
        return getattr(self.speculative_decoder, "metadata", None)

    @property
    def medusa_load_error(self):
        return self.speculative_load_error

    @property
    def medusa_runtime_error(self):
        return self.speculative_runtime_error

    def load(self):
        """Lazy model loading; torch and transformers are only imported on first use."""
        if self.processor is not None and self.model is not None:
            return self
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"找不到 VLM 模型目录: {self.model_path}")

        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        import torch
        from transformers import AutoProcessor

        try:
            from transformers import Qwen3_5ForConditionalGeneration as VisionModelCls
        except ImportError:
            try:
                from transformers import AutoModelForImageTextToText as VisionModelCls
            except ImportError:
                from transformers import AutoModelForVision2Seq as VisionModelCls

        if self.torch_dtype == "auto":
            dtype = "auto"
        elif hasattr(torch, self.torch_dtype):
            dtype = getattr(torch, self.torch_dtype)
        else:
            raise ValueError(f"不支持的 torch_dtype: {self.torch_dtype}")

        print(f"Loading PMI VLM from {self.model_path} ...")
        self.processor = AutoProcessor.from_pretrained(
            self.model_path, trust_remote_code=True,
        )
        self.model = VisionModelCls.from_pretrained(
            self.model_path,
            torch_dtype=dtype,
            device_map=self.device_map,
            trust_remote_code=True,
        )
        self.model.eval()
        self._torch = torch
        print("PMI VLM loaded; this batch shares one model instance.")
        if self.speculative_enabled:
            self._load_speculative_decoder()
        return self

    def _load_speculative_decoder(self):
        """Load the backend through the shared factory; on failure warn clearly
        and keep the plain greedy path."""
        if self._speculative_load_attempted:
            return
        self._speculative_load_attempted = True
        if not self.speculative_checkpoint:
            self.speculative_load_error = "未设置 speculative_checkpoint"
        elif not os.path.isfile(self.speculative_checkpoint):
            self.speculative_load_error = f"找不到检查点: {self.speculative_checkpoint}"
        else:
            try:
                self.speculative_decoder = _speculative_runtime().create_speculative_decoder(
                    self.speculative_method,
                    model=self.model,
                    checkpoint=self.speculative_checkpoint,
                    options=self.speculative_options,
                )
                if self.speculative_method == "medusa":
                    print(
                        f"Medusa loaded: {self.speculative_decoder.active_heads}/"
                        f"{self.speculative_decoder.available_heads} extra heads enabled, "
                        f"prompt mode {self.medusa_metadata.get('prompt_mode')}, "
                        f"supports the four built-in PMI prompts; checkpoint {self.speculative_checkpoint}"
                    )
                else:
                    print(
                        f"Speculative backend {self.speculative_method} loaded; "
                        f"checkpoint {self.speculative_checkpoint}"
                    )
            except Exception as exc:
                self.speculative_decoder = None
                self.speculative_load_error = f"{type(exc).__name__}: {exc}"
        if self.speculative_load_error:
            print(
                f"\033[33mSpeculative decoding disabled, falling back to plain greedy decoding: "
                f"{self.speculative_load_error}\033[0m"
            )

    def _eos_token_ids(self):
        values = []
        generation_config = getattr(self.model, "generation_config", None)
        for value in (
            getattr(generation_config, "eos_token_id", None),
            getattr(getattr(self.processor, "tokenizer", None), "eos_token_id", None),
        ):
            if isinstance(value, (list, tuple, set)):
                values.extend(value)
            elif value is not None:
                values.append(value)
        return sorted({int(value) for value in values})

    @staticmethod
    def _to_rgb_image(image):
        from PIL import Image

        if isinstance(image, (str, os.PathLike)):
            with Image.open(os.fspath(image)) as opened:
                return opened.convert("RGB").copy()
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        raise TypeError("image 必须是图片路径或 PIL.Image.Image")

    def predict(self, image, prompt=PMI_PROMPT) -> str:
        """Predict a single image or patch page, keeping the original string API."""
        response, _ = self.predict_with_stats(image, prompt=prompt)
        return response

    def predict_with_stats(self, image, prompt=PMI_PROMPT):
        """Predict and return (answer, per-stage timing and token stats)."""
        from transformers import StoppingCriteria, StoppingCriteriaList

        class FirstTokenTimer(StoppingCriteria):
            def __init__(self):
                self.first_token_time = None

            def __call__(self, input_ids, scores, **kwargs):
                if self.first_token_time is None:
                    self.first_token_time = time.perf_counter()
                return False

        total_started = time.perf_counter()
        load_started = time.perf_counter()
        self.load()
        model_load_seconds = time.perf_counter() - load_started

        image_started = time.perf_counter()
        image = self._to_rgb_image(image)
        image_load_seconds = time.perf_counter() - image_started
        image_width, image_height = image.size
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }]

        template_started = time.perf_counter()
        try:
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            messages[0]["content"][-1]["text"] = prompt + " /no_think"
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
        chat_template_seconds = time.perf_counter() - template_started

        processor_started = time.perf_counter()
        inputs = self.processor(
            text=[text], images=[image], return_tensors="pt",
        )
        processor_seconds = time.perf_counter() - processor_started
        transfer_started = time.perf_counter()
        inputs = inputs.to(self.model.device)
        device_transfer_seconds = time.perf_counter() - transfer_started

        input_tokens = int(inputs.input_ids.shape[1])
        first_token_timer = FirstTokenTimer()
        stopping_criteria = StoppingCriteriaList([first_token_timer])
        generated_ids = None
        generation_stats = None
        fallback_reason = None
        prompt_supported = is_speculative_prompt(prompt)
        speculative_requested = self.speculative_enabled and prompt_supported
        if self.speculative_enabled and not prompt_supported:
            fallback_reason = "prompt_not_supported"
        elif speculative_requested and self.speculative_load_error:
            fallback_reason = "speculative_load_failed: " + self.speculative_load_error
        elif speculative_requested and self.speculative_runtime_error:
            fallback_reason = (
                "previous_speculative_runtime_error: " + self.speculative_runtime_error
            )

        generate_started = time.perf_counter()
        # The backend shares the model with generate(); the lock prevents
        # concurrent requests from corrupting the Qwen state.
        with self._generate_lock:
            if (speculative_requested and self.speculative_decoder is not None
                    and fallback_reason is None):
                try:
                    generated_ids, generation_stats = self.speculative_decoder.generate(
                        self.model, inputs,
                        max_new_tokens=self.max_new_tokens,
                        eos_token_id=self._eos_token_ids(),
                    )
                except Exception as exc:
                    self.speculative_runtime_error = f"{type(exc).__name__}: {exc}"
                    fallback_reason = (
                        "speculative_runtime_error: " + self.speculative_runtime_error
                    )
                    print(
                        f"\033[33m{self.speculative_method} failed in this run, "
                        f"falling back to plain greedy decoding; later requests will not retry: "
                        f"{self.speculative_runtime_error}\033[0m"
                    )
            if generated_ids is None:
                first_token_timer = FirstTokenTimer()
                stopping_criteria = StoppingCriteriaList([first_token_timer])
                generate_started = time.perf_counter()
                with self._torch.no_grad():
                    output_ids = self.model.generate(
                        **inputs,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=False,
                        stopping_criteria=stopping_criteria,
                    )
                generated_ids = output_ids[0, input_tokens:].tolist()
                generate_seconds = time.perf_counter() - generate_started
                prefill_seconds = None
                decode_seconds = None
                if first_token_timer.first_token_time is not None:
                    prefill_seconds = first_token_timer.first_token_time - generate_started
                    decode_seconds = max(0.0, generate_seconds - prefill_seconds)
                generation_stats = {
                    "decoding_strategy": "greedy",
                    "generate_seconds": round(generate_seconds, 6),
                    "prefill_seconds": (
                        None if prefill_seconds is None else round(prefill_seconds, 6)
                    ),
                    "decode_seconds": (
                        None if decode_seconds is None else round(decode_seconds, 6)
                    ),
                    "generated_tokens": len(generated_ids),
                    "tokens_per_second": (
                        round(len(generated_ids) / generate_seconds, 3)
                        if generate_seconds > 0 else None
                    ),
                    "decode_tokens_per_second": (
                        round((len(generated_ids) - 1) / decode_seconds, 3)
                        if decode_seconds and len(generated_ids) > 1 else None
                    ),
                }
        generation_stats["fallback_reason"] = fallback_reason

        output_decode_started = time.perf_counter()
        response = self.processor.batch_decode(
            [generated_ids], skip_special_tokens=True,
        )[0].strip()
        output_decode_seconds = time.perf_counter() - output_decode_started
        postprocess_started = time.perf_counter()
        response = strip_thinking(response)
        postprocess_seconds = time.perf_counter() - postprocess_started

        stats = {
            "model_load_seconds": round(model_load_seconds, 6),
            "image_load_seconds": round(image_load_seconds, 6),
            "chat_template_seconds": round(chat_template_seconds, 6),
            "processor_seconds": round(processor_seconds, 6),
            "device_transfer_seconds": round(device_transfer_seconds, 6),
            "output_decode_seconds": round(output_decode_seconds, 6),
            "postprocess_seconds": round(postprocess_seconds, 6),
            "total_seconds": round(time.perf_counter() - total_started, 6),
            "image_width": int(image_width),
            "image_height": int(image_height),
            "input_tokens": input_tokens,
            "prompt": prompt,
            "speculative_requested": bool(speculative_requested),
        }
        stats.update(generation_stats)
        return response, stats


def predict_pmi(image, recognizer=None, model_path=DEFAULT_MODEL_PATH,
                max_new_tokens=DEFAULT_MAX_NEW_TOKENS, prompt=PMI_PROMPT,
                use_medusa=False, medusa_checkpoint=None,
                medusa_draft_top_k=0, medusa_active_heads=0,
                speculative_method=None, speculative_checkpoint=None,
                speculative_options=None) -> str:
    """Single-image helper; batch jobs should pass a shared recognizer."""
    if recognizer is None:
        recognizer = PMIVLMRecognizer(
            model_path=model_path, max_new_tokens=max_new_tokens,
            use_medusa=use_medusa, medusa_checkpoint=medusa_checkpoint,
            medusa_draft_top_k=medusa_draft_top_k,
            medusa_active_heads=medusa_active_heads,
            speculative_method=speculative_method,
            speculative_checkpoint=speculative_checkpoint,
            speculative_options=speculative_options,
        )
    return recognizer.predict(image, prompt=prompt)


def _preview(value, limit=500, saved=False):
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False)
    text = value.replace("\r", "").strip()
    if len(text) > limit:
        note = "full answer written to the result file" if saved else "use --output to save the full answer"
        return text[:limit] + f"\n... ({note}, {len(text)} chars in total)"
    return text


_font_cache = {}


def _load_patch_font(size=14):
    if size in _font_cache:
        return _font_cache[size]
    from PIL import ImageFont

    font = None
    for name in [
        "arial.ttf", "simhei.ttf", "msyh.ttc",
        "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/simhei.ttf",
    ]:
        try:
            font = ImageFont.truetype(name, size)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()
    _font_cache[size] = font
    return font


def _pack_patch_layout(blocks, canvas_max=PATCH_CANVAS_MAX):
    """Row packing at original resolution, tallest first; every page stays
    within the given canvas."""
    inner = int(canvas_max) - 2 * PATCH_MARGIN
    order = sorted(
        range(len(blocks)),
        key=lambda i: (-blocks[i]["height"], -blocks[i]["width"], i),
    )
    pages = []
    current = []
    x = y = row_h = 0

    def flush_page():
        nonlocal current, x, y, row_h
        if not current:
            return
        page_w = max(pos[0] + blocks[i]["width"] for i, pos in current)
        page_h = max(
            pos[1] + blocks[i]["height"] + PATCH_NUM_STRIP_H
            for i, pos in current
        )
        pages.append({"items": current, "width": page_w, "height": page_h})
        current = []
        x = y = row_h = 0

    for block_index in order:
        block = blocks[block_index]
        width = block["width"]
        height = block["height"] + PATCH_NUM_STRIP_H
        if current and x + width > inner:
            y += row_h + PATCH_GAP
            x = 0
            row_h = 0
        if current and y + height > inner:
            flush_page()
        current.append((block_index, (x, y)))
        x += width + PATCH_GAP
        row_h = max(row_h, height)
    flush_page()
    return pages


def _compose_patch_layouts(blocks, layouts, start_id=1):
    """Render patch pages for the given layouts, keeping the id-to-record mapping."""
    from PIL import Image, ImageDraw

    pages = []
    next_id = int(start_id)
    for layout in layouts:
        canvas = Image.new(
            "RGB",
            (layout["width"] + 2 * PATCH_MARGIN,
             layout["height"] + 2 * PATCH_MARGIN),
            (0, 0, 0),
        )
        draw = ImageDraw.Draw(canvas)
        font = _load_patch_font(14)
        items = layout["items"]
        position_of = {block_index: pos for block_index, pos in items}
        reading_order = sorted(
            (block_index for block_index, _ in items),
            key=lambda i: (position_of[i][1], position_of[i][0], i),
        )
        id_to_record = {}
        record_to_id = {}
        for block_index in reading_order:
            record_index = blocks[block_index]["record_index"]
            id_to_record[next_id] = record_index
            record_to_id[record_index] = next_id
            next_id += 1

        for block_index, (x, y) in items:
            block = blocks[block_index]
            with Image.open(block["path"]) as opened:
                image = opened.convert("RGB")
                canvas.paste(image, (x + PATCH_MARGIN, y + PATCH_MARGIN))
            number = str(record_to_id[block["record_index"]])
            try:
                text_box = draw.textbbox((0, 0), number, font=font)
                text_w = text_box[2] - text_box[0]
                text_h = text_box[3] - text_box[1]
            except AttributeError:
                text_w, text_h = draw.textsize(number, font=font)
            text_x = x + PATCH_MARGIN + (block["width"] - text_w) // 2
            text_y = (
                y + PATCH_MARGIN + block["height"]
                + (PATCH_NUM_STRIP_H - text_h) // 2 - 2
            )
            draw.text((text_x, text_y), number, font=font, fill=(255, 255, 255))

        patch_classes = sorted({
            blocks[block_index].get("detected_class")
            for block_index, _ in items
            if blocks[block_index].get("detected_class")
        })
        pages.append({
            "image": canvas,
            "id_to_record": id_to_record,
            "record_to_id": record_to_id,
            "patch_classes": patch_classes,
        })
    return pages


def _compose_patch_pages(blocks, canvas_max=PATCH_CANVAS_MAX, start_id=1):
    """Build patch pages with continuous numbering."""
    layouts = _pack_patch_layout(blocks, canvas_max=canvas_max)
    return _compose_patch_layouts(blocks, layouts, start_id=start_id)


def _write_detection_json(records, output_path):
    if output_path is None:
        return None
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as output_file:
        json.dump(records, output_file, ensure_ascii=False, indent=2)
        output_file.write("\n")
    os.replace(temporary_path, output_path)
    return output_path


def _extract_patch_items(value):
    """Accept a plain array (and tolerate light wrapping); return an id-keyed dict."""
    if isinstance(value, dict):
        for key in ("results", "items", "data"):
            if isinstance(value.get(key), list):
                value = value[key]
                break
        if isinstance(value, dict) and "id" in value:
            value = [value]
    if not isinstance(value, list):
        raise ValueError("Patch 回答必须是 JSON 数组")
    items = {}
    for item in value:
        if not isinstance(item, dict) or "id" not in item:
            continue
        items[str(item["id"])] = item
    return items


def _mark_error(record, message, elapsed=None, raw_response=None):
    record["status"] = "error"
    record["error"] = message
    record["response"] = None
    if elapsed is not None:
        record["elapsed_seconds"] = round(elapsed, 3)
    if raw_response is not None:
        record["raw_response"] = raw_response


def _apply_task_result(task, raw_response, exception, elapsed, analysis,
                       prediction_stats=None):
    """Split a single or patch answer back into the detection records;
    returns the task's error list."""
    records = task["records"]
    indices = task["record_indices"]
    errors = []
    for index in indices:
        records[index]["elapsed_seconds"] = round(elapsed, 3)
        if prediction_stats is not None:
            records[index]["timing"] = dict(prediction_stats)
            records[index]["timing"]["scope"] = (
                "single" if task["kind"] == "single" else "patch_page"
            )

    if exception is not None:
        message = f"{type(exception).__name__}: {exception}"
        for index in indices:
            _mark_error(records[index], message)
        return [message]

    if task["kind"] == "single":
        index = indices[0]
        record = records[index]
        try:
            record["response"] = (
                parse_json_response(raw_response) if analysis else raw_response
            )
            record["status"] = "success"
            record["error"] = None
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            _mark_error(record, message, raw_response=raw_response)
            errors.append(message)
        return errors

    try:
        value = parse_json_response(raw_response)
        items = _extract_patch_items(value)
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        for index in indices:
            _mark_error(records[index], message, raw_response=raw_response)
        return [message]

    value_key = "analysis" if analysis else "pmi"
    for patch_id, index in task["id_to_record"].items():
        item = items.get(str(patch_id))
        if item is None:
            message = f"Patch 回答缺少编号 {patch_id}"
        elif value_key not in item:
            message = f"Patch 编号 {patch_id} 缺少字段 {value_key}"
        else:
            records[index]["response"] = item[value_key]
            records[index]["status"] = "success"
            records[index]["error"] = None
            continue
        _mark_error(records[index], message)
        errors.append(message)
    return errors


def _predict_task(recognizer, task):
    started = time.perf_counter()
    stats = None
    try:
        if hasattr(recognizer, "predict_with_stats"):
            response, stats = recognizer.predict_with_stats(
                task["image"], prompt=task["prompt"],
            )
        else:
            response = recognizer.predict(task["image"], prompt=task["prompt"])
        return response, None, time.perf_counter() - started, stats
    except Exception as exc:
        return None, exc, time.perf_counter() - started, stats


def _summarize_request_timings(timings):
    """Aggregate per request so detections sharing one patch page are not
    counted multiple times."""
    if not timings:
        return None
    summary = {"requests_with_timing": len(timings)}
    for key in (
        "model_load_seconds", "image_load_seconds", "chat_template_seconds",
        "processor_seconds", "device_transfer_seconds", "generate_seconds",
        "prefill_seconds", "decode_seconds", "draft_seconds",
        "verification_seconds", "rollback_seconds", "output_decode_seconds",
        "postprocess_seconds", "total_seconds",
    ):
        summary[key] = round(sum(
            timing.get(key) or 0.0 for timing in timings
        ), 6)
    for key in (
        "input_tokens", "generated_tokens", "proposed_medusa_tokens",
        "accepted_medusa_tokens", "proposed_draft_tokens", "accepted_draft_tokens",
        "verification_cycles", "target_forward_calls", "replay_forward_calls",
    ):
        summary[key] = sum(timing.get(key) or 0 for timing in timings)
    proposed = summary["proposed_draft_tokens"] or summary["proposed_medusa_tokens"]
    accepted = summary["accepted_draft_tokens"] or summary["accepted_medusa_tokens"]
    summary["real_acceptance_rate"] = accepted / proposed if proposed else None
    summary["speculative_requests"] = sum(
        timing.get("decoding_strategy") not in (None, "greedy")
        for timing in timings
    )
    summary["medusa_requests"] = sum(
        timing.get("decoding_strategy") == "medusa" for timing in timings
    )
    summary["fallback_requests"] = sum(
        timing.get("fallback_reason") is not None for timing in timings
    )
    generate_seconds = summary["generate_seconds"]
    summary["tokens_per_second"] = (
        round(summary["generated_tokens"] / generate_seconds, 3)
        if generate_seconds > 0 else None
    )
    return summary


def _format_request_timing(stats):
    prefill = stats.get("prefill_seconds")
    decode = stats.get("decode_seconds")
    prefill_text = "n/a" if prefill is None else f"{prefill:.3f}s"
    decode_text = "n/a" if decode is None else f"{decode:.3f}s"
    text = (
        f"Stage timing: processor {stats.get('processor_seconds', 0):.3f}s, "
        f"prefill/first-token {prefill_text}, decode {decode_text}, "
        f"detokenize {stats.get('output_decode_seconds', 0):.3f}s; "
        f"generated {stats.get('generated_tokens', 0)} tokens, "
        f"speed {stats.get('tokens_per_second') or 0:.3f} token/s."
    )
    strategy = stats.get("decoding_strategy")
    if strategy not in (None, "greedy"):
        acceptance = stats.get("real_acceptance_rate")
        acceptance_text = "no drafts" if acceptance is None else f"{acceptance:.2%}"
        proposed = stats.get("proposed_draft_tokens", stats.get("proposed_medusa_tokens", 0))
        accepted = stats.get("accepted_draft_tokens", stats.get("accepted_medusa_tokens", 0))
        text += (
            f" {strategy}: proposed {proposed}, accepted {accepted} ({acceptance_text}), "
            f"{stats.get('verification_cycles', 0)} verification cycles, "
            f"{stats.get('replay_forward_calls', 0)} rejection replays; "
            f"draft {stats.get('draft_seconds', 0):.3f}s, "
            f"verify {stats.get('verification_seconds', 0):.3f}s, "
            f"rollback {stats.get('rollback_seconds', 0):.3f}s"
        )
        if strategy == "medusa":
            text += (
                f", active heads {stats.get('active_medusa_heads', 0)}/"
                f"{stats.get('available_medusa_heads', 0)}, "
                f"draft top-K {stats.get('draft_top_k', 0)}."
            )
        else:
            text += "."
    if stats.get("fallback_reason"):
        text += f" Fallback reason: {stats['fallback_reason']}."
    return text


def run_pmi_batch(image_paths, model_path=DEFAULT_MODEL_PATH,
                  output_path=None, max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
                  continue_on_error=True, recognizer=None, recognize=True,
                  analysis=False, use_patch=True, max_workers=4,
                  patch_output_dir=None, patch_max_size=PATCH_CANVAS_MAX,
                  use_medusa=False,
                  medusa_checkpoint=None, medusa_draft_top_k=0,
                  medusa_active_heads=0, speculative_method=None,
                  speculative_checkpoint=None, speculative_options=None):
    """
    Run batch recognition and save the unified detection JSON.

    analysis=False uses PMI; True uses PMI-Analysis and stores the response as
    the parsed JSON value. With use_patch=True, small images are packed at
    original resolution onto pages of at most patch_max_size x patch_max_size;
    oversized images are still predicted one by one. All patchable classes are
    packed together.
    When detection record dicts are passed in, they are updated in place so
    the caller can keep using their response, status, mode and timing fields
    for HTML generation without re-reading the JSON.
    With speculative_method="medusa", all four built-in prompts (PMI,
    PMI-Analysis and their patch variants) use speculative decoding; Medusa
    can select the first N heads via medusa_active_heads or
    speculative_options["active_heads"]. Other backends are swapped in through
    the shared factory. PMI_Line_group is only recorded, never sent to the model.
    """
    batch_started = time.perf_counter()
    max_workers = max(1, int(max_workers))
    patch_max_size = int(patch_max_size)
    min_patch_size = 2 * PATCH_MARGIN + PATCH_NUM_STRIP_H + 1
    if patch_max_size < min_patch_size:
        raise ValueError(f"patch_max_size 不能小于 {min_patch_size}")
    base_mode = "PMI-Analysis" if analysis else "PMI"
    selected_speculative_method = speculative_method or (
        "medusa" if use_medusa else "none"
    )
    selected_speculative_checkpoint = (
        speculative_checkpoint if speculative_checkpoint is not None
        else medusa_checkpoint
    )
    input_items = list(image_paths)
    if input_items and isinstance(input_items[0], dict):
        # Keep the caller's dict references: response/status/timing must be
        # written back into the same detection_records the main pipeline and
        # the HTML/JSON outputs use. Copying here (dict(item)) would leave the
        # JSON copy answered while the original records stay None.
        detection_records = input_items
    else:
        detection_records = []
        for index, path in enumerate(input_items):
            path = os.fspath(path)
            label = Path(path).parent.name.split(".", 1)[-1]
            detection_records.append({
                "index": index,
                "detected_class": label,
                "image": path,
                "confidence": None,
                "response": None,
                "error": None,
            })

    for index, record in enumerate(detection_records):
        record.setdefault("index", index)
        record.setdefault("image", None)
        label = record.get("detected_class")
        if not label and record["image"]:
            label = Path(record["image"]).parent.name.split(".", 1)[-1]
        record["detected_class"] = label
        record.setdefault("confidence", None)
        record.setdefault("response", None)
        record.setdefault("error", None)
        record.setdefault("elapsed_seconds", None)
        record.pop("patch_id", None)
        record.pop("patch_image", None)
        record.pop("raw_response", None)
        record.pop("timing", None)

        if label == "PMI_Line_group":
            record["mode"] = None
            record["status"] = "skipped"
            record["skip_reason"] = (
                record.get("skip_reason")
                or "PMI_Line_group 不绘制、不裁剪、不执行文本识别"
            )
        else:
            record["mode"] = base_mode
            record.setdefault("status", "pending")
            record.setdefault("skip_reason", None)

    skipped_line_group = sum(
        record["detected_class"] == "PMI_Line_group"
        for record in detection_records
    )
    if skipped_line_group:
        print(f"Recorded and skipped {skipped_line_group} PMI_Line_group boxes; no VLM recognition for them.")

    if not recognize:
        for record in detection_records:
            if record["detected_class"] != "PMI_Line_group" and record["status"] != "error":
                record["status"] = "skipped"
                record["skip_reason"] = "VLM 已关闭，仅导出检测信息"
        output_file = _write_detection_json(detection_records, output_path)
        return {
            "mode": base_mode,
            "total_detections": len(detection_records),
            "total": 0,
            "succeeded": 0,
            "failed": sum(
                record["detected_class"] != "PMI_Line_group"
                and record["status"] == "error"
                for record in detection_records
            ),
            "skipped_line_group": skipped_line_group,
            "recognition_enabled": False,
            "patch_enabled": bool(use_patch),
            "patch_max_size": patch_max_size,
            "medusa_enabled": False,
            "medusa_checkpoint": None,
            "speculative_method": "none",
            "speculative_checkpoint": None,
            "speculative_loaded": False,
            "prediction_requests": 0,
            "patch_pages": 0,
            "single_predictions": 0,
            "elapsed_seconds": round(time.perf_counter() - batch_started, 3),
            "prediction_elapsed_seconds": None,
            "timing_summary": None,
            "output_path": None if output_file is None else str(output_file),
        }

    vlm_indices = {
        index for index, record in enumerate(detection_records)
        if (record["detected_class"] != "PMI_Line_group"
            and record["status"] != "error"
            and record["image"])
    }
    vlm_total = len(vlm_indices)
    tasks = []
    patch_pages = 0
    patch_detections = 0

    if use_patch and vlm_indices:
        from PIL import Image

        blocks = []
        inner = patch_max_size - 2 * PATCH_MARGIN
        for index in sorted(vlm_indices):
            record = detection_records[index]
            path = os.fspath(record["image"])
            try:
                with Image.open(path) as opened:
                    width, height = opened.size
            except Exception as exc:
                _mark_error(record, f"{type(exc).__name__}: {exc}")
                continue

            # The number strip and canvas margin must fit the canvas too;
            # the original crop is never rescaled.
            if width > inner or height + PATCH_NUM_STRIP_H > inner:
                tasks.append({
                    "kind": "single",
                    "record_indices": [index],
                    "image": path,
                    "prompt": PMI_ANALYSIS_PROMPT if analysis else PMI_PROMPT,
                    "records": detection_records,
                    "name": path,
                })
                continue
            blocks.append({
                "record_index": index,
                "detected_class": record["detected_class"],
                "path": path,
                "width": width,
                "height": height,
            })

        pages = _compose_patch_pages(blocks, canvas_max=patch_max_size)
        patch_pages = len(pages)
        patch_detections = len(blocks)
        if patch_output_dir is None and output_path is not None:
            patch_output_dir = Path(output_path).parent / "pmi_patches"
        if patch_output_dir is not None and pages:
            patch_output_dir = Path(patch_output_dir)
            patch_output_dir.mkdir(parents=True, exist_ok=True)

        for page_number, page in enumerate(pages, start=1):
            patch_path = None
            if patch_output_dir is not None:
                patch_path = patch_output_dir / f"patch_{page_number:04d}.png"
                page["image"].save(patch_path)
            for index, patch_id in page["record_to_id"].items():
                detection_records[index]["mode"] = base_mode + "-patch"
                detection_records[index]["patch_id"] = patch_id
                detection_records[index]["patch_image"] = (
                    None if patch_path is None else str(patch_path)
                )
            tasks.append({
                "kind": "patch",
                "record_indices": list(page["record_to_id"]),
                "id_to_record": page["id_to_record"],
                "image": page["image"],
                "patch_path": patch_path,
                "prompt": (
                    PMI_ANALYSIS_PATCH_PROMPT if analysis else PMI_PATCH_PROMPT
                ),
                "records": detection_records,
                "name": f"Patch page {page_number}",
            })
    else:
        for index in sorted(vlm_indices):
            path = os.fspath(detection_records[index]["image"])
            tasks.append({
                "kind": "single",
                "record_indices": [index],
                "image": path,
                "prompt": PMI_ANALYSIS_PROMPT if analysis else PMI_PROMPT,
                "records": detection_records,
                "name": path,
            })

    if recognizer is None and tasks:
        recognizer = PMIVLMRecognizer(
            model_path=model_path, max_new_tokens=max_new_tokens,
            use_medusa=use_medusa, medusa_checkpoint=medusa_checkpoint,
            medusa_draft_top_k=medusa_draft_top_k,
            medusa_active_heads=medusa_active_heads,
            speculative_method=speculative_method,
            speculative_checkpoint=speculative_checkpoint,
            speculative_options=speculative_options,
        )
    if tasks:
        recognizer.load()

    prediction_started = time.perf_counter()
    fatal_error = None
    completed_requests = 0
    request_timings = []
    if tasks:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_task = {
                executor.submit(_predict_task, recognizer, task): task
                for task in tasks
            }
            for future in as_completed(future_to_task):
                task = future_to_task[future]
                request_stats = None
                if future.cancelled():
                    errors = []
                    for index in task["record_indices"]:
                        message = "识别任务已在首次错误后取消"
                        _mark_error(detection_records[index], message)
                        errors.append(message)
                    raw_response = None
                else:
                    raw_response, exception, elapsed, request_stats = future.result()
                    if request_stats is not None:
                        request_timings.append(request_stats)
                    errors = _apply_task_result(
                        task, raw_response, exception, elapsed, analysis,
                        prediction_stats=request_stats,
                    )
                completed_requests += 1
                print(
                    f"[VLM {completed_requests}/{len(tasks)}] {task['name']} "
                    f"({task['kind']})"
                )
                if errors:
                    print(f"Recognition failed: {errors[0]}")
                else:
                    print(_preview(raw_response, saved=output_path is not None))
                if request_stats is not None:
                    print(_format_request_timing(request_stats))
                if errors and not continue_on_error and fatal_error is None:
                    fatal_error = f"{task['name']}: {errors[0]}"
                    for pending in future_to_task:
                        pending.cancel()

    prediction_elapsed = time.perf_counter() - prediction_started
    timing_summary = _summarize_request_timings(request_timings)
    if timing_summary is not None:
        timing_summary["wall_tokens_per_second"] = (
            round(timing_summary["generated_tokens"] / prediction_elapsed, 3)
            if prediction_elapsed > 0 else None
        )
    print(
        f"{GREEN}VLLM total prediction time: {prediction_elapsed:.3f}s; "
        f"{len(tasks)} requests, concurrency {max_workers}.{COLOR_RESET}"
    )
    if timing_summary is not None:
        print(
            f"{GREEN}VLLM stage totals: processor "
            f"{timing_summary['processor_seconds']:.3f}s, prefill/first-token "
            f"{timing_summary['prefill_seconds']:.3f}s, decode "
            f"{timing_summary['decode_seconds']:.3f}s, detokenize "
            f"{timing_summary['output_decode_seconds']:.3f}s; generated "
            f"{timing_summary['generated_tokens']} tokens in total.{COLOR_RESET}"
        )
        if max_workers > 1:
            print("Stage totals sum per-request timings; with concurrency they do not equal wall-clock time.")
    output_file = _write_detection_json(detection_records, output_path)

    succeeded = sum(
        record["detected_class"] != "PMI_Line_group"
        and record["status"] == "success"
        for record in detection_records
    )
    failed = sum(
        record["detected_class"] != "PMI_Line_group"
        and record["status"] == "error"
        for record in detection_records
    )
    summary = {
        "mode": base_mode,
        "total_detections": len(detection_records),
        "total": vlm_total,
        "succeeded": succeeded,
        "failed": failed,
        "skipped_line_group": skipped_line_group,
        "recognition_enabled": True,
        "patch_enabled": bool(use_patch),
        "patch_max_size": patch_max_size,
        "medusa_enabled": bool(
            recognizer and getattr(recognizer, "use_medusa", use_medusa)
        ),
        "medusa_checkpoint": selected_speculative_checkpoint,
        "medusa_loaded": bool(
            recognizer and getattr(recognizer, "medusa_heads", None) is not None
        ),
        "speculative_method": selected_speculative_method,
        "speculative_checkpoint": selected_speculative_checkpoint,
        "speculative_loaded": bool(
            recognizer and getattr(recognizer, "speculative_decoder", None) is not None
        ),
        "speculative_options": (
            dict(getattr(recognizer, "speculative_options", speculative_options or {}))
            if recognizer else dict(speculative_options or {})
        ),
        "prediction_requests": len(tasks),
        "completed_requests": completed_requests,
        "patch_pages": patch_pages,
        "patch_detections": patch_detections,
        "single_predictions": len(tasks) - patch_pages,
        "max_workers": max_workers,
        "elapsed_seconds": round(time.perf_counter() - batch_started, 3),
        "prediction_elapsed_seconds": round(prediction_elapsed, 3),
        "timing_summary": timing_summary,
        "output_path": None if output_file is None else str(output_file),
    }
    if fatal_error is not None:
        raise RuntimeError(f"VLM 识别失败：{fatal_error}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="PMI / PMI-Analysis batch recognition")
    parser.add_argument("--image", action="append", default=[], help="single image; repeatable")
    parser.add_argument("--image-dir", help="recursively read images from a directory")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--output", help="optional standard JSON result file (root is an array)")
    parser.add_argument("--stop-on-error", action="store_true", help="cancel pending tasks after the first failure")
    parser.add_argument("--analysis", action="store_true", help="use PMI-Analysis mode")
    parser.add_argument("--no-patch", action="store_true", help="disable patch stitching")
    parser.add_argument(
        "--use-medusa", action="store_true",
        help="enable Medusa for the four PMI / PMI-Analysis / patch prompts",
    )
    parser.add_argument("--medusa-checkpoint", help="path to medusa_final.pt")
    parser.add_argument(
        "--medusa-draft-top-k", type=int, default=0,
        help="Medusa-only option; 0=full vocabulary recommended",
    )
    parser.add_argument(
        "--medusa-active-heads", type=int, default=0,
        help="use only the first N heads; 0=all heads in the checkpoint",
    )
    parser.add_argument(
        "--speculative-method",
        help="generic backend name, e.g. medusa; overrides --use-medusa",
    )
    parser.add_argument("--speculative-checkpoint", help="generic backend checkpoint path")
    parser.add_argument(
        "--speculative-options", default=None,
        help='backend-specific options JSON, e.g. {"active_heads": 2}',
    )
    parser.add_argument("--workers", type=int, default=4, help="concurrent predictions, default 4")
    parser.add_argument(
        "--patch-size", type=int, default=PATCH_CANVAS_MAX,
        help="patch square canvas side, default 1024",
    )
    parser.add_argument("--patch-output-dir", help="patch image directory; defaults to next to the result JSON")
    args = parser.parse_args()

    images = list(args.image)
    if args.image_dir:
        images.extend(
            str(path) for path in sorted(Path(args.image_dir).rglob("*"))
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    if not images:
        parser.error("请通过 --image 或 --image-dir 指定至少一张图片")
    try:
        speculative_options = json.loads(args.speculative_options or "{}")
    except json.JSONDecodeError as error:
        parser.error(f"--speculative-options 不是有效 JSON：{error}")
    if not isinstance(speculative_options, dict):
        parser.error("--speculative-options 必须是 JSON 对象")

    summary = run_pmi_batch(
        images,
        model_path=args.model_path,
        output_path=args.output,
        max_new_tokens=args.max_new_tokens,
        continue_on_error=not args.stop_on_error,
        analysis=args.analysis,
        use_patch=not args.no_patch,
        max_workers=args.workers,
        patch_output_dir=args.patch_output_dir,
        patch_max_size=args.patch_size,
        use_medusa=args.use_medusa,
        medusa_checkpoint=args.medusa_checkpoint,
        medusa_draft_top_k=args.medusa_draft_top_k,
        medusa_active_heads=args.medusa_active_heads,
        speculative_method=args.speculative_method,
        speculative_checkpoint=args.speculative_checkpoint,
        speculative_options=speculative_options,
    )
    print("VLM batch recognition done: " + json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
