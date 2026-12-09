# PMI-rec-V2

[English](README.md) | **简体中文**

基于 **旋转目标检测（OBB）+ 方向矫正 + 视觉语言模型（VLM）** 的机械工程图纸 **PMI（Product and Manufacturing Information，产品制造信息）自动识别流水线**。

给定一张大幅面工程图纸（PNG/JPG 等），项目自动完成：图框分割 → 自适应缩放 → 切片检测 → 旋转框合并 → 方向矫正 → VLM 结构化识别，并可选地进行**毛坯尺寸估计（Blank Estimation）**，最终输出结构化 JSON 与可交互的 HTML 高亮页面。

## 效果演示

![demo](2023-2024-1-2187-demo.png)

*交互式 HTML 结果页：左侧为图纸与检测框高亮（点击可查看 PMI-Analysis 详情），右侧为毛坯估计与全部 PMI 条目列表，支持缩放、拖拽与中英切换。*

## 功能特性

- **大幅面图纸切片检测**：根据笔画粗细 / 最小字符尺寸自动推导缩放比例，按 1024×1024 切片 + 重叠区域推理，跨切片旋转框（OBB）多进程合并，保证小目标在大图纸上不丢失。
- **15 类 PMI 旋转框检测**：覆盖线性尺寸、直径 / 半径、螺纹、角度、形位公差（FCF）、基准、倒角、粗糙度、焊接 / 其他标注等（见下文类别表）。
- **两级方向矫正**：4 分类（0°/90°/180°/270°）粗矫正 + 2 分类（0°/180°）细矫正，保证送入 VLM 的裁剪图方向正确。
- **VLM 结构化识别**：基于微调 Qwen 视觉语言模型，支持四种提示词模式：
  - `PMI`：直接输出标注原文；
  - `PMI-Analysis`：输出结构化 JSON（原文 + 语义描述，如 FCF 类型、公差值、基准字母）；
  - `PMI-patch` / `PMI-Analysis-patch`：小裁剪图原分辨率拼版（patch）批量识别，显著减少请求次数。
- **可插拔推测解码加速**：内置 Medusa，并自动注册 JetSpec / EAGLE3 / DSpark 三种草稿头后端，切换只需改方法名与检查点路径；支持 Medusa 自适应头剪枝、草稿 top-K 限制等选项，全程统计草稿 / 验证 / 回滚耗时与接受率。
- **毛坯尺寸估计**：基于 DSU（pic_dsu）图块切分，由 VLM 推理毛坯标注点位置，并生成可点击联动的 HTML 页面。
- **批量评估工具**：`detect_batch.py` 支持对整个图纸文件夹 + LabelMe 格式 GT 进行四种模式的准确率评估（中心命中、文本精确 / 忽略空格 / 近似匹配、误检统计、VLM 分阶段耗时），并输出汇总 `index.html` 与 `detect_batch_results.json`。

## 工作流程

```
原始图纸
  │
  ├─ 0. 加载模型（OBB / 方向矫正 ×2 / VLM，批量模式全程共享一个实例）
  │
  ├─ 1. 图框分割 drawing_segment → 01.segment_line / 02.segment_inner / 03.segment_outer
  │     自适应缩放（笔画 / 字符约束）→ 04.resize_image（切片网格预览）
  │     切片 OBB 推理 + 跨片合并 → 05.cut_detect_show（可选调试图）
  │     检测框导出 + 局部裁剪   → 06 结果预览 / results/outputs/
  │
  ├─ 1.1（可选）DSU 图块渲染与透明底裁剪 → 07.colorLabelImg / 08.rendered / results/cut_draw/
  │
  ├─ 2. 方向矫正：4 分类粗矫正 → 2 分类细矫正（就地改写裁剪图）
  │
  ├─ 3. VLM 批量识别（patch 拼版 + 单图并发，推测解码可选）
  │     → results/pmi_results.json
  │
  └─ 4.（可选）毛坯尺寸估计 + PMI 匹配
        → results/blank_estimation_results.json
        → results/09.blank_estimation.html（交互式页面）
```

## 目录结构

```
PMI-rec-V2/
├── detect.py                      # 单张图纸完整流水线（在 PyCharm 中直接运行）
├── detect_batch.py                # 批量检测 + GT 评估（四种模式对比）
├── PMI_detect_lib/                # 核心库
│   ├── __init__.py                # 统一导出入口；自动注册 jetspec/eagle3/dspark 后端
│   ├── pmi_OBB_detect.pyd/.so     # OBB 检测（编译模块，Windows/Linux）
│   ├── pic_dsu.pyd/.so            # DSU 图块切分（编译模块，Windows/Linux）
│   ├── pmi_zero_detect.py         # 方向矫正（4 分类 / 2 分类 ONNX 推理）
│   ├── auto_scale_drawing.py      # 笔画 / 字符感知的自适应缩放
│   ├── vlm_pmi.py                 # VLM 识别器、patch 拼版、批量调度、计时统计
│   ├── speculative_decoding.py    # 推测解码后端抽象与注册工厂
│   ├── medusa_runtime.py          # Medusa 推测解码运行时
│   ├── jetspec_runtime.py         # JetSpec 草稿头运行时
│   ├── eagle3_runtime.py          # EAGLE3 草稿头运行时
│   ├── dspark_runtime.py          # DSpark 草稿头运行时
│   ├── blank_estimation.py        # 毛坯尺寸估计
│   └── blank_estimation_html.py   # 交互式 HTML 结果页生成
├── model/
│   └── models.txt                 # 模型下载地址（Hugging Face 合集）
└── 2023-2024-1-2187-demo.png      # 效果演示截图
```

## 环境要求

- Python 3.9+（`.pyd` 为 Windows 编译产物，`.so` 为 Linux 编译产物，二选一即可）
- 依赖：`opencv-python`、`numpy`、`Pillow`、`onnxruntime`（GPU 推理换 `onnxruntime-gpu`）、`torch`、`transformers`

```bash
pip install opencv-python numpy Pillow onnxruntime torch transformers
```

## 模型下载

模型文件不在仓库中，请从 Hugging Face 合集下载并放入 `model/` 目录：

**<https://huggingface.co/collections/ZXWCAX/pmi-rec-v2>**

所需文件（与代码中的默认路径对应）：

| 路径 | 说明 |
| --- | --- |
| `model/1.PMI_OBB_v3.6.onnx` | PMI 旋转框检测模型（15 类，输入 1024×1024） |
| `model/2-1.PMI_zero_V1.2_n.onnx` | 方向矫正模型，4 分类（0°/90°/180°/270°），输入 224×224 |
| `model/2-2.LCnet-2_V1.0.onnx` | 方向矫正模型，2 分类（0°/180°），输入 160×80 |
| `model/Qwen3.5-2b-PMI/` | 微调 Qwen VLM（PMI 识别专用） |
| `model/Qwen3.5-2b-PMI/*_final.pt` | 推测解码草稿头检查点（如 `dspark_final.pt`） |

## 快速开始

### 单张图纸

编辑 `detect.py` 顶部的运行参数，然后在 PyCharm 中直接运行：

```python
providers = ["CPUExecutionProvider"]     # 或 ["CUDAExecutionProvider"]
raw_img_path = "test-100/img/2023-2024-1-62.png"
```

常用开关：

| 参数 | 说明 |
| --- | --- |
| `AUTO_SCALE` / `RESIZE_SCALE` | 自动 / 手动缩放（自动模式按笔画与字符尺寸推导安全缩放比） |
| `TILE_SIZE` / `TILE_OVERLAP` | 切片边长与重叠率（`MODEL_INPUT_SIZE` 须与 ONNX 输入一致） |
| `SAVE_TILE_DEBUG` | 是否导出每片调试图 |
| `ENABLE_VLM_PMI` | VLM 总开关；关闭时仅导出检测框信息 |
| `VLM_USE_ANALYSIS` | `False`=PMI 原文模式；`True`=PMI-Analysis 结构化模式 |
| `VLM_USE_PATCH` / `VLM_PATCH_MAX_SIZE` | 小图原分辨率拼版批量识别 |
| `VLM_SPECULATIVE_METHOD` | 推测解码后端：`none` / `medusa` / `jetspec` / `eagle3` / `dspark` |
| `VLM_SPECULATIVE_CHECKPOINT` | 对应后端的草稿头检查点 |
| `VLM_MAX_WORKERS` | VLM 并发数；使用推测解码时请保持 `1`（请求由锁保护） |
| `ENABLE_BLANK_ESTIMATION` | 毛坯尺寸估计开关 |

输出位于 `results/`：

```
results/
├── 01.segment_line.jpg            # 图框分割轮廓
├── 02.segment_inner.jpg           # 图框内区域（检测输入）
├── 03.segment_outer.jpg           # 图框外区域
├── 04.resize_image.jpg            # 切片网格预览
├── 05.cut_detect_show/            # 每片检测调试图（可选）
├── 06.*.jpg                       # 整图检测结果预览
├── 07.colorLabelImg.png           # DSU 彩色标注（毛坯估计开启时）
├── 08.rendered.png                # DSU 渲染图
├── 09.blank_estimation.html       # 交互式结果页（毛坯估计开启时）
├── outputs/                       # 方向矫正后的检测裁剪图（按类别分文件夹）
├── cut_draw/                      # DSU 图块透明底裁剪
├── pmi_results.json               # 全部检测 + VLM 识别结果
└── blank_estimation_results.json  # 毛坯尺寸估计结果
```

### 批量评估

编辑 `detect_batch.py` 顶部的"运行参数"一节并直接运行：

```python
DRAWING_DIR = "test-100/img"     # 图纸文件夹
GT_DIR      = "test-100/gt"      # LabelMe 格式 GT JSON（与图纸同名）
HTML_DIR    = "results_batch"
MODE        = "all"              # all / PMI / PMI-Analysis / PMI-patch / PMI-Analysis-patch
DEVICE      = "cpu"              # cpu / cuda
```

评估规则：预测框中心落入 GT 多边形即命中，再比较识别文本（精确 / 忽略空格 / 近似三档）。输出：

- `results_batch/<图纸>_<模式>.html`：逐图纸逐模式的可视化页面；
- `results_batch/index.html`：总体准确率汇总表（中英切换，含推测解码统计）；
- `results_batch/detect_batch_results.json`：完整指标与逐请求计时。

### 命令行单独使用 VLM 识别

```bash
python PMI_detect_lib/vlm_pmi.py \
    --image-dir "results/outputs" \
    --output "results/pmi_results.json" \
    --workers 4
# 加 --analysis 使用 PMI-Analysis；加 --no-patch 关闭拼版
```

也可在代码中单图调用：

```python
from PMI_detect_lib import predict_pmi

response = predict_pmi("results/outputs/12.PMI_ex_Muti/0.png")
print(response)
```

## 检测类别

| 类别 | 含义 |
| --- | --- |
| `PMI_Line` | 线性尺寸 |
| `PMI_Line_group` | 尺寸线组（仅记录，不送 VLM） |
| `PMI_PMI_Line_zero_base` | 零基准尺寸 |
| `PMI_Circle_diam` / `PMI_Circle_radius` / `PMI_Circle_screw` | 直径 / 半径 / 螺纹 |
| `PMI_Angle` | 角度 |
| `PMI_FCF` / `PMI_FCF_base` | 形位公差框 / 基准符号 |
| `PMI_Chamfer` | 倒角 |
| `PMI_Rough` | 表面粗糙度 |
| `PMI_ex` / `PMI_ex_Muti` | 单处 / 多处复合标注（沉孔、方孔等） |
| `PMI_ex_Visual_scale` / `PMI_ex_Others` | 比例标注 / 其他 |

二级符号识别另含 28 个子类（公差类型、粗糙度符号、直径 / 沉孔 / 方孔等修饰符号）。

## 推测解码后端

所有后端实现统一的 `SpeculativeDecoder.generate` 接口，通过 `register_speculative_backend` 注册，切换零侵入：

| 后端 | `VLM_SPECULATIVE_METHOD` | 说明 |
| --- | --- | --- |
| Medusa | `"medusa"` | 内置；支持 `active_heads`（选用前 N 个头）、`draft_top_k`、自适应头剪枝 |
| JetSpec | `"jetspec"` | 自动注册，配 `jetspec_final.pt` |
| EAGLE3 | `"eagle3"` | 自动注册，支持 `{"ttt_steps": 8}` 等选项 |
| DSpark | `"dspark"` | 自动注册，支持 `{"confidence_threshold": 0.5}` 置信度截断 |

后端专有选项写入 `VLM_BACKEND_OPTIONS`，各选项详见对应 `*_runtime.py` 头部注释。运行结束会打印草稿提议 / 接受数、接受率、回退次数及草稿 / 验证 / 回滚耗时。

## 注意事项

- `PMI_Line_group` 类只记录不识别（不裁剪、不送 VLM）。
- patch 拼版始终按原始分辨率排版，超大裁剪图自动退回单图识别。
- 推测解码请求由锁保护，`VLM_MAX_WORKERS` 请保持 `1`。
- `test-100/` 与 `results_batch/` 目录使用 Git LFS 管理。
