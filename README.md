# waifu2x-unlimited（nunif ONNX）模块

[unlimited:waifu2x](https://unlimited.waifu2x.net/)（nunif 内置的浏览器版
waifu2x 演示）的**本地化接入**：使用演示站同款 ONNX 权重
（`waifu2x_onnx_models_20250502.zip`，GitHub Release），以 onnxruntime
进程内推理复刻浏览器版编排（`unlimited_waifu2x/public_html/script.js`
逐行移植到 numpy，见 `unlimited_runner.py` 模块注解）。

- 状态：experimental（首版接入）
- 上游许可：MIT（nunif）
- 运行时：Python `>=3.10,<3.13`；**无 torch、无 git 依赖**（不克隆 nunif）
- backends：`cuda` / `cpu`（默认 cpu；见「启用 CUDA」）

## 与 waifu2x 模块的关系

| | modules/waifu2x | modules/waifu2x-unlimited（本模块） |
|---|---|---|
| 执行栈 | nunif PyTorch CLI（子进程） | onnxruntime 进程内 |
| 权重 | `waifu2x_pretrained_models_*.zip`（.pth） | `waifu2x_onnx_models_*.zip`（ONNX） |
| 依赖 | torch 全家桶 + 惰性克隆 nunif | onnxruntime + numpy + pillow |
| 能力 | upscale_image + upscale_video | upscale_image（unlimited 演示为纯图像） |
| 独有 | 视频、TTA 布尔、batch_size、16bit(wand) | **4x 全 style 覆盖、tta_level 0-3、alpha 通路、单色旁路** |

两者可并存：重负载/视频走 waifu2x（GPU/torch），轻依赖/无 torch 环境
（如无 sm_61 内核的 Pascal GPU 机器）走本模块。

## 能力

### `upscale_image`（image → file，max_file_size_mb = 100）

| param | type | 约束 | 默认 | 说明 |
|---|---|---|---|---|
| arch | select | swin_unet/cunet | swin_unet | cunet 仅 art、最高 2x（上游 UI 同规则） |
| style | select | art/photo/art_scan | art | photo 用 reflection padding，其余 replication |
| method | select | noise_scale/scale/noise/noise_scale4x/scale4x | noise_scale | 映射到 `noise{N}_scale2x` / `scale2x` / `noise{N}` / `noise{N}_scale4x` / `scale4x` |
| noise_level | integer | 0–3 | 0 | 降噪等级 |
| tta_level | integer | 0–3 | 0 | TTA 等级（utils tta_split/tta_merge；仅 RGB 侧） |
| tile_size | integer | 64–1024 | 256 | 基准值；按上游 calc_tile_size 归整（swin_unet 向上凑 `(t-16)%12==0 ∧ %16==0`，cunet 按倍率重算，实际值可略大） |
| alpha | boolean | — | true | 保留透明通道（输入无 alpha 时忽略；alpha 通路 = alpha_border_padding + 同倍率 scale 模型复用，script.js 同款） |
| format | select | png/webp | png | 输出格式 |

**输出规则**：优先用执行器注入的 `output_path`；否则写
`<EP_WORKSPACE>/waifu2x-unlimited/<uuid>.<ext>`。响应 `result` = 输出文件绝对路径。

**护栏**：输出像素预算默认 6400 万（`WAIFU2X_UNLIMITED_MAX_OUTPUT_PIXELS`），
超出 → 400 INVALID_INPUT；推理超时默认 1800s（`WAIFU2X_UNLIMITED_IMAGE_TIMEOUT`，
瓦片粒度协作检查，进程内推理无法强杀）。

## 模型来源与落位

- **权重**：`https://github.com/nagadomi/nunif/releases/download/0.0.0/waifu2x_onnx_models_20250502.zip`
  （约 701 MB；zip 内层多一级 `onnx_models/`，含 `swin_unet/{art,art_scan,photo}`、
  `cunet/art`、`utils/` 辅助模型——pad/tta/seam 混合核/alpha 边界等全部有 ONNX 辅助模型）。
- 经 `[[models]]` url 下载到 `EP_MODEL_DIR/<target_dir>`，adapter 惰性解压为
  `<原文件名>-extracted/`（幂等；health 503 → starting → ok 迁移）。
- 运行时不需要 nunif 代码本体；`onnx_models/` 目录布局即唯一契约。

## 启用 CUDA

requirements 默认装 onnxruntime **CPU 构建**（wheel 约 16MB，部署友好）。
要启用 GPU：同 venv 内换装 `onnxruntime-gpu`（CUDA 12 + cuDNN 9），并置
`EP_BACKEND=cuda`。runner 启动会话时按 `EP_BACKEND` × `get_available_providers()`
决策：cuda 且构建含 CUDAExecutionProvider → GPU；否则自动回退 CPU EP，
`/health` 与 `/info` 的 `providers` 字段可观察实际生效值。

## 本地开发与自验

```bash
# mock 层单测（无真权重/onnxruntime 依赖）
cd modules/waifu2x-unlimited && python -m pytest tests -q

# 真权重冒烟（需 EP_MODEL_DIR + onnxruntime）
WAIFU2X_UNLIMITED_REAL_SMOKE=1 \
EP_MODEL_DIR=<models>/waifu2x-onnx-20250502 \
python -m pytest tests -q -k real
```

## 平台保留键

执行器注入的 `output_path` 透传消费；`staging_dir` / `output_format`
声明残留不消费，校验时忽略（与 waifu2x adapter 同约定）。

## 模型下载源（2026-12-13 ModelScope 核实）

- `onnx-20250502`：ModelScope 无 nagadomi/nunif 的 `waifu2x_onnx_models_20250502.zip`
  （`deepghs/waifu2x_onnx` 为另一套权重，布局与本模块 `onnx_models/` 契约不符）
  → **保留 nunif GitHub Release 直链**。
