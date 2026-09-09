"""unlimited_runner.py — waifu2x-unlimited ONNX 本地推理编排。

上游参照：nunif `waifu2x/unlimited_waifu2x/public_html/script.js`（浏览器版
onnxruntime-web 实现）逐行移植到 numpy + onnxruntime；权重为上游 Release
`waifu2x_onnx_models_20250502.zip`（unlimited:waifu2x 演示站同款 ONNX 模型，
含 swin_unet 4x 全家桶 / cunet / utils 辅助模型）。

与 modules/waifu2x（PyTorch CLI 子进程链）的关系：同源模型、不同执行栈——
本模块不依赖 torch、不克隆 nunif（git-free），纯 onnxruntime 进程内推理；
模型解析 / 输出路径 / 错误类型约定与 waifu2x_runner.py 保持同型。

编排要点（括号内为 script.js 对应物）：
- to_input：RGBA→CHW float 0-1；无 alpha 时按白底合成（to_input，bg=1.0）
- alpha 通路：alpha_border_padding 辅助模型 → RGB/alpha3 同参 padding →
  alpha 通道用 {scale1x,2x,4x} 同款模型超分（process() 的 alpha_config）
- 瓦片：SeamBlending.calc_parameters（nunif/utils/seam_blending.py 同源公式）
  + create_seam_blending_filter 权重核累积加权混合（SeamBlending.update）
- 单色旁路：color_stability（仅 swin_unet.art / cunet.art）瓦片免推理
- TTA：utils tta_split/tta_merge，level 0-3（仅 RGB，alpha 不做 TTA）
- 输出：+0.49999 四舍五入回 0-255，alpha 取 3 通道均值（to_image_data）

会话：进程内缓存（懒加载）；EP_BACKEND=cuda 且 onnxruntime 构建含 CUDA EP
时启用 GPU，否则回退 CPU（requirements 默认 CPU 构建也能跑）。
"""

from __future__ import annotations

import io
import math
import os
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image

MODULE_ID = "waifu2x-unlimited"

# script.js BLEND_SIZE：瓦片接缝混合带宽（输出空间像素）
BLEND_SIZE = 16

IMAGE_EXTS = {".png", ".webp", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff"}


# ── 异常（与 waifu2x_runner.py 同型，adapter 按类型映射错误码） ───────


class ModelNotFoundError(RuntimeError):
    """EP_MODEL_DIR 缺失 / zip 未含 onnx_models 布局 / 具体模型文件缺失。"""


class RunnerError(RuntimeError):
    """推理失败（模型加载 / 编排错误）。"""

    def __init__(self, message: str, stderr_tail: str = ""):
        super().__init__(message)
        self.stderr_tail = stderr_tail


class RunnerTimeout(RunnerError):
    """推理超出时限（瓦片粒度协作式检查；进程内推理无法强杀）。"""


class InputTooLargeError(RunnerError):
    """输入放大后超出输出像素预算（防 OOM 护栏）。"""


# ── 架构 / 风格 / 方法配置（script.js gen_arch_config 逐行移植） ──────

# style → (color_stability, padding mode)；padding mode 即 utils/{mode}_pad.onnx
ARCH_STYLE_CONFIG: dict[str, dict[str, dict]] = {
    "swin_unet": {
        "art": {"color_stability": True, "padding": "replication"},
        "art_scan": {"color_stability": False, "padding": "replication"},
        "photo": {"color_stability": False, "padding": "reflection"},
    },
    "cunet": {
        "art": {"color_stability": True, "padding": "replication"},
    },
}

# 放大倍率 → 模型边缘裁切像素（script.js 各 method config 的 offset）
_SWIN_OFFSET = {1: 8, 2: 16, 4: 32}
_CUNET_OFFSET = {1: 28, 2: 36}


def method_scale(method_name: str) -> int:
    """ONNX method 名 → 放大倍率（noise0_scale4x → 4 / scale1x → 1）。"""
    if method_name.endswith("scale4x"):
        return 4
    if method_name.endswith("scale2x"):
        return 2
    return 1


def method_offset(arch: str, method_name: str) -> int:
    table = _CUNET_OFFSET if arch == "cunet" else _SWIN_OFFSET
    return table[method_scale(method_name)]


def _build_supported() -> set[tuple[str, str, str]]:
    supported: set[tuple[str, str, str]] = set()
    for style in ("art", "art_scan", "photo"):
        for i in range(4):
            supported.add(("swin_unet", style, f"noise{i}"))
            supported.add(("swin_unet", style, f"noise{i}_scale2x"))
            supported.add(("swin_unet", style, f"noise{i}_scale4x"))
        supported.add(("swin_unet", style, "scale1x"))
        supported.add(("swin_unet", style, "scale2x"))
        supported.add(("swin_unet", style, "scale4x"))
    for i in range(4):
        supported.add(("cunet", "art", f"noise{i}"))
        supported.add(("cunet", "art", f"noise{i}_scale2x"))
    supported.add(("cunet", "art", "scale1x"))
    supported.add(("cunet", "art", "scale2x"))
    return supported


SUPPORTED_METHODS = _build_supported()


def resolve_method_name(method: str, noise_level: int) -> str:
    """模块参数 (method, noise_level) → ONNX method 名（script.js process() 映射）。"""
    if method == "noise":
        return f"noise{noise_level}"
    if method == "noise_scale":
        return f"noise{noise_level}_scale2x"
    if method == "noise_scale4x":
        return f"noise{noise_level}_scale4x"
    if method == "scale":
        return "scale2x"
    if method == "scale4x":
        return "scale4x"
    raise RunnerError(f"unknown method: {method!r}")


def alpha_method_name(method_name: str) -> str:
    """alpha 通道模型选择（script.js process()：同倍率 scale 模型复用）。"""
    if "scale2x" in method_name:
        return "scale2x"
    if "scale4x" in method_name:
        return "scale4x"
    return "scale1x"


def calc_tile_size(arch: str, tile_size: int, scale: int, offset: int) -> int:
    """用户 tile_size → 实际推理 tile（script.js calc_tile_size_{swin_unet,cunet}）。

    swin_unet：向上凑到满足 (t-16)%12==0 且 (t-16)%16==0 的最小值；
    cunet：按 ((t*scale + offset*2) - adj)/scale 重算（adj=16 if scale==1 else 32）
    并向下取 4 的倍数——因此 cunet 实际 tile 可大于声明值。
    """
    if arch == "swin_unet":
        while not ((tile_size - 16) % 12 == 0 and (tile_size - 16) % 16 == 0):
            tile_size += 1
        return tile_size
    adj = 16 if scale == 1 else 32
    t = ((tile_size * scale + offset * 2) - adj) // scale
    return t - (t % 4)


def calc_parameters(
    x_h: int, x_w: int, scale: int, offset: int, tile_size: int,
    blend_size: int = BLEND_SIZE,
) -> dict:
    """瓦片铺排参数（script.js SeamBlending.calc_parameters；同源
    nunif/utils/seam_blending.py）。返回 dict 键与 JS 对象属性一致。"""
    p: dict = {}
    p["y_h"] = x_h * scale
    p["y_w"] = x_w * scale
    p["input_offset"] = math.ceil(offset / scale)
    p["input_blend_size"] = math.ceil(blend_size / scale)
    p["input_tile_step"] = tile_size - (p["input_offset"] * 2 + p["input_blend_size"])
    p["output_tile_step"] = p["input_tile_step"] * scale
    h_blocks = w_blocks = 0
    input_h = input_w = 0
    while input_h < x_h + p["input_offset"] * 2:
        input_h = h_blocks * p["input_tile_step"] + tile_size
        h_blocks += 1
    while input_w < x_w + p["input_offset"] * 2:
        input_w = w_blocks * p["input_tile_step"] + tile_size
        w_blocks += 1
    p["h_blocks"] = h_blocks
    p["w_blocks"] = w_blocks
    p["y_buffer_h"] = input_h * scale
    p["y_buffer_w"] = input_w * scale
    p["pad"] = [
        p["input_offset"],
        input_w - (x_w + p["input_offset"]),
        p["input_offset"],
        input_h - (x_h + p["input_offset"]),
    ]
    return p


# ── 数值编排（纯 numpy，无 ORT 依赖，便于单测） ───────────────────────


def to_input(rgba: np.ndarray, keep_alpha: bool):
    """HWC uint8 RGBA（或 RGB，按不透明处理）→ CHW float32 0-1
    （script.js to_input 移植）。

    keep_alpha=True：返回 (rgb[1,3,H,W], alpha1[1,1,H,W], alpha3[1,3,H,W])；
    keep_alpha=False：alpha 按白底合成（bg_color=1.0）→ rgb[1,3,H,W]。
    """
    if rgba.shape[2] == 3:
        rgba = np.concatenate(
            [rgba, np.full(rgba.shape[:2] + (1,), 255, np.uint8)], axis=2
        )
    arr = rgba.astype(np.float32) / 255.0
    if keep_alpha:
        rgb = np.ascontiguousarray(arr[:, :, :3].transpose(2, 0, 1))
        alpha = arr[:, :, 3]
        alpha1 = np.ascontiguousarray(alpha[None])
        alpha3 = np.ascontiguousarray(np.repeat(alpha1, 3, axis=0))
        return rgb[None], alpha1[None], alpha3[None]
    a = arr[:, :, 3:4]
    comp = arr[:, :, :3] * a + (1.0 - a) * 1.0
    rgb = np.ascontiguousarray(comp.transpose(2, 0, 1))
    return rgb[None]


def to_output_image(rgb: np.ndarray, alpha3: Optional[np.ndarray]) -> Image.Image:
    """CHW float 0-1 → PIL（script.js to_image_data：+0.49999 四舍五入；
    alpha 取 3 通道均值）。"""
    hwc = np.clip(rgb.transpose(1, 2, 0) * 255.0 + 0.49999, 0, 255).astype(np.uint8)
    if alpha3 is not None:
        a = np.clip(alpha3.mean(axis=0) * 255.0 + 0.49999, 0, 255).astype(np.uint8)
        rgba = np.concatenate([hwc, a[:, :, None]], axis=2)
        return Image.fromarray(rgba, "RGBA")
    return Image.fromarray(hwc, "RGB")


def check_single_color(
    tile_x: np.ndarray, tile_alpha3: Optional[np.ndarray], keep_alpha: bool
) -> Optional[tuple]:
    """单色瓦片判定（script.js check_single_color；color_stability 旁路）。

    tile_x [1,3,h,w]；返回 None=非单色，或 (r, g, b, a) float 0-1。
    keep_alpha=False 时按白底合成（与 to_input 同规则）。"""
    x = tile_x[0]
    first = x[:, 0, 0]
    if not np.array_equal(x, np.broadcast_to(first[:, None, None], x.shape)):
        return None
    if tile_alpha3 is not None:
        a = float(tile_alpha3[0, 0, 0, 0])
        if not np.array_equal(
            tile_alpha3[0], np.full_like(tile_alpha3[0], a)
        ):
            return None
    else:
        a = 1.0
    if keep_alpha:
        return (float(first[0]), float(first[1]), float(first[2]), a)
    r, g, b = (float(v) * a + (1.0 - a) * 1.0 for v in first)
    return (r, g, b, 1.0)


def single_color_tiles(color: tuple, size: int) -> tuple[np.ndarray, np.ndarray]:
    """单色旁路输出张量（script.js create_single_color_tensor；CHW）。"""
    r, g, b, a = color
    rgb = np.empty((1, 3, size, size), np.float32)
    rgb[0, 0] = r
    rgb[0, 1] = g
    rgb[0, 2] = b
    alpha3 = np.full((1, 3, size, size), a, np.float32)
    return rgb, alpha3


class SeamBlending:
    """瓦片累积加权混合（script.js SeamBlending 的 numpy 向量化等价）。

    pixels/weights 为输出空间 [3, y_buffer_h, y_buffer_w] 缓冲；filter 为
    create_seam_blending_filter 辅助模型产出的 [3, oh, ow] 权重核。"""

    def __init__(self, y_buffer_h: int, y_buffer_w: int, blend_filter: np.ndarray):
        self.pixels = np.zeros((3, y_buffer_h, y_buffer_w), np.float32)
        self.weights = np.zeros_like(self.pixels)
        self.filter = blend_filter
        self.oh = int(blend_filter.shape[1])
        self.ow = int(blend_filter.shape[2])

    def update(self, tile_y: np.ndarray, h_block: int, w_block: int, output_step: int) -> None:
        r = h_block * output_step
        c = w_block * output_step
        rs = slice(r, r + self.oh)
        cs = slice(c, c + self.ow)
        region_w = self.weights[:, rs, cs]
        region_p = self.pixels[:, rs, cs]
        next_w = region_w + self.filter
        old_w = region_w / next_w
        self.pixels[:, rs, cs] = region_p * old_w + tile_y * (1.0 - old_w)
        self.weights[:, rs, cs] = next_w


# ── 会话缓存（进程内懒加载；EP_BACKEND 决定 provider） ────────────────

_SESSION_LOCK = threading.Lock()
_SESSIONS: dict[str, "object"] = {}


def available_providers() -> list[str]:
    """当前 onnxruntime 构建可用的 EP（/info 展示；无 ort 时兜底 cpu）。"""
    try:
        import onnxruntime as ort
    except ImportError:
        return ["CPUExecutionProvider"]
    return list(ort.get_available_providers())


def _resolve_providers() -> tuple[list[str], list[dict]]:
    backend = os.environ.get("EP_BACKEND", "cpu").strip().lower() or "cpu"
    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover — venv 缺依赖
        raise RunnerError(f"onnxruntime is not installed: {exc}") from exc
    avail = ort.get_available_providers()
    if backend == "cuda" and "CUDAExecutionProvider" in avail:
        try:
            index = int(os.environ.get("EP_DEVICE_INDEX", "0") or "0")
        except ValueError:
            index = 0
        return (
            ["CUDAExecutionProvider", "CPUExecutionProvider"],
            [{"device_id": str(max(0, index))}, {}],
        )
    return ["CPUExecutionProvider"], [{}]


def get_sessions() -> dict[str, "object"]:
    return _SESSIONS


def reset_sessions() -> None:
    """清空会话缓存（测试/更换 backend 后用）。"""
    with _SESSION_LOCK:
        _SESSIONS.clear()


def _session(path: Path):
    import onnxruntime as ort

    key = str(path)
    with _SESSION_LOCK:
        sess = _SESSIONS.get(key)
        if sess is None:
            providers, provider_options = _resolve_providers()
            sess = ort.InferenceSession(
                key, providers=providers, provider_options=provider_options
            )
            _SESSIONS[key] = sess
        return sess


def _run(path: Path, feeds: dict) -> np.ndarray:
    return _session(path).run(None, feeds)[0]


def _int64(v: int) -> np.ndarray:
    return np.asarray(v, dtype=np.int64)


# ── utils 辅助模型调用（script.js padding/tta_*/alpha_border_padding） ─


def _pad(x: np.ndarray, models_root: Path, mode: str,
         left: int, right: int, top: int, bottom: int) -> np.ndarray:
    return _run(
        models_root / "utils" / f"{mode}_pad.onnx",
        {
            "x": x,
            "left": _int64(left), "right": _int64(right),
            "top": _int64(top), "bottom": _int64(bottom),
        },
    )


def _alpha_border_padding(
    models_root: Path, rgb: np.ndarray, alpha1: np.ndarray, offset: int
) -> np.ndarray:
    """边界色外推（script.js alpha_border_padding；进 [3,H,W]/[1,H,W]，
    出 [3,H,W] → 回 [1,3,H,W]）。"""
    y = _run(
        models_root / "utils" / "alpha_border_padding.onnx",
        {
            "rgb": np.ascontiguousarray(rgb[0]),
            "alpha": np.ascontiguousarray(alpha1[0]),
            "offset": _int64(offset),
        },
    )
    if y.shape != rgb[0].shape:
        raise RunnerError(
            f"alpha_border_padding changed dims: {rgb[0].shape} -> {y.shape}"
        )
    return y[None]


def _seam_blending_filter(
    models_root: Path, scale: int, offset: int, tile_size: int
) -> np.ndarray:
    return _run(
        models_root / "utils" / "create_seam_blending_filter.onnx",
        {"scale": _int64(scale), "offset": _int64(offset), "tile_size": _int64(tile_size)},
    )


# ── 模型根解析（EP_MODEL_DIR：已解压目录 / 平台下载 zip 惰性解压） ────


def _has_models_layout(d: Path) -> bool:
    return (
        (d / "utils" / "create_seam_blending_filter.onnx").is_file()
        and (d / "swin_unet").is_dir()
    )


def _find_models_root(base: Path, deep: bool) -> Optional[Path]:
    """定位含 onnx_models 布局的根目录（zip 内层多一级 onnx_models/）。"""
    if _has_models_layout(base):
        return base
    try:
        if deep:
            for hit in sorted(base.rglob("create_seam_blending_filter.onnx")):
                cand = hit.parent.parent
                if _has_models_layout(cand):
                    return cand
        else:
            for child in sorted(base.iterdir()):
                if child.is_dir() and _has_models_layout(child):
                    return child
    except OSError:
        return None
    return None


def extracted_zip_candidate(zip_path: Path) -> Path:
    """zip → 同目录 `<name>-extracted/` 约定（与 waifu2x_runner 一致）。"""
    return zip_path.parent / (zip_path.stem + "-extracted")


def extract_model_archive(zip_path: Path, dest: Optional[Path] = None) -> Path:
    """幂等解压模型 zip；返回解压目录。zip 内无 onnx_models 布局 → 报错。"""
    dest = dest or extracted_zip_candidate(zip_path)
    if _find_models_root(dest, deep=True) is not None:
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            parts = Path(info.filename).parts
            if Path(info.filename).is_absolute() or ".." in parts:
                raise ModelNotFoundError(
                    f"unsafe path in model archive: {info.filename!r}"
                )
        zf.extractall(dest)
    if _find_models_root(dest, deep=True) is None:
        raise ModelNotFoundError(
            f"model archive has no onnx_models layout: {zip_path}"
        )
    return dest


def find_model_archive(env_dir: Optional[str]) -> Optional[Path]:
    """定位待解压的 zip：EP_MODEL_DIR 本身是 zip，或其目录下的单个 zip。"""
    if not env_dir:
        return None
    base = Path(env_dir)
    if base.is_file() and base.suffix.lower() == ".zip":
        return base
    if base.is_dir():
        try:
            zips = sorted(p for p in base.glob("*.zip") if p.is_file())
        except OSError:
            return None
        if len(zips) == 1:
            return zips[0]
    return None


def resolve_models_root(env_dir: Optional[str]) -> Path:
    """EP_MODEL_DIR → onnx_models 根目录（zip 惰性解压）。"""
    if not env_dir:
        raise ModelNotFoundError("EP_MODEL_DIR is not set")
    base = Path(env_dir)
    if base.is_file() and base.suffix.lower() == ".zip":
        base = extract_model_archive(base)
    if base.is_dir():
        hit = _find_models_root(base, deep=True)
        if hit is not None:
            return hit
    raise ModelNotFoundError(f"no onnx_models layout found under {env_dir!r}")


def peek_model_state() -> tuple[str, str]:
    """health 快速探测（只做目录检查，无网络/无解压副作用）。

    返回 (state, reason)；state ∈ {"ok", "starting", "unavailable"}。"""
    env_dir = os.environ.get("EP_MODEL_DIR")
    if not env_dir:
        return "unavailable", "EP_MODEL_DIR is not set"
    base = Path(env_dir)
    if base.is_file() and base.suffix.lower() == ".zip":
        dest = extracted_zip_candidate(base)
        if _find_models_root(dest, deep=True) is not None:
            return "ok", str(dest)
        return "starting", f"model archive not extracted yet: {env_dir}"
    if base.is_dir():
        if _find_models_root(base, deep=False) is not None:
            return "ok", str(base)
        if _find_models_root(base, deep=True) is not None:
            return "ok", str(base)
        archive = find_model_archive(env_dir)
        if archive is not None:
            return "starting", f"model archive not extracted yet: {archive}"
        return "unavailable", f"no onnx_models layout under {env_dir}"
    return "unavailable", f"EP_MODEL_DIR does not exist: {env_dir}"


# ── 输出路径（realesr / waifu2x 同款规则） ────────────────────────────


def build_output_path(params: dict) -> Path:
    """输出路径：params.output_path（执行器注入）优先；否则
    `<EP_WORKSPACE>/waifu2x-unlimited/<uuid>.<ext>`。"""
    injected = params.get("output_path")
    if injected:
        out = Path(str(injected)).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        return out
    ws = os.environ.get("EP_WORKSPACE") or ""
    out_dir = (Path(ws) if ws else Path(tempfile.gettempdir())) / MODULE_ID
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{uuid.uuid4().hex}.{params['format']}"


def image_timeout() -> int:
    return int(os.environ.get("WAIFU2X_UNLIMITED_IMAGE_TIMEOUT", "1800") or "1800")


def _max_output_pixels() -> int:
    return int(
        os.environ.get("WAIFU2X_UNLIMITED_MAX_OUTPUT_PIXELS", "64000000")
        or "64000000"
    )


# ── 瓦片渲染主循环（script.js onnx_runner.tiled_render 移植） ─────────


def _tiled_render(
    models_root: Path,
    *,
    rgb: np.ndarray,
    alpha3: Optional[np.ndarray],
    arch: str,
    style: str,
    method_name: str,
    tile_size: int,
    tta_level: int,
    deadline: float,
    on_progress: Optional[Callable[[int], None]] = None,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    cfg = ARCH_STYLE_CONFIG[arch][style]
    scale = method_scale(method_name)
    offset = method_offset(arch, method_name)
    has_alpha = alpha3 is not None
    model_path = models_root / arch / style / f"{method_name}.onnx"
    if not model_path.is_file():
        raise ModelNotFoundError(f"model file not found: {model_path}")
    alpha_path: Optional[Path] = None
    if has_alpha:
        alpha_path = models_root / arch / style / f"{alpha_method_name(method_name)}.onnx"
        if not alpha_path.is_file():
            raise ModelNotFoundError(f"alpha model file not found: {alpha_path}")

    p = calc_parameters(rgb.shape[2], rgb.shape[3], scale, offset, tile_size)

    # padding（script.js：SeamBlending 基于未 pad 的原始 dims 计算）
    left, right, top, bottom = p["pad"]
    rgb = _pad(rgb, models_root, cfg["padding"], left, right, top, bottom)
    if has_alpha:
        alpha3 = _pad(alpha3, models_root, cfg["padding"], left, right, top, bottom)

    blend_filter = _seam_blending_filter(models_root, scale, offset, tile_size)
    expected_shape = (3, tile_size * scale - offset * 2, tile_size * scale - offset * 2)
    if tuple(blend_filter.shape) != expected_shape:
        raise RunnerError(
            f"unexpected seam blending filter shape: {blend_filter.shape} "
            f"(expected {expected_shape})"
        )
    buffer = SeamBlending(p["y_buffer_h"], p["y_buffer_w"], blend_filter)
    alpha_buffer = SeamBlending(p["y_buffer_h"], p["y_buffer_w"], blend_filter)

    utils_dir = models_root / "utils"
    total = p["h_blocks"] * p["w_blocks"]
    done = 0
    last_pct = -1
    for h_i in range(p["h_blocks"]):
        for w_i in range(p["w_blocks"]):
            if time.monotonic() > deadline:
                raise RunnerTimeout(
                    f"waifu2x-unlimited inference timed out "
                    f"({image_timeout()}s budget; {done}/{total} tiles done)"
                )
            r = h_i * p["input_tile_step"]
            c = w_i * p["input_tile_step"]
            tile_x = np.ascontiguousarray(rgb[0:1, :, r:r + tile_size, c:c + tile_size])
            tile_a = None
            if has_alpha:
                tile_a = np.ascontiguousarray(
                    alpha3[0:1, :, r:r + tile_size, c:c + tile_size]
                )
            single = (
                check_single_color(tile_x, tile_a, has_alpha)
                if cfg["color_stability"]
                else None
            )
            if single is None:
                if tta_level > 0:
                    tile_x = _run(
                        utils_dir / "tta_split.onnx",
                        {"x": tile_x, "tta_level": _int64(tta_level)},
                    )
                tile_y = _run(model_path, {"x": tile_x})
                if tta_level > 0:
                    tile_y = _run(
                        utils_dir / "tta_merge.onnx",
                        {"x": tile_y, "tta_level": _int64(tta_level)},
                    )
                tile_ay = _run(alpha_path, {"x": tile_a}) if has_alpha else None
            else:
                size = tile_size * scale - offset * 2
                tile_y, tile_ay_arr = single_color_tiles(single, size)
                tile_ay = tile_ay_arr if has_alpha else None
            buffer.update(tile_y[0], h_i, w_i, p["output_tile_step"])
            if has_alpha:
                alpha_buffer.update(tile_ay[0], h_i, w_i, p["output_tile_step"])
            done += 1
            if on_progress is not None:
                pct = done * 100 // total
                if pct != last_pct:
                    last_pct = pct
                    try:
                        on_progress(pct)
                    except Exception:  # 回调异常不拖垮推理
                        pass
    y = buffer.pixels[:, : p["y_h"], : p["y_w"]].copy()
    ya = (
        alpha_buffer.pixels[:, : p["y_h"], : p["y_w"]].copy()
        if has_alpha
        else None
    )
    return y, ya


# ── 入口 ─────────────────────────────────────────────────────────────


def run_inference(
    *,
    input_bytes: bytes,
    input_filename: str,
    params: dict,
    on_progress: Optional[Callable[[int], None]] = None,
) -> Path:
    """同步执行一次 waifu2x-unlimited 图像推理，返回输出文件绝对路径。

    抛出：ModelNotFoundError / InputTooLargeError / RunnerTimeout / RunnerError。
    """
    suffix = Path(input_filename or "").suffix.lower()
    if suffix not in IMAGE_EXTS:
        raise RunnerError(f"unsupported input type: {suffix or '(no suffix)'}")
    try:
        rgba = Image.open(io.BytesIO(input_bytes)).convert("RGBA")
    except Exception as exc:
        raise RunnerError(f"cannot decode image: {exc}") from exc
    width, height = rgba.size

    arch = str(params["arch"])
    style = str(params["style"])
    method_name = resolve_method_name(str(params["method"]), int(params["noise_level"]))
    if (arch, style, method_name) not in SUPPORTED_METHODS:
        raise RunnerError(
            f"unsupported combination: arch={arch!r} style={style!r} "
            f"method={method_name!r}"
        )
    scale = method_scale(method_name)
    offset = method_offset(arch, method_name)
    tile_size = calc_tile_size(arch, int(params["tile_size"]), scale, offset)
    if width * height * scale * scale > _max_output_pixels():
        raise InputTooLargeError(
            f"{width}x{height} x{scale} exceeds output pixel budget "
            f"({_max_output_pixels()}); use a smaller image or lower scale"
        )

    injected = bool(params.get("output_path"))
    out_path = build_output_path(params)
    try:
        models_root = resolve_models_root(os.environ.get("EP_MODEL_DIR"))
        keep_alpha = bool(params.get("alpha", True)) and _has_alpha_channel(rgba)
        feeds = to_input(np.asarray(rgba), keep_alpha)
        if keep_alpha:
            rgb, alpha1, alpha3 = feeds
            rgb = _alpha_border_padding(models_root, rgb, alpha1, offset)
        else:
            rgb = feeds
            alpha3 = None
        deadline = time.monotonic() + image_timeout()
        y, ya = _tiled_render(
            models_root,
            rgb=rgb,
            alpha3=alpha3,
            arch=arch,
            style=style,
            method_name=method_name,
            tile_size=tile_size,
            tta_level=int(params.get("tta_level", 0) or 0),
            deadline=deadline,
            on_progress=on_progress,
        )
        img = to_output_image(y, ya)
        img.save(out_path, format=str(params["format"]).upper())
        return out_path
    except BaseException:
        # 失败时清理自建输出（执行器注入的 output_path 归平台所有，不碰）
        if not injected:
            try:
                out_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def _has_alpha_channel(rgba: Image.Image) -> bool:
    """任一像素 alpha < 255 即视为带透明（script.js check_alpha_channel）。"""
    alpha = np.asarray(rgba.getchannel("A"))
    return bool((alpha < 255).any())
