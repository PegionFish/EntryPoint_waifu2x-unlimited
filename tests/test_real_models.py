"""test_real_models.py — 真权重冒烟测试（默认跳过）。

运行前提（本地真机验证）：
    1. EP_MODEL_DIR 指向已解压/可解析的 waifu2x-onnx-20250502 模型目录
       （如 EntryPoint models/waifu2x-onnx-20250502，含 onnx_models/ 布局）；
    2. venv 内装有 onnxruntime；
    3. WAIFU2X_UNLIMITED_REAL_SMOKE=1。

    cd modules/waifu2x-unlimited && \\
    WAIFU2X_UNLIMITED_REAL_SMOKE=1 \\
    EP_MODEL_DIR=/home/bob/EntryPoint/models/waifu2x-onnx-20250502 \\
    ../../runtime/venvs/waifu2x-unlimited/bin/python -m pytest tests -q -k real
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

_TESTS_DIR = Path(__file__).resolve().parent
_MODULE_DIR = _TESTS_DIR.parent
for _p in (str(_TESTS_DIR), str(_MODULE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import unlimited_runner as runner  # noqa: E402

SMOKE = os.environ.get("WAIFU2X_UNLIMITED_REAL_SMOKE") == "1"

pytestmark = pytest.mark.skipif(
    not SMOKE, reason="set WAIFU2X_UNLIMITED_REAL_SMOKE=1 with real EP_MODEL_DIR"
)


def _png(w=32, h=24, alpha=False) -> bytes:
    yy, xx = np.mgrid[0:h, 0:w]
    arr = np.stack(
        [xx * 8 % 256, yy * 10 % 256, np.full_like(xx, 90)], axis=-1
    ).astype(np.uint8)
    mode = "RGB"
    if alpha:
        a = np.full((h, w, 1), 255, np.uint8)
        a[: h // 2, :, 0] = 100
        arr = np.concatenate([arr, a], axis=-1)
        mode = "RGBA"
    buf = io.BytesIO()
    Image.fromarray(arr, mode).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def models_root():
    root = runner.resolve_models_root(os.environ.get("EP_MODEL_DIR"))
    runner.reset_sessions()
    yield root
    runner.reset_sessions()


def test_real_swin_unet_scale2x(models_root, tmp_path):
    params = {
        "arch": "swin_unet", "style": "art", "method": "scale",
        "noise_level": 0, "tta_level": 0, "tile_size": 64,
        "alpha": True, "format": "png",
    }
    out = runner.run_inference(
        input_bytes=_png(), input_filename="in.png", params=params
    )
    assert out.is_file()
    with Image.open(out) as img:
        assert img.size == (64, 48)
        assert img.mode == "RGB"


def test_real_swin_unet_alpha(models_root):
    params = {
        "arch": "swin_unet", "style": "art", "method": "noise_scale",
        "noise_level": 1, "tta_level": 0, "tile_size": 64,
        "alpha": True, "format": "png",
    }
    out = runner.run_inference(
        input_bytes=_png(alpha=True), input_filename="in.png", params=params
    )
    with Image.open(out) as img:
        assert img.size == (64, 48)
        assert img.mode == "RGBA"


def test_real_swin_unet_scale4x(models_root):
    params = {
        "arch": "swin_unet", "style": "art", "method": "scale4x",
        "noise_level": 0, "tta_level": 0, "tile_size": 64,
        "alpha": True, "format": "png",
    }
    out = runner.run_inference(
        input_bytes=_png(w=16, h=12), input_filename="in.png", params=params
    )
    with Image.open(out) as img:
        assert img.size == (64, 48)


def test_real_cunet_noise(models_root):
    params = {
        "arch": "cunet", "style": "art", "method": "noise",
        "noise_level": 2, "tta_level": 0, "tile_size": 128,
        "alpha": True, "format": "png",
    }
    out = runner.run_inference(
        input_bytes=_png(), input_filename="in.png", params=params
    )
    with Image.open(out) as img:
        assert img.size == (32, 24)  # noise = 1x


def test_real_tta_and_photo(models_root):
    params = {
        "arch": "swin_unet", "style": "photo", "method": "scale",
        "noise_level": 0, "tta_level": 1, "tile_size": 64,
        "alpha": True, "format": "png",
    }
    out = runner.run_inference(
        input_bytes=_png(), input_filename="in.png", params=params
    )
    with Image.open(out) as img:
        assert img.size == (64, 48)


def test_real_utils_helpers_exist(models_root):
    for name in (
        "replication_pad", "reflection_pad", "tta_split", "tta_merge",
        "create_seam_blending_filter", "alpha_border_padding",
    ):
        assert (models_root / "utils" / f"{name}.onnx").is_file(), name
