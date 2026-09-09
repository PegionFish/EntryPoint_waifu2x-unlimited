"""test_render_math.py — 编排数学与瓦片渲染单测（假会话驱动，无真权重）。

覆盖：method/scale/offset 映射、calc_tile_size（swin/cunet 两公式）、
calc_parameters（与 script.js SeamBlending.calc_parameters 手算对齐）、
单色旁路判定、SeamBlending.update 重叠混合、端到端 _tiled_render
（RGB / RGBA / 多瓦片 / TTA / 单色旁路 / 输出像素预算）。
"""

from __future__ import annotations

import sys
import time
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
from conftest import install_fake_sessions  # noqa: E402


# ── method / scale / offset 映射 ──────────────────────────────────────


def test_resolve_method_name_mapping():
    assert runner.resolve_method_name("noise", 2) == "noise2"
    assert runner.resolve_method_name("noise_scale", 0) == "noise0_scale2x"
    assert runner.resolve_method_name("noise_scale4x", 3) == "noise3_scale4x"
    assert runner.resolve_method_name("scale", 0) == "scale2x"
    assert runner.resolve_method_name("scale4x", 0) == "scale4x"


def test_alpha_method_mapping():
    # script.js process()：含 scale2x/scale4x 用同倍率模型，否则 scale1x
    assert runner.alpha_method_name("noise0") == "scale1x"
    assert runner.alpha_method_name("noise3") == "scale1x"
    assert runner.alpha_method_name("noise0_scale2x") == "scale2x"
    assert runner.alpha_method_name("scale2x") == "scale2x"
    assert runner.alpha_method_name("noise0_scale4x") == "scale4x"
    assert runner.alpha_method_name("scale4x") == "scale4x"


def test_method_scale_and_offset():
    assert (runner.method_scale("noise0"), runner.method_offset("swin_unet", "noise0")) == (1, 8)
    assert (runner.method_scale("scale2x"), runner.method_offset("swin_unet", "scale2x")) == (2, 16)
    assert (runner.method_scale("scale4x"), runner.method_offset("swin_unet", "scale4x")) == (4, 32)
    assert (runner.method_scale("noise1"), runner.method_offset("cunet", "noise1")) == (1, 28)
    assert (runner.method_scale("noise1_scale2x"), runner.method_offset("cunet", "noise1_scale2x")) == (2, 36)


def test_supported_combinations():
    assert ("swin_unet", "art", "scale4x") in runner.SUPPORTED_METHODS
    assert ("swin_unet", "photo", "noise3_scale4x") in runner.SUPPORTED_METHODS
    assert ("swin_unet", "art_scan", "noise0") in runner.SUPPORTED_METHODS
    # cunet：仅 art、最高 2x
    assert ("cunet", "art", "scale2x") in runner.SUPPORTED_METHODS
    assert ("cunet", "art", "scale4x") not in runner.SUPPORTED_METHODS
    assert ("cunet", "photo", "noise0") not in runner.SUPPORTED_METHODS
    assert ("cunet", "art_scan", "noise0") not in runner.SUPPORTED_METHODS


# ── calc_tile_size（script.js 两公式） ────────────────────────────────


def test_calc_tile_size_swin_unet():
    calc = lambda t: runner.calc_tile_size("swin_unet", t, 2, 16)  # noqa: E731
    assert calc(256) == 256  # (240%12==0, 240%16==0)
    assert calc(64) == 64
    assert calc(255) == 256  # 向上凑合法值
    assert calc(100) == 112  # (96%12==0, 96%16==0)
    assert calc(1024) == 1024


def test_calc_tile_size_cunet():
    # scale2/offset36: ((t*2+72)-32)/2 = t+20，向下取 4 倍数
    assert runner.calc_tile_size("cunet", 128, 2, 36) == 148
    assert runner.calc_tile_size("cunet", 127, 2, 36) == 147 - (147 % 4)
    # scale1/offset28: ((t+56)-16)/1 = t+40
    assert runner.calc_tile_size("cunet", 100, 1, 28) == 140


# ── calc_parameters（script.js SeamBlending.calc_parameters 手算对齐） ─


def test_calc_parameters_single_block():
    # 16x12 输入、scale2、offset16、tile64：手算（见测试注释推导）
    p = runner.calc_parameters(12, 16, 2, 16, 64)
    assert p["input_offset"] == 8
    assert p["input_blend_size"] == 8
    assert p["input_tile_step"] == 64 - (8 * 2 + 8) == 40
    assert p["output_tile_step"] == 80
    assert (p["h_blocks"], p["w_blocks"]) == (1, 1)
    assert p["y_buffer_h"] == 128 and p["y_buffer_w"] == 128
    assert p["pad"] == [8, 40, 8, 44]
    assert (p["y_h"], p["y_w"]) == (24, 32)


def test_calc_parameters_multi_block():
    # 100x80 输入、scale2、offset16、tile64
    p = runner.calc_parameters(80, 100, 2, 16, 64)
    assert p["input_tile_step"] == 40
    # h: 0<96 → 64; 64<96 → 104 ≥ 96 → 2 块；w: 64<116, 104<116 → 144 → 3 块
    assert (p["h_blocks"], p["w_blocks"]) == (2, 3)
    assert (p["y_buffer_h"], p["y_buffer_w"]) == (208, 288)
    assert p["pad"] == [8, 144 - (100 + 8), 8, 104 - (80 + 8)]


# ── 单色旁路判定（script.js check_single_color） ──────────────────────


def test_check_single_color_rgb():
    tile = np.full((1, 3, 4, 4), 0.5, np.float32)
    out = runner.check_single_color(tile, None, keep_alpha=False)
    assert out == (0.5, 0.5, 0.5, 1.0)


def test_check_single_color_composite():
    # a=0.5、r=0.2 → 合成后 0.2*0.5+0.5 = 0.6（keep_alpha=False 白底合成）
    tile = np.full((1, 3, 2, 2), 0.2, np.float32)
    alpha3 = np.full((1, 3, 2, 2), 0.5, np.float32)
    out = runner.check_single_color(tile, alpha3, keep_alpha=False)
    assert out[0] == pytest.approx(0.6)
    assert out[3] == 1.0


def test_check_single_color_keep_alpha():
    tile = np.full((1, 3, 2, 2), 0.2, np.float32)
    alpha3 = np.full((1, 3, 2, 2), 0.5, np.float32)
    out = runner.check_single_color(tile, alpha3, keep_alpha=True)
    assert out[0] == pytest.approx(0.2)
    assert out[3] == pytest.approx(0.5)


def test_check_single_color_rejects_gradient():
    tile = np.zeros((1, 3, 2, 2), np.float32)
    tile[0, 0, 0, 1] = 0.1
    assert runner.check_single_color(tile, None, keep_alpha=False) is None
    tile = np.zeros((1, 3, 2, 2), np.float32)
    alpha3 = np.zeros((1, 3, 2, 2), np.float32)
    alpha3[0, 0, 1, 1] = 0.3
    assert runner.check_single_color(tile, alpha3, keep_alpha=True) is None


# ── SeamBlending.update（script.js 累积加权混合的向量化等价） ─────────


def test_seam_blending_single_tile_passthrough():
    filt = np.ones((3, 8, 8), np.float32)
    sb = runner.SeamBlending(8, 8, filt)
    tile = np.arange(3 * 8 * 8, dtype=np.float32).reshape(3, 8, 8)
    sb.update(tile, 0, 0, 8)
    assert np.array_equal(sb.pixels, tile)


def test_seam_blending_overlap_averages():
    # 全 1 权重核、输出步距 4 < 瓦片 8 → 重叠 4 像素取均值
    filt = np.ones((3, 8, 8), np.float32)
    sb = runner.SeamBlending(12, 8, filt)
    t1 = np.full((3, 8, 8), 1.0, np.float32)
    t2 = np.full((3, 8, 8), 3.0, np.float32)
    sb.update(t1, 0, 0, 4)
    sb.update(t2, 1, 0, 4)
    assert np.all(sb.pixels[:, 0:4, :] == 1.0)
    assert np.all(sb.pixels[:, 4:8, :] == 2.0)  # (1+3)/2
    assert np.all(sb.pixels[:, 8:12, :] == 3.0)


# ── 端到端 _tiled_render（假会话；最近邻放大可作精确断言） ────────────


def _to_u8(z: np.ndarray) -> np.ndarray:
    """与 runner.to_output_image 同一取整规则：z*255 + 0.49999 截断。"""
    return np.clip(z * 255.0 + 0.49999, 0, 255).astype(np.uint8)


def _gradient_rgba(w: int, h: int, alpha: bool = False) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    rgb = np.stack(
        [
            (xx * 255 // max(1, w - 1)),
            (yy * 255 // max(1, h - 1)),
            np.full_like(xx, 128),
        ],
        axis=-1,
    ).astype(np.uint8)
    if alpha:
        a = np.full((h, w, 1), 255, np.uint8)
        a[: h // 2, :, 0] = 128
        return np.concatenate([rgb, a], axis=-1)
    return rgb


def _render(models_root: Path, **kw):
    params = {
        "arch": "swin_unet", "style": "art", "method": "scale",
        "noise_level": 0, "tta_level": 0, "tile_size": 64,
    }
    params.update(kw)
    method_name = runner.resolve_method_name(params["method"], params["noise_level"])
    rgba = kw.pop("_rgba")
    feeds = runner.to_input(rgba, keep_alpha=params.pop("_keep_alpha", False))
    if isinstance(feeds, tuple):
        rgb, alpha1, alpha3 = feeds
        rgb = runner._alpha_border_padding(models_root, rgb, alpha1, 16)
    else:
        rgb = feeds
        alpha3 = None
    deadline = time.monotonic() + 60
    return runner._tiled_render(
        models_root,
        rgb=rgb, alpha3=alpha3,
        arch=params["arch"], style=params["style"],
        method_name=method_name,
        tile_size=runner.calc_tile_size(
            params["arch"], params["tile_size"],
            runner.method_scale(method_name),
            runner.method_offset(params["arch"], method_name),
        ),
        tta_level=params["tta_level"],
        deadline=deadline,
    )


def test_tiled_render_rgb_single_tile(tmp_path):
    onnx_root = tmp_path / "onnx_models"
    install_fake_sessions(_make_tree(tmp_path))
    rgba = _gradient_rgba(16, 12)
    y, ya = _render(tmp_path / "onnx_models", _rgba=rgba)
    assert ya is None
    expected = np.repeat(np.repeat(rgba[:, :, :3], 2, axis=0), 2, axis=1)
    assert y.shape == (3, 24, 32)
    # 假模型 = 最近邻 2x（相位一致）→ 与直接 2x 逐像素相同
    assert np.array_equal(_to_u8(y.transpose(1, 2, 0)), expected)


def test_tiled_render_rgb_multi_tile(tmp_path):
    install_fake_sessions(_make_tree(tmp_path))
    rgba = _gradient_rgba(100, 80)  # 6 瓦片（2x3），重叠区混合
    y, _ = _render(tmp_path / "onnx_models", _rgba=rgba, tile_size=64)
    expected = np.repeat(np.repeat(rgba[:, :, :3], 2, axis=0), 2, axis=1)
    assert y.shape == (3, 160, 200)
    assert np.array_equal(_to_u8(y.transpose(1, 2, 0)), expected)


def test_tiled_render_rgba_alpha_path(tmp_path):
    install_fake_sessions(_make_tree(tmp_path))
    rgba = _gradient_rgba(16, 12, alpha=True)
    y, ya = _render(tmp_path / "onnx_models", _rgba=rgba, _keep_alpha=True)
    assert ya is not None
    expected_rgb = np.repeat(np.repeat(rgba[:, :, :3], 2, axis=0), 2, axis=1)
    expected_a = np.repeat(np.repeat(rgba[:, :, 3], 2, axis=0), 2, axis=1)
    assert np.array_equal(_to_u8(y.transpose(1, 2, 0)), expected_rgb)
    # alpha3 三通道相同 → 均值即原 alpha
    assert np.array_equal(_to_u8(ya.mean(axis=0)), expected_a)


def test_tiled_render_4x(tmp_path):
    install_fake_sessions(_make_tree(tmp_path))
    rgba = _gradient_rgba(16, 12)
    y, _ = _render(tmp_path / "onnx_models", _rgba=rgba, method="scale4x")
    expected = np.repeat(np.repeat(rgba[:, :, :3], 4, axis=0), 4, axis=1)
    assert y.shape == (3, 48, 64)
    assert np.array_equal(_to_u8(y.transpose(1, 2, 0)), expected)


def test_tiled_render_single_color_bypass(tmp_path, monkeypatch):
    root = _make_tree(tmp_path)
    install_fake_sessions(root)
    # 纯色图（art 有 color_stability）→ 主模型零调用
    rgba = np.full((16, 12, 3), 77, np.uint8)
    y, _ = _render(root, _rgba=rgba)
    main = runner._SESSIONS[str(root / "swin_unet" / "art" / "scale2x.onnx")]
    assert main.calls == 0
    assert np.array_equal(_to_u8(y), np.full((3, 32, 24), 77, np.uint8))
    # photo 无 color_stability → 正常推理
    y2, _ = _render(root, _rgba=rgba, style="photo")
    photo = runner._SESSIONS[str(root / "swin_unet" / "photo" / "scale2x.onnx")]
    assert photo.calls == 1
    assert np.array_equal(_to_u8(y2), np.full((3, 32, 24), 77, np.uint8))


def test_tiled_render_tta_calls_helpers(tmp_path):
    root = _make_tree(tmp_path)
    install_fake_sessions(root)
    rgba = _gradient_rgba(16, 12)
    y0, _ = _render(root, _rgba=rgba, tta_level=0)
    y1, _ = _render(root, _rgba=rgba, tta_level=1)
    # 假 split/merge 恒等 → 结果一致，但辅助会话被调用
    assert np.array_equal(y0, y1)
    assert runner._SESSIONS[str(root / "utils" / "tta_split.onnx")].calls == 1
    assert runner._SESSIONS[str(root / "utils" / "tta_merge.onnx")].calls == 1


def test_tiled_render_missing_model_file(tmp_path):
    root = _make_tree(tmp_path)
    install_fake_sessions(root)
    (root / "swin_unet" / "art" / "scale2x.onnx").unlink()
    rgba = _gradient_rgba(16, 12)
    with pytest.raises(runner.ModelNotFoundError):
        _render(root, _rgba=rgba)


def test_run_inference_output_pixel_budget(tmp_path, monkeypatch):
    root = _make_tree(tmp_path)
    install_fake_sessions(root)
    monkeypatch.setenv("EP_MODEL_DIR", str(tmp_path))  # tmp_path/onnx_models
    monkeypatch.setenv("WAIFU2X_UNLIMITED_MAX_OUTPUT_PIXELS", "1")
    img = Image.fromarray(_gradient_rgba(16, 12), "RGB")
    import io

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    with pytest.raises(runner.InputTooLargeError):
        runner.run_inference(
            input_bytes=buf.getvalue(),
            input_filename="in.png",
            params={"arch": "swin_unet", "style": "art", "method": "scale",
                    "noise_level": 0, "tta_level": 0, "tile_size": 64,
                    "alpha": True, "format": "png"},
        )


# ── 辅助：构建假模型树（conftest 同款布局） ───────────────────────────


def _make_tree(tmp_path: Path) -> Path:
    from conftest import build_fake_models_tree

    # build_fake_models_tree 返回的就是 onnx_models 根（内层目录已含）
    return build_fake_models_tree(tmp_path)
