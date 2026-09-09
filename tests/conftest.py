"""waifu2x-unlimited 模块测试脚手架（pytest fixtures）。

提供：
- module_env:      函数级隔离环境（monkeypatch EP_* 环境变量 + tmp_path）：
                   EP_MODULE_DIR、EP_WORKSPACE、EP_MODEL_DIR（含 onnx_models/
                   假权重布局）等，并安装假 ONNX 会话。
- install_fake_sessions / FakeSession:
                   onnxruntime.InferenceSession 契约替身——主模型满足
                   "out = nearest_up(x, scale) 后每边裁 offset"（与真模型
                   输出尺寸契约 tile*scale - offset*2 一致），utils 辅助模型
                   按语义直实现（pad/tta 恒等/seam 权重核全 1/alpha 边界恒等）。
                   nearest_up 的相位一致性使多瓦片重叠区两份输出逐像素相同，
                   与真模型同源对齐（上游瓦片重叠混合的前提），因此
                   "端到端输出 == nearest_up(原图)" 可作强断言。

范式与 waifu2x / comfyui-bridge 一致：tests/ 与模块根目录均无 __init__.py，
双路径兜底 sys.path，测试进程内 ASGITransport 直发，永不依赖真权重/外网；
onnxruntime 在 runner 内懒加载，单测环境无需安装。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

# 保证测试模块可直接 import adapter / unlimited_runner
_TESTS_DIR = Path(__file__).resolve().parent
_MODULE_DIR = _TESTS_DIR.parent
for _p in (str(_TESTS_DIR), str(_MODULE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import unlimited_runner as runner  # noqa: E402

# ── 假 ONNX 会话 ──────────────────────────────────────────────────────


def _nearest_up(x: np.ndarray, scale: int) -> np.ndarray:
    """最近邻放大（CHW）；相位一致性使重叠瓦片输出逐像素相同。"""
    if scale == 1:
        return x
    return np.repeat(np.repeat(x, scale, axis=2), scale, axis=3)


class FakeSession:
    """onnxruntime.InferenceSession 契约替身：run(None, feeds) → [y]。"""

    def __init__(self, kind: str, name: str, arch: str = "swin_unet"):
        self.kind = kind
        self.name = name
        self.arch = arch
        self.calls = 0

    def run(self, _ignored, feeds: dict):
        self.calls += 1
        if self.kind == "main":
            scale = runner.method_scale(self.name)
            offset = runner.method_offset(self.arch, self.name)
            x = feeds["x"]
            up = _nearest_up(x, scale)
            out_h = x.shape[2] * scale - offset * 2
            out_w = x.shape[3] * scale - offset * 2
            return [up[:, :, offset:offset + out_h, offset:offset + out_w].copy()]
        if self.kind == "pad":
            x = feeds["x"]
            left = int(feeds["left"])
            right = int(feeds["right"])
            top = int(feeds["top"])
            bottom = int(feeds["bottom"])
            mode = "edge" if self.name == "replication_pad" else "reflect"
            return [
                np.pad(
                    x,
                    ((0, 0), (0, 0), (top, bottom), (left, right)),
                    mode=mode,
                )
            ]
        if self.kind == "tta":
            return [feeds["x"]]  # 恒等（契约：split/merge 成对抵消）
        if self.kind == "seam_filter":
            scale = int(feeds["scale"])
            offset = int(feeds["offset"])
            tile = int(feeds["tile_size"])
            side = tile * scale - offset * 2
            return [np.ones((3, side, side), np.float32)]
        if self.kind == "alpha_border_padding":
            return [feeds["rgb"]]  # 恒等（真模型做边界色外推，尺寸不变）
        raise AssertionError(f"unexpected fake kind: {self.kind}")


def install_fake_sessions(models_root: Path, runner_module=runner) -> None:
    """为 models_root 下所有 .onnx 路径安装假会话（runner._SESSIONS 直填）。"""
    for path in sorted(models_root.rglob("*.onnx")):
        rel = path.relative_to(models_root).parts
        name = path.stem
        if len(rel) >= 3 and rel[0] in ("swin_unet", "cunet"):
            kind, arch = "main", rel[0]
        elif name in ("replication_pad", "reflection_pad"):
            kind, arch = "pad", ""
        elif name in ("tta_split", "tta_merge"):
            kind, arch = "tta", ""
        elif name == "create_seam_blending_filter":
            kind, arch = "seam_filter", ""
        elif name == "alpha_border_padding":
            kind, arch = "alpha_border_padding", ""
        else:
            kind, arch = "tta", ""  # pad.onnx / antialias.onnx 未用到 → 恒等
        runner_module._SESSIONS[str(path)] = FakeSession(kind, name, arch)


def build_fake_models_tree(model_dir: Path) -> Path:
    """构建 onnx_models 假权重布局（文件存在即可，内容由假会话取代）。

    布局与真 zip 一致：内层多一级 onnx_models/。"""
    root = model_dir / "onnx_models"
    swin_methods = ["scale1x", "scale2x", "scale4x"]
    swin_methods += [f"noise{i}" for i in range(4)]
    swin_methods += [f"noise{i}_scale2x" for i in range(4)]
    swin_methods += [f"noise{i}_scale4x" for i in range(4)]
    for style in ("art", "art_scan", "photo"):
        for m in swin_methods:
            f = root / "swin_unet" / style / f"{m}.onnx"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"fake-onnx")
    cunet_methods = ["scale1x", "scale2x"] + [f"noise{i}" for i in range(4)]
    cunet_methods += [f"noise{i}_scale2x" for i in range(4)]
    for m in cunet_methods:
        f = root / "cunet" / "art" / f"{m}.onnx"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"fake-onnx")
    utils = [
        "replication_pad", "reflection_pad", "pad", "tta_split", "tta_merge",
        "create_seam_blending_filter", "alpha_border_padding", "antialias",
    ]
    for name in utils:
        f = root / "utils" / f"{name}.onnx"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"fake-onnx")
    return root


@pytest.fixture()
def module_env(monkeypatch, tmp_path) -> SimpleNamespace:
    """隔离 EP_* 环境变量 + 假模型树 + 假会话；返回路径句柄。"""
    module_dir = tmp_path / "module"
    module_dir.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    model_dir = tmp_path / "models" / "waifu2x-onnx-20250502"
    onnx_root = build_fake_models_tree(model_dir)

    monkeypatch.setenv("EP_MODULE_DIR", str(module_dir))
    monkeypatch.setenv("EP_WORKSPACE", str(workspace))
    monkeypatch.setenv("EP_MODEL_DIR", str(model_dir))
    monkeypatch.setenv("EP_MODEL_ID", "onnx-20250502")
    monkeypatch.setenv("EP_BACKEND", "cpu")
    monkeypatch.setenv("EP_DEVICE_INDEX", "0")
    monkeypatch.setenv("EP_HOST", "127.0.0.1")
    monkeypatch.setenv("EP_PORT", "8922")
    monkeypatch.setenv("EP_LOG_LEVEL", "INFO")
    runner.reset_sessions()
    install_fake_sessions(onnx_root)
    yield SimpleNamespace(
        module_dir=module_dir,
        workspace=workspace,
        model_dir=model_dir,
        onnx_root=onnx_root,
    )
    runner.reset_sessions()


@pytest.fixture(autouse=True)
def _isolate_sessions():
    """兜底：任何用例（含不用 module_env 的）不串会话缓存。"""
    runner.reset_sessions()
    yield
    runner.reset_sessions()
