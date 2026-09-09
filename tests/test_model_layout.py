"""test_model_layout.py — 模型根解析 / zip 惰性解压 / health 状态探测单测。

真 zip 布局：内层多一级 onnx_models/（unzip 实测 20250502 包），因此解析
与解压断言均按 `<base>/onnx_models/{swin_unet,cunet,utils}` 构建。
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_MODULE_DIR = _TESTS_DIR.parent
for _p in (str(_TESTS_DIR), str(_MODULE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import unlimited_runner as runner  # noqa: E402


def _make_zip(dest: Path, inner: str = "onnx_models") -> Path:
    """构建最小假模型 zip（内层目录可调，默认与真包一致）。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w") as zf:
        zf.writestr(f"{inner}/swin_unet/art/scale2x.onnx", b"fake")
        zf.writestr(f"{inner}/utils/create_seam_blending_filter.onnx", b"fake")
    return dest


def test_find_models_root_direct_and_child(tmp_path):
    # 直接布局：EP_MODEL_DIR 本身含 utils + swin_unet
    direct = tmp_path / "a"
    (direct / "utils").mkdir(parents=True)
    (direct / "utils" / "create_seam_blending_filter.onnx").write_bytes(b"x")
    (direct / "swin_unet").mkdir()
    assert runner._find_models_root(direct, deep=True) == direct
    # 子目录布局：真 zip 解压后 <base>/onnx_models/
    base = tmp_path / "b" / "onnx_models"
    (base / "utils").mkdir(parents=True)
    (base / "utils" / "create_seam_blending_filter.onnx").write_bytes(b"x")
    (base / "swin_unet").mkdir()
    assert runner._find_models_root(base.parent, deep=True) == base


def test_resolve_models_root_missing_env(monkeypatch):
    monkeypatch.delenv("EP_MODEL_DIR", raising=False)
    with pytest.raises(runner.ModelNotFoundError):
        runner.resolve_models_root(None)
    with pytest.raises(runner.ModelNotFoundError):
        runner.resolve_models_root(str(_TESTS_DIR))  # 无布局目录


def test_peek_model_state_transitions(monkeypatch, tmp_path):
    monkeypatch.delenv("EP_MODEL_DIR", raising=False)
    assert runner.peek_model_state() == ("unavailable", "EP_MODEL_DIR is not set")

    # 目录含 zip（平台 url 下载落位）→ starting（未解压）
    base = tmp_path / "m"
    base.mkdir()
    monkeypatch.setenv("EP_MODEL_DIR", str(base))
    _make_zip(base / "waifu2x_onnx_models_20250502.zip")
    state, _ = runner.peek_model_state()
    assert state == "starting"

    # 解压后 → ok（深层解析命中解压目录内的 onnx_models/）
    monkeypatch.setenv(
        "EP_MODEL_DIR",
        str(runner.extract_model_archive(base / "waifu2x_onnx_models_20250502.zip")),
    )
    state, reason = runner.peek_model_state()
    assert state == "ok"
    assert reason.endswith("-extracted")

    # 无布局目录 → unavailable
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("EP_MODEL_DIR", str(empty))
    state, _ = runner.peek_model_state()
    assert state == "unavailable"


def test_extract_model_archive_idempotent(tmp_path):
    zip_path = _make_zip(tmp_path / "models.zip")
    dest1 = runner.extract_model_archive(zip_path)
    assert (dest1 / "onnx_models" / "swin_unet" / "art" / "scale2x.onnx").is_file()
    # 幂等：已解压（含布局）→ 直接返回，不重解压
    marker = dest1 / "onnx_models" / "sentinel"
    marker.write_bytes(b"keep")
    dest2 = runner.extract_model_archive(zip_path)
    assert dest2 == dest1
    assert marker.is_file()


def test_extract_model_archive_rejects_unsafe_paths(tmp_path):
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../escape.onnx", b"fake")
    with pytest.raises(runner.ModelNotFoundError):
        runner.extract_model_archive(evil)
    assert not (tmp_path / "escape.onnx").exists()


def test_find_model_archive_positions(monkeypatch, tmp_path):
    assert runner.find_model_archive(None) is None
    # EP_MODEL_DIR 本身是 zip
    z = _make_zip(tmp_path / "m.zip")
    assert runner.find_model_archive(str(z)) == z
    # 目录内单个 zip → 命中；两个 zip → 不猜（None）
    d = tmp_path / "d"
    d.mkdir()
    z2 = _make_zip(d / "m.zip")
    assert runner.find_model_archive(str(d)) == z2
    _make_zip(d / "m2.zip")
    assert runner.find_model_archive(str(d)) is None
    # 空目录
    d2 = tmp_path / "d2"
    d2.mkdir()
    assert runner.find_model_archive(str(d2)) is None


def test_resolve_models_root_from_zip(monkeypatch, tmp_path):
    base = tmp_path / "waifu2x-onnx-20250502"
    base.mkdir()
    _make_zip(base / "waifu2x_onnx_models_20250502.zip")
    monkeypatch.setenv("EP_MODEL_DIR", str(base / "waifu2x_onnx_models_20250502.zip"))
    root = runner.resolve_models_root(str(base / "waifu2x_onnx_models_20250502.zip"))
    assert root.name == "onnx_models"
