"""test_adapter_flow.py — waifu2x-unlimited adapter HTTP 层流程测试（mock 层门禁）。

- 推理经假 ONNX 会话（conftest.install_fake_sessions）驱动全编排，
  端到端断言输出 = nearest_up(原图)（相位一致性，见 conftest 注解）。
- adapter 经 httpx ASGITransport 进程内直发（不起 uvicorn、不占端口）。
- 每个测试用独立 tmp_path 作 EP_WORKSPACE/EP_MODEL_DIR。
- 永不依赖真权重 / onnxruntime / 外网。

覆盖：健康 503(unavailable/starting)→200 迁移、info 形状、图片推理全流程
（result 落盘 + 尺寸断言）、output_path 注入、arch/style/method 组合校验
422、错误码 404/400/422/503(MODEL_NOT_LOADED)/500/504(TIMEOUT)、并发闸
503(QUEUE_FULL)、输入护栏。
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image

_TESTS_DIR = Path(__file__).resolve().parent
_MODULE_DIR = _TESTS_DIR.parent
for _p in (str(_TESTS_DIR), str(_MODULE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import adapter  # noqa: E402
import unlimited_runner as runner  # noqa: E402
from conftest import _nearest_up  # noqa: E402
from test_render_math import _gradient_rgba  # noqa: E402

ADAPTER_BASE = "http://adapter.test"


def _run(coro):
    return asyncio.run(coro)


def _client() -> httpx.AsyncClient:
    """进程内 ASGI 客户端（不占端口、不起 uvicorn）。"""
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=adapter.app, raise_app_exceptions=False),
        base_url=ADAPTER_BASE,
        timeout=60.0,
    )


@contextlib.asynccontextmanager
async def _lifespan_client():
    async with adapter.app.router.lifespan_context(adapter.app):
        async with _client() as client:
            yield client


def _png_bytes(rgba: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA" if rgba.shape[2] == 4 else "RGB").save(
        buf, format="PNG"
    )
    return buf.getvalue()


def _post_image(client, params=None, filename="in.png", content=None):
    data = {}
    if params is not None:
        data["params"] = params if isinstance(params, str) else json.dumps(params)
    return client.post(
        "/predict/upscale_image",
        data=data,
        files={
            "file": (
                filename,
                content if content is not None else _png_bytes(_gradient_rgba(16, 12)),
                "application/octet-stream",
            )
        },
    )


def _assert_error(resp, status: int, error_code: str) -> dict:
    assert resp.status_code == status, resp.text
    body = resp.json()
    assert body["status"] == "error"
    assert body["error_code"] == error_code, body
    assert body["message"]
    return body


# ── /health ──────────────────────────────────────────────────────────


def test_health_unavailable_without_model_dir(monkeypatch):
    monkeypatch.delenv("EP_MODEL_DIR", raising=False)

    async def flow():
        async with _lifespan_client() as client:
            resp = await client.get("/health")
        return resp

    resp = _run(flow())
    assert resp.status_code == 503, resp.text
    body = resp.json()
    assert body["status"] == "unavailable"
    assert body["reason"]


def test_health_ok_with_fake_models(module_env):
    async def flow():
        async with _lifespan_client() as client:
            return await client.get("/health")

    resp = _run(flow())
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "ok"
    assert body["module_id"] == "waifu2x-unlimited"
    assert body["providers"]


def test_health_starting_triggers_extraction(monkeypatch, tmp_path):
    # 目录内单个 zip → starting → 后台解压 → ok（轮询迁移）
    import zipfile

    base = tmp_path / "m"
    base.mkdir()
    with zipfile.ZipFile(base / "models.zip", "w") as zf:
        zf.writestr("onnx_models/swin_unet/art/scale2x.onnx", b"fake")
        zf.writestr("onnx_models/utils/create_seam_blending_filter.onnx", b"fake")
    monkeypatch.setenv("EP_MODEL_DIR", str(base))

    async def flow():
        async with _lifespan_client() as client:
            first = await client.get("/health")
            for _ in range(100):
                resp = await client.get("/health")
                if resp.status_code == 200:
                    return first, resp
                await asyncio.sleep(0.05)
        return first, resp

    first, final = _run(flow())
    assert first.status_code == 503
    assert final.status_code == 200, final.text


# ── /info ────────────────────────────────────────────────────────────


def test_info_contract(module_env):
    async def flow():
        async with _lifespan_client() as client:
            return await client.get("/info")

    body = _run(flow()).json()
    assert body["module_id"] == "waifu2x-unlimited"
    assert body["version"] == "0.1.0"
    assert body["model_id"] == "onnx-20250502"
    assert body["backend"] == "cpu"
    assert body["providers"]
    caps = body["capabilities"]
    assert len(caps) == 1
    cap = caps[0]
    assert cap["name"] == "upscale_image"
    assert cap["input_type"] == "image"
    assert cap["output_type"] == "file"
    params = cap["params"]
    assert params["arch"]["default"] == "swin_unet"
    assert params["method"]["options"] == [
        "noise_scale", "scale", "noise", "noise_scale4x", "scale4x",
    ]
    assert params["tta_level"]["maximum"] == 3
    assert params["tile_size"]["default"] == 256


# ── /predict/upscale_image 全流程 ────────────────────────────────────


def test_predict_happy_path_defaults(module_env):
    async def flow():
        async with _lifespan_client() as client:
            return await _post_image(client)

    resp = _run(flow())
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "completed"
    assert body["output_type"] == "file"
    out = Path(body["result"])
    assert out.is_file() and out.suffix == ".png"
    assert body["elapsed_seconds"] >= 0
    # 默认参数：swin_unet/art + noise_scale(→noise0_scale2x) → 2x 尺寸
    with Image.open(out) as img:
        assert img.size == (32, 24)


def test_predict_matches_nearest_up_multi_tile(module_env):
    rgba = _gradient_rgba(100, 80)  # 多瓦片 + 重叠混合
    params = {"method": "scale", "tile_size": 64}

    async def flow():
        async with _lifespan_client() as client:
            return await _post_image(client, params=params, content=_png_bytes(rgba))

    body = _run(flow()).json()
    with Image.open(body["result"]) as img:
        out = np.asarray(img.convert("RGB"))
    expected = _nearest_up(rgba[:, :, :3].transpose(2, 0, 1)[None], 2)[0].transpose(1, 2, 0)
    assert np.array_equal(out, expected)


def test_predict_alpha_preserved(module_env):
    rgba = _gradient_rgba(16, 12, alpha=True)

    async def flow():
        async with _lifespan_client() as client:
            return await _post_image(client, content=_png_bytes(rgba))

    body = _run(flow()).json()
    with Image.open(body["result"]) as img:
        assert img.mode == "RGBA"
        out = np.asarray(img)
    assert out.shape == (24, 32, 4)
    assert np.array_equal(out[:, :, 3], _nearest_up(rgba[:, :, 3:].transpose(2, 0, 1)[None], 2)[0, 0])
    assert np.array_equal(
        out[:, :, :3],
        _nearest_up(rgba[:, :, :3].transpose(2, 0, 1)[None], 2)[0].transpose(1, 2, 0),
    )


def test_predict_cunet_2x(module_env):
    params = {"arch": "cunet", "style": "art", "method": "noise_scale", "noise_level": 1}

    async def flow():
        async with _lifespan_client() as client:
            return await _post_image(client, params=params)

    body = _run(flow()).json()
    with Image.open(body["result"]) as img:
        assert img.size == (32, 24)
    # cunet 假会话被调用（offset 28/36 不同于 swin，尺寸仍 2x）
    sess = runner._SESSIONS[
        str(module_env.onnx_root / "cunet" / "art" / "noise1_scale2x.onnx")
    ]
    assert sess.calls == 1


def test_predict_output_path_injection(module_env, tmp_path):
    injected = tmp_path / "out" / "result.webp"
    params = {"output_path": str(injected), "format": "webp"}

    async def flow():
        async with _lifespan_client() as client:
            return await _post_image(client, params=params)

    body = _run(flow()).json()
    assert Path(body["result"]) == injected
    assert injected.is_file()
    with Image.open(injected) as img:
        assert img.format == "WEBP"


def test_predict_progress_printed(module_env, capsys):
    async def flow():
        async with _lifespan_client() as client:
            return await _post_image(client, params={"method": "scale", "tile_size": 64})

    _run(flow())
    captured = capsys.readouterr().out
    assert "EP-PROGRESS:100%" in captured


# ── 参数校验与错误码 ─────────────────────────────────────────────────


def test_predict_unknown_capability(module_env):
    async def flow():
        async with _lifespan_client() as client:
            return await client.post(
                "/predict/upscale_video",
                files={"file": ("in.mp4", b"x", "application/octet-stream")},
            )

    body = _assert_error(_run(flow()), 404, "INVALID_CAPABILITY")
    assert "upscale_image" in body["message"]


@pytest.mark.parametrize(
    "params,frag",
    [
        ({"arch": "cunet", "method": "scale4x"}, "cunet"),
        ({"arch": "cunet", "style": "photo"}, "cunet"),
        ({"method": "bogus"}, "method"),
        ({"noise_level": 4}, "noise_level"),
        ({"tile_size": 8}, "tile_size"),
        ({"unknown_param": 1}, "unknown param"),
        ({"alpha": "yes"}, "alpha"),
    ],
)
def test_predict_invalid_params(module_env, params, frag):
    async def flow():
        async with _lifespan_client() as client:
            return await _post_image(client, params=params)

    body = _assert_error(_run(flow()), 422, "INVALID_PARAMS")
    assert frag in body["message"]


def test_predict_platform_reserved_keys_ignored(module_env, tmp_path):
    """staging_dir/output_format 为执行器注入保留键：忽略而非拒绝。"""
    params = {"staging_dir": str(tmp_path / "stage"), "output_format": "png"}

    async def flow():
        async with _lifespan_client() as client:
            return await _post_image(client, params=params)

    assert _run(flow()).status_code == 200


def test_predict_invalid_input_ext(module_env):
    async def flow():
        async with _lifespan_client() as client:
            return await _post_image(client, filename="in.txt", content=b"hello")

    _assert_error(_run(flow()), 400, "INVALID_INPUT")


def test_predict_empty_file(module_env):
    async def flow():
        async with _lifespan_client() as client:
            return await _post_image(client, content=b"")

    _assert_error(_run(flow()), 400, "INVALID_INPUT")


def test_predict_missing_file_field(module_env):
    async def flow():
        async with _lifespan_client() as client:
            return await client.post("/predict/upscale_image", data={})

    _assert_error(_run(flow()), 400, "INVALID_INPUT")


def test_predict_bad_image_bytes(module_env):
    async def flow():
        async with _lifespan_client() as client:
            return await _post_image(client, filename="in.png", content=b"not-an-image")

    _assert_error(_run(flow()), 500, "INFERENCE_ERROR")


def test_predict_input_too_large_guard(module_env, monkeypatch):
    monkeypatch.setenv("WAIFU2X_UNLIMITED_MAX_OUTPUT_PIXELS", "1")

    async def flow():
        async with _lifespan_client() as client:
            return await _post_image(client)

    _assert_error(_run(flow()), 400, "INVALID_INPUT")


def test_predict_max_input_mb(module_env, monkeypatch):
    monkeypatch.setattr(adapter, "MAX_INPUT_MB", {"upscale_image": 0})

    async def flow():
        async with _lifespan_client() as client:
            return await _post_image(client)

    _assert_error(_run(flow()), 400, "INVALID_INPUT")


def test_predict_model_not_loaded(monkeypatch, tmp_path):
    empty = tmp_path / "no-models"
    empty.mkdir()
    monkeypatch.setenv("EP_MODEL_DIR", str(empty))
    monkeypatch.setenv("EP_WORKSPACE", str(tmp_path))

    async def flow():
        async with _lifespan_client() as client:
            return await _post_image(client)

    body = _assert_error(_run(flow()), 503, "MODEL_NOT_LOADED")
    assert "not ready" in body["message"]


def test_predict_error_mapping(monkeypatch, module_env):
    cases = [
        (runner.RunnerTimeout("t"), 504, "TIMEOUT"),
        (runner.ModelNotFoundError("m"), 503, "MODEL_NOT_LOADED"),
        (runner.RunnerError("e"), 500, "INFERENCE_ERROR"),
        (RuntimeError("boom"), 500, "INTERNAL_ERROR"),
    ]
    for exc, status, code in cases:
        monkeypatch.setattr(
            runner, "run_inference",
            lambda *a, _exc=exc, **kw: (_ for _ in ()).throw(_exc),
        )

        async def flow():
            async with _lifespan_client() as client:
                return await _post_image(client)

        _assert_error(_run(flow()), status, code)
    monkeypatch.undo()


def test_predict_queue_full(module_env):
    async def flow():
        async with _lifespan_client() as client:
            if not adapter._INFERENCE_GATE.acquire(blocking=False):
                pytest.fail("gate should be free")
            try:
                return await _post_image(client)
            finally:
                adapter._INFERENCE_GATE.release()

    _assert_error(_run(flow()), 503, "QUEUE_FULL")


def test_predict_failed_selfbuilt_output_cleaned(module_env, monkeypatch, tmp_path):
    """推理失败 → 自建输出被清理；output_path 注入的归平台所有不碰。

    monkeypatch _tiled_render（run_inference try 块内的步骤）→ 走真实
    run_inference 的 out_path 构建与失败清理逻辑，与生产行为一致。"""

    def fake_render(_models_root, **kw):
        raise runner.RunnerError("boom")

    monkeypatch.setattr(runner, "_tiled_render", fake_render)
    injected = tmp_path / "keep" / "out.png"
    injected.parent.mkdir(parents=True)
    injected.write_bytes(b"platform-owned")

    async def flow():
        async with _lifespan_client() as client:
            r1 = await _post_image(client)  # 自建 → 清理
            r2 = await _post_image(client, params={"output_path": str(injected)})
        return r1, r2

    r1, r2 = _run(flow())
    assert r1.status_code == 500 and r2.status_code == 500
    ws_outputs = list((module_env.workspace / "waifu2x-unlimited").glob("*"))
    assert ws_outputs == []
    assert injected.read_bytes() == b"platform-owned"  # 平台所有，不碰
