"""adapter.py — EntryPoint waifu2x-unlimited 模块适配器。

范式参照：modules/waifu2x/adapter.py（端点面/错误体/EP-PROGRESS/并发闸同型）。
上游即 unlimited:waifu2x 演示站（https://unlimited.waifu2x.net/）的本地化：
unlimited_waifu2x/public_html/script.js 的 onnxruntime-web 编排移植到
numpy + onnxruntime（见 unlimited_runner.py 模块注解），演示站同款
ONNX 权重经 [[models]] url 下载（GitHub Release，无需克隆 nunif / 无 torch）。

端点：
    GET  /health                 就绪 200 / 模型未就绪或不可用 503（<1s）
    GET  /info                   模块信息 + capability 参数契约
    POST /predict/upscale_image  multipart `file`(+`params` JSON 字符串) → 图片超分/降噪
    POST /predict/{capability}   未登记能力 → 404 INVALID_CAPABILITY

生命周期：启动时重置状态位；health 触发模型 zip 幂等后台解压（平台 url
下载落位 `<target_dir>/<原文件名>.zip`）。无克隆、无权重外链下载逻辑。

错误码（ADAPTER_API §3）：INVALID_CAPABILITY(404)/INVALID_PARAMS(422)/
INVALID_INPUT(400)/MODEL_NOT_LOADED(503)/TIMEOUT(504)/INFERENCE_ERROR(500)/
INTERNAL_ERROR(500)；并发闸占用 → 503 QUEUE_FULL。

模块私有环境变量（可选）：
    WAIFU2X_UNLIMITED_IMAGE_TIMEOUT        推理超时秒（默认 1800，瓦片粒度协作检查）
    WAIFU2X_UNLIMITED_MAX_OUTPUT_PIXELS    输出像素预算（默认 64000000，防 OOM）
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.datastructures import UploadFile

import unlimited_runner as runner

logger = logging.getLogger("waifu2x-unlimited")

MODULE_ID = "waifu2x-unlimited"
MODULE_NAME = "waifu2x-unlimited"
VERSION = "0.1.0"
DEFAULT_PORT = 8922
DEFAULT_HOST = "127.0.0.1"

# 单并发闸（进程内 ORT 推理重资源；第二请求立即 503 QUEUE_FULL）
_INFERENCE_GATE = threading.Semaphore(1)

# 输入大小护栏（与 module.toml max_file_size_mb 一致）
MAX_INPUT_MB = {"upscale_image": 100}

# ── capability 参数契约（/info 与校验共用此单源） ─────────────────────


def _p(ptype: str, **kw: Any) -> dict:
    entry = {"type": ptype}
    entry.update(kw)
    return entry


PARAM_SPECS: dict[str, dict[str, dict]] = {
    "upscale_image": {
        "arch": _p(
            "select", options=["swin_unet", "cunet"], default="swin_unet",
        ),
        "style": _p(
            "select", options=["art", "photo", "art_scan"], default="art",
        ),
        "method": _p(
            "select",
            options=["noise_scale", "scale", "noise", "noise_scale4x", "scale4x"],
            default="noise_scale",
        ),
        "noise_level": _p("integer", minimum=0, maximum=3, default=0),
        "tta_level": _p("integer", minimum=0, maximum=3, default=0),
        "tile_size": _p("integer", minimum=64, maximum=1024, default=256),
        "alpha": _p("boolean", default=True),
        "format": _p("select", options=["png", "webp"], default="png"),
    },
}
CAPABILITIES: list[dict] = [
    {
        "name": "upscale_image",
        "input_type": "image",
        "output_type": "file",
        "params": PARAM_SPECS["upscale_image"],
    },
]


# ── 通用错误体（ADAPTER_API §2/§3） ──────────────────────────────────


def _error(
    status_code: int, error_code: str, message: str, detail: Optional[str] = None
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "status": "error",
            "error_code": error_code,
            "message": message,
            "detail": detail,
        },
    )


def _print_progress(pct: int) -> None:
    """EP-PROGRESS:NN%（平台解析约定，与 waifu2x / comfyui-bridge 同格式）。"""
    try:
        value = max(0, min(100, int(pct)))
    except (TypeError, ValueError):
        return
    print(f"EP-PROGRESS:{value}%", flush=True)


# ── 参数解析与校验 ────────────────────────────────────────────────────


def _validate_value(name: str, spec: dict, value: Any) -> tuple[Any, Optional[str]]:
    """单参数校验 → (规范化值, 错误)。"""
    ptype = spec["type"]
    if ptype == "select":
        if not isinstance(value, str) or value not in spec["options"]:
            return None, (
                f"{name}: expected one of {spec['options']}, got {value!r}"
            )
        return value, None
    if ptype == "integer":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None, f"{name}: expected integer, got {type(value).__name__}"
        if isinstance(value, float) and not value.is_integer():
            return None, f"{name}: expected integer, got {value!r}"
        value = int(value)
        lo, hi = spec.get("minimum"), spec.get("maximum")
        if (lo is not None and value < lo) or (hi is not None and value > hi):
            return None, f"{name}: {value} out of range [{lo}, {hi}]"
        return value, None
    if ptype == "boolean":
        if not isinstance(value, bool):
            return None, f"{name}: expected boolean, got {type(value).__name__}"
        return value, None
    if ptype == "string":
        if not isinstance(value, str):
            return None, f"{name}: expected string, got {type(value).__name__}"
        pattern = spec.get("pattern")
        if pattern and not re.match(pattern, value):
            return None, f"{name}: {value!r} does not match {pattern}"
        return value, None
    return None, f"{name}: unsupported param type {ptype!r}"


# 执行器注入的平台保留键（executor.rs send_module_request）：output_path 由
# runner 消费；staging_dir 是中间数据建议落点、output_format 是节点声明残留
# ——两者本模块不消费，校验时忽略而非拒绝。
PLATFORM_RESERVED_KEYS = {"staging_dir", "output_format"}

# 单模型模块：capability 可服务的 model id（module.toml models[].id）。
# 请求级 params.model 仅做校验——激活目录（EP_MODEL_DIR）就是该权重的目录，
# 不存在可切换的其它变体；缺省 / null / 空串保持既有行为。
SUPPORTED_MODEL_IDS = ("onnx-20250502",)


def _validate_combination(effective: dict, errors: list[str]) -> None:
    """arch/style/method 组合校验（上游模型 zoo 的硬边界）：

    - cunet 仅有 art 风格、无 4x 模型（unlimited UI 亦隐藏 4x 档）；
    - 4x 两档 method 仅 swin_unet 可用。
    """
    try:
        method_name = runner.resolve_method_name(
            str(effective["method"]), int(effective["noise_level"])
        )
    except (KeyError, TypeError, ValueError):
        return  # 基础校验已报错，此处不重复
    if (effective["arch"], effective["style"], method_name) not in (
        runner.SUPPORTED_METHODS
    ):
        errors.append(
            f"arch={effective['arch']!r} has no {effective['method']!r} model "
            f"for style={effective['style']!r} (cunet: art-only, 2x max)"
        )


def validate_params(capability: str, raw: Any) -> tuple[dict, list[str]]:
    """原始 params dict → (生效参数, 错误列表)。缺省填声明默认值；
    output_path（执行器注入）透传，仅要求非空字符串。"""
    specs = PARAM_SPECS[capability]
    effective: dict[str, Any] = {}
    errors: list[str] = []
    known = set(specs) | {"output_path"}
    for key, value in raw.items():
        if key == "output_path":
            if not isinstance(value, str) or not value.strip():
                errors.append("output_path: expected non-empty string")
            else:
                effective[key] = value
            continue
        if key in PLATFORM_RESERVED_KEYS:
            continue
        if key == "model":
            # 请求级模型校验：单模型不支持重载；空值视为未指定（保持现有行为）。
            if value is None or (isinstance(value, str) and not value.strip()):
                continue
            model_id = value.strip() if isinstance(value, str) else value
            if not isinstance(model_id, str) or model_id not in SUPPORTED_MODEL_IDS:
                errors.append(
                    f"model: unsupported model id {value!r} "
                    f"(this module serves: {', '.join(SUPPORTED_MODEL_IDS)})"
                )
            continue
        if key not in specs:
            errors.append(f"unknown param: {key!r}")
            continue
        normalized, err = _validate_value(key, specs[key], value)
        if err:
            errors.append(err)
        else:
            effective[key] = normalized
    for key, spec in specs.items():
        if key not in effective and "default" in spec:
            effective[key] = spec["default"]
    if not errors:
        _validate_combination(effective, errors)
    return effective, errors


def _parse_params(capability: str, raw: Any) -> tuple[dict, Optional[str]]:
    """multipart params 字段（JSON 字符串）→ 生效参数；非法 → 错误串。"""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        effective, errors = validate_params(capability, {})
        return effective, ("; ".join(errors) or None)
    if not isinstance(raw, str):
        return {}, "params: expected a JSON object as string"
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        return {}, f"invalid params JSON: {exc}"
    if not isinstance(parsed, dict):
        return {}, "params: expected a JSON object"
    effective, errors = validate_params(capability, parsed)
    if errors:
        return {}, "; ".join(errors)
    return effective, None


# ── 模型 zip 后台解压（health 触发一次；避免阻塞 <1s 契约） ──────────

_MODEL_EXTRACT_LOCK = threading.Lock()
_MODEL_EXTRACT: dict[str, Any] = {"running": False, "error": None}


def _kick_model_extraction() -> None:
    with _MODEL_EXTRACT_LOCK:
        if _MODEL_EXTRACT["running"]:
            return
        env_dir = os.environ.get("EP_MODEL_DIR") or ""
        zip_path = runner.find_model_archive(env_dir)
        if zip_path is None:
            return
        _MODEL_EXTRACT["running"] = True

    def _work() -> None:
        try:
            runner.extract_model_archive(zip_path)
            _MODEL_EXTRACT["error"] = None
        except Exception as exc:  # noqa: BLE001
            _MODEL_EXTRACT["error"] = str(exc)
            logger.warning("model archive extraction failed: %s", exc)
        finally:
            with _MODEL_EXTRACT_LOCK:
                _MODEL_EXTRACT["running"] = False

    threading.Thread(
        target=_work, name="waifu2x-unlimited-model-extract", daemon=True
    ).start()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """启动：重置解压状态（推理会话在首次请求时懒加载）。"""
    with _MODEL_EXTRACT_LOCK:
        _MODEL_EXTRACT.update(running=False, error=None)
    yield


app = FastAPI(title=MODULE_ID, version=VERSION, docs_url=None, redoc_url=None,
              lifespan=lifespan)


# ── 标准端点 ─────────────────────────────────────────────────────────


@app.get("/health")
async def health():
    """就绪判定：模型目录可解析（onnx_models 布局）+ 无解压错误。"""
    state, reason = runner.peek_model_state()
    if state == "ok":
        return {
            "status": "ok",
            "module_id": MODULE_ID,
            "model_dir": reason,
            "providers": runner.available_providers(),
        }
    if state == "starting":
        _kick_model_extraction()
        with _MODEL_EXTRACT_LOCK:
            extract_error = _MODEL_EXTRACT["error"]
        if extract_error:
            return JSONResponse(
                {"status": "unavailable",
                 "reason": f"model archive extraction failed: {extract_error}"},
                status_code=503,
            )
        return JSONResponse({"status": "starting", "reason": reason},
                            status_code=503)
    return JSONResponse({"status": "unavailable", "reason": reason},
                        status_code=503)


@app.get("/info")
async def info():
    """模块信息 + capability 参数契约（与 module.toml 一致）。"""
    backend = os.environ.get("EP_BACKEND", "cpu").strip().lower() or "cpu"
    index = os.environ.get("EP_DEVICE_INDEX", "0") or "0"
    device = "cpu" if backend == "cpu" else f"cuda:{index}"
    return {
        "module_id": MODULE_ID,
        "name": MODULE_NAME,
        "version": VERSION,
        "model_id": os.environ.get("EP_MODEL_ID", ""),
        "device": device,
        "backend": backend,
        "providers": runner.available_providers(),
        "capabilities": CAPABILITIES,
    }


# ── 推理端点 ─────────────────────────────────────────────────────────


async def _predict(capability: str, request: Request):
    t0 = time.monotonic()
    try:
        form = await request.form()
    except Exception:  # noqa: BLE001 —— multipart 解析失败
        return _error(400, "INVALID_INPUT", "malformed multipart request body")

    upload = form.get("file")
    if upload is None or not isinstance(upload, UploadFile):
        return _error(400, "INVALID_INPUT",
                      "missing multipart field 'file' (required)")
    params, err = _parse_params(capability, form.get("params"))
    if err:
        return _error(422, "INVALID_PARAMS", err)
    data = await upload.read()
    filename = upload.filename or ""
    if not data:
        return _error(400, "INVALID_INPUT", "empty upload for field 'file'")
    suffix = Path(filename).suffix.lower()
    if suffix not in runner.IMAGE_EXTS:
        return _error(
            400, "INVALID_INPUT",
            f"unsupported input type for {capability}: {suffix or '(no suffix)'}; "
            f"allowed: {sorted(runner.IMAGE_EXTS)}",
        )
    max_mb = MAX_INPUT_MB.get(capability)
    if max_mb is not None and len(data) > max_mb * 1024 * 1024:
        return _error(400, "INVALID_INPUT",
                      f"input exceeds max size {max_mb} MB for {capability}")

    # 就绪门禁：模型目录未就绪/不可用 → MODEL_NOT_LOADED(503)
    state, reason = runner.peek_model_state()
    if state != "ok":
        if state == "starting":
            _kick_model_extraction()
        return _error(503, "MODEL_NOT_LOADED",
                      f"waifu2x-unlimited model not ready: {reason}")

    # 并发闸（同一时间只允许 1 个推理；第二请求立即 QUEUE_FULL）
    if not _INFERENCE_GATE.acquire(blocking=False):
        return _error(503, "QUEUE_FULL",
                      "another inference is already running; retry later")
    try:
        out_path = await asyncio.to_thread(
            runner.run_inference,
            input_bytes=data,
            input_filename=filename,
            params=params,
            on_progress=_print_progress,
        )
    except runner.InputTooLargeError as exc:
        return _error(400, "INVALID_INPUT", str(exc))
    except runner.RunnerTimeout as exc:
        return _error(504, "TIMEOUT", str(exc), getattr(exc, "stderr_tail", ""))
    except runner.ModelNotFoundError as exc:
        return _error(503, "MODEL_NOT_LOADED", str(exc))
    except runner.RunnerError as exc:
        return _error(500, "INFERENCE_ERROR", str(exc), exc.stderr_tail)
    except Exception as exc:  # noqa: BLE001
        logger.exception("unexpected inference failure")
        return _error(500, "INTERNAL_ERROR", f"unexpected error: {exc}")
    finally:
        _INFERENCE_GATE.release()
    return {
        "status": "completed",
        "output_type": "file",
        "result": str(out_path.resolve()),
        "elapsed_seconds": round(time.monotonic() - t0, 3),
    }


@app.post("/predict/upscale_image")
async def predict_upscale_image(request: Request):
    return await _predict("upscale_image", request)


@app.post("/predict/{capability}")
async def predict_unknown(capability: str):
    return _error(
        404, "INVALID_CAPABILITY",
        f'unknown capability "{capability}"; available: upscale_image',
    )


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(
        level=getattr(
            logging,
            os.environ.get("EP_LOG_LEVEL", "INFO").upper(),
            logging.INFO,
        ),
        format="%(asctime)s [waifu2x-unlimited] %(levelname)s %(message)s",
    )
    host = os.environ.get("EP_HOST") or DEFAULT_HOST
    port = int(os.environ.get("EP_PORT") or DEFAULT_PORT)
    logger.info("starting waifu2x-unlimited adapter on %s:%d", host, port)
    uvicorn.run(app, host=host, port=port, log_level="info")
