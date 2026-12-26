from __future__ import annotations

import base64
import io
import os
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
from flask import Flask, jsonify, request, send_file, send_from_directory
from PIL import Image, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
DEFAULT_CHECKPOINT = BASE_DIR / "artifacts" / "model.pt"
SAMPLE_IMAGE_PATH = BASE_DIR / "samples" / "sample_character.png"

EXPECTED_SIZE = (64, 64)
TOTAL_PIXELS = EXPECTED_SIZE[0] * EXPECTED_SIZE[1]
MAX_UPLOAD_BYTES = 2 * 1024 * 1024  # 2 MB
MIN_FOREGROUND_PIXELS = 16
MIN_TRANSPARENT_PIXELS = 64

DEFAULT_LABELS = ("background", "other", "hair", "top", "footwear")
DISPLAY_LAYER_ORDER = ("hair", "top", "footwear", "other")
LAYER_META = {
    "hair": {"label": "头发", "desc": "可见的头发像素"},
    "top": {"label": "上衣", "desc": "可见的上衣像素"},
    "footwear": {"label": "鞋履", "desc": "脚部鞋靴区域"},
    "other": {"label": "其余部位", "desc": "身体、脸部、下装及其他非背景像素"},
}


class InputValidationError(ValueError):
    """输入图片不符合模型约束时抛出的校验异常。"""


class ModelUnavailableError(RuntimeError):
    """模型模块或权重文件不可用时抛出的异常。"""


class PredictorManager:
    """线程安全的模型懒加载与缓存管理器。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._predictor: Any = None
        self._cached_key: tuple[str, int] | None = None
        self._export_layers_fn: Callable[[Image.Image, np.ndarray], dict[str, Image.Image]] | None = None
        self._labels: tuple[str, ...] = DEFAULT_LABELS

    def get_checkpoint_path(self) -> Path:
        env_path = os.environ.get("PIXEL_LAYER_CHECKPOINT", "").strip()
        if env_path:
            return Path(env_path).expanduser()
        return DEFAULT_CHECKPOINT

    def get_status(self) -> dict[str, Any]:
        ckpt = self.get_checkpoint_path()
        module_available = True
        module_error = None
        try:
            from pixel_layers.inference import LABELS, LayerPredictor, export_layers  # noqa: F401
        except Exception as exc:
            module_available = False
            module_error = f"{type(exc).__name__}: {exc}"

        ckpt_exists = ckpt.is_file()
        ready = module_available and ckpt_exists
        if not module_available:
            message = f"推理模块 pixel_layers.inference 尚未就绪（{module_error}）"
        elif not ckpt_exists:
            message = f"未找到模型权重文件：{ckpt}"
        else:
            message = "模型已就绪"

        return {
            "ready": ready,
            "checkpoint_path": str(ckpt),
            "checkpoint_exists": ckpt_exists,
            "module_available": module_available,
            "message": message,
        }

    def load(self) -> tuple[Any, Callable[[Image.Image, np.ndarray], dict[str, Image.Image]], tuple[str, ...]]:
        ckpt = self.get_checkpoint_path()
        try:
            from pixel_layers.inference import LABELS, LayerPredictor, export_layers
        except Exception as exc:
            raise ModelUnavailableError(
                f"无法导入推理模块 pixel_layers.inference：{type(exc).__name__}: {exc}"
            ) from exc

        if not ckpt.is_file():
            raise ModelUnavailableError(
                f"模型权重文件不存在：{ckpt}。请先完成模型训练，或通过环境变量 PIXEL_LAYER_CHECKPOINT 指定权重路径。"
            )

        stat = ckpt.stat()
        cache_key = (str(ckpt.resolve()), stat.st_mtime_ns)

        with self._lock:
            if self._predictor is None or self._cached_key != cache_key:
                try:
                    self._predictor = LayerPredictor(ckpt)
                except TypeError:
                    self._predictor = LayerPredictor(str(ckpt))
                except Exception as exc:
                    raise ModelUnavailableError(
                        f"加载模型权重失败（{ckpt}）：{type(exc).__name__}: {exc}"
                    ) from exc
                self._cached_key = cache_key
                self._export_layers_fn = export_layers
                self._labels = tuple(LABELS)

            assert self._export_layers_fn is not None
            return self._predictor, self._export_layers_fn, self._labels


def validate_and_load_png(raw_bytes: bytes) -> tuple[Image.Image, dict[str, int]]:
    """校验上传或示例图片字节流，返回 64x64 RGBA PIL Image 及像素统计。"""
    if not raw_bytes:
        raise InputValidationError("上传文件为空，请选择 64×64 透明背景 PNG 图片。")

    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        size_kb = len(raw_bytes) / 1024
        raise InputValidationError(
            f"文件过大（{size_kb:.1f} KB），单张 64×64 PNG 不应超过 {MAX_UPLOAD_BYTES // 1024} KB。"
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            img_format = (opened.format or "").upper()
            if img_format != "PNG":
                raise InputValidationError(
                    f"仅支持 PNG 格式图片，当前检测到格式：{img_format or '未知'}。"
                )

            width, height = opened.size
            if (width, height) != EXPECTED_SIZE:
                raise InputValidationError(
                    f"图片尺寸必须为 64×64 像素，当前为 {width}×{height} 像素。"
                )

            has_alpha_channel = opened.mode in ("RGBA", "LA", "PA")
            has_palette_transparency = opened.mode == "P" and "transparency" in opened.info
            if not (has_alpha_channel or has_palette_transparency):
                raise InputValidationError(
                    f"图片不包含透明通道（当前色彩模式：{opened.mode}），请上传带透明背景的 RGBA PNG。"
                )

            if getattr(opened, "is_animated", False):
                raise InputValidationError("请上传单帧 PNG。")
            rgba = opened.convert("RGBA")
    except InputValidationError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise InputValidationError(f"无法解析为有效的 PNG 图片：{exc}") from exc

    alpha = np.asarray(rgba, dtype=np.uint8)[:, :, 3]
    fg_pixels = int(np.count_nonzero(alpha > 0))
    transparent_pixels = int(np.count_nonzero(alpha == 0))

    if fg_pixels == 0:
        raise InputValidationError(
            "图片为全透明图像（非透明像素数为 0），请上传包含正面站立角色的 64×64 PNG。"
        )
    if fg_pixels < MIN_FOREGROUND_PIXELS:
        raise InputValidationError(
            f"有效前景像素过少（仅检测到 {fg_pixels} 个非透明像素，至少需要 {MIN_FOREGROUND_PIXELS} 个），"
            "请上传完整的 64×64 像素角色图。"
        )
    if transparent_pixels == 0:
        raise InputValidationError(
            f"图片缺少透明背景（全部 {TOTAL_PIXELS} 个像素均不透明），请去除实色底后再上传。"
        )
    if transparent_pixels < MIN_TRANSPARENT_PIXELS:
        raise InputValidationError(
            f"透明背景像素过少（仅 {transparent_pixels} 个，要求至少 {MIN_TRANSPARENT_PIXELS} 个），"
            "请确认输入为透明背景的独立角色精灵图。"
        )

    stats = {
        "width": EXPECTED_SIZE[0],
        "height": EXPECTED_SIZE[1],
        "total_pixels": TOTAL_PIXELS,
        "foreground_pixels": fg_pixels,
        "transparent_pixels": transparent_pixels,
    }
    return rgba, stats


def image_to_png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def bytes_to_data_url(png_bytes: bytes) -> str:
    encoded = base64.b64encode(png_bytes).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def build_layers_zip_bytes(layer_png_map: dict[str, bytes]) -> bytes:
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, png_bytes in layer_png_map.items():
            zf.writestr(f"{name}.png", png_bytes)
    return zip_buf.getvalue()


def create_app(
    predictor_loader: Callable[
        [],
        tuple[Any, Callable[[Image.Image, np.ndarray], dict[str, Image.Image]], tuple[str, ...]],
    ]
    | None = None,
    sample_path: Path | None = None,
) -> Flask:
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES + 256 * 1024

    manager = PredictorManager()
    demo2_profile = manager.get_checkpoint_path().name == "demo2-model.pt"
    default_sample_path = SAMPLE_IMAGE_PATH
    resolved_sample_path = sample_path if sample_path is not None else default_sample_path

    def load_inference_bundle():
        if predictor_loader is not None:
            return predictor_loader()
        return manager.load()

    @app.errorhandler(413)
    def handle_file_too_large(_err):
        return (
            jsonify(
                {
                    "ok": False,
                    "error": f"上传请求过大，单张 64×64 PNG 不应超过 {MAX_UPLOAD_BYTES // 1024} KB。",
                }
            ),
            413,
        )

    @app.get("/")
    def index():
        return send_from_directory(WEB_DIR, "index.html")

    @app.get("/web/<path:filename>")
    def serve_web_asset(filename: str):
        return send_from_directory(WEB_DIR, filename)

    @app.get("/api/status")
    def api_status():
        if predictor_loader is not None:
            model_status = {
                "ready": True,
                "checkpoint_path": "injected",
                "checkpoint_exists": True,
                "module_available": True,
                "message": "模型已就绪",
            }
        else:
            model_status = manager.get_status()

        sample_exists = resolved_sample_path.is_file()
        return jsonify(
            {
                "ok": True,
                "model": model_status,
                "sample": {
                    "available": sample_exists,
                    "path": f"samples/{default_sample_path.name}",
                    "label": f"使用示例（samples/{default_sample_path.name}）",
                },
                "constraints": {
                    "format": "PNG",
                    "width": EXPECTED_SIZE[0],
                    "height": EXPECTED_SIZE[1],
                    "require_transparency": True,
                    "min_foreground_pixels": MIN_FOREGROUND_PIXELS,
                    "min_transparent_pixels": MIN_TRANSPARENT_PIXELS,
                    "max_upload_bytes": MAX_UPLOAD_BYTES,
                    "style": "LPC 与已适配的 Q 版 RPG 站立单人像素角色" if demo2_profile else "LPC 风格正面站立单人精灵图",
                },
            }
        )

    @app.get("/api/sample")
    def api_sample():
        if not resolved_sample_path.is_file():
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": "示例文件暂不存在，请直接上传本地 64×64 透明 PNG。",
                    }
                ),
                404,
            )
        return send_file(resolved_sample_path, mimetype="image/png", max_age=0)

    @app.post("/api/predict")
    def api_predict():
        use_sample = request.form.get("use_sample", "").lower() in ("1", "true", "yes")
        source_name = "sample.png"

        if use_sample:
            if not resolved_sample_path.is_file():
                return (
                    jsonify(
                        {
                            "ok": False,
                            "error": "示例文件暂不存在，请改为上传本地 64×64 透明 PNG。",
                        }
                    ),
                    404,
                )
            raw_bytes = resolved_sample_path.read_bytes()
            source_name = resolved_sample_path.name
        else:
            upload = request.files.get("file")
            if upload is None or not upload.filename:
                return (
                    jsonify(
                        {
                            "ok": False,
                            "error": "未收到图片文件，请上传 64×64 透明背景 PNG 或点击“使用示例”。",
                        }
                    ),
                    400,
                )
            source_name = Path(upload.filename).name
            raw_bytes = upload.read()

        try:
            rgba_image, input_stats = validate_and_load_png(raw_bytes)
        except InputValidationError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

        try:
            predictor, export_layers_fn, labels = load_inference_bundle()
        except ModelUnavailableError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 503

        t0 = time.perf_counter()
        try:
            mask = predictor.predict(rgba_image)
            mask_arr = np.asarray(mask, dtype=np.uint8)
            if mask_arr.shape != (EXPECTED_SIZE[1], EXPECTED_SIZE[0]):
                raise RuntimeError(
                    f"模型输出 mask 尺寸异常：{mask_arr.shape}，预期为 {(EXPECTED_SIZE[1], EXPECTED_SIZE[0])}。"
                )
            exported_layers = export_layers_fn(rgba_image, mask_arr)
        except Exception as exc:
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": f"模型推理失败：{type(exc).__name__}: {exc}",
                    }
                ),
                500,
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        expected_layer_names = [name for name in labels if name != "background"]
        ordered_names = [name for name in DISPLAY_LAYER_ORDER if name in expected_layer_names]
        for name in expected_layer_names:
            if name not in ordered_names:
                ordered_names.append(name)

        layer_png_map: dict[str, bytes] = {}
        layer_items: list[dict[str, Any]] = []
        fg_total = max(1, input_stats["foreground_pixels"])

        for layer_name in ordered_names:
            layer_img = exported_layers.get(layer_name)
            if layer_img is None:
                layer_img = Image.new("RGBA", EXPECTED_SIZE, (0, 0, 0, 0))
            else:
                layer_img = layer_img.convert("RGBA")

            layer_alpha = np.asarray(layer_img, dtype=np.uint8)[:, :, 3]
            pixel_count = int(np.count_nonzero(layer_alpha > 0))
            png_bytes = image_to_png_bytes(layer_img)
            layer_png_map[layer_name] = png_bytes

            meta = LAYER_META.get(layer_name, {"label": layer_name, "desc": ""})
            layer_items.append(
                {
                    "name": layer_name,
                    "label": meta["label"],
                    "desc": meta["desc"],
                    "width": layer_img.width,
                    "height": layer_img.height,
                    "pixel_count": pixel_count,
                    "ratio_percent": round(pixel_count / fg_total * 100.0, 1),
                    "data_url": bytes_to_data_url(png_bytes),
                }
            )

        input_png_bytes = image_to_png_bytes(rgba_image)
        zip_bytes = build_layers_zip_bytes(layer_png_map)
        stem = Path(source_name).stem or "character"
        safe_stem = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in stem).strip("_") or "character"

        return jsonify(
            {
                "ok": True,
                "source_name": source_name,
                "elapsed_ms": elapsed_ms,
                "input": {
                    **input_stats,
                    "data_url": bytes_to_data_url(input_png_bytes),
                },
                "layers": layer_items,
                "zip": {
                    "filename": f"{safe_stem}_layers.zip",
                    "size_bytes": len(zip_bytes),
                    "base64": base64.b64encode(zip_bytes).decode("ascii"),
                },
            }
        )

    return app


def _make_memory_png(
    size: tuple[int, int] = EXPECTED_SIZE,
    mode: str = "RGBA",
    fill_rect: tuple[int, int, int, int, tuple[int, ...]] | None = None,
    bg_color: tuple[int, ...] = (0, 0, 0, 0),
) -> bytes:
    img = Image.new(mode, size, bg_color)
    if fill_rect is not None:
        x0, y0, x1, y1, color = fill_rect
        for y in range(y0, y1):
            for x in range(x0, x1):
                img.putpixel((x, y), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def run_smoke_test() -> None:
    """使用内存 PNG 运行 Flask 接口全链路自验，不写入任何临时文件。"""

    class _DummyPredictor:
        def predict(self, image: Image.Image) -> np.ndarray:
            arr = np.asarray(image.convert("RGBA"), dtype=np.uint8)
            mask = np.zeros((64, 64), dtype=np.uint8)
            fg = arr[:, :, 3] > 0
            # 按纵向区域模拟四层标签：2=hair, 3=top, 4=footwear, 1=other
            mask[fg] = 1
            mask[fg & (np.arange(64)[:, None] < 24)] = 2
            mask[fg & (np.arange(64)[:, None] >= 24) & (np.arange(64)[:, None] < 44)] = 3
            mask[fg & (np.arange(64)[:, None] >= 52)] = 4
            return mask

    def _dummy_export_layers(image: Image.Image, mask: np.ndarray) -> dict[str, Image.Image]:
        rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
        result: dict[str, Image.Image] = {}
        for idx, name in enumerate(DEFAULT_LABELS):
            if name == "background":
                continue
            out = np.zeros_like(rgba)
            keep = (mask == idx) & (rgba[:, :, 3] > 0)
            out[keep] = rgba[keep]
            result[name] = Image.fromarray(out, mode="RGBA")
        return result

    test_app = create_app(
        predictor_loader=lambda: (_DummyPredictor(), _dummy_export_layers, DEFAULT_LABELS),
        sample_path=BASE_DIR / "__nonexistent_sample__.png",
    )
    client = test_app.test_client()

    # 1. 页面与状态接口
    r_index = client.get("/")
    assert r_index.status_code == 200, f"GET / failed: {r_index.status_code}"
    r_status = client.get("/api/status")
    assert r_status.status_code == 200 and r_status.get_json()["ok"] is True
    assert r_status.get_json()["sample"]["available"] is False

    # 2. 缺失示例时优雅返回 404
    r_sample = client.post("/api/predict", data={"use_sample": "true"})
    assert r_sample.status_code == 404

    # 3. 校验非法格式
    r_bad_fmt = client.post("/api/predict", data={"file": (io.BytesIO(b"not-a-png"), "bad.png")})
    assert r_bad_fmt.status_code == 400

    # 4. 校验错误尺寸
    wrong_size_png = _make_memory_png(size=(32, 32), fill_rect=(4, 4, 24, 24, (200, 100, 50, 255)))
    r_bad_size = client.post("/api/predict", data={"file": (io.BytesIO(wrong_size_png), "small.png")})
    assert r_bad_size.status_code == 400 and "64×64" in r_bad_size.get_json()["error"]

    # 5. 校验无透明通道 RGB
    opaque_rgb = _make_memory_png(mode="RGB", bg_color=(120, 120, 120))
    r_no_alpha = client.post("/api/predict", data={"file": (io.BytesIO(opaque_rgb), "rgb.png")})
    assert r_no_alpha.status_code == 400 and "透明" in r_no_alpha.get_json()["error"]

    # 6. 校验全透明空图
    empty_rgba = _make_memory_png(mode="RGBA", bg_color=(0, 0, 0, 0))
    r_empty = client.post("/api/predict", data={"file": (io.BytesIO(empty_rgba), "empty.png")})
    assert r_empty.status_code == 400 and "全透明" in r_empty.get_json()["error"]

    # 7. 正常 64x64 透明 PNG 推理 + ZIP 内容核验
    valid_png = _make_memory_png(fill_rect=(20, 10, 44, 58, (180, 90, 60, 255)))
    r_ok = client.post("/api/predict", data={"file": (io.BytesIO(valid_png), "hero.png")})
    assert r_ok.status_code == 200, f"Valid predict failed: {r_ok.data}"
    payload = r_ok.get_json()
    assert payload["ok"] is True
    assert len(payload["layers"]) == 4
    layer_names = {item["name"] for item in payload["layers"]}
    assert layer_names == {"hair", "top", "footwear", "other"}

    zip_bytes = base64.b64decode(payload["zip"]["base64"])
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        assert names == {"hair.png", "top.png", "footwear.png", "other.png"}
        for fname in names:
            with Image.open(io.BytesIO(zf.read(fname))) as layer_img:
                assert layer_img.size == (64, 64)
                assert layer_img.mode == "RGBA"

    print("SMOKE TEST PASSED: status, validation, 4-layer inference, and in-memory ZIP verified.")


app = create_app()


if __name__ == "__main__":
    if "--smoke-test" in sys.argv:
        run_smoke_test()
    elif "--click-selection" in sys.argv:
        from click_app import serve

        serve()
    else:
        host = os.environ.get("PIXEL_LAYER_HOST", "127.0.0.1")
        port = int(os.environ.get("PIXEL_LAYER_PORT", "7860"))
        app.run(host=host, port=port, debug=False)
