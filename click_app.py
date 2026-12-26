"""Local web UI for selecting one visible part of a 64×64 pixel sprite."""

import base64
import binascii
import json
import os
import threading
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image
import torch

from app import InputValidationError, MAX_UPLOAD_BYTES, bytes_to_data_url, image_to_png_bytes, validate_and_load_png
from pixel_layers.click_model import (
    BACKBONE_FILE, MAX_CLICKS, SIZE, ClickUNet, accepted_mask, click_maps,
)
from pixel_layers.interactive import ImageFeatures, FusionPredictor, deployment
from pixel_layers.fusion import FusionSpec
from pixel_layers.texture import TextureSpec, load_texture
from pixel_layers.repair import RepairSpec, load_repair
from pixel_layers.workspace import MAX_LAYERS, register_projects


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "web" / "click"
SAMPLES = {"character": "sample_character.png", "alt": "sample_alt.png", "wings": "sample_alt.png"}
BACKBONE = ROOT / "artifacts" / BACKBONE_FILE
CHECKPOINT = ROOT / "artifacts" / "click-open-parts.pt"
ENHANCED = ROOT / "artifacts" / "interactive-v3" / "step-800.pt"
TOPS = ROOT / "artifacts" / "tops-v6" / "step-300.pt"
STYLE = ROOT / "artifacts" / "style-v5" / "step-400.pt"
ADAPTIVE = ROOT / "artifacts" / "adaptive-v4" / "step-400.pt"
FUSION_MANIFEST = ROOT / "artifacts/fusion-v7/deployment.json"
TEXTURE_MANIFEST = ROOT / "artifacts/texture-v8/deployment.json"
REPAIR_MANIFEST = ROOT / "artifacts/repair-v9/deployment.json"
PACKED_BYTES = SIZE * SIZE // 8


class ClickPredictor:
    def __init__(self, checkpoint=CHECKPOINT, mirror=False, features=None):
        self.mirror = mirror
        self.features = features if features is not None else ImageFeatures(BACKBONE)
        self.device = self.features.device
        self.model = ClickUNet()
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.model.eval().to(self.device)
        self._lock = threading.Lock()

    @torch.inference_mode()
    def predict(self, rgba, clicks, previous):
        normalized, semantic = self.features.get(rgba, self.mirror)
        guides = torch.from_numpy(click_maps(clicks)[None]).to(self.device)
        past = torch.from_numpy(previous[None, None]).to(device=self.device, dtype=torch.float32)
        if self.mirror:
            guides, past = [torch.cat((v, v.flip(3))) for v in (guides, past)]
        with self._lock:
            logits = self.model(normalized, semantic, guides, past)
            if self.mirror:
                logits = (logits[:1] + logits[1:].flip(2)) * .5
            return accepted_mask(logits, normalized[:1], guides[:1])[0].cpu().numpy()


def read_clicks(raw, foreground, pixel_edit=False, has_selection=False):
    try:
        values = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise InputValidationError("选点格式无效。") from exc
    limit = 1 if pixel_edit else MAX_CLICKS
    if not isinstance(values, list) or not 1 <= len(values) <= limit:
        raise InputValidationError(f"请添加 1 到 {limit} 个选点。")
    locations = {}
    for click in values:
        if not isinstance(click, dict):
            raise InputValidationError("选点格式无效。")
        x, y, positive = click.get("x"), click.get("y"), click.get("positive")
        if (type(x) is not int or type(y) is not int or type(positive) is not bool
                or not 0 <= x < SIZE or not 0 <= y < SIZE):
            raise InputValidationError("选点坐标超出图像范围。")
        if not foreground[y, x]:
            raise InputValidationError("请点在角色的可见像素上。")
        locations.pop((x, y), None)  # A repeated coordinate is the latest action.
        locations[x, y] = positive
    if not pixel_edit and not has_selection and not any(locations.values()):
        raise InputValidationError("请先用加选点标记要保留的部件。")
    return [(x, y, positive) for (x, y), positive in locations.items()]


def read_previous(encoded, foreground):
    if not encoded:
        return np.zeros((SIZE, SIZE), dtype=bool)
    if len(encoded) != 4 * ((PACKED_BYTES + 2) // 3):
        raise InputValidationError("上一版选区数据无效。")
    try:
        packed = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InputValidationError("上一版选区数据无效。") from exc
    if len(packed) != PACKED_BYTES:
        raise InputValidationError("上一版选区数据无效。")
    return np.unpackbits(np.frombuffer(packed, dtype=np.uint8)).reshape(SIZE, SIZE).astype(bool) & foreground


def refine_selection(previous, predicted, click, protected, *, rgba, clicks, color_assist=True, radius=18):
    """Grow a correction from its seed, respecting prior votes and pixel edits."""
    x, y, positive = click
    if previous[y, x] == positive:
        return previous

    rows, cols = np.ogrid[:SIZE, :SIZE]
    distance_sq = (cols - x) ** 2 + (rows - y) ** 2
    candidates = (predicted == positive)
    if color_assist:
        # Add local shade evidence even if the model rejected the clicked pixel.
        rgb = rgba[..., :3].astype(np.int32)
        color_sq = np.sum((rgb - rgb[y, x]) ** 2, axis=2)
        candidates |= (distance_sq <= 5 ** 2) & (color_sq <= 55 ** 2)
        for cx, cy, include in clicks[:-1]:
            if include != positive:
                # Stop before crossing into a conflicting click's territory.
                candidates &= distance_sq <= (cols - cx) ** 2 + (rows - cy) ** 2
            candidates[cy, cx] = False
    candidates &= (previous != positive) & (rgba[..., 3] > 0) & ~protected & (distance_sq <= radius ** 2)

    result = previous.copy()
    pending = [(x, y)]
    result[y, x] = positive
    candidates[y, x] = False
    while pending:
        cx, cy = pending.pop()
        for ny in range(max(0, cy - 1), min(SIZE, cy + 2)):
            for nx in range(max(0, cx - 1), min(SIZE, cx + 2)):
                if candidates[ny, nx]:
                    candidates[ny, nx] = False
                    result[ny, nx] = positive
                    pending.append((nx, ny))
    return result


def recolor_selected(rgba, mask, color):
    if len(color) != 7 or not color.startswith("#") or any(c not in "0123456789abcdefABCDEF" for c in color[1:]):
        raise InputValidationError("请选择有效的换色颜色。")
    if not mask.any():
        raise InputValidationError("请先选中要换色的区域。")
    color_rgb = np.array([int(color[k:k + 2], 16) for k in (1, 3, 5)], dtype=np.float32)
    brightness_weights = np.array([.2126, .7152, .0722], dtype=np.float32)
    brightness = rgba[mask, :3] @ brightness_weights
    target_brightness = float(color_rgb @ brightness_weights)
    low = brightness[:, None] / max(target_brightness, 1e-4) * color_rgb
    blend = (brightness[:, None] - target_brightness) / max(255 - target_brightness, 1e-4)
    high = color_rgb + blend * (255 - color_rgb)
    new_rgb = np.where(brightness[:, None] <= target_brightness, low, high)
    output = rgba.copy()
    output[mask, :3] = np.clip(np.rint(new_rgb), 0, 255).astype(np.uint8)
    return output


def create_app(checkpoints=None, *, studio=False):
    app = Flask(__name__, static_folder=str(ASSETS), static_url_path="/assets")
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES + 256 * 1024
    register_projects(app, read_previous, read_clicks, recolor_selected)
    lock = threading.Lock()
    # HTTP requests can only select a registered name, never a filesystem path.
    if checkpoints is None:
        checkpoints = {"v2": CHECKPOINT}
        if ENHANCED.is_file():
            checkpoints["v3"] = ENHANCED
        if ADAPTIVE.is_file():
            checkpoints["v4"] = ADAPTIVE
        if STYLE.is_file():
            checkpoints["v5"] = STYLE
        if TOPS.is_file():
            checkpoints["v6"] = TOPS
        try:
            spec = deployment(FUSION_MANIFEST, (ENHANCED, STYLE, TOPS))
            if spec:
                checkpoints["v7"] = spec
                adapter = load_texture(TEXTURE_MANIFEST, spec, FUSION_MANIFEST)
                if adapter:
                    checkpoints["v8"] = adapter
                    repair = load_repair(REPAIR_MANIFEST, adapter, TEXTURE_MANIFEST)
                    if repair:
                        checkpoints["v9"] = repair
        except (KeyError, TypeError, ValueError, OSError) as exc:
            app.logger.warning("融合模型不可用，保留其他模型。%s", exc)
    default = next((key for key in ("v8", "v7", "v3", "v2") if key in checkpoints), next(iter(checkpoints)))
    features = ImageFeatures(BACKBONE)
    predictors = {}
    studio_root = ROOT / "artifacts/studio-v10"
    if studio:
        from pixel_layers.studio import custom_edit, dominant_surface, extend_patch, levels, twin_mask
        from pixel_layers.dual import DualPredictor
        if (studio_root/"deployment.json").is_file() and (studio_root/"gate.pt").is_file():
            checkpoints = {**checkpoints, "v10": studio_root/"gate.pt"}

        long_root = studio_root.parent / "studio-long"
        if (long_root / "deployment.json").is_file() and (long_root / "gate.pt").is_file():
            checkpoints["long"] = long_root / "gate.pt"

    def get_predictor(name):
        with lock:
            if name not in predictors:
                spec = checkpoints[name]
                if studio and name in ("v10", "long"):
                    predictors[name] = DualPredictor(long_root if name == "long" else studio_root, features)
                elif isinstance(spec, (FusionSpec, TextureSpec, RepairSpec)):
                    predictors[name] = FusionPredictor(spec, features)
                else:
                    predictors[name] = ClickPredictor(spec, mirror=name in ("v3", "v4", "v5", "v6"), features=features)
            return predictors[name]

    if studio:
        @app.get("/api/materials")
        def material_folders():
            root = ASSETS / "素材库"
            return jsonify({folder.name: sorted(item.name for item in folder.glob("*.png")
                                                 if item.is_file() and not item.is_symlink())
                            for folder in root.glob("*") if folder.is_dir() and not folder.is_symlink()})

    @app.get("/")
    def index():
        if studio:
            page = (ASSETS / "index.html").read_text(encoding="utf8")
            return page.replace("</head>", '<link rel="stylesheet" href="/assets/studio.css"></head>').replace(
                '<script src="/assets/select.js"', '<script src="/assets/detail.js" defer></script><script src="/assets/studio.js" defer></script><script src="/assets/select.js"')
        return send_from_directory(ASSETS, "index.html")

    @app.get("/api/status")
    def status():
        return jsonify(ready=BACKBONE.is_file() and checkpoints[default].is_file(), max_clicks=MAX_CLICKS,
                       models=list(checkpoints), default=default, max_layers=MAX_LAYERS)

    @app.get("/api/sample")
    def sample():
        name = SAMPLES.get(request.args.get("kind", "character"))
        if name is None:
            return jsonify(error="无此示例。"), 404
        return send_from_directory(ROOT / "samples", name, mimetype="image/png", max_age=0)

    @app.errorhandler(413)
    def too_large(_exc):
        return jsonify(error="上传文件过大，请选择 2 MB 以内的 PNG。"), 413

    @app.post("/api/select")
    def select():
        upload = request.files.get("image")
        try:
            image, _ = validate_and_load_png(upload.read() if upload is not None else b"")
            rgba = np.array(image, dtype=np.uint8)
            foreground = rgba[..., 3] > 0
            reserved = read_previous(request.form.get("reserved"), foreground)
            foreground &= ~reserved
            previous = read_previous(request.form.get("previous"), foreground)
            protected = read_previous(request.form.get("protected"), foreground) | reserved
            scope = request.form.get("scope", "auto")
            local_scope = studio and scope in ("patch", "edge", "family", "shade", "swatch")
            raw_tol = request.form.get("tolerance", "32") if studio else "32"
            if not raw_tol.isascii() or not raw_tol.isdigit() or len(raw_tol)>3 or int(raw_tol)>100:
                raise InputValidationError("色差范围无效。")
            tolerance = int(raw_tol)
            conservative = studio and scope == "guarded"
            if conservative:
                scope = "guided"
            guided = studio and scope == "guided" and "v9" in checkpoints
            if not guided and not local_scope and scope not in ("auto", "fine", "region"):
                raise InputValidationError("纠错范围无效。")
            model_name = request.form.get("model", default)
            if model_name not in checkpoints:
                raise InputValidationError("该模型不可用，请刷新页面后重试。")
            detail = studio and model_name == "v8" and request.form.get("detail448") == "1"
            if guided and not previous.any():
                scope = "auto"
            mode = request.form.get("mode", "region")
            if mode not in ("region", "pixel"):
                raise InputValidationError("编辑模式无效。")
            pixel_edit = mode == "pixel"
            stroke = read_previous(request.form.get("stroke"), foreground) if pixel_edit else None
            clicks = read_clicks(request.form.get("clicks"), foreground, pixel_edit, previous.any())
        except InputValidationError as exc:
            return jsonify(error=str(exc)), 400
        choices = []
        review = [] if studio and request.form.get("review") == "1" else None
        try:
            color_assist = request.form.get("color_assist") != "0"
            if pixel_edit:
                x, y, positive = clicks[0]
                stroke[y, x] = True
                previous[stroke] = positive
                result = previous
            elif guided and previous.any():
                result = get_predictor("v9").predict(
                    rgba, clicks, previous, protected, scope, color_assist, review=review, detail=detail)
                if color_assist:
                    result = extend_patch(rgba, clicks, previous, protected, result, conservative=conservative)
            elif local_scope and scope == "swatch":
                region = "patch" if previous.any() else "family"
                result = custom_edit(rgba, clicks, previous, protected, region, tolerance)
            elif local_scope:
                result = custom_edit(rgba, clicks, previous, protected, scope, tolerance)
            elif studio and model_name in ("v10", "long"):
                result = twin_mask(get_predictor(model_name), rgba, clicks, previous, protected,
                                   scope, color_assist)
            elif isinstance(checkpoints[model_name], (FusionSpec, TextureSpec, RepairSpec)):
                suggest = (request.form.get("choices") == "1" and len(clicks) == 1 and not previous.any())
                result = get_predictor(model_name).predict(
                    rgba, clicks, previous, protected, scope, color_assist,
                    choices=choices if suggest else None, review=review, detail=detail)
            else:
                result = get_predictor(model_name).predict(rgba, clicks, previous)
                if previous.any():
                    fine = scope == "fine" or (scope == "auto" and model_name in ("v3", "v4", "v5", "v6") and len(clicks) >= 3)
                    result = refine_selection(
                        previous, result, clicks[-1], protected, rgba=rgba, clicks=clicks,
                        color_assist=color_assist, radius=3 if fine else 18,
                    )
                else:
                    result[protected] = False
                    x, y, positive = clicks[-1]
                    result[y, x] = positive
            if guided and not pixel_edit and not previous.any() and len(clicks) == 1 and color_assist:
                surface = dominant_surface(rgba, foreground, protected, result, clicks[0], tolerance)
                if surface is not result:
                    choices.append(result)
                    result = surface
            hierarchy = None
            if (studio and not pixel_edit and len(clicks)==1 and not previous.any()
                    and request.form.get("choices")=="1"):
                hierarchy = levels(rgba,clicks,result,choices,protected,tolerance)
        except (OSError, RuntimeError, ValueError, ImportError):
            app.logger.exception("Click segmentation failed")
            return jsonify(error="本地选区模型未能运行，请查看启动窗口。"), 503
        def serialize(mask):
            mask = mask & foreground
            cutout = np.zeros_like(rgba)
            cutout[mask] = rgba[mask]
            png = image_to_png_bytes(Image.fromarray(cutout))
            packed = base64.b64encode(np.packbits(mask).tobytes()).decode("ascii")
            return dict(mask=packed, png=bytes_to_data_url(png), pixels=int(mask.sum()))

        response = serialize(result)
        if review:
            from scipy.ndimage import binary_dilation
            boundary = binary_dilation(result) & binary_dilation(~result)
            uncertain = review[0] & boundary & foreground & ~protected
            for x, y, _ in clicks:
                uncertain[y, x] = False
            response["review"] = base64.b64encode(np.packbits(uncertain)).decode("ascii")
        if hierarchy:
            response["levels"] = [dict(name=name,**serialize(mask)) for name,mask in hierarchy]
        elif choices:
            response["choices"] = [serialize(mask) for mask in choices]
        return jsonify(response)

    @app.post("/api/recolor")
    def recolor():
        upload = request.files.get("image")
        try:
            image, _ = validate_and_load_png(upload.read() if upload is not None else b"")
            rgba = np.array(image, dtype=np.uint8)
            mask = read_previous(request.form.get("mask"), rgba[..., 3] > 0)
            from pixel_layers.tint import tint
            try:
                style = json.loads(request.form["style"]) if "style" in request.form else None
            except (ValueError, RecursionError):
                raise InputValidationError("换色选项无效。")
            output = tint(rgba, mask, request.form.get("color", ""), style, recolor_selected)
        except InputValidationError as exc:
            return jsonify(error=str(exc)), 400
        return jsonify(png=bytes_to_data_url(image_to_png_bytes(Image.fromarray(output))))

    if studio:
        from pixel_layers.detail_export import register_detail
        register_detail(app, read_previous, recolor_selected)
        from pixel_layers.sheets import register_sheets
        register_sheets(app, read_previous, recolor_selected)
    if studio and "v10" in checkpoints:
        from pixel_layers.studio_search import register_search
        register_search(app,lambda: get_predictor("v10"),read_previous)
    return app


def serve():
    host = os.environ.get("PIXEL_LAYER_HOST", "127.0.0.1")
    port = int(os.environ.get("PIXEL_LAYER_PORT", "7862"))
    create_app().run(host=host, port=port, debug=False)


if __name__ == "__main__":
    serve()
