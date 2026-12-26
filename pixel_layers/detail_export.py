"""Source-resolution editing for the 64-cell interactive model."""
from io import BytesIO
import json

import numpy as np
from flask import jsonify, request
from PIL import Image
from scipy.ndimage import binary_dilation, binary_propagation, distance_transform_edt

from app import InputValidationError, MAX_UPLOAD_BYTES, bytes_to_data_url, image_to_png_bytes
from .tint import tint


def prepare_source(raw):
    if not raw or len(raw) > MAX_UPLOAD_BYTES:
        raise InputValidationError("请选择 2 MB 以内的 PNG。")
    with Image.open(BytesIO(raw), formats=["PNG"]) as im:
        if im.width != im.height or not 64 <= im.width <= 1280 or im.is_animated:
            raise InputValidationError("请上传边长 64 至 1280 像素的正方形单帧 PNG。")
        source = np.array(im.convert("RGBA"))
    white = not np.any(source[..., 3] == 0)
    if white:
        background = (source == 255).all(-1)
        border = np.zeros_like(background)
        border[[0, -1]] = True
        border[:, [0, -1]] = True
        if background[border].mean() < .90:
            raise InputValidationError("请使用透明背景或纯白背景的角色 PNG。")
        source[binary_propagation(background & border, mask=background)] = 0
    small = np.array(Image.fromarray(source).resize((64, 64), Image.Resampling.NEAREST))
    if not 16 <= np.count_nonzero(small[..., 3]) <= 4032:
        raise InputValidationError("角色过小或背景不足，请检查图片。")
    return source, small, white


def project(source, small, selection, edited=None, *, phase=None, sigma=55):
    """Use colour and spatial proximity only at transitions in the coarse mask."""
    visible = source[..., 3] > 0
    grid = small[..., 3] > 0
    if not selection.any() or not grid.any():
        raise InputValidationError("请先选中可见部件。")
    if len(source) == 64:
        return selection & visible
    # Extend labels to missing samples along the silhouette before projecting.
    nearest = distance_transform_edt(~grid, return_distances=False, return_indices=True)
    labels = selection[tuple(nearest)]
    scale = 64 / len(source)
    pos = (np.arange(len(source), dtype=np.float32) + .5) * scale - .5
    cells = np.floor(pos + .5).astype(int)
    index = np.ix_(cells, cells)
    # At 2x, Pillow samples at 1,3,... instead of the centres of pixel pairs.
    if phase is None:
        phase = .25 if len(source)==128 else 0.
    pos -= phase
    result = labels[index] & visible
    kernel = np.ones((3, 3), bool)
    edge = binary_dilation(labels, kernel) & binary_dilation(~labels, kernel)
    if edited is not None:
        edge &= ~edited
    y, x = np.where(edge[index] & visible)
    if not len(x):
        return result
    # Bound temporary memory on noisy, highly fragmented selections.
    for start in range(0, len(x), 65536):
        xx, yy = x[start:start+65536], y[start:start+65536]
        colors = source[yy, xx, :3].astype(np.float32)
        best = np.full(len(xx), np.inf, np.float32)
        chosen = result[yy, xx]
        for dy in (0, -1, 1):
            for dx in (0, -1, 1):
                u = (cells[xx] + dx).clip(0, 63)
                v = (cells[yy] + dy).clip(0, 63)
                diff = small[v, u, :3] - colors
                dist = (pos[xx] - u)**2 + (pos[yy] - v)**2
                score = dist + np.minimum((diff*diff).sum(1) / sigma**2, 2.0)
                take = grid[v, u] & (score < best)
                chosen[take] = selection[v[take], u[take]]
                best[take] = score[take]
        result[yy, xx] = chosen
    return result


def register_detail(app, read_mask, recolor):
    def png(a):
        return bytes_to_data_url(image_to_png_bytes(Image.fromarray(a)))

    @app.post("/api/source")
    @app.post("/api/detail")
    def detail():
        try:
            upload = request.files.get("image")
            source, small, white = prepare_source(upload.read() if upload else b"")
            if request.path == "/api/source":
                return jsonify(proxy=png(small), original=png(source), white=white)
            valid = small[..., 3] > 0
            mask = read_mask(request.form.get("mask"), valid)
            fixed = read_mask(request.form.get("edited"), valid)
            selected = project(source, small, mask, fixed)
            if "fine" in request.form:
                changes = json.loads(request.form["fine"])
                if not isinstance(changes, list) or len(changes)>25000 or any(
                    type(i) is not int or not 0 < abs(i) <= selected.size for i in changes
                ):
                    raise InputValidationError("原图修正数据无效。")
                for i in changes:
                    selected.flat[abs(i)-1] = i > 0
                selected &= source[...,3] > 0
                if not selected.any():
                    raise InputValidationError("请保留至少一个可见像素。")
            if "color" in request.form:
                style = json.loads(request.form.get("style", "null"))
                out = tint(source, selected, request.form["color"], style, recolor)
            else:
                out = np.zeros_like(source)
                out[selected] = source[selected]
            return jsonify(png=png(out), pixels=int(selected.sum()))
        except InputValidationError as exc:
            return jsonify(error=str(exc)), 400
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, RecursionError):
            return jsonify(error="无法解析原图或换色参数。"), 400
