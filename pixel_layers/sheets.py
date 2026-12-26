"""Apply a reference selection to regular PNG grids by exact palette matching."""
from io import BytesIO
import json
import numpy as np
from flask import jsonify, request
from PIL import Image
from app import InputValidationError, MAX_UPLOAD_BYTES, bytes_to_data_url, image_to_png_bytes
from pixel_layers.tint import tint


def frame(data, width, height, index):
    if not data or len(data) > MAX_UPLOAD_BYTES or not (1 <= width <= 64 and 1 <= height <= 64):
        raise ValueError('请选择 2 MB 以内的 PNG，单格宽高范围为 1–64。')
    with Image.open(BytesIO(data), formats=['PNG']) as src:
        if src.width % width or src.height % height or src.is_animated:
            raise ValueError('请检查单格宽高，整张静态 PNG 须能按网格整除。')
        columns = src.width // width
        count = columns * (src.height // height)
        if not 1 <= index <= count <= 256:
            raise ValueError(f'共 {count} 格，最多支持 256 格，请检查参考帧编号。')
        sheet = np.array(src.convert('RGBA'))
    row, col = divmod(index - 1, columns)
    cell = np.s_[row*height:(row+1)*height, col*width:(col+1)*width]
    x, y = (64-width)//2, (64-height)//2
    area = np.s_[y:y+height, x:x+width]
    ref = np.zeros((64, 64, 4), np.uint8)
    ref[area] = sheet[cell]
    if not 16 <= np.count_nonzero(ref[..., 3]) <= 4032:
        raise ValueError('参考帧为空、太小或缺少透明背景，请改选一格。')
    return sheet, ref, cell, area, count


def codes(image):
    return image[..., :3].astype(np.uint32) @ np.array([65536, 256, 1], np.uint32)


def confirm_edges(sheet, out, cell, palette, mask, visible, painted, shared_keys):
    """Check whether a nearly selected colour consistently borders the part in other cells."""
    from scipy.ndimage import maximum_filter
    height, width = sheet[cell].shape[:2]
    # Filtering on separate frames avoids linking adjacent rows of the sheet.
    anchor = (sheet != out).any(-1)
    anchor[cell] = False
    if not anchor.any():
        return 0
    tiles = anchor.reshape(sheet.shape[0]//height, height, -1, width)
    near = maximum_filter(tiles, size=(1, 5, 1, 5), mode="constant").reshape(anchor.shape)
    colors = codes(sheet)
    other = sheet[..., 3] > 0
    other[cell] = False
    count = 0
    for key in shared_keys:
        same = (palette == key) & visible
        picked = same & mask
        if picked.sum() < .9 * same.sum():
            continue
        occurrences = other & (colors == key)
        adjacent = occurrences & near
        votes = adjacent.reshape(tiles.shape).any(axis=(1, 3))
        if votes.sum() >= 2 and adjacent.sum() >= .8 * occurrences.sum():
            out[..., :3][adjacent] = painted[picked][0, :3]
            count += 1
    return count


def confirm_vertical_band(sheet, out, cell, area, palette, mask, visible, painted, shared_keys):
    """Match shared colours in other cells only when vertically separated from non-selected regions."""
    height, width = sheet[cell].shape[:2]
    ref_cell = palette[area]
    cell_mask = mask[area]
    cell_vis = visible[area]
    rows_total = sheet.shape[0] // height
    cols_total = sheet.shape[1] // width
    tiles_colors = codes(sheet).reshape(rows_total, height, cols_total, width)
    tiles_vis = (sheet[..., 3] > 0).reshape(rows_total, height, cols_total, width)
    tiles_out = out[..., :3].reshape(rows_total, height, cols_total, width, 3)
    ref_row = cell[0].start // height
    ref_col = cell[1].start // width
    matched_keys = set()
    for key in shared_keys:
        same_in = (ref_cell == key) & cell_mask
        same_out = (ref_cell == key) & cell_vis & ~cell_mask
        if not same_in.any() or not same_out.any():
            continue
        ys_in = np.where(same_in)[0]
        ys_out = np.where(same_out)[0]
        in_lo, in_hi = int(ys_in.min()), int(ys_in.max())
        out_lo, out_hi = int(ys_out.min()), int(ys_out.max())
        margin = max(2, min(4, (in_hi - in_lo + 1) // 4))
        if in_hi < out_lo:
            # Selected part sits strictly above non-selected occurrences of this colour.
            band_lo = max(0, in_lo - margin)
            band_hi = (in_hi + out_lo) // 2
        elif out_hi < in_lo:
            # Selected part sits strictly below non-selected occurrences of this colour.
            band_lo = (out_hi + in_lo + 1) // 2
            band_hi = min(height - 1, in_hi + margin)
        else:
            # Vertically overlapping in the reference cell; skip to avoid false recolouring.
            continue
        color_rgb = painted[area][same_in][0, :3]
        row_mask = np.zeros(height, dtype=bool)
        row_mask[band_lo:band_hi + 1] = True
        hit = tiles_vis & (tiles_colors == key) & row_mask[None, :, None, None]
        hit[ref_row, :, ref_col, :] = False
        if hit.any():
            tiles_out[hit] = color_rgb
            matched_keys.add(int(key))
    return matched_keys


def propagate(sheet, ref, cell, area, mask, painted, allow_shared=False, check_edges=False, use_band=False):
    palette = codes(ref)
    keys, first = np.unique(palette[mask], return_index=True)
    shared = np.isin(keys, palette[(ref[..., 3] > 0) & ~mask])
    # A protected outline can map the same RGB to two different outputs.
    ambiguous = np.unique(palette[mask & (ref == painted).all(-1)])
    keep = ~np.isin(keys, ambiguous)
    if not allow_shared:
        keep &= ~shared
    edge_keys = keys[shared & ~np.isin(keys, ambiguous)]
    keys = keys[keep]
    values = painted[mask][first[keep], :3]
    out = sheet.copy()
    if keys.size:
        colors = codes(sheet)
        pos = np.searchsorted(keys, colors).clip(max=keys.size-1)
        hit = (sheet[..., 3] > 0) & (keys[pos] == colors)
        out[..., :3][hit] = values[pos[hit]]
    band_matched = set()
    if use_band and not allow_shared and edge_keys.size:
        band_matched = confirm_vertical_band(
            sheet, out, cell, area, palette, mask, ref[..., 3] > 0, painted, edge_keys
        )
    remaining_edges = np.array([k for k in edge_keys if int(k) not in band_matched], dtype=edge_keys.dtype)
    confirmed = 0
    if check_edges and not allow_shared and remaining_edges.size:
        confirmed = confirm_edges(sheet, out, cell, palette, mask, ref[..., 3] > 0, painted, remaining_edges)
    if allow_shared:
        # Keep the reference cell consistent with global shared-colour replacement while honouring painted selection.
        cell_mask = mask[area]
        out[cell][cell_mask] = painted[area][cell_mask]
    else:
        out[cell] = painted[area]
    used_total = int(len(keys) + len(band_matched) + confirmed)
    shared_total = int(shared.sum())
    skipped_shared = 0 if allow_shared else max(0, int(len(edge_keys) - len(band_matched) - confirmed))
    return out, used_total, shared_total, len(band_matched), skipped_shared


def register_sheets(app, read_previous, classic):
    @app.post('/api/frame')
    @app.post('/api/sheet')
    def handle_sheet():
        try:
            upload = request.files.get('image')
            args = [int(request.form.get(key, '0')) for key in ('width', 'height', 'index')]
            sheet, ref, cell, area, count = frame(upload.read() if upload else b'', *args)
            result = ref
            info = {'count': count}
            if request.path == '/api/sheet':
                mask = read_previous(request.form.get('mask'), ref[..., 3] > 0)
                style = json.loads(request.form.get('style', 'null'))
                painted = tint(ref, mask, request.form.get('color', ''), style, classic)
                result, used, shared, band_used, skipped_shared = propagate(
                    sheet, ref, cell, area, mask, painted,
                    request.form.get('shared') == '1',
                    request.form.get('edges') == '1',
                    request.form.get('band') == '1',
                )
                changed = (sheet != result).any(-1)
                width, height, _ = args
                cells = changed.reshape(sheet.shape[0]//height, height, -1, width)
                other = changed.copy()
                other[cell] = False
                other_cells = other.reshape(sheet.shape[0]//height, height, -1, width)
                info.update(
                    used=used,
                    shared=shared,
                    band_used=band_used,
                    skipped_shared=skipped_shared,
                    changed=int(cells.any(axis=(1, 3)).sum()),
                    other_changed=int(other_cells.any(axis=(1, 3)).sum()),
                    other_pixels=int(other.sum()),
                    ref_pixels=int(changed[cell].sum()),
                )
            return jsonify(png=bytes_to_data_url(image_to_png_bytes(Image.fromarray(result))), **info)
        except (InputValidationError, ValueError) as exc:
            return jsonify(error=str(exc)), 400
        except (Image.DecompressionBombError, OSError, SyntaxError, RecursionError, OverflowError):
            return jsonify(error='PNG 或参数无效。'), 400
