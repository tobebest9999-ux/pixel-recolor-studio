"""Unit tests for click selection, local corrections, pixel brush locks, and recoloring."""

import base64
import io
import json
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import click_app as app


def post(client, path, png, **fields):
    return client.post(path, data={"image": (io.BytesIO(png), "sprite.png"), **fields})


def select(client, png, points, previous="", **fields):
    clicks = [dict(x=x, y=y, positive=positive) for x, y, positive in points]
    return post(client, "/api/select", png, clicks=json.dumps(clicks), previous=previous, **fields)


def pack(mask):
    return base64.b64encode(np.packbits(mask).tobytes()).decode("ascii")


def unpack(response):
    assert response.status_code == 200, response.json
    return app.read_previous(response.json["mask"], np.ones((64, 64), bool))


def decoded(response):
    return np.array(Image.open(io.BytesIO(base64.b64decode(response.json["png"].split(",")[1]))))


class ClickTests(unittest.TestCase):
    def setUp(self):
        self.client = app.create_app({"v3": app.ENHANCED}).test_client()
        self.rgba = np.zeros((64, 64, 4), dtype=np.uint8)
        self.rgba[:4, :] = (200, 50, 30, 127)
        self.png = app.image_to_png_bytes(Image.fromarray(self.rgba))

    def test_local_corrections_and_pixel_lock(self):
        start = np.zeros((64, 64), bool)
        start[0, [0, 63]] = True
        add = np.zeros_like(start)
        add[1, :40] = True
        add[1, 63] = True
        points = [(0, 0, True)]
        with patch.object(app, "ClickPredictor") as predictor:
            predictor.return_value.predict.side_effect = [start, add, add, np.zeros_like(start)]
            first = select(self.client, self.png, points)
            np.testing.assert_array_equal(unpack(first), start)
            points.append((0, 1, True))
            second = select(self.client, self.png, points, first.json["mask"])
            mask = unpack(second)
            self.assertTrue(mask[0, 63] and mask[1, 1])
            self.assertFalse(mask[1, 63] or mask[1, 39])
            self.assertTrue(np.all(mask[start]))
            repeat = select(self.client, self.png, points, second.json["mask"])
            np.testing.assert_array_equal(unpack(repeat), mask)
            pixel = select(self.client, self.png, [(1, 1, False)], second.json["mask"], mode="pixel")
            edited = unpack(pixel)
            self.assertEqual(np.count_nonzero(mask ^ edited), 1)
            locked = np.zeros_like(mask)
            locked[0, 0] = True
            points.extend([(1, 1, True), (0, 1, False)])
            last = unpack(select(self.client, self.png, points, pixel.json["mask"], protected=pack(locked)))
            self.assertTrue(last[0, 0] and last[0, 63] and last[1, 2])
            self.assertFalse(last[1, 0] or np.any(last & ~edited))

    def test_color_support_stops_at_boundary_and_opposing_click(self):
        self.rgba[:4, :] = (15, 20, 220, 255)
        self.rgba[0, :6] = (210, 40, 20, 255)
        self.rgba[0, 1] = (180, 50, 20, 127)
        self.rgba[0, 3, 3] = 0
        png = app.image_to_png_bytes(Image.fromarray(self.rgba))
        start = np.zeros((64, 64), bool)
        start[0, 63] = True
        raw = start.copy()
        raw[0, 0] = True
        points = [(63, 0, True), (0, 0, True)]
        with patch.object(app, "ClickPredictor") as predictor:
            predictor.return_value.predict.return_value = raw
            result = unpack(select(self.client, png, points, pack(start)))
            off = unpack(select(self.client, png, points, pack(start), color_assist="0"))
            np.testing.assert_array_equal(off, raw)
            expected = start.copy()
            expected[0, :3] = True
            np.testing.assert_array_equal(result, expected)
            points.insert(1, (3, 1, False))
            expected[0, 2] = False
            np.testing.assert_array_equal(unpack(select(self.client, png, points, pack(start))), expected)
            locked = np.zeros_like(start)
            locked[0, 1] = True
            result = unpack(select(self.client, png, points, pack(start), protected=pack(locked)))
            np.testing.assert_array_equal(result, raw)

    def test_negative_color_support_and_radius(self):
        start = self.rgba[..., 3] > 0
        raw = start.copy()
        raw[0, 0] = False
        with patch.object(app, "ClickPredictor") as predictor:
            predictor.return_value.predict.return_value = raw
            result = unpack(select(self.client, self.png, [(63, 0, True), (0, 0, False)], pack(start)))
            self.assertFalse(result[0, 5])
            self.assertTrue(result[0, 6] and result[0, 63])
            self.assertFalse(np.any(result & ~start))

    def test_brush_and_options(self):
        stroke = np.zeros((64, 64), bool)
        stroke[:5, :4] = True
        result = select(self.client, self.png, [(0, 0, True)], mode="pixel", stroke=pack(stroke))
        np.testing.assert_array_equal(unpack(result), stroke & (self.rgba[..., 3] > 0))
        for fields in (dict(model="../unknown"), dict(scope="invalid"), dict(mode="pixel", stroke="bad")):
            self.assertEqual(select(self.client, self.png, [(0, 0, True)], **fields).status_code, 400)
        with patch.object(app, "ClickPredictor") as predictor:
            predictor.return_value.predict.return_value = self.rgba[..., 3] > 0
            start = np.zeros_like(stroke)
            start[0, 63] = True
            points = [(63, 0, True), (0, 0, True)]
            fine = unpack(select(self.client, self.png, points, pack(start), scope="fine"))
            wide = unpack(select(self.client, self.png, points, pack(start), scope="region"))
            self.assertTrue(fine[0, 3] and not fine[0, 4] and wide[0, 4])

    def test_input_and_export(self):
        for point in [(0, 0, False), (64, 0, True), (-1, 0, True), (0, 4, True)]:
            self.assertEqual(select(self.client, self.png, [point]).status_code, 400)
        for key in ("previous", "protected"):
            self.assertEqual(select(self.client, self.png, [(0, 0, True)], **{key: "bad"}).status_code, 400)
        pixel = select(self.client, self.png, [(63, 3, True)], mode="pixel")
        mask = unpack(pixel)
        np.testing.assert_array_equal(decoded(pixel), np.where(mask[..., None], self.rgba, 0))
        recolor = post(self.client, "/api/recolor", self.png, mask=pack(mask), color="#0099ff")
        output = decoded(recolor)
        np.testing.assert_array_equal(output[~mask], self.rgba[~mask])
        np.testing.assert_array_equal(output[..., 3], self.rgba[..., 3])
        self.assertTrue(np.any(output[mask] != self.rgba[mask]))


if __name__ == "__main__":
    unittest.main()
