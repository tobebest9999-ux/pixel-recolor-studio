"""Pixel protections, corrections, tint styles, and HD projection checks for Studio."""

import io
import json
import unittest

import numpy as np
from PIL import Image

import click_app
from tests.test_click_selection import decoded, pack, post, select, unpack


class StudioTests(unittest.TestCase):
    def setUp(self):
        self.client = click_app.create_app({"v3": click_app.ENHANCED}, studio=True).test_client()
        image = np.zeros((64, 64, 4), np.uint8)
        image[:8, :9] = (197, 62, 45, 255)
        image[3:6, 1:6] = (157, 46, 27, 178)
        image[:8, 9:14] = (26, 55, 167, 255)
        image[61:, 61:] = (197, 62, 45, 255)
        self.im = image
        self.raw = click_app.image_to_png_bytes(Image.fromarray(image))
        self.fg = image[..., 3] > 0

    def test_levels_and_direction(self):
        lock = np.zeros_like(self.fg)
        lock[2, 1] = 1
        lock[61, 61] = 1
        reserved = np.zeros_like(lock)
        reserved[0, 1] = 1
        for scope in ("patch", "edge", "family", "shade"):
            with self.subTest(scope=scope):
                fields = dict(scope=scope, protected=pack(lock), reserved=pack(reserved), tolerance="15")
                r = select(self.client, self.raw, [(0, 0, True)], choices="1", **fields)
                first = unpack(r)
                self.assertTrue(first[0, 0])
                self.assertEqual(bool(first[63, 63]), scope in ("family", "shade"))
                for candidate in r.json["levels"]:
                    m = click_app.read_previous(candidate["mask"], self.fg)
                    self.assertFalse((m & (lock | reserved)).any())
                a = select(self.client, self.raw, [(0, 0, True), (12, 0, True)], r.json["mask"], **fields)
                added = unpack(a)
                self.assertTrue(added[0, 12])
                self.assertFalse((first & ~added).any())
                b = select(self.client, self.raw, [(0, 0, True), (12, 0, True), (2, 0, False)], a.json["mask"], **fields)
                removed = unpack(b)
                self.assertFalse(removed[0, 2])
                self.assertTrue(removed[0, 0])
                self.assertFalse((removed & ~added).any())
                self.assertFalse((removed & (lock | reserved)).any())

    def test_style(self):
        mask = self.fg.copy()
        mask[:2] = False
        for mode in ("relative", "classic", "palette", "flat"):
            r = post(self.client, "/api/recolor", self.raw, color="#317ba1", mask=pack(mask),
                     style=json.dumps(dict(mode=mode, strength=75, saturation=130, contrast=120, brightness=-5)))
            im = decoded(r)
            np.testing.assert_array_equal(im[~mask], self.im[~mask])
            np.testing.assert_array_equal(im[..., 3], self.im[..., 3])
        for style in ({"strength": False}, {"mode": "xyz"}, {"highlight": 0}, {"steps": 20}, {"contrast": None}):
            r = post(self.client, "/api/recolor", self.raw, color="#317ba1", mask=pack(mask), style=json.dumps(style))
            self.assertEqual(r.status_code, 400)
        for val in ("xx", "-1", "101"):
            self.assertEqual(select(self.client, self.raw, [(0, 0, True)], tolerance=val, scope="patch").status_code, 400)

    def test_local_commands_and_scope(self):
        from app import InputValidationError
        from pixel_layers.studio_search import parse
        self.assertEqual(parse("把头发换成紫色"), ("头发", "hair", "#8653c6"))
        self.assertEqual(parse("选中翅膀"), ("翅膀", "wings", None))
        self.assertEqual(parse("我的披肩 #0422ab"), ("我的披肩", "cape", "#0422ab"))
        for text in ("武器和鞋子", "保留头发", "把头发换成未知色"):
            with self.assertRaises(InputValidationError):
                parse(text)
        old = click_app.create_app({"v3": click_app.ENHANCED}).test_client()
        self.assertEqual(select(old, self.raw, [(0, 0, True)], scope="edge").status_code, 400)
        with old.get("/") as response:
            self.assertNotIn("studio.js", response.get_data(as_text=True))
        self.assertIn("studio.js", self.client.get("/").get_data(as_text=True))

    def test_all_white_panel(self):
        fg = self.fg
        image = self.im.copy()
        image[fg, :3] = 255
        raw = click_app.image_to_png_bytes(Image.fromarray(image))
        normal = decoded(post(self.client, "/api/recolor", raw, mask=pack(fg), color="#414bbf"))
        np.testing.assert_array_equal(normal, image)
        for mode in ("relative", "palette", "flat"):
            enhanced = decoded(post(self.client, "/api/recolor", raw, mask=pack(fg), color="#414bbf",
                                    style=json.dumps(dict(mode=mode))))
            self.assertTrue(np.all(enhanced[fg, :3] == [65, 75, 191]))
            np.testing.assert_array_equal(enhanced[..., 3], image[..., 3])

    def test_extreme_tints_preserve_shading(self):
        image = self.im.copy()
        mask = np.zeros_like(self.fg)
        mask[:8, :9] = True
        image[:8, :9, :3] = 255
        image[0, :9, :3] = np.array([188, 190, 191, 231, 232, 255, 255, 255, 255])[:, None]
        raw = click_app.image_to_png_bytes(Image.fromarray(image))
        for color in ("#000000", "#ffffff"):
            out = decoded(post(self.client, "/api/recolor", raw, mask=pack(mask),
                               color=color, style='{"mode":"relative"}'))
            self.assertTrue(np.all(np.diff(out[0, :6, 0].astype(int)) > 0))
            np.testing.assert_array_equal(out[~mask], image[~mask])
            np.testing.assert_array_equal(out[..., 3], image[..., 3])

    def test_source_projection_and_materials_api(self):
        for side in (128, 256):
            native = np.array(Image.fromarray(self.im).resize((side, side), Image.Resampling.NEAREST))
            raw = click_app.image_to_png_bytes(Image.fromarray(native))
            r = post(self.client, "/api/detail", raw, mask=pack(self.fg))
            self.assertEqual(r.status_code, 200)
            out = decoded(r)
            self.assertEqual(out.shape, (side, side, 4))
        mats = self.client.get("/api/materials")
        self.assertEqual(mats.status_code, 200)
        self.assertIsInstance(mats.json, dict)


if __name__ == "__main__":
    unittest.main()
