"""Safety, round-trip fidelity, boundaries, and fusion invariants."""

import io
import json
import unittest
import zipfile
from unittest.mock import patch

import numpy as np
from PIL import Image

import click_app as app
from pixel_layers.fusion import adjust, grid_step
from pixel_layers.workspace import FORMAT
from tests.test_click_selection import decoded, pack, post, select, unpack


class Projects(unittest.TestCase):
    def setUp(self):
        self.client = app.create_app({"v3": app.ENHANCED}).test_client()
        rng = np.random.default_rng(20)
        self.img = rng.integers(0, 256, (64, 64, 4), dtype=np.uint8)
        self.img[..., 3] = 0
        self.img[:8, :, 3] = np.arange(1, 65, dtype=np.uint8)[None, :]
        self.img[:4, :, 3] = 255
        self.raw = app.image_to_png_bytes(Image.fromarray(self.img))
        y, x = np.indices((64, 64))
        self.a = (y < 8) & (x < 12)
        self.b = (y < 8) & (x > 42)
        self.lock = (y == 5) & (x < 3)
        self.doc = dict(
            format=FORMAT,
            layers=[dict(name="披风", mask=pack(self.a), color="#1199aa",
                         clicks=[dict(x=4, y=6, positive=True)], protected=pack(self.lock))],
            active=dict(name="上衣", mask=pack(self.b), color="#dd7700"),
        )

    def call(self, action="export", doc=None):
        return post(self.client, "/api/project/" + action, self.raw,
                    project=json.dumps(self.doc if doc is None else doc))

    def reopen(self, blob):
        return self.client.post("/api/project/open", data={"project": (io.BytesIO(blob), "layers.zip")})

    def test_project_roundtrip(self):
        preview = self.call("preview")
        self.assertEqual(preview.status_code, 200)
        rgb = decoded(preview)
        expected = app.recolor_selected(self.img, self.a, "#1199aa")
        expected = app.recolor_selected(expected, self.b, "#dd7700")
        np.testing.assert_array_equal(rgb, expected)
        np.testing.assert_array_equal(rgb[~(self.a | self.b)], self.img[~(self.a | self.b)])
        np.testing.assert_array_equal(rgb[..., 3], self.img[..., 3])
        out = self.call()
        self.assertEqual(out.status_code, 200)
        self.assertEqual(out.mimetype, "application/zip")
        with zipfile.ZipFile(io.BytesIO(out.data)) as z:
            def get(name):
                return np.asarray(Image.open(io.BytesIO(z.read(name))))
            parts = [get(name) for name in z.namelist() if name.startswith("layers/")]
            self.assertEqual(len(parts), 3)
            np.testing.assert_array_equal(np.stack(parts).sum(0), self.img)
            np.testing.assert_array_equal(get("source.png"), self.img)
            np.testing.assert_array_equal(get("preview.png"), expected)
        restored = self.reopen(out.data)
        self.assertEqual(restored.status_code, 200)
        self.assertEqual(restored.json["png"], preview.json["png"])
        doc = restored.json["project"]
        self.assertEqual(doc["layers"][0]["protected"], pack(self.lock))
        self.assertEqual(doc["layers"][0]["clicks"], self.doc["layers"][0]["clicks"])
        self.assertEqual(doc["layers"][0]["name"], "披风")
        self.assertEqual(doc["active"]["mask"], pack(self.b))
        self.assertEqual(self.call("preview", doc).json["png"], preview.json["png"])

    def test_reject_invalid_project(self):
        for data in (b"bad", b"PK", b""):
            self.assertEqual(self.reopen(data).status_code, 400)
        for fields in (
            dict(mask=pack(self.a)), dict(mask="123"), dict(name=""), dict(color="#XYZ123"),
            dict(mask=pack(np.ones((64, 64), bool))), dict(protected=42), dict(clicks="bad"),
            dict(clicks=[dict(x=2, y=3, positive=True)]), dict(name="a\nb"),
        ):
            doc = dict(self.doc, active={**self.doc["active"], **fields})
            self.assertEqual(self.call(doc=doc).status_code, 400, fields)
        for fields in (dict(format=2), dict(layers=[], active=None), dict(layers=[{}] * 33)):
            self.assertEqual(self.call(doc={**self.doc, **fields}).status_code, 400)
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as z:
            z.writestr("source.png", self.raw)
            z.writestr("project.json", json.dumps(dict(self.doc, source_sha256="bad")))
        self.assertEqual(self.reopen(stream.getvalue()).status_code, 400)

    def test_saved_pixels_unavailable(self):
        fields = {"reserved": pack(self.a)}
        for mode in ("region", "pixel"):
            self.assertEqual(select(self.client, self.raw, [(0, 0, True)], mode=mode, **fields).status_code, 400)
        response = select(self.client, self.raw, [(12, 0, True)], mode="pixel", stroke=pack(self.a | self.b), **fields)
        self.assertFalse(unpack(response)[self.a].any())
        with patch.object(app, "ClickPredictor") as predictor:
            predictor.return_value.predict.return_value = self.img[..., 3] > 0
            response = select(self.client, self.raw, [(12, 0, True)], **fields)
            self.assertFalse(unpack(response)[self.a].any())
            self.assertTrue(unpack(response)[self.b].all())

    def test_layer_names_are_data_only(self):
        self.doc["active"]["name"] = "../a/b"
        with zipfile.ZipFile(io.BytesIO(self.call().data)) as z:
            self.assertTrue(all(".." not in n and not n.startswith("/") for n in z.namelist()))


class CorrectionTests(unittest.TestCase):
    def test_randomized_invariants(self):
        rng = np.random.default_rng(572)
        for _ in range(90):
            p = rng.integers(0, 256, (64, 64, 4), dtype=np.uint8)
            fg = p[..., 3] > 0
            before = (rng.random((64, 64)) < .5) & fg
            locked = (rng.random((64, 64)) < .12) & fg
            y, x = rng.choice(np.argwhere(fg & ~locked))
            add = not bool(before[y, x])
            prior = [(int(i), int(j), bool(before[j, i])) for j, i in rng.choice(np.argwhere(fg), 4)
                     if (i, j) != (x, y)]
            for scope, radius in [("auto", 18), ("fine", 3), ("region", 18)]:
                out = adjust(p, prior + [(x, y, add)], before, locked, rng.random((64, 64)), scope=scope)
                self.assertEqual(out[y, x], add)
                self.assertFalse(out[~fg].any())
                self.assertFalse((before & ~out if add else out & ~before).any())
                np.testing.assert_array_equal(out[locked], before[locked])
                self.assertTrue(all(out[j, i] == v for i, j, v in prior))
                rows, cols = np.nonzero(out ^ before)
                self.assertTrue(np.all((cols - x) ** 2 + (rows - y) ** 2 <= radius ** 2))

    def test_lattice_and_separate_islands(self):
        p = np.zeros((64, 64, 4), np.uint8)
        p[:4, :24] = (85, 80, 80, 220)
        self.assertEqual(grid_step(p), 4)
        empty = np.zeros((64, 64), bool)
        prob = np.zeros((64, 64))
        prob[:4, :4] = 1
        prob[:4, 16:20] = 1
        initial = adjust(p, [(0, 0, True)], empty, empty, prob)
        self.assertTrue(initial[3, 19])
        before = empty.copy()
        before[0, 23] = True
        out = adjust(p, [(23, 0, True), (0, 0, True)], before, empty, prob)
        self.assertTrue(out[:4, :4].all())
        self.assertFalse(out[:4, 16:20].any())
        self.assertTrue(out[0, 23])
        locked = empty.copy()
        locked[2, 2] = True
        out = adjust(p, [(23, 0, True), (0, 0, True)], before, locked, prob)
        self.assertFalse(out[2, 2])


class LiveEditor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app.create_app().test_client()
        cls.status = cls.client.get("/api/status").json
        with cls.client.get("/api/sample") as response:
            cls.raw = response.data
        cls.pixels = np.array(Image.open(io.BytesIO(cls.raw)))
        cls.valid = cls.pixels[..., 3] > 0

    def _require_backbone(self):
        if not app.BACKBONE.is_file():
            self.skipTest("Run `python download_models.py` to execute live DINOv2 model tests.")

    def test_default_and_candidates(self):
        self._require_backbone()
        self.assertIn("v7", self.status["models"])
        self.assertIn(self.status["default"], ("v7", "v8"))
        for model in [k for k in self.status["models"] if k in ("v7", "v8", "v9")]:
            points = [(32, 36, True)]
            auto = select(self.client, self.raw, points, choices="1", model=model)
            main = unpack(auto)
            manual = unpack(select(self.client, self.raw, points, model=model))
            np.testing.assert_array_equal(main, manual)
            self.assertLessEqual(len(auto.json.get("choices", [])), 2)
            for alt in auto.json.get("choices", []):
                mask = app.read_previous(alt["mask"], self.valid)
                self.assertTrue(mask[36, 32])
                self.assertNotEqual(alt["mask"], auto.json["mask"])
                self.assertEqual(alt["pixels"], mask.sum())
            repeated = unpack(select(self.client, self.raw, points, auto.json["mask"], model=model))
            np.testing.assert_array_equal(repeated, main)
            reserved = main.copy()
            reserved[36, 32] = False
            locked = select(self.client, self.raw, points, model=model, choices="1", reserved=pack(reserved))
            for entry in [locked.json, *locked.json.get("choices", [])]:
                self.assertFalse(np.any(app.read_previous(entry["mask"], self.valid) & reserved))

    def test_live_manual_lock(self):
        self._require_backbone()
        pts = [(32, 18, True)]
        start = select(self.client, self.raw, pts)
        first = unpack(start)
        y, x = map(int, np.argwhere(first)[-1])
        cut = select(self.client, self.raw, [(x, y, False)], start.json["mask"], mode="pixel")
        no = unpack(cut)
        lock = first ^ no
        self.assertEqual(int(lock.sum()), 1)
        rest = np.argwhere(self.valid & ~first)
        cy, cx = map(int, rest[np.argmin(np.square(rest - [y, x]).sum(1))])
        pts.append((cx, cy, True))
        grow = select(self.client, self.raw, pts, cut.json["mask"], protected=pack(lock))
        end = unpack(grow)
        self.assertFalse(end[y, x])
        self.assertTrue(end[cy, cx])
        self.assertFalse((no & ~end).any())
        pts.append((cx, cy, False))
        remove = select(self.client, self.raw, pts, grow.json["mask"], protected=pack(lock))
        last = unpack(remove)
        self.assertFalse(last[cy, cx])
        self.assertFalse((last & ~end).any())
        self.assertTrue(last[18, 32])
        self.assertFalse(last[y, x])
        recolored = decoded(post(self.client, "/api/recolor", self.raw, mask=remove.json["mask"], color="#3eae92"))
        np.testing.assert_array_equal(recolored[..., 3], self.pixels[..., 3])
        np.testing.assert_array_equal(recolored[~last], self.pixels[~last])

    def test_repair_direction_and_brush(self):
        self._require_backbone()
        if "v9" not in self.status["models"]:
            self.skipTest("Local correction weights unavailable")
        points = [(32, 36, True)]
        start = select(self.client, self.raw, points, model="v9")
        first = unpack(start)
        np.testing.assert_array_equal(first, unpack(select(self.client, self.raw, points, model="v8")))
        rest = np.argwhere(self.valid & ~first)
        y, x = map(int, rest[0])
        protected = np.zeros_like(first)
        py, px = map(int, rest[1])
        protected[py, px] = True
        points.append((x, y, True))
        added = select(self.client, self.raw, points, start.json["mask"], model="v9", protected=pack(protected))
        middle = unpack(added)
        self.assertTrue(middle[y, x])
        self.assertFalse(middle[py, px])
        self.assertFalse(np.any(first & ~middle))
        points.append((x, y, False))
        last = unpack(select(self.client, self.raw, points, added.json["mask"], model="v9"))
        self.assertFalse(last[y, x])
        self.assertTrue(last[36, 32])
        self.assertFalse(np.any(last & ~middle))

    def test_patch_corners(self):
        import torch
        from pixel_layers.repair import R, SIDE, crop
        tile = torch.arange(64 * 64).view(1, 1, 64, 64).expand(4, 1, -1, -1)
        centers = [(0, 0), (63, 0), (0, 63), (63, 63)]
        patches = crop(tile, centers)
        self.assertEqual(tuple(patches.shape), (4, 1, SIDE, SIDE))
        for i, (x, y) in enumerate(centers):
            self.assertEqual(patches[i, 0, R, R].item(), 64 * y + x)
            self.assertEqual(patches[i, 0, R, R + (-1 if x == 0 else 1)].item(), 0)

    def test_fallback_without_fusion(self):
        with patch.object(app, "deployment", return_value=None):
            simple = app.create_app().test_client().get("/api/status").json
            self.assertEqual(simple["default"], "v3")
            self.assertNotIn("v7", simple["models"])


if __name__ == "__main__":
    unittest.main()
