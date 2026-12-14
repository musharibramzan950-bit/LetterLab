"""Portable API and model integration tests. No browser driver is needed."""
import hashlib
import io
import json
import unittest

import numpy as np
from PIL import Image, ImageDraw

from app import app
from letterlab.recognition import ROOT, LETTERS, normalize, features

SAMPLES = json.loads((ROOT / "static/samples.json").read_text(encoding="utf-8"))


def png(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def rasterize(paths, width=7.2):
    """Independently render the quadratic pen paths used by the web UI."""
    image = Image.new("RGBA", (400, 400))
    draw = ImageDraw.Draw(image)
    for path in paths:
        points = np.array(path).reshape(-1, 2) * 4
        assert len(points) % 2 == 1
        for i in range(0, len(points)-1, 2):
            a, b, c = points[i:i+3]
            for t in np.linspace(0, 1, 70):
                x, y = (1-t)**2*a + 2*t*(1-t)*b + t*t*c
                r = width * 2
                draw.ellipse((x-r, y-r, x+r, y+r), fill="black")
    return image


class LetterLabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = app.test_client()

    def submit(self, image):
        return self.api.post("/api/predict", data=png(image), content_type="image/png")

    def test_all_samples(self):
        self.assertEqual("".join(SAMPLES), LETTERS)
        for expected, strokes in SAMPLES.items():
            with self.subTest(letter=expected):
                response = self.submit(rasterize(strokes))
                self.assertEqual(response.status_code, 200)
                payload = response.get_json()
                scores = payload["probabilities"]
                self.assertEqual("".join(scores), LETTERS)
                self.assertAlmostEqual(sum(scores.values()), 1.0, places=5)
                self.assertTrue(all(0 <= v <= 1 for v in scores.values()))
                self.assertEqual(payload["confidence"], max(scores.values()))
                self.assertEqual(max(scores, key=scores.get), payload["letter"])
                self.assertEqual(expected, payload["letter"])
                tile = np.array(payload["pixels"])
                self.assertEqual(tile.shape, (28, 28))
                self.assertTrue(0 <= tile.min() < tile.max() <= 255)

    def test_stroke_thickness_and_position(self):
        for width in (3, 6, 10):
            img = rasterize(SAMPLES["A"], width)
            shifted = Image.new("RGBA", (850, 610))
            shifted.paste(img, (420, 190))
            self.assertEqual(self.submit(shifted).get_json()["letter"], "A")
            self.assertEqual(self.submit(img).get_json(), self.submit(shifted).get_json())

    def test_splits_and_report(self):
        stats = self.api.get("/api/metrics").get_json()
        matrix = np.array(stats["confusion_matrix"])
        self.assertEqual(matrix.shape, (26, 26))
        self.assertEqual(stats["test_size"], matrix.sum())
        self.assertEqual(stats["correct"], matrix.trace())
        self.assertAlmostEqual(stats["accuracy"], matrix.trace() / matrix.sum())
        for split in ("train", "test"):
            path = ROOT / "data" / f"{split}.npz"
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), stats["data_sha256"][split])
            with np.load(path, allow_pickle=False) as data:
                y = data["labels"]
                self.assertEqual(data["images"].shape, (len(y), 28, 28))
                self.assertEqual(len(np.unique(data["indices"])), len(y))
                self.assertEqual(set(y), set(range(26)))
                if split == "train":
                    self.assertEqual(stats["train_size"] + stats["validation_size"], len(y))
                else:
                    np.testing.assert_array_equal(matrix.sum(1), np.bincount(y))

    def test_bad_requests(self):
        self.assertEqual(self.api.post("/api/predict", json={}).status_code, 415)
        for data, code in [(b"not png", 400), (b"." * (1024**2 + 1), 413)]:
            response = self.api.post("/api/predict", data=data, content_type="image/png")
            self.assertEqual(response.status_code, code)
        self.assertEqual(self.submit(Image.new("RGBA", (80, 80))).status_code, 422)
        self.assertEqual(self.submit(Image.new("RGB", (80, 80))).status_code, 400)
        self.assertEqual(self.submit(Image.new("RGBA", (1025, 50))).status_code, 400)

    def test_pages_and_health(self):
        self.assertTrue(self.api.get("/api/health").get_json()["ready"])
        for route in ("/", "/insights", "/static/samples.json", "/static/fonts/dm-sans.woff2"):
            with self.api.get(route) as response:
                self.assertEqual(response.status_code, 200, route)
        self.assertEqual(self.api.get("/model/network.npz").status_code, 404)

    def test_blank_features(self):
        tile = normalize(np.zeros((100, 70), dtype=np.uint8))
        x = features([tile])
        self.assertEqual(x.shape, (1, 588))
        self.assertFalse(x.any())


if __name__ == "__main__":
    unittest.main()
