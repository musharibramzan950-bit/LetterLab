"""Shared preprocessing, feature extraction and lightweight NumPy inference."""
from pathlib import Path
from string import ascii_uppercase

import numpy as np
from PIL import Image, ImageFilter
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
LETTERS = ascii_uppercase
SIZE = 28
MODEL = ROOT / "model" / "network.npz"
REPORT = ROOT / "model" / "metrics.json"


def normalize(image):
    """Fit a bright-on-black letter to the same centered 28 px box at any scale."""
    ink = Image.fromarray(image)
    box = ink.point(lambda p: 255 if p >= 32 else 0).getbbox()
    if not box:
        return np.zeros((SIZE, SIZE), dtype=np.uint8)
    ink = ink.crop(box)
    w, h = ink.size
    scale = 22 / max(w, h)
    # Limit extreme aspect ratios slightly without turning a vertical I into a square.
    w, h = [max(2, round(length * scale)) for length in (w, h)]
    ink = ink.resize((w, h), Image.Resampling.BILINEAR)
    tile = Image.new("L", (SIZE, SIZE))
    tile.paste(ink, ((SIZE - w) // 2, (SIZE - h) // 2))
    # Thin mouse strokes need extra width. Area relative to the ink boundary
    # estimates stroke thickness independently of the complexity of the letter.
    expansion = tile.filter(ImageFilter.MaxFilter(3))
    a = np.asarray(tile).sum(dtype=float)
    b = np.asarray(expansion).sum(dtype=float)
    ratio = min(0.86, max(0.0, (b / max(a, 1) - 1.95) * 0.6))
    if ratio > 0:
        tile = Image.blend(tile, expansion, ratio)
    return np.asarray(tile, dtype=np.uint8)


# Triangular, overlapping 4 px cells. Soft voting avoids a sharp response
# when a contour moves across a cell boundary.
_GRID = np.arange(SIZE, dtype=np.float32)
_POOL = np.maximum(0, 1 - abs((_GRID[None, :] - 1.5) / 4 - _GRID[:7, None]))
_ANGLES = np.arange(8, dtype=np.float32) * (np.pi / 8)
_DIRECTIONS = np.stack((np.cos(_ANGLES), np.sin(_ANGLES))).astype("f")


def features(batch):
    """Combine local orientation histograms with a coarse grayscale image."""
    x = np.asarray(batch, dtype=np.float32) / 255
    if x.ndim != 3 or x.shape[1:] != (SIZE, SIZE):
        raise ValueError("Expected a batch of normalized 28 x 28 images")
    n = len(x)
    dy, dx = np.gradient(x, axis=(1, 2))
    gradient = np.stack((dx, dy), axis=-1)
    magnitude = np.sqrt(dx * dx + dy * dy + 1e-6)[..., None]
    votes = (gradient @ _DIRECTIONS) / magnitude
    votes *= votes
    votes *= votes
    votes *= votes
    votes *= magnitude
    bins = votes.transpose(0, 3, 1, 2).copy()
    hist = (_POOL @ bins @ _POOL.T).transpose(0, 2, 3, 1)
    hist /= np.sqrt(np.sum(hist * hist, axis=-1, keepdims=True) + 0.8)
    pixels = x.reshape(n, 14, 2, 14, 2).mean(axis=(2, 4))
    return np.concatenate((hist.reshape(n, -1), 0.65 * pixels.reshape(n, -1)), axis=1)


def logits(x, weights):
    hidden = np.maximum(x @ weights["w1"] + weights["b1"], 0)
    return hidden @ weights["w2"] + weights["b2"]


def probabilities(x, weights):
    return softmax(logits(x, weights) / float(weights["temperature"]), axis=1)


def load_model(path=MODEL):
    with np.load(path, allow_pickle=False) as f:
        weights = dict(f)
    if weights["w2"].shape[1] != len(LETTERS) or float(weights["temperature"]) <= 0:
        raise ValueError("Incompatible model. Run python train.py.")
    return weights


def predict(image, weights):
    tile = normalize(image)
    scores = probabilities(features(tile[None, ...]), weights)[0]
    best = int(scores.argmax())
    return {
        "letter": LETTERS[best],
        "confidence": float(scores[best]),
        "probabilities": dict(zip(LETTERS, scores.tolist())),
        "pixels": tile.tolist(),
    }
