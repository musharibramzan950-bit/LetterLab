"""Train, calibrate, and evaluate the bundled uppercase EMNIST classifier offline."""
import argparse
import hashlib
import json
import os
import time
from importlib.metadata import version

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"

import numpy as np
from PIL import Image, ImageFilter
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from letterlab.recognition import (
    ROOT, LETTERS, MODEL, REPORT, features, load_model, logits, normalize, probabilities,
)

SEED = 42
BATCH = 192


def dataset(split):
    with np.load(ROOT / "data" / f"{split}.npz", allow_pickle=False) as archive:
        return archive["images"], archive["labels"]


def augment(tile, rng):
    """One extra training view with mild slant, rotation, scale and pen variation."""
    ink = Image.fromarray(tile)
    dx, dy = rng.uniform(0.89, 1.12, 2)
    angle, shear = rng.uniform(-0.14, 0.14, 2)
    a, b, d, e = dx, shear - angle, angle, dy
    matrix = (a, b, 14 * (1 - a - b), d, e, 14 * (1 - d - e))
    ink = ink.transform(ink.size, Image.Transform.AFFINE, matrix, Image.Resampling.BILINEAR)
    filt = ImageFilter.MinFilter(3) if rng.random() < 0.6 else ImageFilter.MaxFilter(3)
    return np.asarray(Image.blend(ink, ink.filter(filt), rng.uniform(0.1, 0.46)))


def encode(images, rng=None):
    copies = 2 if rng is not None else 1
    out = np.empty((copies * len(images), 588), dtype=np.float32)
    for i in range(0, len(images), BATCH):
        tiles = [normalize(image) for image in images[i:i+BATCH]]
        out[i:i+len(tiles)] = features(tiles)
        if rng is not None:
            start = i + len(images)
            out[start:start+len(tiles)] = features([augment(tile, rng) for tile in tiles])
        if i and i % (50 * BATCH) == 0:
            print(f"  {i:,} / {len(images):,} source images encoded", flush=True)
    return out


def evaluate(weights):
    images, labels = dataset("test")
    matrix = np.zeros((26, 26), dtype=int)
    for i in range(0, len(images), BATCH):
        x = encode(images[i:i+BATCH])
        result = probabilities(x, weights).argmax(axis=1)
        np.add.at(matrix, (labels[i:i+BATCH], result), 1)
    return matrix


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(epochs):
    start = time.perf_counter()
    images, labels = dataset("train")
    fit, valid = train_test_split(np.arange(len(labels)), test_size=0.08, stratify=labels, random_state=SEED)
    print(f"Training on {len(fit):,} originals and one augmented view each. Validation: {len(valid):,}.")
    rng = np.random.default_rng(SEED)
    val_x, val_y = encode(images[valid]), labels[valid]
    x, y = encode(images[fit], rng), np.tile(labels[fit], 2)
    del images, labels
    net = MLPClassifier(hidden_layer_sizes=(160,), activation="relu", solver="adam",
                        batch_size=384, learning_rate_init=0.002, alpha=0.025,
                        random_state=np.random.RandomState(SEED))
    best = -1
    history = []
    for epoch in range(1, epochs + 1):
        net.partial_fit(x, y, classes=np.arange(26))
        score = net.score(val_x, val_y)
        history.append({"epoch": epoch, "accuracy": float(score), "loss": float(net.loss_)})
        print(f"Epoch {epoch:2}: loss {net.loss_:.4f}, validation {score:.3%}", flush=True)
        if score > best:
            best, best_epoch = score, epoch
            weights = dict(w1=net.coefs_[0].copy(), b1=net.intercepts_[0].copy(),
                           w2=net.coefs_[1].copy(), b2=net.intercepts_[1].copy())
    del x, y, net
    scores = logits(val_x, weights)

    def nll(t):
        return -log_softmax(scores.astype(float) / t, axis=1)[np.arange(len(val_y)), val_y].mean()

    temperature = float(minimize_scalar(nll, bounds=(0.5, 4.0), method="bounded").x)
    parameters = sum(arr.size for arr in weights.values())
    weights["temperature"] = temperature
    print("Evaluating the selected checkpoint on the separate NIST test split...", flush=True)
    matrix = evaluate(weights)
    report = {
        "dataset": "EMNIST ByClass", "classes": LETTERS, "train_size": len(fit),
        "validation_size": len(valid), "augmented_size": len(fit), "test_size": int(matrix.sum()),
        "correct": int(matrix.trace()), "accuracy": float(matrix.trace() / matrix.sum()),
        "macro_recall": float((matrix.diagonal() / matrix.sum(axis=1)).mean()),
        "confusion_matrix": matrix.tolist(), "history": history, "best_epoch": best_epoch,
        "temperature": temperature, "parameters": parameters, "seed": SEED,
        "architecture": [588, 160, 26], "sklearn": version("scikit-learn"),
        "data_sha256": {s: digest(ROOT / "data" / f"{s}.npz") for s in ("train", "test")},
    }
    np.savez_compressed(MODEL, **weights)
    report["model_sha256"] = digest(MODEL)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Test accuracy {report['accuracy']:.4%} in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--verify", action="store_true", help="Recompute test matrix without training")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.verify:
            stats = json.loads(REPORT.read_text(encoding="utf-8"))
            if digest(MODEL) != stats["model_sha256"]:
                raise SystemExit("Network checksum mismatch")
            actual = evaluate(load_model())
            np.testing.assert_array_equal(actual, stats["confusion_matrix"])
            print(f"Verified {actual.trace():,} / {actual.sum():,} ({actual.trace() / actual.sum():.4%})")
        elif args.epochs > 0:
            train(args.epochs)
        else:
            parser.error("--epochs must be positive")
