"""Optional rebuild of the bundled subset from the original NIST gzip.zip."""
import argparse
import gzip
import struct
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent
SEED = 2817
CAP = 2600


def extract(archive, split):
    prefix = f"gzip/emnist-byclass-{split}"
    raw = gzip.decompress(archive.read(prefix + "-labels-idx1-ubyte.gz"))
    magic, count = struct.unpack(">II", raw[:8])
    labels = np.frombuffer(raw, dtype="u1", offset=8)
    if magic != 2049 or len(labels) != count:
        raise ValueError("Invalid IDX labels")
    rng = np.random.default_rng(SEED)
    indices = []
    for code in range(10, 36):
        rows = np.flatnonzero(labels == code)
        if split == "train" and len(rows) > CAP:
            rows = rng.choice(rows, CAP, replace=False)
        indices.extend(rows)
    ix = np.sort(np.asarray(indices))
    images = np.empty((len(ix), 28, 28), np.uint8)
    with archive.open(prefix + "-images-idx3-ubyte.gz") as member, gzip.GzipFile(fileobj=member) as stream:
        if struct.unpack(">IIII", stream.read(16)) != (2051, count, 28, 28):
            raise ValueError("Invalid IDX images")
        # Stream the archive in small blocks, correcting EMNIST orientation.
        for start in range(0, count, 4096):
            size = min(4096, count - start)
            block = np.frombuffer(stream.read(size * 784), dtype="u1").reshape(size, 28, 28)
            lo, hi = np.searchsorted(ix, [start, start + size])
            images[lo:hi] = block[ix[lo:hi] - start].transpose(0, 2, 1)
        if stream.read(1):
            raise ValueError("Unexpected trailing image data")
    y = labels[ix] - 10
    print(split, len(y), np.bincount(y), flush=True)
    np.savez_compressed(ROOT / "data" / f"{split}.npz", images=images, labels=y, indices=ix.astype("i4"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Path to NIST gzip.zip")
    with ZipFile(parser.parse_args().archive) as archive:
        mapping = dict(map(int, row.split()) for row in archive.read("gzip/emnist-byclass-mapping.txt").splitlines())
        assert all(mapping[i] == 55 + i for i in range(10, 36))
        for split in ("train", "test"):
            extract(archive, split)
