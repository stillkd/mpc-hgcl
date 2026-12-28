"""Check split integrity and report undirected consensus graph statistics."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from utils.consensus_graph import SPECS, build

ROOT = Path(__file__).resolve().parent


def check(root, ds):
    d = root / ds
    y = np.load(d / "labels.npy").reshape(-1)
    n = len(y)
    if not n:
        raise ValueError(f"Empty dataset: {ds}")
    for k in [20, 40, 60]:
        tr, va, te = [
            np.load(d / f"{s}_{k}.npy").reshape(-1) for s in ("train", "val", "test")
        ]
        indices = np.concatenate([tr, va, te])
        if (
            np.min(indices) < 0
            or np.max(indices) >= n
            or np.unique(indices).size != len(indices)
        ):
            raise ValueError(
                f"{ds} {k}: overlapping, duplicated or out-of-range indices"
            )
        if (
            len(va) != 1000
            or len(te) != 1000
            or any(np.count_nonzero(y[tr] == c) != k for c in np.unique(y))
        ):
            raise ValueError(f"{ds} {k}: unexpected split sizes")
    graphs, meta = build(root, ds, "full")
    g = graphs[0].copy()
    g.setdiag(0)
    g.eliminate_zeros()
    degree = g.getnnz(axis=1)
    e = g.nnz // 2
    if e != meta["reference_edges"] or g.shape != (n, n):
        raise ValueError("Incorrect intersection")
    p = sp.load_npz(d / "pos.npz").tocsr()
    if p.shape != (n, n) or p.getnnz(axis=1).min() < 1 or not np.all(p.data == 1):
        raise ValueError("Invalid positive-pair mask")
    print(
        f"{ds:10} {n:6d} {e:7d} {100*2*e/(n*(n-1)):10.5f} {degree.mean():9.2f} {100*(degree==0).mean():10.2f} {p.getnnz(axis=1).max():9d}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--dataset", choices=SPECS)
    parser.add_argument("--checksums", action="store_true")
    args = parser.parse_args()
    datasets = [args.dataset] if args.dataset else list(SPECS)
    if args.checksums:
        for line in (ROOT / "data" / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ", 1)
            if name.split("/")[0] in datasets:
                if (
                    hashlib.sha256((args.data / name).read_bytes()).hexdigest()
                    != digest
                ):
                    raise ValueError(f"File differs from the archived version: {name}")
        print("Checksums verified.")
    print("Dataset     Nodes   Edges   Density%  Mean deg  Isolated%  Max pos.")
    for ds in datasets:
        check(args.data, ds)


if __name__ == "__main__":
    main()
