"""Exact metric-tree baseline: scikit-learn BallTree (leaf_size 40, exact) on our PCA-rotated data.
Single thread, one query at a time, first --nq queries. Recall is checked against the exact top-10.
Usage: python balltree_bench.py fashion sift ... [--nq 100]
"""
import argparse
import os
import time

import numpy as np
from sklearn.neighbors import BallTree

BIN = "data/bin"

ap = argparse.ArgumentParser()
ap.add_argument("datasets", nargs="+")
ap.add_argument("--nq", type=int, default=100)
ap.add_argument("--leaf", type=int, default=40)
args = ap.parse_args()
for name in args.datasets:
    with open(os.path.join(BIN, f"{name}.txt")) as fh:
        N, D, nq = map(int, fh.read().split())
    X = np.fromfile(os.path.join(BIN, f"{name}_base.f32"), np.float32).reshape(N, D)
    Q = np.fromfile(os.path.join(BIN, f"{name}_query.f32"), np.float32).reshape(nq, D)[: args.nq]
    GD = np.fromfile(os.path.join(BIN, f"{name}_gt.f32"), np.float32).reshape(nq, 10)[: args.nq]
    t0 = time.perf_counter()
    tree = BallTree(X, leaf_size=args.leaf)
    build = time.perf_counter() - t0
    t0 = time.perf_counter()
    dd = np.stack([tree.query(Q[i:i + 1], k=10)[0][0] for i in range(len(Q))])
    ms = (time.perf_counter() - t0) / len(Q) * 1000
    rec = float(np.mean(dd <= GD[:, -1:] * (1 + 1e-4) + 1e-5))
    print(f"RESULT {name} method=balltree leaf={args.leaf} build={build:.1f}s nq={len(Q)} threads=1 ms={ms:.3f} recall={rec:.4f}",
          flush=True)
