"""Chiang 2026 (hierarchical PCA cascade + k-means ball bound, exact; github.com/taiwuchiang-gmail/
hierarchical-pca-search, MIT) on our binary data. Their implementation is NumPy, so we compare WORK
(their count_ops: per-dimension terms, as % of a full scan N*d) and check exactness; their wall time is
reported only for information.
Usage: python chiang_bench.py fashion sift ... [--nq 100] [--k 10]
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, "third_party/chiang_hpca")
from hybrid_search import HybridIndex, count_ops  # noqa: E402

BIN = "data/bin"

ap = argparse.ArgumentParser()
ap.add_argument("datasets", nargs="+")
ap.add_argument("--nq", type=int, default=100)
ap.add_argument("--k", type=int, default=10)
args = ap.parse_args()
for name in args.datasets:
    with open(os.path.join(BIN, f"{name}.txt")) as fh:
        N, D, nq = map(int, fh.read().split())
    X = np.fromfile(os.path.join(BIN, f"{name}_base.f32"), np.float32).reshape(N, D)
    Q = np.fromfile(os.path.join(BIN, f"{name}_query.f32"), np.float32).reshape(nq, D)[: args.nq]
    GD = np.fromfile(os.path.join(BIN, f"{name}_gt.f32"), np.float32).reshape(nq, 10)[: args.nq]
    t0 = time.perf_counter()
    idx = HybridIndex(levels="auto").fit(X)
    build = time.perf_counter() - t0
    k = args.k
    for use_ball in (True, False):
        terms_sum, ok, tt = 0.0, 0, 0.0
        for i in range(len(Q)):
            t0 = time.perf_counter()
            ids, d2, stats = idx.query(Q[i], use_ball=use_ball, k=k)
            tt += time.perf_counter() - t0
            terms, bops = count_ops(stats, idx.levels, D, n_clusters=len(idx.C), use_ball=use_ball,
                                    probe=min(50 * k, N - 1))
            terms_sum += terms
            ok += int(np.sum(np.sqrt(np.maximum(d2, 0)) <= GD[i, k - 1] * (1 + 1e-4) + 1e-5))
        print(f"RESULT {name} method=chiang ball={int(use_ball)} levels={idx.levels} clusters={len(idx.C)} "
              f"build={build:.1f}s nq={len(Q)} k={k} workpct={100 * terms_sum / len(Q) / (N * D):.3f} "
              f"recall={ok / (len(Q) * k):.4f} python_ms={tt / len(Q) * 1000:.2f}", flush=True)
