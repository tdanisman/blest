"""FAISS Panorama (exact progressive PCA-prefix bounds with Cauchy-Schwarz tail; arXiv 2510.00566)
on our PCA-rotated binary data.

Indexes: IndexFlatL2Panorama (flat) and IndexIVFFlatPanorama with nprobe = nlist (exhaustive, exact),
nlist as for PDX (2*sqrt(N) for N < 2.5M, sqrt(N) for N <= 500K).
Modes: {1 thread, all threads} x {one query at a time, one batch of all queries}; best of 3.
Run single-thread modes with OMP/BLAS env vars = 1 for a true single core, e.g.
  OMP_NUM_THREADS=1 python panorama_bench.py sift --threads 1
Usage: python panorama_bench.py sift deep ... [--levels 8 16] [--threads 1 32] [--kinds flat ivf]
"""
import argparse
import math
import os
import time

import faiss
import numpy as np

BIN = "data/bin"


def load(name):
    with open(os.path.join(BIN, f"{name}.txt")) as fh:
        N, D, nq = map(int, fh.read().split())
    X = np.fromfile(os.path.join(BIN, f"{name}_base.f32"), np.float32).reshape(N, D)
    Q = np.fromfile(os.path.join(BIN, f"{name}_query.f32"), np.float32).reshape(nq, D)
    GD = np.fromfile(os.path.join(BIN, f"{name}_gt.f32"), np.float32).reshape(nq, 10)
    return X, Q, GD


def recall(Dd, GD):
    return float(np.mean(np.sqrt(np.maximum(Dd, 0)) <= GD[:, -1:] * (1 + 1e-4) + 1e-5))


def timeit(fn, reps=3):
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def levels_for(D, want):
    # Panorama splits D into n_levels equal-width levels; use the nearest divisor of D
    divs = [d for d in range(1, D + 1) if D % d == 0]
    return min(divs, key=lambda d: (abs(d - want), d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--levels", type=int, nargs="+", default=[8, 16])
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 32])
    ap.add_argument("--kinds", nargs="+", default=["flat", "ivf"])
    ap.add_argument("--n1", type=int, default=200, help="queries timed one by one")
    args = ap.parse_args()
    for name in args.datasets:
        X, Q, GD = load(name)
        N, D = X.shape
        nq = len(Q)
        for kind in args.kinds:
            for want in args.levels:
                L = levels_for(D, want)
                if kind == "flat":
                    index = faiss.IndexFlatL2Panorama(D, L, 512)
                    index.add(X)
                else:
                    nl = math.ceil((2 if N < 2_500_000 else 4) * math.sqrt(N))
                    if N <= 500_000:
                        nl = math.ceil(math.sqrt(N))
                    quant = faiss.IndexFlatL2(D)
                    index = faiss.IndexIVFFlatPanorama(quant, D, nl, L)
                    rng = np.random.default_rng(1)
                    index.train(X[rng.choice(N, min(N, nl * 50), replace=False)])
                    index.add(X)
                    index.nprobe = nl
                for th in args.threads:
                    faiss.omp_set_num_threads(th)
                    index.search(Q[:20], 10)
                    out = {}
                    tb = timeit(lambda: out.__setitem__("D", index.search(Q, 10)[0]))
                    rb = recall(out["D"], GD)
                    n1 = min(nq, args.n1)
                    t1 = timeit(lambda: [index.search(Q[i:i + 1], 10) for i in range(n1)])
                    print(f"{name} Panorama-{kind} levels={L} threads={th}: batch {tb / nq * 1000:.4f} ms/q "
                          f"(recall {rb:.4f}) | one-by-one {t1 / n1 * 1000:.4f} ms/q", flush=True)
                del index


if __name__ == "__main__":
    main()
