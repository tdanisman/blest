"""FAISS IndexFlatL2 batch time (all queries in one call) at 1 core and all threads, for the scaling sets.
Run the 1-thread case with OMP/OPENBLAS/MKL_NUM_THREADS=1 (BLAS threads otherwise leak in).
Usage: python faiss_scale.py deep1m deep2m ... --threads 1   (or 32)
"""
import argparse
import os
import time

import faiss
import numpy as np

BIN = "data/bin"
ap = argparse.ArgumentParser()
ap.add_argument("datasets", nargs="+")
ap.add_argument("--threads", type=int, default=32)
ap.add_argument("--k", type=int, default=10)
args = ap.parse_args()
faiss.omp_set_num_threads(args.threads)
faiss.cvar.distance_compute_blas_threshold = 20
for name in args.datasets:
    with open(os.path.join(BIN, f"{name}.txt")) as fh:
        N, D, nq = map(int, fh.read().split())
    X = np.fromfile(os.path.join(BIN, f"{name}_base.f32"), np.float32).reshape(N, D)
    Q = np.fromfile(os.path.join(BIN, f"{name}_query.f32"), np.float32).reshape(nq, D)
    index = faiss.IndexFlatL2(D)
    index.add(X)
    best = 1e18
    for _ in range(3):
        t0 = time.perf_counter()
        index.search(Q, args.k)
        best = min(best, time.perf_counter() - t0)
    print(f"RESULT {name} method=faiss_flat mode=batch threads={args.threads} k={args.k} ms={best / nq * 1000:.4f}", flush=True)
    del X, index
