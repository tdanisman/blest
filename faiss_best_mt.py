"""FAISS IndexFlatL2 batch search with all threads: best of BLAS threshold 20 vs default.
Usage: python faiss_best_mt.py sift gist ...
"""
import os
import sys
import time

import faiss
import numpy as np

BIN = "data/bin"
default_thr = faiss.cvar.distance_compute_blas_threshold
for name in sys.argv[1:]:
    with open(os.path.join(BIN, f"{name}.txt")) as fh:
        N, D, nq = map(int, fh.read().split())
    X = np.fromfile(os.path.join(BIN, f"{name}_base.f32"), np.float32).reshape(N, D)
    Q = np.fromfile(os.path.join(BIN, f"{name}_query.f32"), np.float32).reshape(nq, D)
    index = faiss.IndexFlatL2(D)
    index.add(X)
    out = []
    for thr in (20, default_thr):
        faiss.cvar.distance_compute_blas_threshold = thr
        index.search(Q[:50], 10)
        best = 1e9
        for _ in range(3):
            t0 = time.perf_counter()
            index.search(Q, 10)
            best = min(best, (time.perf_counter() - t0) / nq * 1000)
        out.append(f"thr={thr}: {best:.4f} ms/q")
    print(f"{name} FAISS {faiss.omp_get_max_threads()} threads batch: " + " | ".join(out), flush=True)
