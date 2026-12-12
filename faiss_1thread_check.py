"""Check whether FAISS 'single-thread' batch search really runs on one core:
compare wall time with process CPU time. Run with thread env vars set to 1
(OMP/OPENBLAS/MKL) in a fresh process, and without them.
"""
import os
import sys
import time

import faiss
import numpy as np

BIN = "data/bin"
for name in sys.argv[1:]:
    with open(os.path.join(BIN, f"{name}.txt")) as fh:
        N, D, nq = map(int, fh.read().split())
    X = np.fromfile(os.path.join(BIN, f"{name}_base.f32"), np.float32).reshape(N, D)
    Q = np.fromfile(os.path.join(BIN, f"{name}_query.f32"), np.float32).reshape(nq, D)
    index = faiss.IndexFlatL2(D)
    index.add(X)
    faiss.omp_set_num_threads(1)
    if os.environ.get("BLAS_THRESHOLD"):
        faiss.cvar.distance_compute_blas_threshold = int(os.environ["BLAS_THRESHOLD"])
    index.search(Q[:50], 10)
    w0, c0 = time.perf_counter(), time.process_time()
    index.search(Q, 10)
    w, c = time.perf_counter() - w0, time.process_time() - c0
    env = {k: os.environ.get(k, "-") for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    print(f"{name}: batch wall {w / nq * 1000:.3f} ms/q  cpu {c / nq * 1000:.3f} ms/q  "
          f"cpu/wall {c / w:.1f}  blas_threshold={faiss.cvar.distance_compute_blas_threshold}  env={env}", flush=True)
