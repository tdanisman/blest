"""Exact kNN graph (all-kNN) support, work package 7.

prep : writes data\bin\{name}_selfq_* -- 20,000 random BASE points as queries, with exact top-10
       (self included, distance 0) -- used to time PDX-BOND and to check sampled correctness.
faiss: FAISS IndexFlatL2 on those 20,000 base points, all threads, k=10 (self included); brute force cost
       per point is constant, so total all-kNN time = per-point time x N (reported as such).
Our method's full all-kNN run is ptrie SELF=1 K=9 (k+1 = 10 incl. self, same as here).
Usage: python allknn_faiss.py prep|faiss fashion sift gist deep [--n 20000] [--threads 32]
"""
import argparse
import os
import time

import faiss
import numpy as np

BIN = "data/bin"

ap = argparse.ArgumentParser()
ap.add_argument("what", choices=["prep", "faiss"])
ap.add_argument("datasets", nargs="+")
ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--threads", type=int, default=32)
args = ap.parse_args()
for name in args.datasets:
    with open(os.path.join(BIN, f"{name}.txt")) as fh:
        N, D, _ = map(int, fh.read().split())
    X = np.fromfile(os.path.join(BIN, f"{name}_base.f32"), np.float32).reshape(N, D)
    rng = np.random.default_rng(3)
    sel = np.sort(rng.choice(N, min(args.n, N), replace=False))
    Q = np.ascontiguousarray(X[sel])
    index = faiss.IndexFlatL2(D)
    index.add(X)
    faiss.omp_set_num_threads(args.threads)
    t0 = time.perf_counter()
    GD, GI = index.search(Q, 10)
    el = time.perf_counter() - t0
    if args.what == "prep":
        qn = f"{name}_selfq"
        Q.tofile(os.path.join(BIN, f"{qn}_query.f32"))
        np.sqrt(np.maximum(GD, 0)).astype(np.float32).tofile(os.path.join(BIN, f"{qn}_gt.f32"))
        GI.astype(np.int32).tofile(os.path.join(BIN, f"{qn}_gt.i32"))
        with open(os.path.join(BIN, f"{qn}.txt"), "w") as fh:
            fh.write(f"{N} {D} {len(Q)}\n")
        print(f"{qn} written ({len(Q)} queries)", flush=True)
    else:
        ms = el / len(Q) * 1000
        print(f"RESULT {name} method=faiss_flat mode=allknn threads={args.threads} n_timed={len(Q)} ms_per_point={ms:.5f} "
              f"extrapolated_total_s={ms * N / 1000:.1f}", flush=True)
    del X, index
