"""FAISS IndexFlatL2 (exact, BLAS) timing on the same binary files as the C++ trie.

Modes: {1 thread, all threads} x {queries one by one, one batch of all queries}.
Usage: python faiss_bench.py sift gist ...
"""
import os
import sys
import time

import faiss
import numpy as np

BIN = "data/bin"


def main():
    for name in sys.argv[1:]:
        with open(os.path.join(BIN, f"{name}.txt")) as fh:
            N, D, nq = map(int, fh.read().split())
        X = np.fromfile(os.path.join(BIN, f"{name}_base.f32"), np.float32).reshape(N, D)
        Q = np.fromfile(os.path.join(BIN, f"{name}_query.f32"), np.float32).reshape(nq, D)
        GD = np.fromfile(os.path.join(BIN, f"{name}_gt.f32"), np.float32).reshape(nq, 10)
        index = faiss.IndexFlatL2(D)
        index.add(X)
        maxt = faiss.omp_get_max_threads()
        print(f"{name} N={N} D={D} nq={nq}", flush=True)
        for th in (1, maxt):
            faiss.omp_set_num_threads(th)
            index.search(Q[:10], 10)                       # warm-up
            t0 = time.perf_counter()
            Dd, _ = index.search(Q, 10)
            batch = (time.perf_counter() - t0) / nq * 1000
            n1 = min(nq, 200 if th == 1 else nq)
            t0 = time.perf_counter()
            for i in range(n1):
                index.search(Q[i:i + 1], 10)
            single = (time.perf_counter() - t0) / n1 * 1000
            rec = np.mean(np.sqrt(np.maximum(Dd, 0)) <= GD[:, -1:] * (1 + 1e-4) + 1e-5)
            print(f"  FAISS {th:>2} thread(s): batch {batch:8.4f} ms/query | one-by-one {single:8.3f} ms/query | "
                  f"recall {rec:.4f}", flush=True)
        faiss.omp_set_num_threads(maxt)


if __name__ == "__main__":
    main()
