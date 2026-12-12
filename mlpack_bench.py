"""Dual-tree / single-tree exact k-NN baseline: mlpack 4.8 knn (epsilon = 0), run in venv_mlpack.
query  : the 1000 test queries, k=10, tree in {kd, ball, cover}, algorithm in {single_tree, dual_tree};
         index built once (output_model), search timed separately (best of --reps).
allknn : exact kNN graph on the base set (reference = query = base, self excluded by mlpack, so k=9 gives
         the same 10 NN incl. self as our run), dual tree, time limit per dataset via --max_n subsample.
Thread count is whatever OMP_NUM_THREADS says (mlpack parallelises single-tree search over queries).
Usage: venv_mlpack\\Scripts\\python.exe -I mlpack_bench.py query fashion sift ... [--trees kd ball cover]
       venv_mlpack\\Scripts\\python.exe -I mlpack_bench.py allknn fashion sift ...
"""
import argparse
import os
import time

import mlpack
import numpy as np

BIN = "data/bin"

ap = argparse.ArgumentParser()
ap.add_argument("what", choices=["query", "allknn"])
ap.add_argument("datasets", nargs="+")
ap.add_argument("--trees", nargs="+", default=["kd", "ball"])  # cover tree segfaults in mlpack 4.8 (Windows wheel)
ap.add_argument("--algos", nargs="+", default=["dual_tree", "single_tree"])
ap.add_argument("--reps", type=int, default=2)
ap.add_argument("--nq", type=int, default=1000)
args = ap.parse_args()
thr = os.environ.get("OMP_NUM_THREADS", "all")
for name in args.datasets:
    with open(os.path.join(BIN, f"{name}.txt")) as fh:
        N, D, nq = map(int, fh.read().split())
    X = np.fromfile(os.path.join(BIN, f"{name}_base.f32"), np.float32).reshape(N, D).astype(np.float64)
    if args.what == "query":
        Q = np.fromfile(os.path.join(BIN, f"{name}_query.f32"), np.float32).reshape(nq, D)[: args.nq].astype(np.float64)
        G = np.fromfile(os.path.join(BIN, f"{name}_gt.f32"), np.float32).reshape(nq, 10)[: args.nq]
        for tree in args.trees:
            t0 = time.perf_counter()
            model = mlpack.knn(reference=X, query=X[:1], k=1, tree_type=tree, leaf_size=20, epsilon=0.0)["output_model"]
            build = time.perf_counter() - t0
            for algo in args.algos:
                best = 1e18
                for _ in range(args.reps):
                    t0 = time.perf_counter()
                    out = mlpack.knn(input_model=model, query=Q, k=10, algorithm=algo, epsilon=0.0)
                    best = min(best, time.perf_counter() - t0)
                dist = np.asarray(out["distances"])
                rec = float(np.mean(dist <= G[:, -1:] * (1 + 1e-4) + 1e-5))
                print(f"RESULT {name} method=mlpack tree={tree} algo={algo} build={build:.1f}s threads={thr} "
                      f"nq={len(Q)} ms={best / len(Q) * 1000:.4f} recall={rec:.4f}", flush=True)
            del model
    else:
        # queries = the 20,000 random base points of {name}_selfq (allknn_faiss.py prep), dual tree on a query
        # tree; k=10 incl. self, same as FAISS / PDX / PAT; per-point time x N = all-kNN time estimate
        qn = f"{name}_selfq"
        with open(os.path.join(BIN, f"{qn}.txt")) as fh:
            nqs = int(fh.read().split()[2])
        Q = np.fromfile(os.path.join(BIN, f"{qn}_query.f32"), np.float32).reshape(nqs, D).astype(np.float64)
        G = np.fromfile(os.path.join(BIN, f"{qn}_gt.f32"), np.float32).reshape(nqs, 10)
        for tree in args.trees:
            model = mlpack.knn(reference=X, query=X[:1], k=1, tree_type=tree, leaf_size=20, epsilon=0.0)["output_model"]
            t0 = time.perf_counter()
            out = mlpack.knn(input_model=model, query=Q, k=10, algorithm="dual_tree", epsilon=0.0)
            el = time.perf_counter() - t0
            rec = float(np.mean(np.asarray(out["distances"]) <= G[:, -1:] * (1 + 1e-4) + 1e-5))
            print(f"RESULT {name} method=mlpack tree={tree} algo=dual_tree mode=allknn threads={thr} n_timed={nqs} "
                  f"ms_per_point={el / nqs * 1000:.5f} extrapolated_total_s={el / nqs * N:.1f} recall={rec:.4f}", flush=True)
            del model
    del X
