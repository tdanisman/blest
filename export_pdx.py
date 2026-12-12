"""Write our (PCA-rotated) binary datasets in the PDX (sigmod branch) index format so that
PDX-BOND can be run by cpp/pdx_bench.cpp on exactly the same data.

Format (IndexPDXIVFFlat::Load): int32 D, int32 G, int32 n_g[G], for each group its block in
column-major (PDX) order, then uint32 ids per group, float means[D], uint8 is_ivf,
and for IVF: centroids (row-major, G x D) followed by centroids in PDX blocks of 64.

flat: random groups of 10240 vectors (as IndexPDXBONDFlat).
ivf : faiss k-means with 2*sqrt(N) lists for N < 2.5M, else 4*sqrt(N) (as PDX's setup_core_index.py),
      trained on 50 points per list.
Usage: python export_pdx.py sift deep ...  [--kind flat ivf]
"""
import argparse
import math
import os

import faiss
import numpy as np

BIN = "data/bin"


def write_index(path, X, groups, centroids=None):
    D = X.shape[1]
    with open(path, "wb") as f:
        f.write(np.int32(D).tobytes())
        f.write(np.int32(len(groups)).tobytes())
        f.write(np.array([len(g) for g in groups], dtype=np.int32).tobytes())
        for g in groups:
            f.write(np.ascontiguousarray(X[g].T).tobytes())     # column-major block
        for g in groups:
            f.write(np.asarray(g, dtype=np.uint32).tobytes())
        f.write(X.mean(axis=0, dtype=np.float64).astype(np.float32).tobytes())
        f.write(np.uint8(1 if centroids is not None else 0).tobytes())
        if centroids is not None:
            C = centroids.astype(np.float32)
            f.write(np.ascontiguousarray(C).tobytes())
            for s in range(0, len(C), 64):
                f.write(np.ascontiguousarray(C[s:s + 64].T).tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--kind", nargs="+", default=["flat", "ivf"])
    args = ap.parse_args()
    for name in args.datasets:
        with open(os.path.join(BIN, f"{name}.txt")) as fh:
            N, D, nq = map(int, fh.read().split())
        X = np.fromfile(os.path.join(BIN, f"{name}_base.f32"), np.float32).reshape(N, D)
        if "flat" in args.kind:
            rng = np.random.default_rng(0)
            perm = rng.permutation(N).astype(np.uint32)
            groups = [perm[s:s + 10240] for s in range(0, N, 10240)]
            write_index(os.path.join(BIN, f"{name}_pdx_flat.bin"), X, groups)
            print(f"{name}: flat {len(groups)} groups", flush=True)
        if "ivf" in args.kind:
            nl = math.ceil((2 if N < 2_500_000 else 4) * math.sqrt(N))
            if N <= 500_000:
                nl = math.ceil(math.sqrt(N))
            rng = np.random.default_rng(1)
            tr = X[rng.choice(N, min(N, nl * 50), replace=False)]
            km = faiss.Kmeans(D, nl, niter=10, seed=1, verbose=False)
            km.train(tr)
            _, a = km.index.search(X, 1)
            a = a[:, 0]
            order = np.argsort(a, kind="stable")
            counts = np.bincount(a, minlength=nl)
            groups, s = [], 0
            keep = []
            for c in range(nl):
                if counts[c]:
                    groups.append(order[s:s + counts[c]])
                    keep.append(c)
                s += counts[c]
            C = np.stack([X[g].mean(0) for g in groups])
            write_index(os.path.join(BIN, f"{name}_pdx_ivf.bin"), X, groups, C)
            print(f"{name}: ivf {len(groups)} lists", flush=True)


if __name__ == "__main__":
    main()
