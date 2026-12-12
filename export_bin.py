"""Export PCA-rotated base/query vectors and exact ground truth as raw binary files,
so the C++ PCA trie and FAISS are benchmarked on exactly the same data.

Files in data\bin\: {name}_base.f32 (N*D), {name}_query.f32 (nq*D),
{name}_gt.i32 / {name}_gt.f32 (nq*10, distances are Euclidean, not squared),
{name}.txt with "N D nq".
Usage: python export_bin.py sift gist glove fashion deep [--nq 1000]
"""
import argparse
import os

import faiss
import h5py
import numpy as np

FILES = {
    "sift": ("sift-128-euclidean.hdf5", False),
    "gist": ("gist-960-euclidean.hdf5", False),
    "glove": ("glove-100-angular.hdf5", True),
    "fashion": ("fashion-mnist-784-euclidean.hdf5", False),
    "deep": ("deep-image-96-angular.hdf5", True),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--dir", default="data")
    ap.add_argument("--nq", type=int, default=1000)
    ap.add_argument("--nmax", type=int, default=1_000_000)
    args = ap.parse_args()
    out = os.path.join(args.dir, "bin")
    os.makedirs(out, exist_ok=True)
    for name in args.datasets:
        fn, angular = FILES[name]
        with h5py.File(os.path.join(args.dir, fn), "r") as f:
            X = f["train"][: args.nmax].astype(np.float32)
            Q = f["test"][: args.nq].astype(np.float32)
        if angular:
            X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
            Q /= np.linalg.norm(Q, axis=1, keepdims=True) + 1e-12
        N, D = X.shape
        rng = np.random.default_rng(0)
        S = X[rng.choice(N, min(N, 100_000), replace=False)].astype(np.float64)
        mu = S.mean(0)
        w, V = np.linalg.eigh(np.cov((S - mu).T))
        V = V[:, ::-1]
        Xr = np.ascontiguousarray(((X - mu) @ V).astype(np.float32))
        Qr = np.ascontiguousarray(((Q - mu) @ V).astype(np.float32))
        del X
        index = faiss.IndexFlatL2(D)
        index.add(Xr)
        GD, GI = index.search(Qr, 10)
        Xr.tofile(os.path.join(out, f"{name}_base.f32"))
        Qr.tofile(os.path.join(out, f"{name}_query.f32"))
        GI.astype(np.int32).tofile(os.path.join(out, f"{name}_gt.i32"))
        np.sqrt(np.maximum(GD, 0)).astype(np.float32).tofile(os.path.join(out, f"{name}_gt.f32"))
        with open(os.path.join(out, f"{name}.txt"), "w") as fh:
            fh.write(f"{N} {D} {len(Qr)}\n")
        print(f"{name}: N={N} D={D} nq={len(Qr)} written", flush=True)


if __name__ == "__main__":
    main()
