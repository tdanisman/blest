"""Scaling datasets: Deep (ann-benchmarks deep-image-96-angular, 9.99M, L2-normalised) and
BIGANN/SIFT (first 10M of base.1B.u8bin) at N = 1M, 2M, 5M, 10M. One PCA (fitted on a 100K sample
of the first 1M) per source; all components kept. Exact ground truth top-100 (FAISS IndexFlatL2).

Writes data\bin\{src}{n}m_base.f32, _query.f32, _gt.i32/_gt.f32 (top-10, Euclidean),
_gt100.i32/_gt100.f32 (top-100), {name}.txt "N D nq".
Usage: python export_scale.py deep bigann [--sizes 1 2 5 10] [--nq 1000]
"""
import argparse
import os

import faiss
import h5py
import numpy as np

DATA = "data"
OUT = os.path.join(DATA, "bin")


def load_source(src, nmax, nq):
    if src == "deep":
        with h5py.File(os.path.join(DATA, "deep-image-96-angular.hdf5"), "r") as f:
            X = f["train"][:nmax].astype(np.float32)
            Q = f["test"][:nq].astype(np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
        Q /= np.linalg.norm(Q, axis=1, keepdims=True) + 1e-12
        return X, Q
    if src == "bigann":
        base = os.path.join(DATA, "bigann", "base.10M.u8bin.part")
        qf = os.path.join(DATA, "bigann", "query.public.10K.u8bin")
        n, d = np.fromfile(base, np.int32, 2)
        X = np.fromfile(base, np.uint8, offset=8, count=nmax * d).reshape(nmax, d).astype(np.float32)
        nq0, dq = np.fromfile(qf, np.int32, 2)
        Q = np.fromfile(qf, np.uint8, offset=8, count=nq * dq).reshape(nq, dq).astype(np.float32)
        return X, Q
    raise ValueError(src)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+")
    ap.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 5, 10])
    ap.add_argument("--nq", type=int, default=1000)
    args = ap.parse_args()
    for src in args.sources:
        nmax = max(args.sizes) * 1_000_000
        X, Q = load_source(src, nmax, args.nq)
        nmax = min(nmax, len(X))
        rng = np.random.default_rng(0)
        S = X[rng.choice(1_000_000, 100_000, replace=False)].astype(np.float64)
        mu = S.mean(0)
        _, V = np.linalg.eigh(np.cov((S - mu).T))
        V = V[:, ::-1]
        Qr = np.ascontiguousarray(((Q - mu) @ V).astype(np.float32))
        D = X.shape[1]
        for sz in args.sizes:
            n = min(sz * 1_000_000, nmax)
            Xr = np.empty((n, D), np.float32)
            for s in range(0, n, 1_000_000):
                e = min(n, s + 1_000_000)
                Xr[s:e] = ((X[s:e] - mu) @ V).astype(np.float32)
            name = f"{src}{sz}m"
            index = faiss.IndexFlatL2(D)
            index.add(Xr)
            GD, GI = index.search(Qr, 100)
            GE = np.sqrt(np.maximum(GD, 0)).astype(np.float32)
            Xr.tofile(os.path.join(OUT, f"{name}_base.f32"))
            Qr.tofile(os.path.join(OUT, f"{name}_query.f32"))
            GI[:, :10].astype(np.int32).tofile(os.path.join(OUT, f"{name}_gt.i32"))
            np.ascontiguousarray(GE[:, :10]).tofile(os.path.join(OUT, f"{name}_gt.f32"))
            GI.astype(np.int32).tofile(os.path.join(OUT, f"{name}_gt100.i32"))
            GE.tofile(os.path.join(OUT, f"{name}_gt100.f32"))
            with open(os.path.join(OUT, f"{name}.txt"), "w") as fh:
                fh.write(f"{n} {D} {len(Qr)}\n")
            print(f"{name}: N={n} D={D} written", flush=True)
            del Xr, index


if __name__ == "__main__":
    main()
