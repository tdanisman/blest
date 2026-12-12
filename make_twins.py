"""Spectral twins: for each dataset, a Gaussian dataset with exactly the same PCA eigenvalue spectrum
(N, D and number of queries unchanged). Queries come from the same Gaussian. Exact top-100 ground truth.
If a method's cost on the twin matches the real data, the spectrum alone explains the cost; the gap
measures what the real data's cluster structure adds.

Also prints, for real data and twin: intrinsic dimensionality rho = mu^2 / (2 sigma^2) of the
query-to-point distance distribution (Chavez et al.), and the spectrum energy in the first 8/16/32/64
components.
Writes data\bin\{name}_twin_* in the same format as export_bin.py.
Usage: python make_twins.py fashion sift gist deep glove
"""
import os
import sys

import faiss
import numpy as np

BIN = "data/bin"


def rho(X, Q, rng, n=20000):
    S = X[rng.choice(len(X), min(n, len(X)), replace=False)]
    d = np.sqrt(np.maximum(((Q[:200, None, :] - S[None, :2000, :]) ** 2).sum(-1), 0)).ravel()
    return d.mean() ** 2 / (2 * d.var())


def energy(lam):
    c = np.cumsum(lam) / lam.sum()
    return {m: float(c[min(m, len(lam)) - 1]) for m in (8, 16, 32, 64)}


for name in sys.argv[1:]:
    with open(os.path.join(BIN, f"{name}.txt")) as fh:
        N, D, nq = map(int, fh.read().split())
    X = np.fromfile(os.path.join(BIN, f"{name}_base.f32"), np.float32).reshape(N, D)
    Q = np.fromfile(os.path.join(BIN, f"{name}_query.f32"), np.float32).reshape(nq, D)
    rng = np.random.default_rng(0)
    lam = X[rng.choice(N, min(N, 200_000), replace=False)].astype(np.float64).var(0)  # PCA coords: variances = eigenvalues
    sd = np.sqrt(lam).astype(np.float32)
    T = (rng.standard_normal((N, D), dtype=np.float32) * sd)
    TQ = (rng.standard_normal((nq, D), dtype=np.float32) * sd)
    index = faiss.IndexFlatL2(D)
    index.add(T)
    GD, GI = index.search(TQ, 100)
    GE = np.sqrt(np.maximum(GD, 0)).astype(np.float32)
    tn = f"{name}_twin"
    T.tofile(os.path.join(BIN, f"{tn}_base.f32"))
    TQ.tofile(os.path.join(BIN, f"{tn}_query.f32"))
    GI[:, :10].astype(np.int32).tofile(os.path.join(BIN, f"{tn}_gt.i32"))
    np.ascontiguousarray(GE[:, :10]).tofile(os.path.join(BIN, f"{tn}_gt.f32"))
    GI.astype(np.int32).tofile(os.path.join(BIN, f"{tn}_gt100.i32"))
    GE.tofile(os.path.join(BIN, f"{tn}_gt100.f32"))
    with open(os.path.join(BIN, f"{tn}.txt"), "w") as fh:
        fh.write(f"{N} {D} {nq}\n")
    e = energy(lam)
    print(f"SPECTRUM {name} rho_real={rho(X, Q, rng):.1f} rho_twin={rho(T, TQ, rng):.1f} "
          + " ".join(f"E{m}={v:.3f}" for m, v in e.items()), flush=True)
    del X, T, index
