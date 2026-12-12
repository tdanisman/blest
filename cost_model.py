"""Spectral cost model for prefix-cascade pruning (work package 6).

For a query q (PCA coordinates) and a point x, the prefix distance over the first m PCA components is
    S_m = sum_{i<=m} (x_i - q_i)^2.
Gaussian model: x_i ~ N(0, lam_i) independently  =>  S_m = sum lam_i (Z_i - q_i/sqrt(lam_i))^2, a weighted
non-central chi-square. Its CDF is evaluated with the Lugannani-Rice saddlepoint approximation, accurate
in the far left tail we need (k/N ~ 1e-5).
  r_k^2   : solve P(S_D <= r^2) = k/N              (k-NN radius predicted from the spectrum and q)
  s(m)    : P(S_m <= r_k^2)                        (fraction of points surviving the m-dim prefix)
  work    : sum_s s(st[s-1]) * (st[s] - st[s-1]) / D   (full-distance equivalents / N, oracle radius)
Three numbers per dataset, all for the same oracle-radius flat cascade (stages 8, 16, 32, ...):
  model : saddlepoint prediction from the eigenvalues + query coordinates only;
  twin  : measured on the Gaussian twin (same spectrum)  -> checks the maths;
  real  : measured on the real data                      -> what the spectrum misses (clusters).
Also intrinsic dimensionality rho = E[d]^2 / (2 Var d) (Chavez et al. 2001) for contrast.
Usage: python cost_model.py fashion sift deep glove gist [--nq 50] [--k 10]
"""
import argparse
import os

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

BIN = "data/bin"


def stages_for(D):
    st, m = [], 8
    while m < D:
        st.append(m)
        m *= 2
    return st + [D]


class NCX2:
    """Weighted non-central chi-square sum lam_i (Z_i + b_i)^2, Lugannani-Rice CDF."""

    def __init__(self, lam, b):
        self.l = np.asarray(lam, np.float64)
        self.d2 = np.asarray(b, np.float64) ** 2
        self.tmax = 0.5 / self.l.max()

    def K(self, t, n=0):
        u = 1 - 2 * self.l * t
        l, d2 = self.l, self.d2
        if n == 0:
            return np.sum(-0.5 * np.log(u) + d2 * l * t / u)
        if n == 1:
            return np.sum(l / u + d2 * l / u ** 2)
        return np.sum(2 * l ** 2 / u ** 2 + 4 * d2 * l ** 2 / u ** 3)

    def cdf(self, x):
        mean = self.K(0, 1)
        if abs(x - mean) < 1e-9 * mean:
            return 0.5
        lo, hi = -1e6 / self.l.min(), self.tmax * (1 - 1e-12)
        # saddlepoint K'(t) = x ; K' increasing in t
        f = lambda t: self.K(t, 1) - x
        if x < mean:
            a = -1.0 / self.l.max()
            while f(a) > 0:
                a *= 4
                if a < lo:
                    return 0.0
            t = brentq(f, a, 0)
        else:
            t = brentq(f, 0, hi)
        w = np.sign(t) * np.sqrt(max(2 * (t * x - self.K(t)), 0))
        u = t * np.sqrt(self.K(t, 2))
        if abs(w) < 1e-6 or abs(u) < 1e-12:
            return 0.5
        return float(norm.cdf(w) + norm.pdf(w) * (1 / w - 1 / u))


def model_work(lam, q, k, N, st):
    sd = np.sqrt(lam)
    full = NCX2(lam, -q / sd)
    p = k / N
    mean = full.K(0, 1)
    r2 = brentq(lambda x: full.cdf(x) - p, mean * 1e-6, mean)
    surv, prev, w = [], 0, 0.0
    for m in st:
        s = 1.0 if prev == 0 else NCX2(lam[:prev], -q[:prev] / sd[:prev]).cdf(r2)
        w += s * (m - prev)
        surv.append(s)
        prev = m
    return w / len(lam), r2, surv


def measured_work(X, q, r2, st):
    """Oracle-radius flat cascade on real points: survivors of each prefix stage."""
    acc = np.zeros(len(X), np.float32)
    alive = np.ones(len(X), bool)
    prev, w, surv = 0, 0.0, []
    for m in st:
        frac = alive.mean()
        w += frac * (m - prev)
        surv.append(float(frac))
        idx = np.flatnonzero(alive)
        acc[idx] += ((X[idx, prev:m] - q[prev:m]) ** 2).sum(1)
        alive[idx] = acc[idx] <= r2 * (1 + 1e-5)
        prev = m
    return w / X.shape[1], surv


def rho(X, Q, rng):
    S = X[rng.choice(len(X), 2000, replace=False)]
    d = np.sqrt(np.maximum(((Q[:100, None, :] - S[None]) ** 2).sum(-1), 0)).ravel()
    return d.mean() ** 2 / (2 * d.var())


def load(name):
    with open(os.path.join(BIN, f"{name}.txt")) as fh:
        N, D, nq = map(int, fh.read().split())
    X = np.fromfile(os.path.join(BIN, f"{name}_base.f32"), np.float32).reshape(N, D)
    Q = np.fromfile(os.path.join(BIN, f"{name}_query.f32"), np.float32).reshape(nq, D)
    G = np.fromfile(os.path.join(BIN, f"{name}_gt.f32"), np.float32).reshape(nq, 10)
    return X, Q, G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--nq", type=int, default=50)
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()
    for name in args.datasets:
        rng = np.random.default_rng(0)
        X, Q, G = load(name)
        N, D = X.shape
        st = stages_for(D)
        lam = X[rng.choice(N, min(N, 200_000), replace=False)].astype(np.float64).var(0)
        lam = np.maximum(lam, 1e-12 * lam.max())
        nq = min(args.nq, len(Q))
        mw, rw, rr = [], [], []
        for i in range(nq):
            w, r2, _ = model_work(lam, Q[i].astype(np.float64), args.k, N, st)
            mw.append(w)
            rr.append(np.sqrt(r2) / G[i, args.k - 1])
            rw.append(measured_work(X, Q[i], float(G[i, args.k - 1]) ** 2, st)[0])
        line = (f"COST {name} N={N} D={D} rho={rho(X, Q, rng):.1f} model_work={100 * np.mean(mw):.2f}% "
                f"real_work={100 * np.mean(rw):.2f}% model_rk/true_rk={np.median(rr):.3f}")
        tw = f"{name}_twin"
        if os.path.exists(os.path.join(BIN, f"{tw}.txt")):
            XT, QT, GT = load(tw)
            tww = [measured_work(XT, QT[i], float(GT[i, args.k - 1]) ** 2, st)[0] for i in range(nq)]
            tmw = [model_work(lam, QT[i].astype(np.float64), args.k, N, st)[0] for i in range(nq)]
            line += f" twin_work={100 * np.mean(tww):.2f}% model_on_twin_queries={100 * np.mean(tmw):.2f}% rho_twin={rho(XT, QT, rng):.1f}"
            del XT
        print(line, flush=True)
        del X


if __name__ == "__main__":
    main()
