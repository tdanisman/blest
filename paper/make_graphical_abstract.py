"""Graphical abstract for Pattern Recognition: 13 x 5 cm, one horizontal pipeline (schematic drawings,
synthetic points). Output: figs/graphical_abstract.pdf and .png (>= 1328 x 531 px)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42})
INK, DARK, MID, LIGHT, PALE = "#1a1a1a", "#1f4e79", "#2e75b6", "#9dc3e6", "#deebf7"
QC = ["#f47230", "#00a383", "#c2417a", "#d99400"]
rng = np.random.default_rng(7)

W, H = 13 / 2.54, 5 / 2.54
fig = plt.figure(figsize=(W, H))
main = fig.add_axes([0, 0, 1, 1])
main.set_xlim(0, W)
main.set_ylim(0, H)
main.axis("off")

# header band
main.add_patch(Rectangle((0, H - 0.36), W, 0.36, facecolor=DARK, edgecolor="none"))
main.text(0.1, H - 0.18, "BLEST", fontsize=10, fontweight="bold", color="white", va="center")
main.text(0.72, H - 0.18, "exact $k$-NN search that prunes like an index and computes like a matrix product",
          fontsize=7.2, color="white", va="center")

N, PW, GAP, X0, Y0, PH = 5, 0.86, 0.165, 0.1, 0.30, 1.30


def panel(i, title):
    x = X0 + i * (PW + GAP)
    main.add_patch(FancyBboxPatch((x, Y0), PW, PH, boxstyle="round,pad=0,rounding_size=0.04",
                                  facecolor="white", edgecolor=MID, lw=0.7))
    main.text(x + PW / 2, Y0 + PH - 0.09, title, fontsize=6.6, fontweight="bold", ha="center", va="center",
              color=INK)
    a = fig.add_axes([(x + 0.04) / W, (Y0 + 0.17) / H, (PW - 0.08) / W, (PH - 0.33) / H])
    a.set_xlim(0, 1)
    a.set_ylim(0, 1)
    a.axis("off")
    if i < N - 1:
        main.add_patch(FancyArrowPatch((x + PW + 0.015, Y0 + PH / 2), (x + PW + GAP - 0.015, Y0 + PH / 2),
                                       arrowstyle="-|>", mutation_scale=7, lw=0.9, color=INK))
    return a


P = np.c_[rng.uniform(0, 1, 120), 0.5 + 0.16 * rng.normal(size=120)]
P[:, 0] = 0.5 + 0.5 * np.tanh(2.2 * (P[:, 0] - 0.5)) / np.tanh(1.1)
P = (P - P.min(0)) / (P.max(0) - P.min(0)) * 0.86 + 0.07
xq = np.quantile(P[:, 0], [0.25, 0.5, 0.75])
slabs = np.digitize(P[:, 0], xq)
ysplit = [np.median(P[slabs == s, 1]) for s in range(4)]
xb = [0.03, *xq, 0.97]

# 1 PCA rotation
a = panel(0, "1  PCA rotation")
R = np.array([[np.cos(0.5), -np.sin(0.5)], [np.sin(0.5), np.cos(0.5)]])
Q = (P - 0.5) @ R.T * 0.85 + 0.5
a.scatter(Q[:, 0], Q[:, 1], s=1.5, color=LIGHT, lw=0)
for v, lab, L in ((R[:, 0], "PC1", 0.4), (R[:, 1], "PC2", 0.2)):
    a.annotate("", xy=(0.5 + v[0] * L, 0.5 + v[1] * L), xytext=(0.5, 0.5),
               arrowprops=dict(arrowstyle="-|>", lw=0.9, color=DARK, mutation_scale=6))
    a.text(0.5 + v[0] * (L + 0.1), 0.5 + v[1] * (L + 0.1), lab, fontsize=5.8, ha="center", va="center",
           color=DARK, fontweight="bold")
a.text(0.5, -0.07, "most variance first", fontsize=5.8, ha="center", va="top")

# 2 trie partition
a = panel(1, "2  PCA trie")
a.scatter(P[:, 0], P[:, 1], s=1.5, color=MID, lw=0)
for v in xq:
    a.plot([v, v], [0.02, 0.98], color=DARK, lw=0.7)
for s in range(4):
    a.plot([xb[s], xb[s + 1]], [ysplit[s]] * 2, color=DARK, lw=0.5, ls=(0, (2, 1)))
a.add_patch(Rectangle((0.02, 0.02), 0.96, 0.96, fill=False, edgecolor=DARK, lw=0.6))
q = np.array([0.43, 0.8])
a.scatter(*q, marker="*", s=34, color=QC[0], edgecolor=INK, lw=0.4, zorder=5)
m = (slabs == 1) & (P[:, 1] > ysplit[1])
lo, hi = P[m].min(0), P[m].max(0)
a.add_patch(Rectangle(lo, *(hi - lo), facecolor=QC[0], alpha=0.3, edgecolor=QC[0], lw=0.7))
a.text(0.5, -0.07, "box bounds select leaves", fontsize=5.8, ha="center", va="top")

# 3 leaf sharing
a = panel(2, "3  Leaf sharing")
groups = {1: [1, 3], 3: [0, 2, 1], 6: [3]}
for i, (l, qs) in enumerate(groups.items()):
    y = 0.82 - i * 0.32
    a.add_patch(Rectangle((0.08, y - 0.11), 0.3, 0.22, facecolor=LIGHT, edgecolor=DARK, lw=0.5))
    a.text(0.23, y, rf"leaf $\ell_{l}$", fontsize=5.8, ha="center", va="center")
    for j, qi in enumerate(qs):
        a.add_patch(Circle((0.5 + j * 0.15, y), 0.055, facecolor=QC[qi], edgecolor="none"))
a.text(0.5, -0.07, "queries grouped by leaf", fontsize=5.8, ha="center", va="top")

# 4 tiled kernel
a = panel(3, r"4  Tiled kernel")
stages = [0.0, 0.2, 0.42, 0.88]
ab = {(0, 1): 1, (1, 0): 2, (1, 1): 1, (2, 1): 2, (3, 0): 1}
for i in range(4):
    for j in range(2):
        y = 0.93 - (i * 2 + j) * 0.115
        stop = ab.get((i, j), 3)
        for s in range(3):
            done = s < stop
            a.add_patch(Rectangle((0.06 + stages[s] * 0.9, y - 0.04), (stages[s + 1] - stages[s]) * 0.9, 0.08,
                                  facecolor=(QC[j] if done else "#efefef"), alpha=0.85 if done else 1,
                                  edgecolor="white", lw=0.4))
        if stop < 3:
            a.text(0.06 + stages[stop] * 0.9 + 0.03, y, r"$\times$", fontsize=6.5, va="center", color=INK)
a.text(0.5, -0.07, "early abandon per tile", fontsize=5.8, ha="center", va="top")

# 5 exact kNN
a = panel(4, r"5  Exact $k$-NN")
a.scatter(P[:, 0], P[:, 1], s=1.5, color=LIGHT, lw=0)
nn = np.argsort(np.linalg.norm(P - q, axis=1))[:5]
for i in nn:
    a.add_patch(Circle(P[i], 0.035, fill=False, edgecolor=QC[0], lw=0.8))
a.scatter(*q, marker="*", s=34, color=QC[0], edgecolor=INK, lw=0.4, zorder=5)
a.text(0.5, -0.07, "proven FP-safe pruning", fontsize=5.8, ha="center", va="top")

# results strip
main.text(W / 2, 0.15, "Fastest exact method in 9 of 10 benchmark settings   |   exact 10-NN graph of GIST1M: "
          "220 s vs 2316 s", fontsize=6.6, ha="center", va="center", color=DARK, fontweight="bold")

fig.savefig(os.path.join(OUT, "graphical_abstract.pdf"))
fig.savefig(os.path.join(OUT, "graphical_abstract.png"), dpi=300)
print("ok")
