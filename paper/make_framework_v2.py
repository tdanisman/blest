"""Visual framework figure of BLEST (alternative to the box diagram). Vector PDF, 11.4 cm text width.
All drawings are schematic (synthetic points), not data."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Circle  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42})
INK, DARK, MID, LIGHT, PALE = "#1a1a1a", "#1f4e79", "#2e75b6", "#9dc3e6", "#deebf7"
QC = ["#f47230", "#00a383", "#c2417a", "#d99400"]  # query colours q1..q4
LANE1, LANE2 = "#f3f6fa", "#e9f0f8"
rng = np.random.default_rng(7)

W, H = 4.45, 3.95
fig = plt.figure(figsize=(W, H))
main = fig.add_axes([0, 0, 1, 1])
main.set_xlim(0, W)
main.set_ylim(0, H)
main.axis("off")

PW, PH = 0.93, 0.98          # panel size (offline, 4 per row)
OW = 1.257                   # panel width (online, 3 per row)
X0 = 0.27


def lane(y0, y1, label):
    main.add_patch(Rectangle((0.02, y0), W - 0.04, y1 - y0, facecolor=LANE1 if "Off" in label else LANE2,
                             edgecolor="none", zorder=0))
    main.text(0.125, (y0 + y1) / 2, label, rotation=90, ha="center", va="center", fontsize=6.8,
              fontweight="bold", color=DARK)


def panel(x, y, w, h, num, title, head=MID):
    main.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.035",
                                  facecolor="white", edgecolor=head, lw=0.7, zorder=1))
    main.text(x + 0.05, y + h - 0.075, f"{num}", fontsize=6.6, fontweight="bold", color="white", ha="center",
              va="center", zorder=3, bbox=dict(boxstyle="circle,pad=0.18", facecolor=head, edgecolor="none"))
    main.text(x + 0.135, y + h - 0.075, title, fontsize=6.5, fontweight="bold", color=INK, va="center", zorder=3)
    a = fig.add_axes([(x + 0.04) / W, (y + 0.15) / H, (w - 0.08) / W, (h - 0.3) / H])
    a.set_xlim(0, 1)
    a.set_ylim(0, 1)
    a.axis("off")
    return a


def arrow(p, q, label=None, lpos=None, rad=0.0, fs=5.8):
    main.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.8, color=INK,
                                   connectionstyle=f"arc3,rad={rad}", zorder=5, shrinkA=0, shrinkB=0))
    if label:
        main.text(*lpos, label, fontsize=fs, ha="center", va="center", style="italic", color=INK, zorder=6,
                  bbox=dict(facecolor="white", edgecolor="none", pad=0.5))


def cells(a, x, y, w, h, vals, cmap="Blues", vmin=0, vmax=1, ec="white", lw=0.3):
    n = len(vals)
    cw = w / n
    cm = plt.get_cmap(cmap)
    for i, v in enumerate(vals):
        a.add_patch(Rectangle((x + i * cw, y), cw, h, facecolor=cm(vmin + (vmax - vmin) * v) if isinstance(v, float)
                              else v, edgecolor=ec, lw=lw))


# ----- synthetic point cloud (rotated coordinates) and its trie partition
P = np.c_[rng.uniform(0, 1, 140) ** 1.0, 0.5 + 0.16 * rng.normal(size=140)]
P[:, 0] = 0.5 + 0.5 * np.tanh(2.2 * (P[:, 0] - 0.5)) / np.tanh(1.1)
P = (P - P.min(0)) / (P.max(0) - P.min(0)) * 0.86 + 0.07
xq = np.quantile(P[:, 0], [0.25, 0.5, 0.75])
slabs = np.digitize(P[:, 0], xq)
ysplit = [np.median(P[slabs == s, 1]) for s in range(4)]
xb = [0.03, *xq, 0.97]


def partition(a, alpha=1.0, pts=True, box=None):
    if pts:
        a.scatter(P[:, 0], P[:, 1], s=1.6, color=MID, lw=0, alpha=alpha)
    for v in xq:
        a.plot([v, v], [0.02, 0.98], color=DARK, lw=0.7)
    for s in range(4):
        a.plot([xb[s], xb[s + 1]], [ysplit[s]] * 2, color=DARK, lw=0.5, ls=(0, (2, 1)))
    a.add_patch(Rectangle((0.02, 0.02), 0.96, 0.96, fill=False, edgecolor=DARK, lw=0.6))


def cellbox(s, top):
    m = (slabs == s) & ((P[:, 1] > ysplit[s]) if top else (P[:, 1] <= ysplit[s]))
    lo, hi = P[m].min(0), P[m].max(0)
    return lo, hi


# ================================================================ offline lane
YO = 2.80
lane(YO - 0.07, H - 0.03, "Offline: index")
xs = [X0 + i * (PW + 0.11) for i in range(4)]

a = panel(xs[0], YO, PW, PH, 1, "Data vectors")
for r in range(5):
    cells(a, 0.12, 0.86 - r * 0.2, 0.84, 0.13, list(rng.uniform(0.15, 0.85, 10)))
a.text(0.06, 0.5, "$N$", fontsize=6.5, ha="right", va="center")
a.text(0.54, -0.1, "$N$ vectors, $D$ dimensions", fontsize=5.6, ha="center", va="top")

a = panel(xs[1], YO, PW, PH, 2, "PCA rotation")
R = np.array([[np.cos(0.5), -np.sin(0.5)], [np.sin(0.5), np.cos(0.5)]])
Q = (P - 0.5) @ R.T * 0.85 + 0.5
a.scatter(Q[:, 0], Q[:, 1], s=1.6, color=LIGHT, lw=0)
for v, lab, L in ((R[:, 0], "PC1", 0.42), (R[:, 1], "PC2", 0.2)):
    a.annotate("", xy=(0.5 + v[0] * L, 0.5 + v[1] * L), xytext=(0.5, 0.5),
               arrowprops=dict(arrowstyle="-|>", lw=0.9, color=DARK, mutation_scale=6))
    a.text(0.5 + v[0] * (L + 0.08), 0.5 + v[1] * (L + 0.08), lab, fontsize=5.8, ha="center", va="center",
           color=DARK, fontweight="bold")
a.text(0.5, -0.1, r"$x\mapsto V^{\top}(x-\mu)$", fontsize=6.0, ha="center", va="top")

a = panel(xs[2], YO, PW, PH, 3, "Trie partition")
partition(a)
lo, hi = cellbox(1, True)
a.add_patch(Rectangle(lo, *(hi - lo), facecolor=QC[0], alpha=0.25, edgecolor=QC[0], lw=0.8))
a.text(0.5, -0.1, "PC1 slabs, PC2 halves", fontsize=5.6, ha="center", va="top")

a = panel(xs[3], YO, PW, PH, 4, "PCA trie")
root = (0.58, 0.92)
kids = [(0.3 + i * 0.2, 0.64) for i in range(4)]
leaves = [(0.255 + i * 0.1, 0.36) for i in range(8)]
for k in kids:
    a.plot([root[0], k[0]], [root[1], k[1]], color=INK, lw=0.5)
for i, l in enumerate(leaves):
    a.plot([kids[i // 2][0], l[0]], [kids[i // 2][1], l[1]], color=INK, lw=0.5)
a.add_patch(Circle(root, 0.045, facecolor=DARK, edgecolor="none"))
for k in kids:
    a.add_patch(Circle(k, 0.035, facecolor=MID, edgecolor="none"))
for i, l in enumerate(leaves):
    a.add_patch(Rectangle((l[0] - 0.045, l[1] - 0.045), 0.09, 0.09, facecolor=LIGHT, edgecolor=DARK, lw=0.4))
a.text(0.0, 0.64, "PC1", fontsize=5.4, ha="left", va="center", color=DARK)
a.text(0.0, 0.36, "PC2", fontsize=5.4, ha="left", va="center", color=DARK)
cells(a, 0.03, 0.02, 0.94, 0.13, [LIGHT if i % 2 else PALE for i in range(8)], ec=DARK, lw=0.4)
a.text(0.5, -0.1, "leaves stored contiguously", fontsize=5.6, ha="center", va="top")

for i in range(3):
    arrow((xs[i] + PW, YO + PH / 2 - 0.05), (xs[i + 1], YO + PH / 2 - 0.05))

# ================================================================ online lane
lane(0.03, YO - 0.13, "Online: rounds over a batch of $B$ queries")
OH = 1.12
xo = [X0 + i * (OW + 0.19) for i in range(3)]
Y1, Y2 = 1.48, 0.12

a = panel(xo[0], Y1, OW, OH, 5, "Query batch $Q$", head=DARK)
for r in range(4):
    vals = [matplotlib.colors.to_rgba(QC[r], 0.25 + 0.7 * v) for v in rng.uniform(0, 1, 10)]
    cells(a, 0.2, 0.76 - r * 0.2, 0.75, 0.13, vals)
    a.text(0.15, 0.825 - r * 0.2, f"$q_{r + 1}$", fontsize=6.2, ha="right", va="center", color=QC[r])
a.text(0.57, -0.1, "rotated with the same $\\mu, V$", fontsize=5.6, ha="center", va="top")

a = panel(xo[1], Y1, OW, OH, 6, "Leaf bounds, rounds", head=DARK)
partition(a, alpha=0.35)
q = np.array([0.43, 0.8])
order = []
for s in range(4):
    for top in (True, False):
        lo, hi = cellbox(s, top)
        d = np.linalg.norm(np.clip(q, lo, hi) - q)
        order.append((d, s, top, lo, hi))
order.sort(key=lambda t: t[0])
for rank, (d, s, top, lo, hi) in enumerate(order[:3]):
    a.add_patch(Rectangle(lo, *(hi - lo), facecolor=QC[0], alpha=[0.45, 0.25, 0.12][rank], edgecolor=QC[0], lw=0.6))
    c = np.clip(q, lo, hi)
    if d > 0:
        a.plot([q[0], c[0]], [q[1], c[1]], color=INK, lw=0.5, ls=(0, (1.5, 1)))
a.scatter(*q, marker="*", s=40, color=QC[0], edgecolor=INK, lw=0.4, zorder=5)
a.text(0.5, -0.1, r"best leaf first, then $\leq 4, 16, 64,\dots$", fontsize=5.6, ha="center", va="top")

a = panel(xo[2], Y1, OW, OH, 7, "Group pairs by leaf", head=DARK)
pairs = [(3, 0), (1, 1), (3, 2), (6, 3), (1, 3), (3, 1)]
for i, (l, qi) in enumerate(pairs):
    y = 0.88 - i * 0.15
    a.add_patch(FancyBboxPatch((0.02, y - 0.05), 0.3, 0.1, boxstyle="round,pad=0,rounding_size=0.03",
                               facecolor="white", edgecolor=INK, lw=0.4))
    a.text(0.11, y, rf"$\ell_{l}$", fontsize=5.8, ha="center", va="center")
    a.add_patch(Circle((0.24, y), 0.035, facecolor=QC[qi], edgecolor="none"))
a.annotate("", xy=(0.47, 0.5), xytext=(0.36, 0.5), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK,
                                                                       mutation_scale=6))
groups = {1: [1, 3], 3: [0, 2, 1], 6: [3]}
for i, (l, qs) in enumerate(groups.items()):
    y = 0.8 - i * 0.3
    a.add_patch(Rectangle((0.5, y - 0.09), 0.18, 0.18, facecolor=LIGHT, edgecolor=DARK, lw=0.5))
    a.text(0.59, y, rf"$\ell_{l}$", fontsize=6.0, ha="center", va="center")
    for j, qi in enumerate(qs):
        a.add_patch(Circle((0.76 + j * 0.085, y), 0.035, facecolor=QC[qi], edgecolor="none"))
a.text(0.5, -0.1, "each leaf loaded once per round", fontsize=5.6, ha="center", va="top")

a = panel(xo[2], Y2, OW, OH, 8, r"Tiled kernel ($4\times2$)", head=DARK)
stages = [0.0, 0.2, 0.42, 0.88]
ab = {(0, 1): 1, (1, 0): 2, (1, 1): 1, (2, 1): 2, (3, 0): 1}   # abandoned after stage index
for i in range(4):
    for j in range(2):
        y = 0.86 - (i * 2 + j) * 0.1
        stop = ab.get((i, j), 3)
        for s in range(3):
            done = s < stop
            a.add_patch(Rectangle((0.2 + stages[s] * 0.88, y - 0.035), (stages[s + 1] - stages[s]) * 0.88, 0.07,
                                  facecolor=(QC[j] if done else "#efefef"), alpha=0.8 if done else 1,
                                  edgecolor="white", lw=0.4))
        a.text(0.17, y, rf"$x_{i + 1}q_{'ab'[j]}$", fontsize=5.0, ha="right", va="center")
        if stop < 3:
            a.text(0.2 + stages[stop] * 0.88 + 0.03, y, r"$\times$", fontsize=6.5, va="center", color=INK)
for s, lab in zip(stages[1:], ["32", "64", "$D$"]):
    a.text(0.2 + s * 0.88, 0.95, lab, fontsize=5.2, ha="right", va="bottom", color=INK)
a.text(0.5, -0.1, "staged bounds; stop when all 8 pruned", fontsize=5.6, ha="center", va="top")

a = panel(xo[1], Y2, OW, OH, 9, r"Top-$k$ merge", head=DARK)
d = np.sort(rng.uniform(0.15, 0.95, 7))
for i, v in enumerate(d):
    a.add_patch(Rectangle((0.12 + i * 0.115, 0.12), 0.085, v * 0.75, facecolor=QC[0] if i < 5 else "#dcdcdc",
                          edgecolor="white", lw=0.3))
tau = 0.12 + d[4] * 0.75
a.plot([0.08, 0.95], [tau, tau], color=INK, lw=0.6, ls="--")
a.text(0.95, tau + 0.03, r"$\hat\tau_q$", fontsize=6.2, ha="right", va="bottom")
a.text(0.5, -0.1, r"$k$ best so far; threshold shrinks", fontsize=5.6, ha="center", va="top")

a = panel(xo[0], Y2, OW, OH, 10, r"Exact $k$-NN", head=DARK)
a.scatter(P[:, 0], P[:, 1] * 0.85 + 0.05, s=1.6, color=LIGHT, lw=0)
nn = np.argsort(np.linalg.norm(P - q, axis=1))[:5]
for i in nn:
    a.add_patch(Circle((P[i, 0], P[i, 1] * 0.85 + 0.05), 0.03, fill=False, edgecolor=QC[0], lw=0.8))
a.scatter(q[0], q[1] * 0.85 + 0.05, marker="*", s=40, color=QC[0], edgecolor=INK, lw=0.4, zorder=5)
a.text(0.5, -0.1, "no true neighbour pruned (Lemma 1)", fontsize=5.6, ha="center", va="top")

# flow
my = Y1 + OH / 2 - 0.06
arrow((xo[0] + OW, my), (xo[1], my))
arrow((xo[1] + OW, my), (xo[2], my))
arrow((xo[2] + OW / 2, Y1), (xo[2] + OW / 2, Y2 + OH))
my2 = Y2 + OH / 2 - 0.06
arrow((xo[2], my2), (xo[1] + OW, my2))
arrow((xo[1], my2), (xo[0] + OW, my2))
main.text((xo[0] + OW + xo[1]) / 2, my2 + 0.1, "done", fontsize=5.6, ha="center", style="italic")
arrow((xo[1] + OW * 0.5, Y2 + OH), (xo[1] + OW * 0.5, Y1), "next round", (xo[1] + OW * 0.5, (Y1 + Y2 + OH) / 2))
# offline -> online
arrow((xs[3] + PW * 0.3, YO), (xo[1] + OW * 0.75, Y1 + OH), "boxes", ((xs[3] + PW * 0.3 + xo[1] + OW * 0.75) / 2, (YO + Y1 + OH) / 2), rad=0.0)
arrow((xs[3] + PW * 0.7, YO), (xo[2] + OW * 0.75, Y1 + OH), "leaf data", ((xs[3] + PW * 0.7 + xo[2] + OW * 0.75) / 2, (YO + Y1 + OH) / 2))

fig.savefig(os.path.join(OUT, "fig_framework_v2.pdf"))
print("ok")
