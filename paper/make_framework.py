"""Framework figure of BLEST (vector PDF, 11.4 cm text width). Coordinates are in inches."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42})
INK, DARK, MID, LANE1, LANE2 = "#1a1a1a", "#1f4e79", "#2e75b6", "#eef3f9", "#e3ecf6"
W, H = 4.45, 3.13
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

X0, GAP, BW, BH, HH = 0.30, 0.17, 1.257, 0.66, 0.19
MIDY = (BH - HH) / 2
col = [X0 + i * (BW + GAP) for i in range(3)]
Y_TOP, Y_R1, Y_R2 = 2.40, 1.32, 0.36


def lane(y0, y1, label, color):
    ax.add_patch(Rectangle((0.02, y0), W - 0.04, y1 - y0, facecolor=color, edgecolor="none", zorder=0))
    ax.text(0.13, (y0 + y1) / 2, label, rotation=90, ha="center", va="center", fontsize=6.8,
            fontweight="bold", color=DARK)


def box(x, y, num, title, lines, head=MID, body="white", tcol=INK):
    ax.add_patch(FancyBboxPatch((x, y), BW, BH, boxstyle="round,pad=0,rounding_size=0.04",
                                facecolor=body, edgecolor=head, lw=0.8, zorder=2))
    ax.add_patch(FancyBboxPatch((x, y + BH - HH), BW, HH, boxstyle="round,pad=0,rounding_size=0.04",
                                facecolor=head, edgecolor=head, lw=0.8, zorder=3))
    ax.add_patch(Rectangle((x, y + BH - HH), BW, HH / 2, facecolor=head, edgecolor="none", zorder=3))
    ax.text(x + 0.06, y + BH - HH / 2, f"{num}  {title}", ha="left", va="center", fontsize=6.9,
            fontweight="bold", color="white", zorder=4)
    ax.text(x + 0.06, y + BH - HH - 0.055, "\n".join(lines), ha="left", va="top", fontsize=6.1,
            color=tcol, linespacing=1.22, zorder=4)


def arrow(p, q, label=None, lpos=None, rad=0.0, ha="center", dashed=False):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.8, color=INK,
                                 connectionstyle=f"arc3,rad={rad}", zorder=5,
                                 linestyle=(0, (3, 2)) if dashed else "-", shrinkA=0, shrinkB=0))
    if label:
        ax.text(*lpos, label, fontsize=5.9, ha=ha, va="center", color=INK, style="italic", zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6) if ha == "center" else None)


lane(Y_TOP - 0.10, H - 0.04, "Offline: index", LANE1)
lane(0.26, Y_TOP - 0.16, "Online: per batch of $B$ queries", LANE2)

box(col[0], Y_TOP, "1", "PCA rotation",
    ["Centre and rotate the data,", r"$x \mapsto V^{\top}(x-\mu)$, so that", "variance concentrates in", "the leading coordinates"])
box(col[1], Y_TOP, "2", "PCA trie",
    [r"Level $l$ splits on coordinate $l$", r"into $\leq b$ equal-count children;", "each node keeps a box over", r"the first $M$ coordinates"])
box(col[2], Y_TOP, "3", "Leaf-ordered storage",
    ["Points contiguous per leaf,", "padded to 8 dimensions, with", "squared norms and prefix", "norms at the stage boundaries"])

box(col[0], Y_R1, "4", "Leaf lower bounds",
    [r"Rotate the batch $Q$ and", "compute the box bound from", "every query to every leaf", ""], head=DARK)
box(col[1], Y_R1, "5", "Round selection",
    ["Per query: leaves whose bound", r"is below $\hat\tau_q$, best first;", "at most 1, 4, 16, 64, ... new", "leaves per round"], head=DARK)
box(col[2], Y_R1, "6", "Leaf sharing",
    ["Counting-sort the (leaf, query)", "pairs by leaf, so that each", "leaf is loaded once for all", "queries that need it"], head=DARK)
box(col[2], Y_R2, "7", "Tiled pruning kernel",
    [r"$4\times2$ register tiles (AVX2),", r"$\|x\|^2+\|q\|^2-2x^{\top}q$; staged", "prefix bounds with rounding", "margins abandon whole tiles"], head=DARK)
box(col[1], Y_R2, "8", "Top-$k$ merge",
    ["Thread-local candidate lists", r"merged per query; $\hat\tau_q$, the", r"$k$-th upper bound, shrinks", ""], head=DARK)
box(col[0], Y_R2, "9", "Exact $k$-NN",
    ["Distances of the survivors", "recomputed; no true", "neighbour is ever pruned", "(Lemma 1)"], head=DARK, body="#dbe7f3")

# offline flow
arrow((col[0] + BW, Y_TOP + MIDY), (col[1], Y_TOP + MIDY))
arrow((col[1] + BW, Y_TOP + MIDY), (col[2], Y_TOP + MIDY))
# offline -> online
arrow((col[0] + BW / 2, Y_TOP), (col[0] + BW / 2, Y_R1 + BH), r"$\mu, V$", (col[0] + BW / 2, (Y_TOP + Y_R1 + BH) / 2))
arrow((col[1] + BW / 2, Y_TOP), (col[0] + BW * 0.78, Y_R1 + BH), "boxes", (col[1] + 0.02, (Y_TOP + Y_R1 + BH) / 2 + 0.02))
arrow((col[2] + BW / 2, Y_TOP), (col[2] + BW / 2, Y_R1 + BH), "leaf data", (col[2] + BW / 2, (Y_TOP + Y_R1 + BH) / 2))
# online flow
arrow((col[0] + BW, Y_R1 + MIDY), (col[1], Y_R1 + MIDY))
arrow((col[1] + BW, Y_R1 + MIDY), (col[2], Y_R1 + MIDY))
arrow((col[2] + BW / 2, Y_R1), (col[2] + BW / 2, Y_R2 + BH))
arrow((col[2], Y_R2 + MIDY), (col[1] + BW, Y_R2 + MIDY))
arrow((col[1] + BW * 0.35, Y_R2 + BH), (col[1] + BW * 0.35, Y_R1), "next round", (col[1] + BW * 0.35, (Y_R1 + Y_R2 + BH) / 2))
arrow((col[1], Y_R2 + MIDY), (col[0] + BW, Y_R2 + MIDY))
ax.text((col[0] + BW + col[1]) / 2, Y_R2 + MIDY + 0.04, "done", fontsize=5.6, ha="center", va="bottom",
        color=INK, style="italic", linespacing=1.0)

# analysis note
ax.add_patch(FancyBboxPatch((X0, 0.04), W - X0 - 0.04, 0.16, boxstyle="round,pad=0,rounding_size=0.03",
                            facecolor="white", edgecolor="#7f7f7f", lw=0.7, linestyle=(0, (3, 2)), zorder=2))
ax.text(X0 + 0.06, 0.12, r"Spectral cost model (Section 7): predicts the work of prefix pruning from the PCA "
        r"eigenvalues $\lambda_1,\dots,\lambda_D$ of step 1", fontsize=6.0, va="center", color=INK, zorder=4)

fig.savefig(os.path.join(OUT, "fig_framework.pdf"))
print("ok")
