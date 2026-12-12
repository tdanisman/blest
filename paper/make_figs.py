"""Figures for the Pattern Recognition manuscript: grouped bar charts (vector PDF, 11.4 cm text width, 8 pt).

All numbers are parsed from the experiment logs in ../data. For our method the rigorous-margin re-runs
(strict_*.log) are used once that chain has finished (STRICTDONE in strict_chain.log), otherwise the
earlier clean runs. Baselines: exp_scale.log; cost model: exp_costmodel.log.

Style (chosen by the author): grouped bars with thin black edges, a blue ramp for the methods (ours
darkest), a sequential ramp for ordered settings (batch size), dotted horizontal grid, legend above the
panels, panel letters."""
import os
import re
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import LogLocator, NullFormatter  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)
STRICT = os.path.exists(os.path.join(DATA, "strict_chain.log")) and \
    "STRICTDONE" in open(os.path.join(DATA, "strict_chain.log"), errors="replace").read()

INK = "#1a1a1a"
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "axes.edgecolor": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "ytick.minor.size": 1.5, "legend.frameon": False, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
# methods: blue ramp, ours darkest (order fixed in every figure)
METHODS = ["Ours (batched)", "FAISS Flat", "PDX-BOND", "PAT"]
MCOL = {"Ours (batched)": "#1f4e79", "FAISS Flat": "#2e75b6", "PDX-BOND": "#9dc3e6", "PAT": "#c9c9c9"}
# ordered settings (batch size): sequential light -> dark
BCOL = ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]
# two-way comparisons (real vs twin, Deep vs BIGANN): dark / light
PAIR = ["#1f4e79", "#9dc3e6"]
# data-set pair (Deep / BIGANN) in panels (c, d): hues distinct from the blue method ramp
DSPAIR = ["#e07b39", "#3aa88f"]
EDGE = dict(edgecolor="black", linewidth=0.5)
NAMES = {"fashion": "Fashion-MNIST", "sift": "SIFT1M", "deep": "Deep1M", "glove": "GloVe-100", "gist": "GIST1M"}
SHORTD = {"Fashion-MNIST": "Fashion", "SIFT1M": "SIFT", "Deep1M": "Deep", "GloVe-100": "GloVe", "GIST1M": "GIST"}
W = 4.45  # text width in inches


def log(strict_name, old_name):
    name = strict_name if STRICT else old_name
    return open(os.path.join(DATA, name), encoding="utf-8", errors="replace").read()


def field(line, key):
    m = re.search(r"\b" + key + r"=([0-9.]+)", line)
    return float(m.group(1)) if m else None


def ours(text, mode="batch", threads=1, k=None):
    """{name: (mean ms, work %)} from ptrie RESULT lines, optionally only runs whose header has k=K."""
    res, cur_k = {}, None
    for line in text.splitlines():
        if " nq=" in line and " k=" in line and not line.startswith("RESULT"):
            cur_k = int(field(line, "k"))
        if line.startswith("RESULT") and f"mode={mode} " in line and f"threads={threads} " in line:
            if k is not None and cur_k != k:
                continue
            res[line.split()[1]] = (field(line, "mean"), field(line, "workpct"))
    return res


def style(ax, logy=False):
    ax.set_axisbelow(True)
    ax.grid(True, axis="y", which="major", ls=":", lw=0.6, color="#9a9a9a")
    ax.tick_params(axis="x", length=0)
    if logy:
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(LogLocator(subs=range(2, 10)))
        ax.yaxis.set_minor_formatter(NullFormatter())


def panel(ax, letter):
    ax.text(0.0, 1.03, f"({letter})", transform=ax.transAxes, fontsize=8.5, fontweight="bold",
            ha="left", va="bottom", color=INK)


def bars(ax, groups, series, colors, width=0.8, labels=None, value_fmt=None, value_idx=None):
    """Grouped bars: groups on x, one bar per series. Returns handles."""
    n = len(series)
    w = width / n
    x = np.arange(len(groups))
    hs = []
    for i, (name, ys) in enumerate(series.items()):
        h = ax.bar(x + (i - (n - 1) / 2) * w, ys, w, color=colors[i], label=labels[i] if labels else name, **EDGE)
        hs.append(h)
        if value_fmt and (value_idx is None or i in value_idx):
            for xi, y in zip(x, ys):
                ax.annotate(value_fmt(y), (xi + (i - (n - 1) / 2) * w, y), xytext=(0, 1.5),
                            textcoords="offset points", ha="center", va="bottom", fontsize=5.6, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_xlim(-0.55, len(groups) - 0.45)
    return hs


def top_legend(fig, handles, labels, ncol, y=1.0):
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol, fontsize=6.8,
               handlelength=1.4, handleheight=0.9, columnspacing=1.1, handletextpad=0.4)


# ================================================================ Fig. 1: batch size
main = ours(log("strict_main.log", "exp_main.log"))
bsw, cur = {}, None
for line in log("strict_B.log", "exp_B.log").splitlines():
    if " nq=" in line and " B=" in line and not line.startswith("RESULT"):
        cur = (line.split()[0], int(field(line, "B")))
    if line.startswith("RESULT") and "mode=batch threads=1 " in line and cur:
        bsw.setdefault(cur[0], {})[cur[1]] = field(line, "mean")
Bs = [1, 10, 100, 1000]
groups = [SHORTD[NAMES[k]] for k in NAMES]
TB = {b: [] for b in Bs}
for key in NAMES:
    d = dict(bsw[key])
    d[1000] = main[key][0]
    for b in Bs:
        TB[b].append(d[b])

fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 1.75), gridspec_kw=dict(wspace=0.3))
hs = bars(a1, groups, {f"B={b}": TB[b] for b in Bs}, BCOL)
style(a1, logy=True)
a1.set_ylabel("Time per query (ms)\n[log scale]")
panel(a1, "a")
sp = {f"B={b}": [t1 / tb for t1, tb in zip(TB[1], TB[b])] for b in Bs[1:]}
bars(a2, groups, sp, BCOL[1:], value_fmt=lambda v: f"{v:.1f}", value_idx=[2])
style(a2)
a2.axhline(1, color=INK, lw=0.6)
a2.set_ylim(0, 10)
a2.set_ylabel("Speed-up over $B=1$")
panel(a2, "b")
top_legend(fig, hs, [f"$B={b}$" for b in Bs], ncol=4)
fig.savefig(os.path.join(OUT, "fig_batchsize.pdf"))
plt.close(fig)

# ================================================================ Fig. 2: scaling with N
Ns = [1, 2, 5, 10]
Ng = ["1M", "2M", "5M", "10M"]
o1 = ours(log("strict_scale.log", "fix4_scale.log"), k=10)
fa, pat, pdx = {}, {}, {}
for line in open(os.path.join(DATA, "exp_scale.log"), encoding="utf-8", errors="replace"):
    if line.startswith("RESULT") and "method=faiss_flat" in line and "threads=1 " in line:
        fa[line.split()[1]] = field(line, "ms")
    if line.startswith("RESULT") and "method=PAT" in line:
        pat[line.split()[1]] = field(line, "ms")
    m = re.match(r"(\S+) PDX-BOND .*?1 thread ([0-9.]+) ms/q", line)
    if m:
        pdx[m.group(1)] = min(pdx.get(m.group(1), 1e9), float(m.group(2)))
SC = {}
for ds in ("deep", "bigann"):
    keys = [f"{ds}{n}m" for n in Ns]
    SC[ds] = {"Ours (batched)": [o1[k][0] for k in keys], "FAISS Flat": [fa[k] for k in keys],
              "PDX-BOND": [pdx[k] for k in keys], "PAT": [pat[k] for k in keys],
              "work": [o1[k][1] for k in keys]}

fig, axs = plt.subplots(2, 2, figsize=(W, 3.25), gridspec_kw=dict(wspace=0.42, hspace=0.5))
titles = {"deep": "Deep (96-d)", "bigann": "BIGANN (128-d)"}
for ax, ds, letter in ((axs[0, 0], "deep", "a"), (axs[0, 1], "bigann", "b")):
    hs = bars(ax, Ng, {m: SC[ds][m] for m in METHODS}, [MCOL[m] for m in METHODS])
    style(ax, logy=True)
    ax.set_ylim(0.8, 200)
    ax.set_ylabel("Time per query (ms)\n[log scale]" if ds == "deep" else "")
    ax.set_title(titles[ds], color=INK, pad=3, loc="right")
    panel(ax, letter)
top_legend(fig, hs, ["BLEST (ours)", "FAISS Flat", "PDX-BOND", "PAT"], ncol=4, y=0.925)
ax = axs[1, 0]
h2 = bars(ax, Ng, {"Deep": SC["deep"]["work"], "BIGANN": SC["bigann"]["work"]}, DSPAIR, width=0.7,
          value_fmt=lambda v: f"{v:.1f}")
style(ax)
ax.set_ylim(0, 42)
ax.set_xlabel("Database size $N$")
ax.set_ylabel("Arithmetic performed\n(% of scan)")
ax.legend(h2, ["Deep", "BIGANN"], loc="upper right", ncol=2, fontsize=6.5, handlelength=1.2)
panel(ax, "c")
ax = axs[1, 1]
spd = {ds: [f / o for f, o in zip(SC[ds]["FAISS Flat"], SC[ds]["Ours (batched)"])] for ds in ("deep", "bigann")}
h3 = bars(ax, Ng, {"Deep": spd["deep"], "BIGANN": spd["bigann"]}, DSPAIR, width=0.7,
          value_fmt=lambda v: f"{v:.2f}")
style(ax)
ax.axhline(1, color=INK, lw=0.6)
ax.set_ylim(0, 4)
ax.set_xlabel("Database size $N$")
ax.set_ylabel("Speed-up over\nFAISS Flat")
ax.legend(h3, ["Deep", "BIGANN"], loc="upper left", ncol=2, fontsize=6.5, handlelength=1.2)
panel(ax, "d")
for ax in axs[0]:
    ax.set_xlabel("Database size $N$")
fig.savefig(os.path.join(OUT, "fig_scaling.pdf"))
plt.close(fig)

# ================================================================ Fig. 3: spectral cost model
C = {}
for line in open(os.path.join(DATA, "exp_costmodel.log"), encoding="utf-8", errors="replace"):
    if line.startswith("COST"):
        C[NAMES[line.split()[1]]] = dict(
            rho=field(line, "rho"), rho_t=field(line, "rho_twin"), pred=field(line, "model_work"),
            real=field(line, "real_work"), twin=field(line, "twin_work"),
            pred_t=field(line, "model_on_twin_queries"))
order = list(NAMES.values())
g = [SHORTD[n] for n in order]

fig, (a1, a2) = plt.subplots(2, 1, figsize=(W, 2.85), gridspec_kw=dict(hspace=0.55, height_ratios=[1.15, 1]))
h = bars(a1, g, {"Predicted (model)": [C[n]["pred_t"] for n in order],
                 "Measured, Gaussian twin": [C[n]["twin"] for n in order],
                 "Measured, real data": [C[n]["real"] for n in order]},
         ["#c9c9c9", "#9dc3e6", "#1f4e79"], width=0.72, value_fmt=lambda v: f"{v:.1f}")
style(a1, logy=True)
a1.set_ylim(1, 150)
a1.set_ylabel("Cascade work\n(% of scan) [log]")
a1.legend(h, ["Predicted (model)", "Measured, Gaussian twin", "Measured, real data"], loc="lower right",
          bbox_to_anchor=(1.0, 1.0), ncol=3, fontsize=6.5, handlelength=1.2, columnspacing=1.0, borderaxespad=0.1)
panel(a1, "a")
hb = bars(a2, g, {"Real": [C[n]["rho"] for n in order], "Twin": [C[n]["rho_t"] for n in order]}, PAIR,
          width=0.5, value_fmt=lambda v: f"{v:.0f}")
style(a2, logy=True)
a2.set_ylim(3, 300)
a2.set_ylabel("Intrinsic dim. $\\rho$\n[log]")
a2.legend(hb, ["Real data", "Gaussian twin"], loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2,
          fontsize=6.5, handlelength=1.2, borderaxespad=0.1)
panel(a2, "b")
fig.savefig(os.path.join(OUT, "fig_costmodel.pdf"))
plt.close(fig)

# journal asks for each figure also as a separate file, numbered in order of appearance
for i, n in enumerate(["fig_framework", "fig_batchsize", "fig_scaling", "fig_costmodel"], 1):
    shutil.copy(os.path.join(OUT, n + ".pdf"), os.path.join(OUT, f"Figure_{i}.pdf"))
print("figures written to", OUT, "(strict logs)" if STRICT else "(earlier logs)")
