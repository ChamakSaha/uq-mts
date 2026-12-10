"""Architecture diagram of UQ-MTS, drawn to match `uqmts/models.py` block by block.

Usage:  python scripts/draw_architecture.py   ->  figures/architecture/UQ-MTS_architecture.{png,pdf,svg}
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle

plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})

INK = "#1f2933"
MUTED = "#52606d"
BLUE, BLUE_BG = "#2a6fdb", "#eaf2fd"
ORANGE, ORANGE_BG = "#d9731a", "#fdf1e6"
GREEN, GREEN_BG = "#1f8a5b", "#e8f6ef"
PURPLE, PURPLE_BG = "#7b4bc4", "#f2ecfb"
GREY_BG = "#f4f5f7"

fig, ax = plt.subplots(figsize=(15, 6.6))
ax.set_xlim(0, 150)
ax.set_ylim(0, 66)
ax.axis("off")


def box(x, y, w, h, fc, ec, lw=1.4, r=1.2, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))


def text(x, y, s, size=10, color=INK, weight="normal", ha="center", va="center", z=5, **kw):
    ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va=va, zorder=z,
            linespacing=1.35, **kw)


def arrow(x0, y0, x1, y1, color=INK, lw=1.4, style="-|>", ls="-", z=3, conn="arc3"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=z,
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, linestyle=ls,
                                shrinkA=0, shrinkB=0, mutation_scale=13, connectionstyle=conn))


def elbow(pts, color=INK, lw=1.4, ls="-"):
    """Polyline through pts with an arrowhead on the last segment."""
    for (a, b), (c, d) in zip(pts[:-2], pts[1:-1]):
        line([a, c], [b, d], color=color, lw=lw, ls=ls)
    arrow(*pts[-2], *pts[-1], color=color, lw=lw, ls=ls)


def line(xs, ys, color=INK, lw=1.4, ls="-", z=3):
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="round")


# ---------------------------------------------------------------- input -----
box(1, 22, 14, 20, "white", INK)
text(8, 39.2, "Input window", 10.5, weight="bold")
text(8, 36.2, r"$\mathbf{X}\in\mathbb{R}^{M\times L}$", 11)
t = np.linspace(0, 1, 60)
for k, (c, ph) in enumerate([(BLUE, 0.0), (ORANGE, 1.3), (GREEN, 2.6)]):
    yy = 32.0 - 2.9 * k + 0.8 * np.sin(2 * np.pi * (2 * t) + ph) + 0.3 * np.sin(2 * np.pi * 7 * t + ph)
    line(2.5 + 11 * t, yy, color=c, lw=1.1)
text(8, 23.3, "M variables, L steps", 8, color=MUTED)

# ----------------------------------------------------- last-value norm ------
box(18, 24, 12, 16, GREY_BG, INK)
text(24, 35.5, "Last-value\nnormalization", 9.5, weight="bold")
text(24, 29.0, r"$\mathbf{X}-\mathbf{x}_{L}$", 11)
arrow(15, 32, 18, 32)

# ------------------------------------------------ Temporal Transformer ------
TY = 35
box(34, TY, 49, 26, BLUE_BG, BLUE, lw=1.6, r=1.6, z=1)
text(58.5, TY + 23.4, "Temporal Transformer", 11.5, color=BLUE, weight="bold")
text(58.5, TY + 20.6, "attention over time, one encoder shared by all variables (PatchTST-style)", 8.4, color=MUTED)
tt = [(36, 10, "Patching", "12 patches\nper variable\n(length P)"),
      (48, 10, "Patch\nembedding", "Linear(P→d)\n+ position"),
      (60, 11, "Encoder ×2", "multi-head\nattention (4)\n+ FFN"),
      (73, 8.5, "Flatten\n+ Linear", "→ d per\nvariable")]
for i, (x, w, title, sub) in enumerate(tt):
    box(x, TY + 2.5, w, 15, "white", BLUE)
    text(x + w / 2, TY + 13.6, title, 9, weight="bold")
    text(x + w / 2, TY + 7.0, sub, 7.8, color=MUTED)
    if i:
        px, pw = tt[i - 1][0], tt[i - 1][1]
        arrow(px + pw, TY + 10, x, TY + 10, color=BLUE)

# ------------------------------------------------ Variable Transformer ------
VY = 3
box(34, VY, 49, 26, ORANGE_BG, ORANGE, lw=1.6, r=1.6, z=1)
text(58.5, VY + 23.4, "Variable Transformer", 11.5, color=ORANGE, weight="bold")
text(58.5, VY + 20.6, "attention across variables, each variable's window = 1 token (iTransformer-style)", 8.4, color=MUTED)
vt = [(36, 10, "Variable\ntokens", "Linear(L→d)\none per\nvariable"),
      (48, 10, "Variable\nidentity", "+ learned\nembedding\nper variable"),
      (60, 11, "Encoder ×2", "attention over\nM variables\n+ FFN"),
      (73, 8.5, "LayerNorm", "attention\nmaps →\ninterpretable")]
for i, (x, w, title, sub) in enumerate(vt):
    box(x, VY + 2.5, w, 15, "white", ORANGE)
    text(x + w / 2, VY + 13.6, title, 9, weight="bold")
    text(x + w / 2, VY + 7.0, sub, 7.8, color=MUTED)
    if i:
        px, pw = vt[i - 1][0], vt[i - 1][1]
        arrow(px + pw, VY + 10, x, VY + 10, color=ORANGE)

# split from norm to both branches
line([30, 32], [32, 32])
line([32, 32], [TY + 10, VY + 10])
arrow(32, TY + 10, 36, TY + 10, color=BLUE)
arrow(32, VY + 10, 36, VY + 10, color=ORANGE)

# --------------------------------------------------------------- fusion -----
FX, FY = 89, 32
ax.add_patch(Circle((FX, FY), 2.3, fc="white", ec=INK, lw=1.5, zorder=4))
text(FX, FY, r"$\odot$", 15)
line([81.5, 86.5], [TY + 10, TY + 10], color=BLUE)
elbow([(86.5, TY + 10), (FX, TY + 10), (FX, FY + 2.3)], color=BLUE)
line([81.5, 86.5], [VY + 10, VY + 10], color=ORANGE)
elbow([(86.5, VY + 10), (FX, VY + 10), (FX, FY - 2.3)], color=ORANGE)
text(83.6, TY + 12.0, r"$\mathbf{E}_t\in\mathbb{R}^{M\times d}$", 9.5, color=BLUE, ha="left")
text(83.6, VY + 8.0, r"$\mathbf{E}_v\in\mathbb{R}^{M\times d}$", 9.5, color=ORANGE, ha="left")
text(FX - 3.2, FY, "Hadamard fusion  " + r"$\mathbf{E}=\mathbf{E}_t\odot\mathbf{E}_v$", 9, ha="right")

# ---------------------------------------------------------------- heads -----
MH = (101, 40, 18, 15)       # mean head
CH = (101, 6, 18, 23)        # covariance head
box(*MH, GREEN_BG, GREEN)
text(MH[0] + MH[2] / 2, 51.8, "Mean head", 10, color=GREEN, weight="bold")
text(MH[0] + MH[2] / 2, 46.4, "shared MLP per variable\nd → 64 → 1", 8.2, color=MUTED)
text(MH[0] + MH[2] / 2, 42.4, r"$\hat{\boldsymbol{\mu}}\in\mathbb{R}^{M}$", 10)

box(*CH, PURPLE_BG, PURPLE)
text(CH[0] + CH[2] / 2, 26.3, "Covariance head", 10, color=PURPLE, weight="bold")
text(CH[0] + CH[2] / 2, 21.4, "MLP on flatten(E)\nM·d → 64 → M(M+1)/2", 8.2, color=MUTED)
text(CH[0] + CH[2] / 2, 15.6, "fill lower-triangular L\n(softplus on diagonal)", 8.2, color=MUTED)
text(CH[0] + CH[2] / 2, 9.6, r"$\Sigma=LL^{\top}+\sigma_{\min}^{2}I$", 10.5)

elbow([(FX + 2.3, FY), (96, FY), (96, 47.5), (MH[0], 47.5)])
elbow([(96, FY), (96, 17.5), (CH[0], 17.5)])

# add-back of the last value (skip connection)
PX, PY = 123, 47.5
ax.add_patch(Circle((PX, PY), 1.6, fc="white", ec=GREEN, lw=1.4, zorder=4))
text(PX, PY, "+", 12, color=GREEN, weight="bold")
arrow(MH[0] + MH[2], PY, PX - 1.6, PY, color=GREEN)
line([24, 24], [40, 63.5], color=GREEN, ls=(0, (4, 3)))
line([24, PX], [63.5, 63.5], color=GREEN, ls=(0, (4, 3)))
arrow(PX, 63.5, PX, PY + 1.6, color=GREEN, ls=(0, (4, 3)))
text(74, 64.8, r"add back the last observed value $\mathbf{x}_{L}$  →  $\boldsymbol{\mu}=\hat{\boldsymbol{\mu}}+\mathbf{x}_{L}$",
     8.6, color=GREEN)

# -------------------------------------------------------------- output ------
OX, OY, OW, OH = 128, 20, 21, 28
box(OX, OY, OW, OH, "white", INK, lw=1.6)
text(OX + OW / 2, OY + OH - 2.6, "Joint predictive\ndistribution", 10, weight="bold")
text(OX + OW / 2, OY + OH - 7.4, r"$\mathbf{y}\sim\mathcal{N}(\boldsymbol{\mu},\,\Sigma)$", 11.5)
# small covariance heat map: full matrix with off-diagonal correlations
n, cs = 5, 2.2
x0, y0 = OX + (OW - n * cs) / 2, OY + 3.0
rng = np.random.default_rng(3)
A = rng.normal(size=(n, n)); C = A @ A.T; d = np.sqrt(np.diag(C)); R = C / np.outer(d, d)
cmap = matplotlib.colormaps["RdBu_r"]
for i in range(n):
    for j in range(n):
        ax.add_patch(Rectangle((x0 + j * cs, y0 + (n - 1 - i) * cs), cs, cs,
                               fc=cmap(0.5 + 0.45 * R[i, j]), ec="white", lw=0.6, zorder=4))
text(OX + OW / 2, OY + 1.4, "full covariance: correlated errors", 7.6, color=MUTED)
elbow([(PX + 1.6, PY), (126, PY), (126, 40), (OX, 40)])
elbow([(CH[0] + CH[2], 17.5), (126, 17.5), (126, 28), (OX, 28)])

# ---------------------------------------------------------------- loss ------
box(128, 3, 21, 12, GREY_BG, INK)
text(138.5, 11.6, "Training loss", 9.5, weight="bold")
text(138.5, 7.0, r"$-\log\mathcal{N}(\mathbf{y};\boldsymbol{\mu},\Sigma)$", 10.5)
arrow(138.5, OY, 138.5, 15, color=MUTED, lw=1.1)

# ------------------------------------------------------------- settings -----
text(1, 1.2, "d = 32, 2 encoder layers, 4 heads, dropout 0.1, $\\sigma_{\\min}$ = 0.03;  "
     "L = 96 (ETTh2, Exchange), 24 (ILI);  P = ⌈L/12⌉", 8, color=MUTED, ha="left")

fig.tight_layout(pad=0.3)
out = Path(__file__).resolve().parents[1] / "figures" / "architecture"
out.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf", "svg"):
    fig.savefig(out / f"UQ-MTS_architecture.{ext}", dpi=220 if ext == "png" else None, bbox_inches="tight")
print(f"saved {out}/UQ-MTS_architecture.png|pdf|svg")
