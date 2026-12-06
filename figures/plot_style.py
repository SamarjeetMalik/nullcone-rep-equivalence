"""plot_style.py: small matplotlib style helper used by make_figures.py and make_figures2.py.

Pure matplotlib (no seaborn). It fixes one colour per meaning and a light,
despined grid:
    semantic blue / orange / green : #2a78d6  #eb6834  #1baf7a
    text and ticks                 : #52514e
    grid                           : #e4e3df
    reference lines                : #8b8a84
    line widths (pt)               : thin 0.5, median 2.0, grid 0.8

Usage:

    import plot_style as ss
    ss.use("tmlr", base_size=8.5)     # preset text widths and font sizes, see VENUES
    fig, axes = ss.subplots(1, 2, width=6.3, height=2.4)
    ss.save(fig, "fig.pdf")
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# ---- palette -----------------------------------------------------------------
# One colour per meaning; keep the mapping fixed across every figure in a paper.
COLORS = {"blue": "#2a78d6", "orange": "#eb6834", "green": "#1baf7a"}
INK = "#52514e"
GRID = "#e4e3df"
REF = "#8b8a84"
FILL = "#e3edf9"
LW = {"thin": 0.5, "median": 2.0, "ref": 1.0, "grid": 0.8}

# ---- venue sizing ------------------------------------------------------------
# (column width, full text width, base font size), all in inches/pt. Values are
# copied from tueplots 0.2.6 (figsizes.* and fontsizes.*, checked 2026-11-29),
# so tueplots is not needed. For single-column venues column == full.
VENUES = {
    "aaai2024":    (3.3,   6.975, 9),
    "aistats2025": (3.25,  6.75,  9),
    "colm2026":    (5.5,   5.5,   9),
    "cvpr2024":    (3.25,  6.875, 8),
    "eccv2024":    (4.8,   4.8,   8),
    "iclr2024":    (5.5,   5.5,   9),
    "icml2024":    (3.25,  6.75,  8),
    "jmlr2001":    (6.0,   6.0,   9.95),
    "neurips2024": (5.5,   5.5,   9),
    "tmlr2023":    (6.5,   6.5,   9),
    "uai2023":     (3.25,  6.75,  9),
}
_ALIASES = {"aaai": "aaai2024", "aistats": "aistats2025", "colm": "colm2026",
            "cvpr": "cvpr2024", "eccv": "eccv2024", "iclr": "iclr2024",
            "icml": "icml2024", "jmlr": "jmlr2001", "neurips": "neurips2024",
            "tmlr": "tmlr2023", "uai": "uai2023"}
VENUE = "aaai2024"                       # set by use()
WIDTH = {"column": VENUES[VENUE][0], "full": VENUES[VENUE][1]}


def _venue_spec(venue: str):
    """Look up a venue; fall back to tueplots (if installed) for unknown ones."""
    v = _ALIASES.get(venue.lower(), venue.lower())
    if v in VENUES:
        return v, VENUES[v]
    try:
        from tueplots import figsizes, fontsizes
    except ImportError:
        raise ValueError(f"unknown venue {venue!r}; built in: {sorted(VENUES)}. "
                         "Install tueplots for more.") from None
    try:
        font = getattr(fontsizes, v)()["font.size"]
        if hasattr(figsizes, f"{v}_half"):
            col = getattr(figsizes, f"{v}_half")()["figure.figsize"][0]
            full = getattr(figsizes, f"{v}_full")()["figure.figsize"][0]
        else:
            col = full = getattr(figsizes, v)()["figure.figsize"][0]
    except AttributeError:
        raise ValueError(f"tueplots has no venue {v!r}") from None
    return v, (col, full, font)


def venues():
    """Built-in venues and their (column, full, font size)."""
    return dict(VENUES)

SEQ = LinearSegmentedColormap.from_list(
    "style_seq", ["#f7fbff", "#c6dbef", "#6baed6", "#2a78d6", "#08306b"])
# explicit stops: a plain 3-colour blend goes muddy on the blue side
DIV = LinearSegmentedColormap.from_list(
    "style_div", [(0, COLORS["orange"]), (.3, "#f5b89e"), (.5, "#f7f6f3"),
                 (.7, "#a9c8ee"), (1, COLORS["blue"])])


def _c(c: str) -> str:
    return COLORS.get(c, c)


# ---- global style ------------------------------------------------------------
def use(venue: str = "aaai2024", base_size: float | None = None) -> None:
    """Set rcParams for the whole session, sized for `venue`.

    `venue` fixes the column/full widths used by subplots() and the base font
    size (the venue's body size, from tueplots). Pass base_size to override
    the font size, e.g. use("icml", base_size=7) for denser panels.
    """
    global VENUE
    VENUE, (col, full, font) = _venue_spec(venue)
    WIDTH.update(column=col, full=full)
    base_size = font if base_size is None else base_size
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",          # matplotlib bundles it
        "font.size": base_size,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.labelsize": base_size * 0.9,
        "axes.titlesize": base_size,
        "axes.titlecolor": "black",
        "axes.titlepad": 5,
        "axes.edgecolor": GRID,
        "axes.linewidth": 0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.prop_cycle": mpl.cycler(color=list(COLORS.values())),
        "grid.color": GRID,
        "grid.linewidth": LW["grid"],
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": base_size * 0.85,
        "ytick.labelsize": base_size * 0.85,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": LW["grid"],
        "ytick.major.width": LW["grid"],
        "legend.frameon": False,
        "legend.fontsize": base_size * 0.9,
        "legend.handlelength": 1.8,
        "legend.columnspacing": 1.6,
        "lines.solid_capstyle": "round",
        # 200 dpi makes every venue width a whole number of pixels, so the
        # figure is exactly the requested size (150 dpi rounded 3.25 -> 3.2467).
        "figure.dpi": 200,
        "savefig.dpi": 300,
        # No "tight" bbox: it crops the saved file to the artists and the PDF
        # would no longer be the venue width. Constrained layout fits instead.
        "savefig.bbox": None,
        "figure.constrained_layout.use": True,
        "savefig.pad_inches": 0.015,
        "pdf.fonttype": 42,                    # embed TrueType, editable text
        "ps.fonttype": 42,
    })


def subplots(nrows=1, ncols=1, width="full", height=None, **kw):
    """width: "column", "full", a fraction of full width (e.g. 0.5), or inches."""
    if isinstance(width, str):
        w = WIDTH[width]
    elif width <= 1:
        w = width * WIDTH["full"]
    else:
        w = width
    h = height if height is not None else w * 0.42
    kw.setdefault("layout", "constrained")
    return plt.subplots(nrows, ncols, figsize=(w, h), **kw)


# ---- the signature layers ----------------------------------------------------
def runs(ax, x, Y, color, alpha=0.25, **kw):
    """Faint per-run lines. Y: array (n_runs, len(x))."""
    for y in np.atleast_2d(Y):
        ax.plot(x, y, color=_c(color), lw=LW["thin"], alpha=alpha, zorder=2, **kw)


def median(ax, x, y, color, label=None, ms=4.5, **kw):
    """Thick median with white-rimmed markers."""
    return ax.plot(x, y, color=_c(color), lw=LW["median"], marker="o", ms=ms,
                   mfc=_c(color), mec="white", mew=0.9, label=label, zorder=3, **kw)[0]


def reference(ax, x, y, **kw):
    ax.plot(x, y, color=REF, lw=LW["ref"], zorder=1, **kw)


def shade_between(ax, x, y1, y2, **kw):
    ax.fill_between(x, y1, y2, color=FILL, lw=0, zorder=0, **kw)


def two_line_title(ax, name, stat_label, value, fmt="{:+.2f}"):
    """e.g. 'two-needed' / 'Ω = -0.37'."""
    ax.set_title(f"{name}\n{stat_label} = {fmt.format(value)}", linespacing=1.3)


def legend_top(fig, ax=None, ncol=None, **kw):
    """Single frameless row above all panels."""
    ax = ax or fig.axes[0]
    h, l = ax.get_legend_handles_labels()
    return fig.legend(h, l, loc="outside upper center", ncol=ncol or len(l), **kw)


def tidy_ticks(ax, x=True, y=True):
    """Ticks only where needed: keep labels, drop tick marks on the y axis."""
    if y:
        ax.tick_params(axis="y", length=0)


# ---- heatmaps ----------------------------------------------------------------
def heatmap(ax, M, rows, cols=None, cmap=SEQ, vmin=0, vmax=1, annotate=False,
            fmt="{:.2f}", gap=1.2, show_xlabels=True, xrot=40):
    """Tiles with white gutters; NaN cells are left blank (white)."""
    M = np.asarray(M, float)
    cols = rows if cols is None else cols
    mesh = ax.pcolormesh(np.ma.masked_invalid(M), cmap=cmap, vmin=vmin, vmax=vmax,
                         edgecolors="white", linewidth=gap)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.grid(False)
    ax.set_yticks(np.arange(len(rows)) + .5, rows)
    if show_xlabels:
        ax.set_xticks(np.arange(len(cols)) + .5, cols, rotation=xrot, ha="right",
                      rotation_mode="anchor")
    else:
        ax.set_xticks([])
    ax.tick_params(length=0)
    if annotate:
        size = mpl.rcParams["font.size"] * 0.62
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    ax.text(j + .5, i + .5, fmt.format(M[i, j]), ha="center",
                            va="center", fontsize=size, color=INK)
    return mesh


def colorbar(fig, mesh, ax, label, ticks=None):
    cb = fig.colorbar(mesh, ax=ax, fraction=0.05, pad=0.03, aspect=25, ticks=ticks)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=mpl.rcParams["xtick.labelsize"],
                      labelcolor="black")
    cb.set_label(label, color=INK, size=mpl.rcParams["axes.labelsize"])
    return cb


# ---- saving ------------------------------------------------------------------
def save(fig, path, **kw):
    fig.savefig(path, facecolor="white", **kw)
    return path
