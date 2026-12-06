"""Figure on the J_K point-split constant c_K under each regulator, as printed in [companion paper].
Same data as figures/make_figures2.py; only row labels changed for the manuscript.
Run from anywhere:  python figures/manuscripts/companion/make_fig_ck.py  -> figures/manuscripts/companion/fig_ck.pdf"""
import os
import sys, glob, re, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); os.chdir(ROOT)   # paths below are relative to the repository root
sys.path.insert(0, os.path.join(ROOT, 'figures')); import plot_style as ss   # vendored style helper
sys.path.insert(0, os.path.join(ROOT, 'code'))
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import FancyArrowPatch
ss.use('tmlr', base_size=8.5); W = 6.30
BL, OR, GR, INK, REF = ss.COLORS['blue'], ss.COLORS['orange'], ss.COLORS['green'], ss.INK, ss.REF
plt.rcParams['mathtext.fontset'] = 'dejavusans'
TS = 8.5   # panel-title size

def load_shapes(f):
    d = {}
    for line in open(f):
        m = re.match(r'(\w+)\s+h = ([\d.]+)\s+c_kin = ([+-][\d.]+)\s+(\w+)', line)
        if m: d.setdefault(m.group(1), []).append((float(m.group(2)), float(m.group(3)), m.group(4) == 'resolved'))
    return {k: np.array(v) for k, v in d.items()}
from jk_shapes_analyse import estimates, LAM

# =====================================================================  fig_hs
# (a) exact Bessel modes (figures/bessel_data.npz, |beta_mn|^2).  (b) the corner density |m||n||L_mn|^2 for
# =====================================================================  fig_ck
# kinetic constants + potential constants; SRC: [companion paper] (psi sharp cutoff 0.525-0.534, Gaussian all
# estimators 0.52-0.57, Legendre 0.166, c_pot -0.252; eps=0.1 phi Gaussian -0.38..-0.43;
# eps=0.3 psi 0.0286-0.0299, c_pot -0.013007), the even-mollifier intervals; shape runs re-extrapolated here (shape-test estimators).
cpot = {0.1: -0.251952, 0.3: -0.013007}
rowsck = {0.1: [], 0.3: []}
def add(e, grp, lab, lo, hi, col, kind='kin'):
    off = cpot[e] if kind == 'kin' else 0.0
    rowsck[e].append((grp, lab, lo + off, hi + off, col))
add(0.1, 'psi', 'sharp cutoff', 0.525, 0.534, GR); add(0.1, 'psi', 'Gaussian, point-split run', 0.52, 0.57, GR)
add(0.3, 'psi', 'Gaussian, point-split run', 0.0286, 0.0299, GR)
for e in (0.1, 0.3):
    for coord, grp, col in (('psi', 'psi', GR), ('phi', 'phi', OR)):
        S = load_shapes(glob.glob(f'results/jk_shapes_{coord}_eps{e}_M*.txt')[0])
        for s in ('Gauss', 'A', 'B', 'C'):
            hc = S[s][S[s][:, 2] == 1][:, :2]; est = estimates(hc)
            if coord == 'phi' and s == 'Gauss' and e == 0.1: add(e, 'phi', 'Gaussian, point-split run', -0.43, -0.38, col)
            add(e, grp, ('Gaussian, shape-test run' if s == 'Gauss' else f'shape {s}'), est.min(), est.max(), col)
add(0.1, 'leg', 'Legendre basis in $v$', 0.166, 0.166, REF)
LL = {0.1: (-0.70, -0.35), 0.3: (-0.0184, -0.0067)}
fig, axs = ss.subplots(1, 2, width=W, height=3.1, gridspec_kw={'wspace': 0.06})
order = [('psi', r'smearing in $\psi$ ($J_s$)'), ('leg', 'mode basis'), ('phi', r'smearing in $\varphi$ (clock)')]
import matplotlib.transforms as mtr
# one common row list, so the two panels line up; a row with no run at one eps is marked 'not run'
labs = {g: [] for g, _ in order}
for e in (0.1, 0.3):
    for (g, lab, *_ ) in rowsck[e]:
        if lab not in labs[g]: labs[g].append(lab)
for ax, e in zip(axs, (0.1, 0.3)):
    y = 0; yt, yl = [], []; gy = {}
    xm = ax.get_xaxis_transform() if False else None
    for g, gname in order:
        y0 = y
        for lab in labs[g]:
            R = [r for r in rowsck[e] if r[0] == g and r[1] == lab]
            if R:
                (_, _, lo, hi, col) = R[0]
                if hi - lo < 1e-9: ax.plot(lo, y, 'D', ms=4.2, color=col, mec='white', mew=0.6, zorder=3)
                else:
                    ax.plot([lo, hi], [y, y], color=col, lw=5, solid_capstyle='butt', zorder=3); ax.plot([lo, hi], [y, y], '|', color=col, ms=6, mew=1.2, zorder=3)
            else:
                ax.text(0.97, y, 'not run', transform=mtr.blended_transform_factory(ax.transAxes, ax.transData), fontsize=6.0, color=REF, ha='right', va='center', style='italic')
            yt.append(y); yl.append(lab); y -= 1
        gy[gname] = (y0, y + 1); y -= 0.6
    ax.axvspan(*LL[e], color=OR, alpha=0.12, lw=0, zorder=0)
    ax.axvline(0, color=REF, lw=0.8, zorder=1)
    ax.set_yticks(yt, yl if e == 0.1 else [''] * len(yl), fontsize=6.4); ax.tick_params(axis='y', length=0); ax.grid(axis='y', visible=False)
    ax.set_ylim(y - 0.9, 1.3)
    for gname, (a_, b_) in gy.items():
        ax.text(0.02, a_ + 0.55, gname, transform=ax.get_yaxis_transform(), fontsize=6.4, color='black', va='center', style='italic')
    ax.set_xlabel(r'$c_K$ (kinetic + potential)')
    ax.set_title(rf'({"a" if e == 0.1 else "b"}) $\varepsilon={e}$', loc='left', fontsize=TS)
    ax.text(0.5*(LL[e][0] + LL[e][1]), 0.012, 'range for even\nmollifiers in $\\varphi$', transform=mtr.blended_transform_factory(ax.transData, ax.transAxes), fontsize=6.2, color=OR, ha='center', va='bottom')
axs[0].set_xlim(-0.88, 0.42); axs[1].set_xlim(-0.022, 0.021)
ss.save(fig, 'figures/manuscripts/companion/fig_ck.pdf')
