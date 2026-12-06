"""Figure on Hilbert-Schmidt fingerprints, as printed in [main paper]: J_K vs J_s (exact Bessel modes,
from figures/bessel_data.npz) against J_s vs J_v (the corner density, from results/glue_corner.txt).
Same data as figures/make_figures*.py; text sizes and labels adjusted for the manuscript.
Run from anywhere:  python figures/manuscripts/paper/make_fig_hs.py  -> figures/manuscripts/paper/fig_hs.pdf"""
import os
import sys, glob, re, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); os.chdir(ROOT)   # paths below are relative to the repository root
sys.path.insert(0, os.path.join(ROOT, 'figures')); import plot_style as ss   # vendored style helper
sys.path.insert(0, os.path.join(ROOT, 'code'))
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import FancyArrowPatch
ss.use('tmlr', base_size=9); W = 6.30
BL, OR, GR, INK, REF = ss.COLORS['blue'], ss.COLORS['orange'], ss.COLORS['green'], ss.INK, ss.REF
plt.rcParams['mathtext.fontset'] = 'dejavusans'
TS = 8.5   # panel-title size

def load_shapes(f):
    d = {}
    for line in open(f):
        m = re.match(r'(\w+)\s+h = ([\d.]+)\s+c_kin = ([+-][\d.]+)\s+(\w+)', line)
        if m: d.setdefault(m.group(1), []).append((float(m.group(2)), float(m.group(3)), m.group(4) == 'resolved'))
    return {k: np.array(v) for k, v in d.items()}

# =====================================================================  fig_hs
# (a) exact Bessel modes (figures/bessel_data.npz, |beta_mn|^2).  (b) the corner density |m||n||L_mn|^2 for
# phi(theta) of Figure 4 (same construction as code/corner_check.py; both sign quadrants folded).  (c) Shale numbers
# ||beta||^2_HS on the first N sine modes, one normalisation for both pairs (results/glue_corner.txt, code/glue.py).
eps = 0.1
d = np.load('figures/bessel_data.npz'); B = d['B']; nh = 128
mm = np.arange(1, nh + 1)
MA = (mm[:, None]*mm[None, :])*B[:nh, :nh]
G = 2048; th = 2*np.pi*(np.arange(G) + 0.5)/G
vv = eps + (1 - eps)*th/(2*np.pi); P = 2*np.pi*(vv**2 - eps**2)/(1 - eps**2)
with np.errstate(divide='ignore', invalid='ignore'):
    L = np.log(np.abs(np.sin((P[:, None] - P[None, :])/2)/np.sin((th[:, None] - th[None, :])/2)))
np.fill_diagonal(L, np.log(2*vv/(1 + eps)))
Lh = np.fft.fft2(L)/G**2; k = np.fft.fftfreq(G, 1/G)
D = np.abs(k)[:, None]*np.abs(k)[None, :]*np.abs(Lh)**2
Dp = D[1:nh + 1, 1:nh + 1] + D[1:nh + 1, :][:, [(-n) % G for n in range(1, nh + 1)]]
MB = (mm[:, None]*mm[None, :])*Dp
rows = [l.split() for l in open('results/glue_corner.txt')]
hs = {e: [(int(r[3]), float(r[5].split('=')[1]), float(r[6].split('=')[1])) for r in rows if r[1] == e] for e in ('0.1', '0.3')}

fig, (h0, h1, h2) = ss.subplots(1, 3, width=W, height=2.6, gridspec_kw={'width_ratios': [1, 1, 1.05]})
norm = LogNorm(vmin=1e-3, vmax=2)
MA = MA/MA[0, 0]; MB = MB/MB[0, 0]
print('hs: diag(128)/diag(1): JK-Js %.2e, Js-Jv %.2e' % (MA[-1, -1], MB[-1, -1]))
edges = np.arange(1, nh + 2) - 0.5
for ax, M, ttl in ((h0, MA, r'(a) $J_K$ vs $J_s$: equivalent'), (h1, MB, r'(b) $J_s$ vs $J_v$: the corner')):
    mesh = ax.pcolormesh(edges, edges, np.clip(M, 1e-12, None), cmap=ss.SEQ, norm=norm, rasterized=True)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_aspect('equal'); ax.grid(False); ax.tick_params(length=0)
    ax.set_xlabel(r'mode $n$'); ax.set_title(ttl, loc='left', fontsize=TS)
h0.set_ylabel(r'mode $m$')
cax = h1.inset_axes([1.05, 0.0, 0.05, 1.0]); cb = fig.colorbar(mesh, cax=cax)
cb.set_label('mass per log-cell,\nrelative to $m=n=1$', fontsize=8); cb.ax.tick_params(labelsize=8); cb.outline.set_visible(False)
h0.text(0.97, 0.95, r'$mn|\beta_{mn}|^2$', transform=h0.transAxes, ha='right', va='top', fontsize=8, color=INK)
h1.text(0.97, 0.95, r'$mn\cdot|m||n||\hat L_{mn}|^2$', transform=h1.transAxes, ha='right', va='top', fontsize=8, color='white')
for e, ls in (('0.1', '-'), ('0.3', (0, (3, 1.5)))):
    N = np.array([r[0] for r in hs[e]]); a = np.array([r[1] for r in hs[e]]); c = np.array([r[2] for r in hs[e]])
    h2.plot(N, c, color=INK, lw=1.8, ls=ls, marker='o', ms=3.2, label=rf'$J_s$ vs $J_v$, $\varepsilon={e}$')
    h2.plot(N, a, color=BL, lw=1.8, ls=ls, marker='o', ms=3.2,
             label=rf'$J_K$ vs $J_s$, $\varepsilon={e}$')
h2.set_xscale('log', base=2); h2.set_xticks([32, 64, 128, 256, 512], ['32', '64', '128', '256', '512'])
h2.set_xlabel(r'sine modes kept, $M$'); h2.set_ylabel(r'$\|\beta\|_{\mathrm{HS}}^2$ on $M$ modes')
h2.set_ylim(-0.01, 0.30)
from matplotlib.lines import Line2D
h2.legend([Line2D([], [], color=REF, lw=1.6, ls='-'), Line2D([], [], color=REF, lw=1.6, ls=(0, (3, 1.5)))], [r'$\varepsilon=0.1$', r'$\varepsilon=0.3$'], loc='upper left', fontsize=8, handlelength=2.2, borderaxespad=0.2)
h2.text(512, 0.16, '$J_s$ vs $J_v$, $\\varepsilon=0.1$:\n+0.018 per doubling', fontsize=8, color=INK, ha='right', va='top')
h2.text(512, 0.075, '$J_s$ vs $J_v$, $\\varepsilon=0.3$', fontsize=8, color=INK, ha='right', va='bottom')
h2.text(512, 0.016, '$J_K$ vs $J_s$: flat (summable)', fontsize=8, color=BL, ha='right', va='bottom')
h2.set_title(r'(c) the Shale sum vs $M$', loc='left', fontsize=TS)
ss.save(fig, 'figures/manuscripts/paper/fig_hs.pdf')
