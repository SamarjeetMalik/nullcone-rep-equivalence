"""Second set of matplotlib figures: fig_hs for [main paper], the others for [companion paper]. Same style and colour meanings as
make_figures.py: blue = Xi / J_K, orange = the clock, green = J_s, grey = references and v3.
Run from anywhere:  python figures/make_figures2.py (paths are resolved from the release root)
  fig_hs.pdf       Hilbert-Schmidt fingerprint: J_K vs J_s (Lemma 10, exact) against J_s vs J_v (Theorem 7's density)
  fig_ck.pdf       the J_K point-split constant c_K under each regulator, with Lemma L's interval
  fig_spike.pdf    why phi-smearing shifts c_K: the lopsided mollifier at the glue point; lambda_+ against eps
  fig_pswitch.pdf  where boundedness switches: weights |sin(phi/2)|^p
  fig_flow.pdf     the clock's linearised flow on the circle (one-way shift)
  fig_shapes.pdf   the non-Gaussian shape test (appendix)
Data sources are named next to each block. Hand-entered numbers are quoted from [companion paper] and marked SRC."""
import os
import sys, glob, re, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)   # all paths below are relative to the release root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import plot_style as ss   # vendored copy in figures/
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
# (a) Lemma 10, exact Bessel modes (figures/bessel_data.npz, |beta_mn|^2).  (b) Theorem 7's density |m||n||L_mn|^2 for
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

fig, (h0, h1, h2) = ss.subplots(1, 3, width=W, height=2.35, gridspec_kw={'width_ratios': [1, 1, 1.05]})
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
cb.set_label('mass per log-cell,\nrelative to $m=n=1$', fontsize=6.8); cb.ax.tick_params(labelsize=6.5); cb.outline.set_visible(False)
h0.text(0.97, 0.95, r'$mn|\beta_{mn}|^2$', transform=h0.transAxes, ha='right', va='top', fontsize=6.8, color=INK)
h1.text(0.97, 0.95, r'$mn\cdot|m||n||\hat L_{mn}|^2$', transform=h1.transAxes, ha='right', va='top', fontsize=6.8, color='white')
for e, ls in (('0.1', '-'), ('0.3', (0, (3, 1.5)))):
    N = np.array([r[0] for r in hs[e]]); a = np.array([r[1] for r in hs[e]]); c = np.array([r[2] for r in hs[e]])
    h2.plot(N, c, color=INK, lw=1.8, ls=ls, marker='o', ms=3.2, label=rf'$J_s$ vs $J_v$, $\varepsilon={e}$')
    h2.plot(N, a, color=BL, lw=1.8, ls=ls, marker='o', ms=3.2,
             label=rf'$J_K$ vs $J_s$, $\varepsilon={e}$')
h2.set_xscale('log', base=2); h2.set_xticks([32, 64, 128, 256, 512], ['32', '64', '128', '256', '512'])
h2.set_xlabel(r'sine modes kept, $N$'); h2.set_ylabel(r'$\|\beta\|_{\mathrm{HS}}^2$ on $N$ modes')
h2.set_ylim(-0.01, 0.30)
from matplotlib.lines import Line2D
h2.legend([Line2D([], [], color=REF, lw=1.6, ls='-'), Line2D([], [], color=REF, lw=1.6, ls=(0, (3, 1.5)))], [r'$\varepsilon=0.1$', r'$\varepsilon=0.3$'], loc='upper left', fontsize=6.4, handlelength=2.2, borderaxespad=0.2)
h2.text(512, 0.16, '$J_s$ vs $J_v$, $\\varepsilon=0.1$:\n+0.018 per doubling', fontsize=6.4, color=INK, ha='right', va='top')
h2.text(512, 0.075, '$J_s$ vs $J_v$, $\\varepsilon=0.3$', fontsize=6.4, color=INK, ha='right', va='bottom')
h2.text(512, 0.016, '$J_K$ vs $J_s$: flat (summable)', fontsize=6.4, color=BL, ha='right', va='bottom')
h2.set_title(r'(c) the Shale sum vs $N$', loc='left', fontsize=TS)
ss.save(fig, 'figures/fig_hs.pdf')

# =====================================================================  fig_ck
# kinetic constants + potential constants; SRC: [companion paper] (psi sharp cutoff 0.525-0.534, Gaussian all
# estimators 0.52-0.57, Legendre 0.166, c_pot -0.252), [companion paper] (eps=0.1 phi Gaussian -0.38..-0.43;
# eps=0.3 psi 0.0286-0.0299, c_pot -0.013007), §3a Lemma L intervals; shape runs re-extrapolated here (§4b estimators).
cpot = {0.1: -0.251952, 0.3: -0.013007}
rowsck = {0.1: [], 0.3: []}
def add(e, grp, lab, lo, hi, col, kind='kin'):
    off = cpot[e] if kind == 'kin' else 0.0
    rowsck[e].append((grp, lab, lo + off, hi + off, col))
add(0.1, 'psi', 'sharp cutoff', 0.525, 0.534, GR); add(0.1, 'psi', 'Gaussian (§4)', 0.52, 0.57, GR)
add(0.3, 'psi', 'Gaussian (§4)', 0.0286, 0.0299, GR)
for e in (0.1, 0.3):
    for coord, grp, col in (('psi', 'psi', GR), ('phi', 'phi', OR)):
        S = load_shapes(glob.glob(f'results/jk_shapes_{coord}_eps{e}_M*.txt')[0])
        for s in ('Gauss', 'A', 'B', 'C'):
            hc = S[s][S[s][:, 2] == 1][:, :2]; est = estimates(hc)
            if coord == 'phi' and s == 'Gauss' and e == 0.1: add(e, 'phi', 'Gaussian (§4)', -0.43, -0.38, col)
            add(e, grp, ('Gaussian' if s == 'Gauss' else f'shape {s}') + ' (§4b)', est.min(), est.max(), col)
add(0.1, 'leg', 'Legendre basis in $v$', 0.166, 0.166, REF)
LL = {0.1: (-0.70, -0.37), 0.3: (-0.0184, -0.0084)}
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
    ax.text(0.5*(LL[e][0] + LL[e][1]), 0.012, 'Lemma L range\n(even, in $\\varphi$)', transform=mtr.blended_transform_factory(ax.transData, ax.transAxes), fontsize=6.2, color=OR, ha='center', va='bottom')
axs[0].set_xlim(-0.88, 0.42); axs[1].set_xlim(-0.022, 0.021)
ss.save(fig, 'figures/fig_ck.pdf')

# =====================================================================  fig_spike
# (a) exact images of an even Gaussian of width h in phi (clock) and in psi (J_s), drawn in J_s's coordinate psi near
# the glue point; maps from Figure 4: psi = 2pi (v^2-eps^2)/(1-eps^2), phi = 2pi (v-eps)/(1-eps).
# (b) Lemma L bounds (§3a) against eps; Gaussian lambda_+ from results/jk_phismear_predict.txt; shapes from §4b.
fig, (s0, s1, ins) = ss.subplots(1, 3, width=W, height=2.45, gridspec_kw={'width_ratios': [1.25, 1, 0.5]})
h = 0.5
def psi_of_phi(ph):   # phi measured from the glue point, positive = eps side, negative = corner side
    v = np.where(ph >= 0, eps + (1 - eps)*ph/(2*np.pi), 1 + (1 - eps)*ph/(2*np.pi))
    ps = 2*np.pi*(v**2 - eps**2)/(1 - eps**2)
    return np.where(ph >= 0, ps, ps - 2*np.pi)
ph = np.linspace(-4*h, 4*h, 4001); rho = np.exp(-ph**2/(2*h**2))/np.sqrt(2*np.pi)/h
ps = psi_of_phi(ph); dps = np.gradient(ps, ph); rho_psi = rho/dps
x = np.linspace(-2.2, 2.2, 2001); rho_sym = np.exp(-x**2/(2*h**2))/np.sqrt(2*np.pi)/h
s0.fill_between(x, 0, rho_sym, color=GR, alpha=0.18, lw=0)
s0.plot(x, rho_sym, color=GR, lw=1.8, label=r'Gaussian in $\psi$: symmetric')
s0.plot(ps, rho_psi, color=OR, lw=2.0, label=r'Gaussian in $\varphi$, seen in $\psi$')
s0.annotate('', xy=(0, -0.75), xytext=(0, 0.0), arrowprops=dict(arrowstyle='-|>', color=BL, lw=2.2, mutation_scale=10))
s0.text(0.12, -0.8, r'point mass $m=-W\ell/(8\pi^2\kappa)$' + '\n' + r'$=-0.31$ at $\varepsilon=0.1$', fontsize=6.5, color=BL, va='bottom', ha='left')
s0.axhline(0, color=REF, lw=0.8)
s0.text(1.45, 3.0, r'$\varepsilon$ side ($v\to\varepsilon$)' + '\n' + r'clock weight $\pi/(1+\varepsilon)$', fontsize=6.4, color=INK, ha='center')
s0.text(-1.25, 3.75, r'corner side ($v\to1$)' + '\n' + 'clock weight 0', fontsize=6.4, color=INK, ha='center')
s0.set_xlim(-2.2, 2.2); s0.set_ylim(-0.95, 4.7)
s0.text(0.1, 4.3, r'peak $\propto(1+\varepsilon)/(2\varepsilon)$', fontsize=6.3, color=OR)
s0.set_xlabel(r'$\psi$ from the glue point ($J_s$ coordinate)'); s0.set_ylabel(r'mollifier density in $\psi$')
s0.legend(loc='center right', bbox_to_anchor=(1.0, 0.45), fontsize=6.2, handlelength=1.6, borderaxespad=0.2)
s0.set_title(rf'(a) one mollifier, two coordinates ($h={h}$)', loc='left', fontsize=TS)
r = np.logspace(np.log10(1/0.95), np.log10(1/0.02), 300); e_ = 1/r
lo = r*np.log(r)/(2*(r - 1)); hi = r*np.log(r)/(4*(r - 1)) + r*np.log((1 + r)/2)/(2*(r - 1))
s1.fill_between(e_, lo, hi, color=OR, alpha=0.16, lw=0, label='Lemma L: all even mollifiers')
s1.plot(e_, lo, color=OR, lw=0.8); s1.plot(e_, hi, color=OR, lw=0.8)
s1.axhline(0.5, color=REF, lw=1, ls=(0, (3, 2)), label=r'$\lambda_+=\frac{1}{2}$: no shift')
for e in (0.1, 0.3):
    s1.plot(e, LAM[e]['Gauss'], 'o', ms=7, mfc='none', mec=INK, mew=1.0, zorder=5, label='Gaussian' if e == 0.1 else None)
    for s, mk in (('A', 's'), ('B', '^'), ('C', 'v')):
        s1.plot(e, LAM[e][s], mk, ms=4.6, color=OR, mec='white', mew=0.5, zorder=4, label=f'shape {s}' if e == 0.1 else None)
s1.set_xscale('log'); s1.invert_xaxis(); s1.set_xlabel(r'$\varepsilon$'); s1.set_ylabel(r'$\lambda_+$')
s1.set_xticks([0.5, 0.2, 0.1, 0.05, 0.02], ['0.5', '0.2', '0.1', '0.05', '0.02'])
s1.legend(loc='upper left', fontsize=6.0, handlelength=1.5, borderaxespad=0.2)
s1.set_title(r'(b) $\lambda_+$ for even mollifiers', loc='left', fontsize=TS)
for e, dx, col_ in ((0.1, -0.12, INK), (0.3, 0.12, REF)):
    r_ = 1/e; lo_ = r_*np.log(r_)/(2*(r_ - 1)); hi_ = r_*np.log(r_)/(4*(r_ - 1)) + r_*np.log((1 + r_)/2)/(2*(r_ - 1))
    for k_, (s, mk) in enumerate((('Gauss', 'o'), ('A', 's'), ('B', '^'), ('C', 'v'))):
        ins.plot(k_ + dx, (LAM[e][s] - lo_)/(hi_ - lo_), mk, ms=4.2, mfc=((INK if s == 'Gauss' else OR) if e == 0.1 else 'white'), mec=(INK if s == 'Gauss' else OR), mew=0.9)
ins.axhspan(0, 1, color=OR, alpha=0.12, lw=0); ins.set_ylim(-0.05, 1.05); ins.set_xlim(-0.6, 3.6); ins.set_yticks([0, 0.5, 1], ['lower\nlimit', '', 'upper\nlimit'], fontsize=6.4)
ins.set_xticks(range(4), ['Gauss', 'A', 'B', 'C'], fontsize=6.4); ins.tick_params(length=0, pad=2); ins.grid(axis='x', visible=False)
ins.set_title('(c) in the band', loc='left', fontsize=TS)
ins.text(0.5, 0.42, 'filled: $\\varepsilon=0.1$\nopen: $\\varepsilon=0.3$', transform=ins.transAxes, ha='center', va='center', fontsize=6.2, color=INK)
ss.save(fig, 'figures/fig_spike.pdf')

# =====================================================================  fig_pswitch
# SRC: results/clock_glue_powers.txt (code/clock_glue_powers.py, exact squeezed minimisation, N = 50..800).
Ns = np.array([50, 100, 200, 400, 800]); pw = {}
for line in open('results/clock_glue_powers.txt'):
    m = re.match(r'p=([\d.]+) bound=(\S+) (.*)', line)
    if m: pw[float(m.group(1))] = (float(m.group(2)), np.array([float(t) for t in m.group(3).split()]))
fig, (p0, p1, p2) = ss.subplots(1, 3, width=W, height=2.35, gridspec_kw={'width_ratios': [1, 1.15, 1]})
phg = np.linspace(-np.pi, np.pi, 801)
cols = {0.5: '#b8332a', 0.75: OR, 1.0: INK, 1.5: '#6fa8dc', 2.0: BL, 3.0: '#1c4e80'}
for p, c in cols.items():
    p0.plot(phg, np.abs(np.sin(phg/2))**p, color=c, lw=1.5, label=f'$p={p:g}$')
p0.set_xlim(-np.pi, np.pi); p0.set_xticks([-np.pi, 0, np.pi], [r'$-\pi$', r'$0$ (glue)', r'$\pi$'])
p0.set_ylim(0, 1.05); p0.set_xlabel(r'$\varphi$'); p0.set_ylabel(r'weight $a(\varphi)$')
p0.set_title(r'(a) weights $|\sin(\varphi/2)|^p$', loc='left', fontsize=TS)
p0.legend(loc='upper center', ncol=3, fontsize=6.4, handlelength=0.9, borderaxespad=0.1, columnspacing=0.5, handletextpad=0.3, bbox_to_anchor=(0.5, 1.0))
p0.set_ylim(0, 1.62); p0.set_yticks([0, 0.5, 1.0])
for p, c in cols.items():
    bnd, E = pw[p]
    if p > 1: continue
    p1.plot(Ns, E, color=c, lw=1.8, marker='o', ms=3.2)
    txt = {0.5: r'$p=0.5$: $\sim -N^{1/2}$', 0.75: r'$p=0.75$: $\sim -N^{1/4}$', 1.0: r'$p=1$: $\sim -\ln N$', 1.5: '', 2.0: '', 3.0: ''}[p]
    if txt: p1.text(930, E[-1], txt, fontsize=6.4, color=c, va='center')
p1.set_xscale('log', base=2); p1.set_xticks(Ns, [str(n) for n in Ns]); p1.set_xlim(42, 3300)
p1.set_xlabel(r'mode cutoff $N$'); p1.set_ylabel(r'minimum energy $E_N$')
p1.set_title(r'(b) $p\leq1$: unbounded', loc='left', fontsize=TS)
for p in (1.5, 2.0, 3.0):
    bnd, E = pw[p]; p2.plot(Ns, E, color=cols[p], lw=1.3, marker='o', ms=3.0, label=f'$p={p:g}$')
    p2.axhline(bnd, color=cols[p], lw=0.9, ls=(0, (3, 2)))
    p2.plot(1250, bnd, marker=4, ms=6, color=cols[p], clip_on=False, zorder=5)
p2.set_xscale('log', base=2); p2.set_xticks(Ns, [str(n) for n in Ns]); p2.set_ylim(-0.0036, 0.0011); p2.set_xlim(42, 1150); p2.set_ylabel(r'$E_N$', labelpad=1)
p2.set_xlabel(r'mode cutoff $N$'); p2.legend(loc='center right', fontsize=6.0, handlelength=1.4, borderaxespad=0.2)
p2.text(46, 0.00022, 'dashes and \u25c0: the\nFewster\u2013Hollands bound', fontsize=6.2, color=INK, va='bottom')
p2.set_title(r'(c) $p>1$: bounded', loc='left', fontsize=TS)
ss.save(fig, 'figures/fig_pswitch.pdf')

# =====================================================================  fig_flow
# The clock's linearised flow phi' = a(phi), a(phi) = pi(1-v)/(2v(1-eps)) (Figure 9). Flow time from the glue point
# t(phi) = int_0^phi dphi'/a (finite near 0+, logarithmically infinite at 2pi-).
from scipy.integrate import cumulative_trapezoid
phf = np.linspace(1e-9, 2*np.pi - 1e-7, 400001); vf = eps + (1 - eps)*phf/(2*np.pi)
af = np.pi*(1 - vf)/(2*vf*(1 - eps)); tf = cumulative_trapezoid(1/af, phf, initial=0)
fig, (f0, f1) = ss.subplots(1, 2, width=W, height=2.6, gridspec_kw={'width_ratios': [1, 1.15]})
f0.set_aspect('equal'); f0.set_axis_off(); f0.set_xlim(-1.45, 1.75); f0.set_ylim(-1.35, 1.35)
tt = np.linspace(0, 2*np.pi, 400); f0.plot(np.cos(tt), np.sin(tt), color=REF, lw=1)
dt = 0.5; ts = np.arange(0, 12.01, dt); phs = np.interp(ts, tf, phf)
f0.scatter(np.cos(phs), np.sin(phs), s=14, color=OR, zorder=3, edgecolor='white', lw=0.5)
for a_ in (0.9, 2.6, 4.3):
    f0.add_patch(FancyArrowPatch((1.16*np.cos(a_), 1.16*np.sin(a_)), (1.16*np.cos(a_ + 0.35), 1.16*np.sin(a_ + 0.35)), arrowstyle='-|>',
                                 mutation_scale=8, color=OR, lw=1.0, connectionstyle='arc3,rad=0.12'))
f0.plot(1, 0, 'o', ms=6, color='black'); f0.text(1.08, 0.0, r'glue point $p$', fontsize=6.8, va='center')
f0.text(1.1, 0.42, r'$\varepsilon$ side: leaves $p$' + '\nin finite time', fontsize=6.3, color=INK, va='bottom')
f0.text(1.1, -0.42, 'corner side: never\nreaches $p$', fontsize=6.3, color=INK, va='top')
f0.text(0, 0, f'dots: equal time\nsteps $\\Delta t={dt}$', fontsize=6.3, color=INK, ha='center', va='center')
f0.set_title(r"(a) one orbit of $\dot\varphi=a(\varphi)$, $\kappa=1$, $\varepsilon=0.1$", loc='left', fontsize=TS)
f1.plot(phf, tf, color=OR, lw=2)
f1.set_xlim(0, 2*np.pi); f1.set_ylim(0, 14); f1.set_xticks([0, np.pi, 2*np.pi], ['0', r'$\pi$', r'$2\pi$'])
f1.axvline(2*np.pi, color=REF, lw=0.8, ls=':')
f1.text(0.25, 12.6, r'$t(\varphi)=\int_0^{\varphi}d\varphi^\prime/a$', fontsize=7.2, color='black')
f1.text(2*np.pi - 0.9, 9.0, r'$\to\infty$ like $-4\ln(2\pi-\varphi)$', fontsize=6.6, color=INK, ha='right')
f1.text(0.25, 1.2, r'near $0^+$: $t\approx 2\varepsilon\varphi/\pi$ (finite)', fontsize=6.6, color=INK)
f1.set_xlabel(r'$\varphi$ (clock coordinate)'); f1.set_ylabel('flow time from the glue point')
f1.set_title('(b) flow time: finite on one side only', loc='left', fontsize=TS)
ss.save(fig, 'figures/fig_flow.pdf')

# =====================================================================  fig_shapes (appendix)
fig, axs = ss.subplots(1, 2, width=W, height=2.45)
for ax, e, ttl in ((axs[0], 0.3, '(a)'), (axs[1], 0.1, '(b)')):
    F = load_shapes(glob.glob(f'results/jk_shapes_phi_eps{e}_M*.txt')[0]); Pp = load_shapes(glob.glob(f'results/jk_shapes_psi_eps{e}_M*.txt')[0])
    mat = -0.25*(1/e**2 - 1)*(1 - e**2)/(8*np.pi**2)*np.pi/(1 + e)
    for s, col, pcol, mk, ls_ in (('B', OR, GR, '^', '-'), ('C', '#b8332a', '#8fc79a', 'v', (0, (4, 1.5)))):
        hA = F['A'][:, 0]; hs_ = [h_ for h_ in F[s][:, 0] if h_ in hA]
        dif = np.array([F[s][F[s][:, 0] == h_][0, 1] - F['A'][F['A'][:, 0] == h_][0, 1] for h_ in hs_])
        res = np.array([bool(F[s][F[s][:, 0] == h_][0, 2] and F['A'][F['A'][:, 0] == h_][0, 2]) for h_ in hs_])
        hs_ = np.array(hs_)
        ax.plot(hs_[res], dif[res], color=col, lw=1.8, ls=ls_, marker=mk, ms=4, label=f'$\\varphi$: {s} $-$ A')
        ax.plot(hs_[~res], dif[~res], color=col, ls='none', marker=mk, ms=4, mfc='white')
        pred = mat*(LAM[e][s] - LAM[e]['A'])
        ax.axhline(pred, color=col, lw=0.9, ls=':')
        ax.plot([0.9, 1.0], [pred, pred], ls=':', lw=0.9, marker=4, markevery=[1], ms=7, color=col, transform=mtr.blended_transform_factory(ax.transAxes, ax.transData), clip_on=False, zorder=5, label=f'Lemma L: {s} $-$ A' if e == 0.3 else None)
        hq = [h_ for h_ in Pp[s][:, 0] if h_ in Pp['A'][:, 0] and Pp[s][Pp[s][:, 0] == h_][0, 2] and Pp['A'][Pp['A'][:, 0] == h_][0, 2]]
        dq = [Pp[s][Pp[s][:, 0] == h_][0, 1] - Pp['A'][Pp['A'][:, 0] == h_][0, 1] for h_ in hq]
        ax.plot(hq, dq, color=pcol, lw=1.0, ls=ls_, label=f'$\\psi$: {s} $-$ A' if e == 0.3 else None)
    ax.axhline(0, color=REF, lw=0.8)
    ax.set_xscale('log'); ax.invert_xaxis(); ax.set_xlabel(r'smearing width $h$')
    ax.set_title(rf'{ttl} $\varepsilon={e}$', loc='left', fontsize=TS)
axs[0].set_ylabel('difference of kinetic constants')
hl_, ll_ = axs[0].get_legend_handles_labels(); fig.legend(hl_, ll_, loc='outside lower center', fontsize=6.4, ncol=6, handlelength=2.0, columnspacing=1.0, frameon=False)
ss.save(fig, 'figures/fig_shapes.pdf')
print('wrote fig_hs, fig_ck, fig_spike, fig_pswitch, fig_flow, fig_shapes')
