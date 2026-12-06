"""fig_spike, fig_flow and fig_shapes as printed in [companion paper]. Same data as figures/make_figures2.py;
figure text only changed ("eps side" -> "cut side"; legends without lemma numbers; W -> \\mathcal{W}).
Run from anywhere:  python figures/manuscripts/companion/make_fig_extra.py  -> figures/manuscripts/companion/fig_*.pdf"""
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

eps = 0.1
import matplotlib.transforms as mtr

# =====================================================================  fig_spike
# (a) exact images of an even Gaussian of width h in phi (clock) and in psi (J_s), drawn in J_s's coordinate psi near
# the glue point; maps from Figure 4: psi = 2pi (v^2-eps^2)/(1-eps^2), phi = 2pi (v-eps)/(1-eps).
# (b) even-mollifier bounds against eps; Gaussian lambda_+ from results/jk_phismear_predict.txt; shapes from the shape-test analysis.
fig, (s0, s1, ins) = ss.subplots(1, 3, width=W, height=2.45, gridspec_kw={'width_ratios': [1.25, 1, 0.5]})
h = 0.5
def psi_of_phi(ph):   # phi measured from the glue point, positive = cut side, negative = corner side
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
s0.text(0.12, -0.8, r'point mass $m=-\mathcal{W}\ell/(8\pi^2\kappa)$' + '\n' + r'$=-0.31$ at $\varepsilon=0.1$', fontsize=6.5, color=BL, va='bottom', ha='left')
s0.axhline(0, color=REF, lw=0.8)
s0.text(1.45, 3.0, r'cut side ($v\to\varepsilon$)' + '\n' + r'clock weight $\pi/(1+\varepsilon)$', fontsize=6.4, color=INK, ha='center')
s0.text(-1.25, 3.75, r'corner side ($v\to1$)' + '\n' + 'clock weight 0', fontsize=6.4, color=INK, ha='center')
s0.set_xlim(-2.2, 2.2); s0.set_ylim(-0.95, 4.7)
s0.text(0.1, 4.3, r'peak $\propto(1+\varepsilon)/(2\varepsilon)$', fontsize=6.3, color=OR)
s0.set_xlabel(r'$\psi$ from the glue point ($J_s$ coordinate)'); s0.set_ylabel(r'mollifier density in $\psi$')
s0.legend(loc='center right', bbox_to_anchor=(1.0, 0.45), fontsize=6.2, handlelength=1.6, borderaxespad=0.2)
s0.set_title(rf'(a) one mollifier, two coordinates ($h={h}$)', loc='left', fontsize=TS)
r = np.logspace(np.log10(1/0.95), np.log10(1/0.02), 300); e_ = 1/r
lo = r*np.log(r)/(2*(r - 1)); hi = r*np.log(r)/(4*(r - 1)) + r*np.log((1 + r)/2)/(2*(r - 1))
s1.fill_between(e_, lo, hi, color=OR, alpha=0.16, lw=0, label='range for all even mollifiers')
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
ss.save(fig, 'figures/manuscripts/companion/fig_spike.pdf')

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
f0.text(1.1, 0.42, r'cut side: leaves $p$' + '\nin finite time', fontsize=6.3, color=INK, va='bottom')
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
ss.save(fig, 'figures/manuscripts/companion/fig_flow.pdf')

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
        ax.plot([0.9, 1.0], [pred, pred], ls=':', lw=0.9, marker=4, markevery=[1], ms=7, color=col, transform=mtr.blended_transform_factory(ax.transAxes, ax.transData), clip_on=False, zorder=5, label=f'predicted: {s} $-$ A' if e == 0.3 else None)
        hq = [h_ for h_ in Pp[s][:, 0] if h_ in Pp['A'][:, 0] and Pp[s][Pp[s][:, 0] == h_][0, 2] and Pp['A'][Pp['A'][:, 0] == h_][0, 2]]
        dq = [Pp[s][Pp[s][:, 0] == h_][0, 1] - Pp['A'][Pp['A'][:, 0] == h_][0, 1] for h_ in hq]
        ax.plot(hq, dq, color=pcol, lw=1.0, ls=ls_, label=f'$\\psi$: {s} $-$ A' if e == 0.3 else None)
    ax.axhline(0, color=REF, lw=0.8)
    ax.set_xscale('log'); ax.invert_xaxis(); ax.set_xlabel(r'smearing width $h$')
    ax.set_title(rf'{ttl} $\varepsilon={e}$', loc='left', fontsize=TS)
axs[0].set_ylabel('difference of kinetic constants')
hl_, ll_ = axs[0].get_legend_handles_labels(); fig.legend(hl_, ll_, loc='outside lower center', fontsize=6.4, ncol=6, handlelength=2.0, columnspacing=1.0, frameon=False)
ss.save(fig, 'figures/manuscripts/companion/fig_shapes.pdf')
print('wrote companion/figures: fig_spike, fig_flow, fig_shapes')
