"""Matplotlib figures: fig_glue, fig_bessel for [main paper], fig_weights for [companion paper] (style: figures/plot_style.py, vendored).
Colour meanings, fixed across figures: blue = corner focusing Xi / J_K; orange = the clock C; green = the flat s-vacuum J_s;
grey = references and the v3 side.  Text width of the article (a4, 2.5 cm margins) = 6.30 in.
  fig_glue.pdf      glued circle (schematic) and the map theta -> phi(theta) of Theorem A with its one-sided slopes
  fig_bessel.pdf    Theorem 11 numerics: |beta_mn|sqrt(mn)(m+n) along rays, partial HS sums (data: bessel_data.npz)
  fig_weights.pdf   kinetic weights of Xi and of the clock in v; the clock's weight a(phi) on the circle
Every plotted number is computed here or in bessel_data.py; nothing is typed in by hand except values quoted in the
paper and marked as such (the referee's S_1200 and the Dirichlet-sine value)."""
import os
import sys, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)   # all paths below are relative to the release root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import plot_style as ss   # vendored copy in figures/
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Arc
ss.use('tmlr', base_size=8.5); W = 6.30
BL, OR, GR, INK, REF = ss.COLORS['blue'], ss.COLORS['orange'], ss.COLORS['green'], ss.INK, ss.REF
plt.rcParams['mathtext.fontset'] = 'dejavusans'
eps = 0.1

# ---------------------------------------------------------------- fig_glue
fig, (a0, a1) = ss.subplots(1, 2, width=W, height=2.45, gridspec_kw={'width_ratios': [1.05, 1]})
a0.set_axis_off(); a0.set_xlim(-0.05, 2.75); a0.set_ylim(-1.15, 1.15); a0.set_aspect('equal')
# interval
a0.plot([0.05, 0.95], [0.55, 0.55], color=INK, lw=1.6)
for x0, lab in ((0.05, r'$v=\varepsilon$' + '\nouter cut'), (0.95, r'$v=1$' + '\ncorner')):
    a0.plot(x0, 0.55, 'o', ms=5, color=INK, mec=INK, mew=1.2)
    a0.text(x0, 0.30, lab, ha='center', va='top', fontsize=7.2, color=INK)
a0.text(0.5, 0.72, r'interval $[\varepsilon,1]$', ha='center', fontsize=7.5, color='black')
a0.add_patch(FancyArrowPatch((1.05, 0.55), (1.35, 0.2), arrowstyle='-|>', mutation_scale=9, color=REF, lw=1,
                             connectionstyle='arc3,rad=-0.25'))
a0.text(1.16, 0.62, 'identify\nend points', fontsize=6.8, color=INK, ha='left')
# circle
cx, cy, R = 1.85, -0.25, 0.42
th = np.linspace(0, 2*np.pi, 300); a0.plot(cx + R*np.cos(th), cy + R*np.sin(th), color=INK, lw=1.6)
a0.plot(cx + R, cy, 'o', ms=6, color='black')
a0.text(cx + R + 0.07, cy, r'$p$ (glue point)', fontsize=7.2, va='center', color='black')
a0.text(cx + R*np.cos(0.5) + 0.04, cy + R*np.sin(0.5) + 0.05, r'$\theta=0^+$ ($v=\varepsilon$ side)', fontsize=6.4, color=INK, va='bottom')
a0.text(cx + R*np.cos(-0.5) + 0.04, cy + R*np.sin(-0.5) - 0.05, r'$\theta=2\pi^-$ ($v=1$ side)', fontsize=6.4, color=INK, va='top')
a0.annotate('', xy=(cx + R*np.cos(1.0), cy + R*np.sin(1.0)), xytext=(cx + R*np.cos(0.5), cy + R*np.sin(0.5)),
            arrowprops=dict(arrowstyle='-|>', color=REF, lw=0.8, mutation_scale=7))
a0.text(cx, cy, r'$\theta\in[0,2\pi)$', ha='center', va='center', fontsize=7.2, color=INK)
a0.text(1.15, -0.95, 'a circle for the radiation data;\nnot a claim about the spacetime', fontsize=6.6,
        color=INK, style='italic', ha='center')
a0.set_title('(a) the glued circle', loc='left', fontsize=8.5)
# map phi(theta) of Theorem A
ell_v = 1 - eps; th = np.linspace(0, 2*np.pi, 400); v = eps + ell_v*th/(2*np.pi)
phi = 2*np.pi*(v**2 - eps**2)/(1 - eps**2)
a1.plot(th, th, color=REF, lw=1, ls=(0, (3, 2)), label=r'identity')
a1.plot(th, phi, color=GR, lw=2, label=r'$\phi(\theta)$ (flat in $s$, $J_s$)')
al, be = 2*eps/(1 + eps), 2/(1 + eps)
t0 = np.linspace(0, 2.0, 2); a1.plot(t0, al*t0, color=INK, lw=0.9, ls=':')
t1 = np.linspace(2*np.pi - 1.6, 2*np.pi, 2); a1.plot(t1, 2*np.pi + be*(t1 - 2*np.pi), color=INK, lw=0.9, ls=':')
a1.annotate(r'$\alpha=2\varepsilon/(1+\varepsilon)=%.3f$' % al, (1.2, 1.2*al), xytext=(2*np.pi - 0.1, 0.55), textcoords='data', fontsize=7.2, color=INK, ha='right', va='center', arrowprops=dict(arrowstyle='-', color=REF, lw=0.6, shrinkB=1))
a1.annotate(r'$\beta=2/(1+\varepsilon)=%.3f$' % be, (2*np.pi - 0.6, 2*np.pi - 0.6*be), xytext=(2*np.pi - 0.1, 1.05), textcoords='data', fontsize=7.2, color=INK, ha='right', va='center', arrowprops=dict(arrowstyle='-', color=REF, lw=0.6, shrinkB=1))
a1.text(0.15, 3.55, r'$\alpha/\beta=\varepsilon=%.1f\neq1$' % eps, fontsize=8, color='black')
a1.set_xticks([0, np.pi, 2*np.pi], ['0', r'$\pi$', r'$2\pi$']); a1.set_yticks([0, np.pi, 2*np.pi], ['0', r'$\pi$', r'$2\pi$'])
a1.set_xlabel(r'$\theta$ (flat in $v$)'); a1.set_ylabel(r'$\phi$ (flat in $s=v^2$)')
a1.set_xlim(0, 2*np.pi); a1.set_ylim(0, 2*np.pi); a1.set_aspect('equal')
a1.legend(loc='upper left', bbox_to_anchor=(0.0, 0.90), fontsize=6.6, handlelength=1.6, borderaxespad=0.2)
a1.set_title(r'(b) $s=v^2$ on the circle, $\varepsilon=%.1f$' % eps, loc='left', fontsize=8.5)
ss.save(fig, 'figures/fig_glue.pdf')

# ---------------------------------------------------------------- fig_bessel
d = np.load('figures/bessel_data.npz'); k, q, B, SM = d['k'], d['q'], d['B'], d['SM']; Mm = len(k); m = np.arange(1, Mm + 1)
fig, (b0, b1) = ss.subplots(1, 2, width=W, height=2.3)
Bm = np.sqrt(B)                                   # |beta_mn|
for r_, col, lab in ((1, BL, r'$n=m$'), (2, '#6fa8dc', r'$n=2m$'), (10, '#b9d3ec', r'$n=10m$')):
    mi = np.arange(1, Mm//r_ + 1); ni = r_*mi
    prod = Bm[mi - 1, ni - 1]*np.sqrt(mi*ni)*(mi + ni)
    b0.plot(mi + ni, prod, color=col, lw=1.8, label=lab)
b0.plot(2*m[-1], Bm[-1, -1]*m[-1]*2*m[-1], 'o', ms=4, color=BL, mec='white', mew=0.8, zorder=3)
b0.annotate(f'{Bm[-1, -1]*m[-1]*2*m[-1]:.4f} at $m=n={Mm}$\n(0.6206 at 2000, independent AI run)', (2*m[-1], Bm[-1, -1]*m[-1]*2*m[-1]),
            xytext=(-4, 7), textcoords='offset points', ha='right', fontsize=6.3, color=INK)
b0.set_xscale('log'); b0.set_ylim(0, 0.8); b0.set_xlabel(r'$m+n$'); b0.set_ylabel(r'$|\beta_{mn}|\sqrt{mn}\,(m+n)$')
b0.legend(loc='lower right', fontsize=6.3, handlelength=1.5, borderaxespad=0.2, title='along', title_fontsize=6.3)
b0.set_title(r'(a) the shape of the bound in the proof', loc='left', fontsize=8.5)
b1.plot(m, SM*1e3, color=BL, lw=1.8, label=r'$S_M$, this run')
b1.axhline(5.8538, color=REF, lw=1, ls=(0, (3, 2)), label=r'AI referee, $M=1200$')
b1.set_xscale('log'); b1.set_ylim(0, 6.6); b1.set_xlabel(r'cutoff $M$'); b1.set_ylabel(r'$10^3\,S_M$')
b1.legend(loc='lower right', fontsize=6.3, handlelength=1.5, borderaxespad=0.2)
b1.text(1.2, 6.15, f'$S_{{{Mm}}}={SM[-1]:.7f}$', fontsize=7, color='black')
b1.set_title(r'(b) partial sums $S_M$', loc='left', fontsize=8.5)
ss.save(fig, 'figures/fig_bessel.pdf')

# ---------------------------------------------------------------- fig_weights
fig, (c0, c1) = ss.subplots(1, 2, width=W, height=2.3)
v = np.linspace(eps, 1, 500)
c0.plot(v, 1/v, color=BL, lw=2, label=r'corner focusing $\Xi_y(1)$: $1/v$')
c0.plot(v, (1 - v)/v, color=OR, lw=2, label=r'clock $C$: $(1-v)/v$')
c0.plot(1, 1, 'o', ms=4.5, color=BL, mec='white', mew=0.9)
c0.annotate('$1$ at the corner', (1, 1), xytext=(-62, 14), textcoords='offset points', fontsize=6.8, color=INK,
            arrowprops=dict(arrowstyle='-', color=REF, lw=0.6))
c0.annotate(r'$\to0$ at the corner', (0.985, 0.05), xytext=(-78, -2), textcoords='offset points', fontsize=6.8, color=INK,
            arrowprops=dict(arrowstyle='-', color=REF, lw=0.6))
c0.set_yscale('log'); c0.set_ylim(0.03, 12); c0.set_xlim(eps - 0.03, 1.04)
c0.set_xlabel(r'$v$  (outer cut $v=\varepsilon$, corner $v=1$)'); c0.set_ylabel(r"weight of $x'^2$ (log scale)")
c0.legend(loc='upper right', fontsize=6.8, handlelength=1.6)
c0.set_title(r'(a) kinetic weights in $v$, $\varepsilon=%.1f$' % eps, loc='left', fontsize=8.5)
ph = np.linspace(0, 2*np.pi, 800)[1:-1]; vv = eps + (1 - eps)*ph/(2*np.pi)
aphi = np.pi*(1 - vv)/(2*vv*(1 - eps))
c1.plot(ph, aphi, color=OR, lw=2, label=r'$a(\varphi)=\dfrac{\pi(1-v)}{2v(1-\varepsilon)}$')
c1.plot(0, np.pi/(2*eps), 'o', ms=5, color=OR, mec=OR, mew=1.2, zorder=3)
c1.plot(2*np.pi, 0, 'o', ms=5, color='white', mec=OR, mew=1.2, zorder=3)
c1.plot([0, 0], [0, np.pi/(2*eps)], color=REF, lw=0.8, ls=':')
c1.text(0.18, np.pi/(2*eps), r'$a(0^+)=\pi/(2\varepsilon)=%.2f$' % (np.pi/(2*eps)), fontsize=7, color=INK, va='center')
c1.text(2*np.pi - 0.12, 1.6, r'$a(2\pi^-)=0$', fontsize=7, color=INK, ha='right')
c1.annotate('jump at the glue point $p$\n($\\varphi=0\\equiv2\\pi$)', (0.02, 8.0), xytext=(1.6, 11.5),
            textcoords='data', fontsize=6.8, color=INK, arrowprops=dict(arrowstyle='-', color=REF, lw=0.6))
c1.set_xticks([0, np.pi, 2*np.pi], ['0', r'$\pi$', r'$2\pi$']); c1.set_xlim(-0.15, 2*np.pi + 0.15); c1.set_ylim(-0.6, 17)
c1.set_xlabel(r'$\varphi=2\pi(v-\varepsilon)/(1-\varepsilon)$'); c1.set_ylabel(r'$a(\varphi)$')
c1.legend(loc='upper right', fontsize=7, handlelength=1.6)
c1.set_title(r"(b) the clock's weight on the glued circle", loc='left', fontsize=8.5)
ss.save(fig, 'figures/fig_weights.pdf')
print('wrote fig_glue.pdf, fig_bessel.pdf, fig_weights.pdf')
