"""
Is there a glue-point renormalisation that makes the J_v-normal-ordered clock bounded below?

Same exact test as clock_squeezed_min.py: inf over all states equal to J_v above Fourier mode N
of <:K:_v> = sum symplectic eigs(K_N) - tr(K_N Gamma_v). Finite-mode Bogoliubov => vector states.

Part A (rate law for a jump): weights a(phi) = a_plus + (a_minus - a_plus) phi/2pi, which jump
at the glue point from a_minus (corner side, phi -> 2pi) to a_plus (eps side, phi -> 0+).
Fit the slope in N and compare with (sqrt a_plus - sqrt a_minus)^2 (the Fewster-Hollands
density (sqrt a)'^2 integrated across a smoothed jump) and with other candidate laws.

Part B (modified clocks): taper the clock at the glue point in its manifestly positive
h-form, C_g = (1/4) int g(v) v(1-v) h'^2 dv, x = v h, g = smoothstep over width w (in phi)
on both sides of the glue point (g ~ 3 t^2 at the glue point). In x:
    kinetic weight   g(phi) * k0 (1-v)/(4v)
    potential        (1/(4 k0)) int [ -g/v^3 + g_v (1-v)/v^2 ] x^2 dphi,  g_v = k0 g_phi.
g = 1 recovers C. Compare the converged inf with the circle form of the sharp QEI,
    B[a] = -(1/12 pi) [ int ((sqrt a)')^2 dphi - (1/4) int a dphi ]    (kinetic part only),
and track how inf scales as w -> 0.
Conventions as clock_squeezed_min.py (kappa = 1, eps = 0.1).
"""
import os
import sys, json
import numpy as np
from numpy.polynomial.legendre import leggauss

kap = 1.0; eps = 0.1; k0 = 2 * np.pi / (1 - eps)
NQ = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
x, w_ = leggauss(NQ); ph = (x + 1) * np.pi; wq = w_ * np.pi
v = eps + (1 - eps) * ph / (2 * np.pi)
a_clock = k0 * (1 - v) / (4 * v)


def EN(a, N, pot=None):
    n = np.arange(1, N + 1)[:, None]
    D = np.empty((2 * N, len(ph))); D[0::2] = -n * np.sin(n * ph); D[1::2] = n * np.cos(n * ph)
    K = (D * (wq * a)) @ D.T
    if pot is not None:
        E = np.empty((2 * N, len(ph))); E[0::2] = np.cos(n * ph) - 1; E[1::2] = np.sin(n * ph)
        K = K + (E * (wq * pot)) @ E.T
    K = 0.5 * (K + K.T)
    W = np.zeros((2 * N, 2 * N))
    for m in range(1, N + 1):
        W[2 * m - 2, 2 * m - 1] = -2 * np.pi * kap * m; W[2 * m - 1, 2 * m - 2] = 2 * np.pi * kap * m
    l, U = np.linalg.eigh(K)
    if l.min() <= 0:
        return float('nan'), float(l.min())
    Kh = (U * np.sqrt(l)) @ U.T
    nu = np.linalg.eigvalsh(1j * (Kh @ np.linalg.inv(W) @ Kh)); nu = nu[nu > 0]
    gv = np.repeat(1 / (4 * np.pi * kap * np.arange(1, N + 1)), 2)
    return float(nu.sum() - np.sum(np.diag(K) * gv)), float(l.min())


def smoothstep(t):
    t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)


def dsmoothstep(t):
    inside = (t > 0) & (t < 1); return np.where(inside, 6 * t * (1 - t), 0.0)


def taper(w):
    """g and dg/dphi: smoothstep over width w on each side of the glue point."""
    tl = ph / w; tr = (2 * np.pi - ph) / w
    g = smoothstep(tl) * smoothstep(tr)
    dg = dsmoothstep(tl) / w * smoothstep(tr) - smoothstep(tl) * dsmoothstep(tr) / w
    return g, dg


def qei_bound(a, da):
    dens = np.where(a > 0, da**2 / (4 * np.where(a > 0, a, 1)), 0.0)
    return float(-(np.sum(wq * dens) - 0.25 * np.sum(wq * a)) / (12 * np.pi))


def slope(Ns, Es):
    return float(np.polyfit(np.array(Ns[-3:], float), np.array(Es[-3:]), 1)[0])


if __name__ == '__main__':
    part = sys.argv[1] if len(sys.argv) > 1 else 'AB'
    out = {}
    if 'A' in part:
        Ns = (100, 200, 400, 800)
        resA = []
        for am, ap in ((0, 1), (0.25, 1), (0.5, 1), (1, 2), (0.75, 1), (0.9, 1), (1, 0.5), (1, 0)):
            a = ap + (am - ap) * ph / (2 * np.pi)
            a = np.maximum(a, 0)
            Es = [EN(a, N)[0] for N in Ns]
            s = slope(Ns, Es)
            rec = dict(a_minus=am, a_plus=ap, E=Es, slope=s,
                       sqrt_law=(np.sqrt(ap) - np.sqrt(am))**2)
            resA.append(rec)
            print('A', json.dumps(rec), flush=True)
        out['A'] = resA
    if 'B' in part:
        resB = []
        # d a_clock / d phi = k0 * d/dv[(1-v)/(4v)] * dv/dphi = k0 * (-1/(4 v^2)) / k0
        da_clock = -1 / (4 * v**2)
        for w in (1.0, 0.5, 0.25, 0.125):
            g, dg = taper(w)
            a = g * a_clock; da = dg * a_clock + g * da_clock
            pot = (-g / v**3 + k0 * dg * (1 - v) / v**2) / (4 * k0)
            B = qei_bound(a, da)
            rows = []
            for N in (100, 200, 400, 800):
                ek, lk = EN(a, N); ep, lp = EN(a, N, pot)
                rows.append(dict(N=N, kin=ek, full=ep, minK_kin=lk, minK_full=lp))
                print(f'B w={w} N={N} kin={ek:.5f} full={ep:.5f} (QEI bound kin {B:.5f}) minK {lk:.1e} {lp:.1e}', flush=True)
            resB.append(dict(w=w, qei_bound_kin=B, rows=rows))
        out['B'] = resB
    json.dump(out, open(os.path.dirname(os.path.abspath(__file__)) + f'/../results/clock_glue_renorm_{part}.json', 'w'), indent=1)
