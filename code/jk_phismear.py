"""phi-smearing of omega_K's clock energy relative to omega_s (J_s), kappa = 1.  Usage: M  log2(grid)  [eps (default 0.1)]

Grid uniform in the CLOCK coordinate phi = 2pi(v - eps)/(1 - eps), v = sqrt(s); glue point at phi = 0.
Exact modes F_m (J_K) and E_n (J_s) as in jk_pointsplit_eps.py, sampled on the phi grid (they vanish at both ends, so they are
periodic in phi and spectral derivatives are legitimate).
Kinetic constant, smeared with a Gaussian of width h in phi:
    c_kin(h) = int a(phi0) [ sum_m |(rho_h * d_phi F_m)(phi0)|^2/(2k_m) - same with E_n, q_n ] dphi0,
    a(phi) = k0 (1 - v)/(4 v) per dphi (clock kinetic weight), trapezoid half-value at the jump (index 0).
Potential constant: c_pot = int P(phi) D dphi, P = -1/(4 k0 v^3) per dphi.
Output label "G at ..." lists phi-grid points 0, 0.031, 0.31, 1.57, 3.14, 6.25 (the shipped results files
say "psi" but are phi points). See [companion paper]."""
import sys, numpy as np
from scipy.special import j0, y0
from scipy.optimize import brentq
EPS = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1; a = EPS**2; ell = 1 - a; k0 = 2*np.pi/(1 - EPS)
M = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
NG = 2**int(sys.argv[2]) if len(sys.argv) > 2 else 2**15
Dfun = lambda k: j0(k*a)*y0(k) - y0(k*a)*j0(k)
def roots(M):
    grid = np.linspace(0.5, np.pi*(M + 3)/ell, 60*(M + 3)); vals = Dfun(grid); ks = []
    for i in np.nonzero(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]:
        ks.append(brentq(Dfun, grid[i], grid[i + 1], xtol=1e-13, rtol=1e-15))
    return np.array(ks[:M])
k = roots(M); q = np.pi*np.arange(1, M + 1)/ell
assert np.all(np.abs(k - q) < np.pi/ell/2), 'root bookkeeping'
# Gauss-Legendre normalisation of u_m
x, w = np.polynomial.legendre.leggauss(32); e = np.linspace(a, 1, 3001)
S = ((e[1:] - e[:-1])[:, None]*(x + 1)/2 + e[:-1, None]).ravel(); Wq = ((e[1:] - e[:-1])[:, None]*w/2).ravel()
def ufun(kk, s):  return np.sqrt(s)*(j0(np.outer(kk, s))*y0(kk*a)[:, None] - y0(np.outer(kk, s))*j0(kk*a)[:, None])
norm = np.empty(M)
for i in range(0, M, 200):
    U = ufun(k[i:i+200], S); norm[i:i+200] = np.sqrt((U**2) @ Wq)
phi = 2*np.pi*np.arange(NG)/NG; v = EPS + (1 - EPS)*phi/(2*np.pi); s = v**2; psi = 2*np.pi*(s - a)/ell   # uniform grid in the CLOCK coordinate phi
atil = k0*(1 - v)/(4*v)      # clock weight a(phi) per dphi (named atil only to reuse the code below)
atil[0] = 0.5*(atil[0] + 0.0)  # trapezoid value at the jump (pi/(2 eps) -> 0)   # trapezoid value at the jump (0+ side pi/(1+eps), 2pi- side 0); the glue spike sits here
Ptil = -1/(4*k0*v**3)          # clock potential per dphi
nfreq = np.fft.fftfreq(NG, 1/NG)
hs = (0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125)
acc = {h: np.zeros(NG) for h in hs}; D = np.zeros(NG)
for fam in ('K', 'S'):
    sign = 1 if fam == 'K' else -1
    for i in range(0, M, 100):
        if fam == 'K':
            kk = k[i:i+100]; U = ufun(kk, s)/norm[i:i+100, None]
        else:
            kk = q[i:i+100]; U = np.sqrt(2/ell)*np.sin(np.outer(kk, s - a))
        F = np.exp(-1j*np.outer(kk, s))*U
        D += sign*(np.abs(F)**2/(2*kk[:, None])).sum(0)
        FF = np.fft.fft(F, axis=1)
        for h in hs:
            g = np.fft.ifft(FF*(1j*nfreq)*np.exp(-(nfreq*h)**2/2), axis=1)
            acc[h] += sign*(np.abs(g)**2/(2*kk[:, None])).sum(0)
dpsi = 2*np.pi/NG   # = dphi here
print(f'M = {M} modes, grid {NG}; k_M/q_M = {k[-1]/q[-1]:.8f}')
# normalisation check of the E-sum against (4 pi)^{-1} sum n rho~^2 (h = 0.1, full sum to M)
nn = np.arange(1, M + 1)
for h in hs:
    G = acc[h]; ck = np.sum(atil*G)*dpsi
    i0 = [0, NG//200, NG//20, NG//4, NG//2, NG - NG//200]
    prof = ' '.join(f'{G[j]:+.4f}' for j in i0)
    print(f'h = {h:<8} c_kin = {ck:+.6f}   G at phi = 0, 0.031, 0.31, 1.57, 3.14, 6.25: {prof}')
cp = np.sum(Ptil*D)*dpsi
print(f'c_pot = {cp:+.6f}   D at phi = 0+, 0.31, 3.14, 2pi-: {D[1]:+.5f} {D[NG//20]:+.5f} {D[NG//2]:+.5f} {D[-1]:+.5f};  max|D| = {np.abs(D).max():.5f}')
