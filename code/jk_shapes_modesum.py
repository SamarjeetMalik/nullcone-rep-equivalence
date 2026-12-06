"""Mode sums for omega_K's clock kinetic constant relative to J_s with NON-GAUSSIAN even mollifiers
(cubic B-spline shapes A, B, C of code/jk_bspline_shapes.py, plus the Gaussian for reference).
Usage: python jk_shapes_modesum.py COORD M log2(grid) eps      COORD = phi | psi
  phi: grid uniform in the clock coordinate phi; weight a(phi) = k0(1-v)/(4v) per dphi; mollifier in phi (as jk_phismear.py).
  psi: grid uniform in J_s's coordinate psi; weight atil = pi(1-v)/ell per dpsi; mollifier in psi (as jk_pointsplit_eps.py).
Theorem K predicts: in psi, every shape has the same limit. Lemma L ([companion paper]) predicts: in phi, the limits differ from the
psi value by m atil(0+) (lambda_+[shape] - 1/2).
Resolution: on the eps side a psi-level n is a phi-frequency n/alpha_+ (phi runs) or n (psi runs). A width h is flagged
'resolved' when the available frequency exceeds 8 pi/(s_min h) (two zeros of sinc^4 of the narrowest hump, half-width s_min),
or 8/h for the Gaussian (sd h)."""
import sys, numpy as np
from scipy.special import j0, y0
from scipy.optimize import brentq
sys.path.insert(0, __file__.rsplit('/', 1)[0]); from jk_bspline_shapes import rhohat, SHAPES
COORD = sys.argv[1]; M = int(sys.argv[2]); NG = 2**int(sys.argv[3]); EPS = float(sys.argv[4])
a = EPS**2; ell = 1 - a; k0 = 2*np.pi/(1 - EPS)
Dfun = lambda k: j0(k*a)*y0(k) - y0(k*a)*j0(k)
grid = np.linspace(0.5, np.pi*(M + 3)/ell, 60*(M + 3)); vals = Dfun(grid); ks = []
for i in np.nonzero(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]:
    ks.append(brentq(Dfun, grid[i], grid[i + 1], xtol=1e-13, rtol=1e-15))
k = np.array(ks[:M]); q = np.pi*np.arange(1, M + 1)/ell
assert np.all(np.abs(k - q) < np.pi/ell/2), 'root bookkeeping'
x, w = np.polynomial.legendre.leggauss(32); e = np.linspace(a, 1, 3001)
S = ((e[1:] - e[:-1])[:, None]*(x + 1)/2 + e[:-1, None]).ravel(); Wq = ((e[1:] - e[:-1])[:, None]*w/2).ravel()
ufun = lambda kk, s: np.sqrt(s)*(j0(np.outer(kk, s))*y0(kk*a)[:, None] - y0(np.outer(kk, s))*j0(kk*a)[:, None])
norm = np.concatenate([np.sqrt((ufun(k[i:i+200], S)**2) @ Wq) for i in range(0, M, 200)])
t = 2*np.pi*np.arange(NG)/NG
if COORD == 'phi':
    v = EPS + (1 - EPS)*t/(2*np.pi); s = v**2
    wt = k0*(1 - v)/(4*v); alpha_eps = (1 + EPS)/(2*EPS)
else:
    s = a + ell*t/(2*np.pi); v = np.sqrt(s)
    wt = np.pi*(1 - v)/ell; alpha_eps = 1.0
wt[0] = 0.5*wt[0]            # trapezoid value at the jump (the other side is 0)
nf = np.fft.fftfreq(NG, 1/NG)
hs = (0.8, 0.4, 0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125)
fams = {'Gauss': lambda kk: np.exp(-kk**2/2), 'A': lambda kk: rhohat('A', kk), 'B': lambda kk: rhohat('B', kk), 'C': lambda kk: rhohat('C', kk)}
smin = {'Gauss': None, 'A': 1.0, 'B': 0.35, 'C': 0.3}
filt = {(f, h): (1j*nf)*fams[f](nf*h) for f in fams for h in hs}
acc = {key: np.zeros(NG) for key in filt}
for fam in ('K', 'S'):
    sg = 1 if fam == 'K' else -1
    for i in range(0, M, 100):
        if fam == 'K': kk = k[i:i+100]; U = ufun(kk, s)/norm[i:i+100, None]
        else: kk = q[i:i+100]; U = np.sqrt(2/ell)*np.sin(np.outer(kk, s - a))
        FF = np.fft.fft(np.exp(-1j*np.outer(kk, s))*U, axis=1)
        for key, fl in filt.items():
            g = np.fft.ifft(FF*fl, axis=1)
            acc[key] += sg*(np.abs(g)**2/(2*kk[:, None])).sum(0)
dt = 2*np.pi/NG; kmax = M/alpha_eps
print(f'{COORD}-smearing, eps = {EPS}, M = {M}, grid 2^{int(np.log2(NG))}; eps-side frequency available ~ {kmax:.0f}')
for f in fams:
    for h in hs:
        need = 8/h if f == 'Gauss' else 8*np.pi/(smin[f]*h)
        flag = 'resolved' if kmax >= need else 'UNRESOLVED'
        print(f'{f:<6} h = {h:<9} c_kin = {np.sum(wt*acc[(f, h)])*dt:+.6f}   {flag}', flush=True)
