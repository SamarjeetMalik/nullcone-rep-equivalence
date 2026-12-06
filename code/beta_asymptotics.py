"""Leading asymptotics of the exact Bogoliubov coefficients of Theorem C ([main paper], prop:asym).

Claim: as min(m,n) -> infinity,
    16 a |beta_mn| sqrt(k_m q_n) (k_m + q_n)  ->  1,        a = eps^2,
so |beta_mn| ~ ell^2 / (16 pi^2 eps^2 sqrt(mn) (m+n)).
The script evaluates R_mn := 16 a |beta_mn| sqrt(k q)(k+q) on a grid of (m,n),
with the same quadrature as code/bessel_check.py, for eps = 0.1 and 0.3."""
import numpy as np
from scipy.special import j0, y0
from scipy.optimize import brentq

def run(EPS, M=800, panels=6000):
    a = EPS**2; ell = 1 - a
    D = lambda k: j0(k * a) * y0(k) - y0(k * a) * j0(k)
    grid = np.linspace(0.5, np.pi * (M + 2) / ell, 400 * (M + 2)); vals = D(grid)
    ks = [brentq(D, grid[i], grid[i + 1], xtol=1e-14)
          for i in np.nonzero(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]]
    k = np.array(ks[:M]); q = np.pi * np.arange(1, M + 1) / ell
    x, w = np.polynomial.legendre.leggauss(24); e = np.linspace(a, 1, panels + 1)
    S = ((e[1:] - e[:-1])[:, None] * (x + 1) / 2 + e[:-1, None]).ravel()
    W = ((e[1:] - e[:-1])[:, None] * w / 2).ravel()
    sel = np.array([10, 20, 50, 100, 200, 400, 800]) - 1
    U = np.sqrt(S) * (j0(np.outer(k[sel], S)) * y0(k[sel] * a)[:, None]
                      - y0(np.outer(k[sel], S)) * j0(k[sel] * a)[:, None])
    U /= np.sqrt((U**2) @ W)[:, None]
    U0 = np.sin(np.outer(q[sel], S - a)); U0 /= np.sqrt((U0**2) @ W)[:, None]
    F = np.exp(-1j * np.outer(k[sel], S)) * U; E = np.exp(-1j * np.outer(q[sel], S)) * U0
    V = 0.125 * (F * (W / S**2)) @ E.T
    R = 16 * a * np.abs(V)            # = 16 a |beta| sqrt(kq)(k+q)
    print(f"eps={EPS}: R_mn on m,n in {list(sel+1)}")
    for i, m in enumerate(sel + 1):
        print(f"  m={m:4d}: " + " ".join(f"{R[i, j]:.4f}" for j in range(len(sel))))
    print(f"  predicted constant ell^2/(16 pi^2 eps^2) = {ell**2/(16*np.pi**2*EPS**2):.5f}")
for eps in (0.1, 0.3):
    run(eps)
