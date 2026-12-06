"""Method M: exact normal modes + Bogoliubov sum  sum_{m,n>0} |beta_hat_mn|^2.
Xi-modes: f_m = e^{i k_m s} F_m(s), F = sqrt(s)[J0(ks)Y0(ka)-Y0(ks)J0(ka)], F(1)=0.
s-modes : g_n = e^{i q_n sigma} sin(q_n sigma), q_n = pi n / l.
L-modes : h_j = e^{i p_j tau} sin(p_j tau), tau = ln(s/a), p_j = pi j / ln(1/a).
KG norm (f,f) = i Omega(fbar,f) = 2 kappa k int F^2 ds; kappa = 1.
beta_mn = Omega(f_m, g_n) = 2 int f_m' g_n ds, computed by direct quadrature (t = ln s grid),
and checked against the exact identity
  Omega(f_m,g_n) = -(1/8) int f_m (e^{2 i q sigma}-1) s^{-2} ds / (q+k)   [kappa=1].
"""
import numpy as np
from scipy.special import j0, y0, j1, y1
from scipy.optimize import brentq
from numpy.polynomial.legendre import leggauss

def roots(a, N):
    l = 1 - a
    c = lambda k: j0(k * a) * y0(k) - y0(k * a) * j0(k)
    ks = []
    grid = np.linspace(1e-6, np.pi * (N + 3) / l, 200 * (N + 3))
    v = c(grid)
    for i in np.nonzero(np.sign(v[:-1]) * np.sign(v[1:]) < 0)[0]:
        ks.append(brentq(c, grid[i], grid[i + 1], xtol=1e-14))
        if len(ks) == N: break
    return np.array(ks)

def nodes_t(a, panels, order=16):
    x, w = leggauss(order)
    e = np.linspace(np.log(a), 0.0, panels + 1); h = np.diff(e)
    t = (e[:-1, None] + (x[None] + 1) * h[:, None] / 2).ravel()
    wt = (w[None] * h[:, None] / 2).ravel()
    s = np.exp(t)
    return s, wt * s          # ds = s dt

def run(eps, N, check=False):
    a = eps**2; l = 1 - a; lt = -np.log(a)
    k = roots(a, N)
    q = np.pi * np.arange(1, N + 1) / l
    p = np.pi * np.arange(1, N + 1) / lt
    s, w = nodes_t(a, panels=max(2000, 30 * N))
    sig = s - a; tau = np.log(s / a)
    totK = totsL = totKL = 0.0
    # chunk over m to save memory
    G = np.exp(1j * np.outer(q, sig)) * np.sin(np.outer(q, sig))       # g_n(s)
    H = np.exp(1j * np.outer(p, tau)) * np.sin(np.outer(p, tau))       # h_j(s)
    Gn = np.sqrt(q * l)                                                # (g,g)=2 q l/2
    Hn = np.sqrt(p * lt)
    # s-modes derivative: g' = q e^{2 i q sigma}
    Gd = q[:, None] * np.exp(2j * np.outer(q, sig))
    # beta(s,L) = Omega(g_n, h_j) = 2 int g_n' h_j ds
    BsL = 2 * (Gd * w) @ H.T
    totsL = np.sum(np.abs(BsL / np.outer(Gn, Hn))**2)
    maxdev = 0.0
    for m0 in range(0, N, 50):
        km = k[m0:m0 + 50]
        ks_ = np.outer(km, s)
        A0 = y0(km * a)[:, None]; B0 = j0(km * a)[:, None]
        F = np.sqrt(s) * (j0(ks_) * A0 - y0(ks_) * B0)
        Fp = F / (2 * s) + np.sqrt(s) * km[:, None] * (-j1(ks_) * A0 + y1(ks_) * B0)
        f = np.exp(1j * ks_) * F
        fp = np.exp(1j * ks_) * (1j * km[:, None] * F + Fp)
        Fn = np.sqrt(2 * km * ((F**2) @ w))
        B = 2 * (fp * w) @ G.T                  # Omega(f_m, g_n)
        totK += np.sum(np.abs(B / np.outer(Fn, Gn))**2)
        if check:
            E = np.exp(2j * np.outer(q, sig)) - 1
            Bf = -(1 / 8) * ((f * (w / s**2)) @ E.T) / (q[None, :] + km[:, None])
            maxdev = max(maxdev, np.abs(B - Bf).max() / np.abs(B).max())
        BKL = 2 * (fp * w) @ H.T                # Omega(f_m, h_j)
        totKL += np.sum(np.abs(BKL / np.outer(Fn, Hn))**2)
    return totK, totsL, totKL, maxdev, k

if __name__ == "__main__":
    for eps in (0.1, 0.3):
        for N in (25, 50, 100, 200, 400):
            tK, tsL, tKL, dev, k = run(eps, N, check=(N <= 100))
            a = eps**2
            print(f"eps={eps} N={N:4d}  Ks={tK:.6e}  sL={tsL:.6f}  KL={tKL:.6f}  "
                  f"formula_reldev={dev:.1e}  k1={k[0]:.5f} kN-qN={k[-1]-np.pi*N/(1-a):.3e} "
                  f"pred={-1/(8*a*np.pi*N/(1-a)):.3e}", flush=True)
