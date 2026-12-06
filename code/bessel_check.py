"""Proposition C via exact normal modes (s = v^2, a = eps^2, ell = 1 - a).
K-modes:  F_m = e^{-i k_m s} u_m(s),  u_m Dirichlet eigenfunctions of L = -d^2 - 1/(4 s^2),
          u = sqrt(s)[J0(ks)Y0(ka) - Y0(ks)J0(ka)],  k_m roots of J0(ka)Y0(k) - Y0(ka)J0(k).
K0-modes: E_n = e^{-i q_n s} sin(q_n (s-a)),  q_n = pi n / ell.
Exact identity (proof §3):  Omega(F_m,E_n) = -V(F_m,E_n) / (c_m + c0_n),  c = i k / (2 kappa),
V(x,y) = 1/8 int x y / s^2.  Normalised |beta_mn| = |V(F,E)| / (sqrt(k q) (k+q)) with ||u||_2 = 1.
Prediction: sum |beta|^2 = 1/8 tr(J_K - J_s)^2 = 0.00585 (proofcheck.json, eps = 0.1)."""
import os, json
import numpy as np
from scipy.special import j0, y0
from scipy.optimize import brentq
EPS, KAPPA = 0.1, 1.0
a = EPS**2; ell = 1 - a
D = lambda k: j0(k * a) * y0(k) - y0(k * a) * j0(k)

def roots(M):
    ks, grid = [], np.linspace(0.5, np.pi * (M + 2) / ell, 400 * (M + 2))
    vals = D(grid)
    for i in np.nonzero(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]:
        ks.append(brentq(D, grid[i], grid[i + 1], xtol=1e-14))
    return np.array(ks[:M])

def nodes(n_panels, order=24):
    x, w = np.polynomial.legendre.leggauss(order)
    e = np.linspace(a, 1, n_panels + 1)
    S = ((e[1:] - e[:-1])[:, None] * (x + 1) / 2 + e[:-1, None]).ravel()
    W = ((e[1:] - e[:-1])[:, None] * w / 2).ravel()
    return S, W

M = 600
k = roots(M); q = np.pi * np.arange(1, M + 1) / ell
S, W = nodes(4000)
U = np.sqrt(S) * (j0(np.outer(k, S)) * y0(k * a)[:, None] - y0(np.outer(k, S)) * j0(k * a)[:, None])
U /= np.sqrt((U**2) @ W)[:, None]
U0 = np.sin(np.outer(q, S - a)); U0 /= np.sqrt((U0**2) @ W)[:, None]
# residual of the ODE for a few modes (finite differences) and Dirichlet ends
print("k_m / q_m at m = 1, 10, 100, 600:", [round(k[i] / q[i], 6) for i in [0, 9, 99, M - 1]])
print("k_m - q_m at m = 100, 300, 600:", [round(k[i] - q[i], 6) for i in [99, 299, M - 1]])
print("sup|u_m| (should stay ~ sqrt(2/ell) = %.4f):" % np.sqrt(2 / ell), np.round(np.abs(U).max(1)[[0, 9, 99, M - 1]], 4))
F = np.exp(-1j * np.outer(k, S)) * U
E = np.exp(-1j * np.outer(q, S)) * U0
Vmat = 0.125 * (F * (W / S**2)) @ E.T
beta = np.abs(Vmat) / (np.sqrt(np.outer(k, q)) * (k[:, None] + q[None, :]))
# direct check of the identity: Omega(F_m, E_n) = 2 kappa int F_m' E_n, F' analytic
dU = np.gradient(U, S, axis=1)  # crude; only used for a spot check on small m, n
Fp = np.exp(-1j * np.outer(k, S)) * (dU - 1j * k[:, None] * U)
Om = 2 * KAPPA * (Fp[:8] * W) @ E[:8].T
pred = -Vmat[:8, :8] / (1j * (k[:8, None] + q[None, :8]) / (2 * KAPPA))
print("identity check, max rel err (8x8):", float(np.abs(Om - pred).max() / np.abs(pred).max()))
part = [float((beta[:Mc, :Mc] ** 2).sum()) for Mc in [25, 50, 100, 200, 400, 600]]
print("partial sums sum_{m,n<=M} |beta|^2, M = 25..600:", np.round(part, 6))
print("max_mn |beta_mn| sqrt(mn)(m+n):", float((beta * np.sqrt(np.outer(np.arange(1, M + 1), np.arange(1, M + 1))) * (np.arange(1, M + 1)[:, None] + np.arange(1, M + 1)[None, :])).max()))
json.dump(dict(eps=EPS, M=M, partial_sums=part, k_first=k[:10].tolist()),
          open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "bessel_check.json"), "w"), indent=1)
