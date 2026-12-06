"""Reduced clock modes on the full space (free ends), s = v^2, a = eps^2.
Free-end modes: G~ = e^{-iks} sqrt(s) w(s), w Neumann eigenfunction of -(1/s)(s w')' on [a,1],
  w = J0(ks)Y1(ka) - Y0(ks)J1(ka),  k roots of J1(ka)Y1(k) - J1(k)Y1(ka) = 0.
Reduced mode in W+:  G = G~ - mu sqrt(s),  mu = (G~(1) - G~(a)) / (1 - eps)   (removes the flat direction v = sqrt(s)).
Mode on V0:  F' = T^{-1} G = G - G(a).   Claim: h(F', F') = 2 kappa k ||u||^2 with u = sqrt(s) w.
Prediction: sum_{m,n} |Omega(F^'_m, E^_n)|^2 -> 1/8 tr(J_red - J_s)^2 = 0.21615 (zeromode_check.json, N = 1024)."""
import os, json
import numpy as np
from scipy.special import j0, y0, j1, y1
from scipy.optimize import brentq
EPS, KAPPA = 0.1, 1.0; a = EPS**2; ell = 1 - a
Dn = lambda k: j1(k * a) * y1(k) - j1(k) * y1(k * a)
def roots(M):
    g = np.linspace(0.3, np.pi * (M + 3) / ell, 400 * (M + 3)); vals = Dn(g)
    ks = [brentq(Dn, g[i], g[i + 1], xtol=1e-14) for i in np.nonzero(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]]
    return np.array(ks[:M])
x, wq = np.polynomial.legendre.leggauss(24); e = np.linspace(a, 1, 4001)
S = ((e[1:] - e[:-1])[:, None] * (x + 1) / 2 + e[:-1, None]).ravel(); Wt = ((e[1:] - e[:-1])[:, None] * wq / 2).ravel()
M = 600; k = roots(M); q = np.pi * np.arange(1, M + 1) / ell
ks = np.outer(k, S)
w = j0(ks) * y1(k * a)[:, None] - y0(ks) * j1(k * a)[:, None]
dw = -k[:, None] * (j1(ks) * y1(k * a)[:, None] - y1(ks) * j1(k * a)[:, None])
U = np.sqrt(S) * w; dU = w / (2 * np.sqrt(S)) + np.sqrt(S) * dw
nrm = np.sqrt((U**2) @ Wt); U /= nrm[:, None]; dU /= nrm[:, None]
print("Neumann check w'(a), w'(1) ~ 0:", float(np.abs(-k * (j1(k * a) * y1(k * a) - y1(k * a) * j1(k * a))).max()),
      float(np.abs(j1(k) * y1(k * a) - y1(k) * j1(k * a)).max()))
ph = np.exp(-1j * ks)
Gt = ph * U; dGt = ph * (dU - 1j * k[:, None] * U)
def end(f, s0):  # value at endpoint via the closed form
    kk = k * s0
    ww = j0(kk) * y1(k * a) - y0(kk) * j1(k * a)
    return np.exp(-1j * kk) * np.sqrt(s0) * ww / nrm
Ga, G1 = end(None, a), end(None, 1.0)
mu = (G1 - Ga) / (1 - EPS)
F = Gt - mu[:, None] * np.sqrt(S) - (Ga - mu * np.sqrt(a))[:, None]          # F' = G - G(a)
dF = dGt - mu[:, None] / (2 * np.sqrt(S))
h = np.real(-1j * KAPPA * ((np.conj(dF) * F - dF * np.conj(F)) @ Wt))
print("h(F',F') / (2 kappa k):", np.round((h / (2 * KAPPA * k))[[0, 9, 99, M - 1]], 6))
print("sup|F^'| * sqrt(k):", np.round((np.abs(F).max(1) / np.sqrt(h) * np.sqrt(k))[[0, 9, 99, M - 1]], 4))
Fh = F / np.sqrt(h)[:, None]
E = np.exp(-1j * np.outer(q, S)) * np.sqrt(2 / ell) * np.sin(np.outer(q, S - a)); Eh = E / np.sqrt(2 * KAPPA * q)[:, None]
dFh = dF / np.sqrt(h)[:, None]
beta = np.abs(2 * KAPPA * (dFh * Wt) @ Eh.T)               # |Omega(F^', E^)|, both in V0
part = [float((beta[:m, :m] ** 2).sum()) for m in [25, 50, 100, 200, 400, 600]]
print("partial sums sum |beta|^2, M = 25..600:", np.round(part, 6))
print("max |beta| sqrt(mn)(m+n):", float((beta * np.sqrt(np.outer(np.arange(1, M + 1), np.arange(1, M + 1))) * (np.arange(1, M + 1)[:, None] + np.arange(1, M + 1)[None, :])).max()))
json.dump(dict(partial_sums=part, k_first=k[:10].tolist()), open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "reduced_modes_check.json"), "w"), indent=1)
