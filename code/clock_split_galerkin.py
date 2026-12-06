"""Clock-adapted split: Galerkin check ([main paper], lem:clocksplit). code/clock_split_check.py is a separate collocation check.
v in [eps,1], kappa = 1. e = -1/(kappa l_v) so Omega(e, v) = 1. g0 in W+ = T(H^1_0): Xi(g0, G) = Xi(e, G) for all G in W+ (Galerkin, sine basis).
Checks: convergence of Xi(e - g0); Omega(g0, v) = 0; Omega(e - g0, v) = 1; Xi(e - g0, G) = 0 on test elements outside the basis;
phi(G) = G + Omega(g0,G) v symplectic and Xi-preserving; closed form e' = A(v^3 - (1+eps+eps^2) v)."""
import json, os
import numpy as np
EPS, KAPPA = 0.1, 1.0; lv = 1 - EPS
x, wq = np.polynomial.legendre.leggauss(40); e_ = np.linspace(EPS, 1, 801)
V = ((e_[1:] - e_[:-1])[:, None] * (x + 1) / 2 + e_[:-1, None]).ravel(); W = ((e_[1:] - e_[:-1])[:, None] * wq / 2).ravel()
I = lambda f: f @ W
def basis(N):
    j = np.arange(1, N + 1)[:, None]; th = j * np.pi * (V - EPS) / lv
    X = np.sin(th); dX = j * np.pi / lv * np.cos(th)
    return X - (2 / lv) * (X @ W)[:, None], dX
def Xi(f, df, g, dg): return 0.25 * (((df * V - f) / V**2 * V) * ((dg * V - g) / V**2)) @ W
def Om(f, df, g, dg): return KAPPA * ((df * g - dg * f) @ W)
one, d1 = np.ones_like(V), np.zeros_like(V); vv, dv = V.copy(), np.ones_like(V)
e, de = -one / (KAPPA * lv), d1
def solve(N):
    B, dB = basis(N)
    A = np.array([[Xi(B[i], dB[i], B[k], dB[k]) for k in range(N)] for i in range(N)])
    c = np.linalg.solve(A, np.array([Xi(e, de, B[i], dB[i]) for i in range(N)])); return c @ B, c @ dB
out = {}
for N in [20, 40, 80, 160]:
    g0, dg0 = solve(N)
    out[N] = dict(Xi_eprime=float(Xi(e - g0, de - dg0, e - g0, de - dg0)), Om_g0_v=float(Om(g0, dg0, vv, dv)), Om_eprime_v=float(Om(e - g0, de - dg0, vv, dv)))
    print(N, out[N])
res = []
for k in range(4):
    f = (V - EPS) * (1 - V) * V**k; df = (1 - V) * V**k - (V - EPS) * V**k + (V - EPS) * (1 - V) * k * V**max(k - 1, 0) * (k > 0)
    res.append(float(Xi(e - g0, de - dg0, f - (2 / lv) * I(f), df) / np.sqrt(Xi(f - (2 / lv) * I(f), df, f - (2 / lv) * I(f), df))))
print("Xi(e', G)/|G|_Xi on test G:", res)
G, dG = (V - EPS) * (1 - V) - (2 / lv) * I((V - EPS) * (1 - V)), (1 - V) - (V - EPS)
f = np.sin(3 * np.pi * (V - EPS) / lv); df = 3 * np.pi / lv * np.cos(3 * np.pi * (V - EPS) / lv)
H, dH = f * V - (2 / lv) * I(f * V), df * V + f
lam = lambda Y, dY: Om(g0, dg0, Y, dY)
pG, dpG = G + lam(G, dG) * vv, dG + lam(G, dG) * dv; pH, dpH = H + lam(H, dH) * vv, dH + lam(H, dH) * dv
sym = (float(Om(pG, dpG, pH, dpH)), float(Om(G, dG, H, dH))); xi = (float(Xi(pG, dpG, pH, dpH)), float(Xi(G, dG, H, dH)))
print("phi symplectic:", sym, " Xi preserved:", xi, " Xi(G,1) =", float(Xi(G, dG, one, d1)))
A = 2 / (KAPPA * (1 - EPS**4)); ep, dep = A * (V**3 - (1 + EPS + EPS**2) * V), A * (3 * V**2 - (1 + EPS + EPS**2))
g0c, dg0c = e - ep, de - dep
cf = dict(Xi_eprime=float(Xi(ep, dep, ep, dep)), predicted=1 / (KAPPA**2 * (1 - EPS**4)),
          g0_in_Wplus=[float(Om(g0c, dg0c, one, d1)), float(Om(g0c, dg0c, vv, dv))], Om_eprime_v=float(Om(ep, dep, vv, dv)),
          Xi_eprime_G=float(Xi(ep, dep, G, dG)), Xi_eprime_H=float(Xi(ep, dep, H, dH)), sup_diff_galerkin=float(np.abs(g0c - g0).max()))
print("closed form:", cf)
json.dump(dict(galerkin=out, orth_test=res, phi_symplectic=sym, phi_Xi=xi, closed_form=cf),
          open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "clock_split_galerkin.json"), "w"), indent=1)
