"""Zero-mode pair of v3 (linear, one cone) and the reduced clock.
(1) chi = 1 and chi = v have no n >= 1 components in v3's (Q, P): W0 = span{1, v}.
(2) W+ = W0^Omega = T(V0), T x = x - (2/a) mean(x) * 1.
(3) Reduced clock on V0: Xi(Tx).  Lemma G (needed): J(Xi o T) ~ J(Xi) = J_K.
Xi(x, y) = 1/4 int v (x/v)' (y/v)' dv  (v3 (4.16); the full form, valid with free ends)."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from ncmodel import omega_matrix, polar_J, focusing_matrix, shale_hs2, quad_nodes, basis, check_J, current_metric
EPS, KAPPA = 0.1, 1.0; a = 1 - EPS; D = a / 2

# (1) Q, P from chi on the half side (linearised (A.44)-(A.45b), single cone)
r = np.linspace(0, D, 20001)
def QP(chi, dchi):
    Q = (chi(EPS + r) + chi(1 - r) - chi(1.0)) / EPS
    B = dchi(EPS + r) + dchi(1 - r)              # d/dr [chi(eps+r) - chi(1-r)]
    return Q, KAPPA * EPS * (-B + 2 * Q)
for name, chi, dchi in [("1", lambda v: np.ones_like(v), lambda v: np.zeros_like(v)), ("v", lambda v: v, lambda v: np.ones_like(v))]:
    Q, P = QP(chi, dchi)
    cq = [np.trapezoid(Q * np.cos(np.pi * n * r / D), r) for n in range(1, 6)]
    cp = [np.trapezoid(P * np.cos(np.pi * n * r / D), r) for n in range(1, 6)]
    print(f"chi = {name}: max |n>=1 cos-coeff| of Q = {max(map(abs, cq)):.1e}, of P = {max(map(abs, cp)):.1e}; Q const = {Q.mean():.4f}, P const = {P.mean():.4f}")
print("Omega(1, v) = kappa int (0*v - 1*1) dv =", -KAPPA * a, "(nonzero: W0 is symplectic)")

# (3) Lemma G in the Dirichlet sine model
rows = []
for N in [32, 64, 128, 256, 512, 1024]:
    W = omega_matrix(N, EPS, KAPPA)
    K = focusing_matrix(N, EPS)                    # Xi on V0
    v, w = quad_nodes(EPS, max(400, 12 * N)); phi, dphi = basis(N, EPS, v)
    alpha = -(2 / a) * (phi @ w)                   # T x = x + alpha(x) * 1
    # Xi(x, 1) = 1/4 int v (x/v)' (-1/v^2) = -1/4 int (x' v - x)/v^3 dv
    Xi_x1 = -0.25 * ((dphi * v - phi) / v**3) @ w
    Xi_11 = 0.25 * np.sum(w / v**3)
    R = np.outer(alpha, Xi_x1) + np.outer(Xi_x1, alpha) + Xi_11 * np.outer(alpha, alpha)
    KT = K + R
    lam_min = np.linalg.eigvalsh(np.linalg.solve(np.linalg.cholesky(K), np.linalg.solve(np.linalg.cholesky(K), KT).T)).min()
    JT = polar_J(W, KT); JK = polar_J(W, K)
    Js = polar_J(W, current_metric(N, EPS, lambda v: 1.0 / v))
    row = dict(N=N, red_vs_K=shale_hs2(JT, JK), red_vs_s=shale_hs2(JT, Js), min_ratio_XiT_over_Xi=float(lam_min), ok=bool(check_J(W, JT)["ok"]))
    rows.append(row); print({k: (round(x, 6) if isinstance(x, float) else x) for k, x in row.items()}, flush=True)
json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "zeromode_check.json"), "w"), indent=1)
