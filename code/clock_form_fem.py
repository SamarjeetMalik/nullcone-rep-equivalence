"""
The quadratic part of v3's clock in the linearised one-harmonic model.

v3 (3.27): u_* = rho_S int_eps^1 exp(Xi_y(v)) dv, Xi_y(v) = (1/4) int_eps^v w h'(w)^2 dw
(one harmonic, one polarisation, h = z = x / v). Its quadratic part is
    C(x) = rho_S int_eps^1 Xi_y(v) dv = (rho_S/4) int_eps^1 v (1 - v) h'(v)^2 dv.
We drop rho_S. With x = v h and x(eps) = x(1) = 0 (the Dirichlet space V0):
    C(x) = (1/4) int [ (1-v)/v x'^2 - x^2 / v^3 ] dv,
compared with the corner focusing Xi_y(1):
    Xi(x) = (1/4) int [ x'^2 / v - x^2 / v^3 ] dv.
Chart t = -ln(1 - v), v = 1 - e^{-t}, dv = (1 - v) dt, t in [t_eps, infinity):
    Omega(x,y) = kappa int (x_t y - y_t x) dt                (flat)
    C(x)       = (1/4) int [ x_t^2 / v - x^2 (1-v)/v^3 ] dt  (speed 1/v in [1, 1/eps])
    Xi(x)      = (1/4) int [ x_t^2 / (v(1-v)) - x^2 (1-v)/v^3 ] dt
    S(x)       = (1/4) int x_t^2 / (v(1-v)) dt   (polar part gives J_s, flat in s = v^2)
The corner v = 1 is t = infinity. We regulate by x(T) = 0 (P1 elements, uniform in t,
step h), i.e. a Dirichlet wall at v_max = 1 - e^{-T}, and study T -> infinity.

Conventions as in ncmodel.py (hbar = 1): <c^T K c>_omega = tr(K Gamma),
inf over states = sum of symplectic eigenvalues of K.
"""
import os
import sys, json
import numpy as np
from numpy.polynomial.legendre import leggauss
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from ncmodel import polar_J, check_J, covariance, symplectic_eigs

KAPPA = 1.0
GX, GW = leggauss(6)


def assemble(eps, T, h):
    t0 = -np.log(1 - eps)
    ne = int(round((T - t0) / h))
    nodes = np.linspace(t0, T, ne + 1)
    n = ne - 1                       # interior nodes (Dirichlet at both ends)
    W = np.zeros((n, n)); C = np.zeros((n, n)); X = np.zeros((n, n)); S = np.zeros((n, n))
    for e in range(ne):
        a, b = nodes[e], nodes[e + 1]; L = b - a
        tq = a + (GX + 1) / 2 * L; wq = GW * L / 2
        v = 1 - np.exp(-tq)
        phi = np.vstack([(b - tq) / L, (tq - a) / L])
        dphi = np.array([-1 / L, 1 / L])
        kin_C = np.sum(wq / v); kin_X = np.sum(wq / (v * (1 - v)))
        pot = (phi * (wq * (1 - v) / v**3)) @ phi.T
        Ke_C = 0.25 * kin_C * np.outer(dphi, dphi) - 0.25 * pot
        Ke_X = 0.25 * kin_X * np.outer(dphi, dphi) - 0.25 * pot
        Ke_S = 0.25 * kin_X * np.outer(dphi, dphi)
        # Omega: kappa int (x_t y - y_t x) dt ; int phi_i' phi_j over element = dphi_i * L/2
        We = KAPPA * (np.outer(dphi, np.full(2, L / 2)) - np.outer(np.full(2, L / 2), dphi))
        idx = [e - 1, e]
        for i in range(2):
            for j in range(2):
                I, J = idx[i], idx[j]
                if 0 <= I < n and 0 <= J < n:
                    W[I, J] += We[i, j]; C[I, J] += Ke_C[i, j]; X[I, J] += Ke_X[i, j]; S[I, J] += Ke_S[i, j]
    return nodes[1:-1], W, C, X, S


def bump(tn, eps, v1, v2):
    """Fixed smooth test profile x(v), supported in [v1, v2], sampled at nodes."""
    v = 1 - np.exp(-tn)
    u = (v - v1) / (v2 - v1)
    f = np.where((u > 0) & (u < 1), np.exp(-1 / np.clip(u * (1 - u), 1e-300, None)), 0.0)
    return f * np.sin(2 * np.pi * u)


def run(eps=0.1, h=0.02, Ts=(4, 6, 8, 12, 16, 20, 24)):
    out = []
    for T in Ts:
        tn, W, C, X, S = assemble(eps, T, h)
        J_C = polar_J(W, C); J_K = polar_J(W, X); J_s = polar_J(W, S)
        ok = [check_J(W, J)['ok'] for J in (J_C, J_K, J_s)]
        nuC = symplectic_eigs(C, W)
        G_K = covariance(W, J_K); G_s = covariance(W, J_s)
        dE_K = float(np.trace(C @ G_K) - nuC.sum())   # <C>_K - <C>_C >= 0
        dE_s = float(np.trace(C @ G_s) - nuC.sum())
        rec = dict(T=T, v_max=float(1 - np.exp(-T)), n=len(tn), J_ok=[bool(o) for o in ok],
                   nuC_low=[float(x) for x in nuC[:4]], nuC_low_times_T=[float(x * T) for x in nuC[:4]],
                   dE_K=dE_K, dE_s=dE_s)
        for name, (v1, v2) in dict(mid=(0.3, 0.6), near_eps=(0.11, 0.2), near_corner=(0.9, 0.99)).items():
            f = bump(tn, eps, v1, v2)
            rec['gC_' + name] = float(f @ W @ J_C @ f)
            rec['gK_' + name] = float(f @ W @ J_K @ f)
        out.append(rec)
        print(json.dumps({k: (round(x, 6) if isinstance(x, float) else x) for k, x in rec.items()}), flush=True)
    return out


if __name__ == '__main__':
    eps = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
    h = float(sys.argv[2]) if len(sys.argv) > 2 else 0.02
    res = run(eps, h)
    json.dump(dict(eps=eps, h=h, runs=res), open(os.path.dirname(os.path.abspath(__file__)) + f'/../results/clock_form_fem_eps{eps}_h{h}.json', 'w'), indent=1)
