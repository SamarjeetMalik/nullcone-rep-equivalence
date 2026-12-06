"""
Is the clock's quadratic part C bounded below when normal-ordered relative to J_s or J_K?

Test (as code/clock_squeezed_min.py for J_v): for a pure quasifree reference J and its
first N normal modes D_N (a J-invariant symplectic subspace), the states that equal J on
D_N^Omega and are arbitrary on D_N satisfy
    inf <:C:_J> = sum nu(C|D_N) - tr(C|D_N Gamma_J|D_N),
because C's cross terms between D_N and D_N^Omega have the same expectation as in J.
Each such state is a finite-mode Bogoliubov transform of J, hence a vector in J's Fock space.
A value that decreases without bound in N shows :C:_J is unbounded below.

Galerkin basis: Fourier modes of the s-flat coordinate psi = 2 pi (s - eps^2)/(1 - eps^2),
s = v^2, on the glued circle: cos(n psi) - 1, sin(n psi), n <= M (a basis of V0).
J_s is exact in this basis (diagonal); J_K and J_v are computed as polar(Omega; form) in it.
Forms (on V0, x = v h):
    C  = (1/4) int [ (1-v)/v x_v^2 - x^2/v^3 ] dv     (clock quadratic part)
    Xi = (1/4) int [ x_v^2/v - x^2/v^3 ] dv           (corner focusing; ground state J_K)
    Fv = int x_v^2 dv                                 (ground state J_v)
Conventions as ncmodel.py (hbar = 1).
"""
import os
import sys, json
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh, eig
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from ncmodel import polar_J, check_J, covariance

KAPPA = 1.0


def matrices(M, eps, nq=12000):
    x, w = leggauss(nq)
    ps = (x + 1) * np.pi; wq = w * np.pi                 # psi in (0, 2 pi)
    s = eps**2 + (1 - eps**2) * ps / (2 * np.pi); v = np.sqrt(s)
    dpsi_dv = 2 * np.pi * 2 * v / (1 - eps**2)
    n = np.arange(1, M + 1)[:, None]
    E = np.empty((2 * M, nq)); Dp = np.empty((2 * M, nq))
    E[0::2] = np.cos(n * ps) - 1; Dp[0::2] = -n * np.sin(n * ps)
    E[1::2] = np.sin(n * ps);     Dp[1::2] = n * np.cos(n * ps)
    Dv = Dp * dpsi_dv                                     # d/dv
    dv = wq / dpsi_dv                                     # dv = dpsi / (dpsi/dv)
    def form(kin_w, pot_w):
        K = (Dv * (dv * kin_w)) @ Dv.T + (E * (dv * pot_w)) @ E.T
        return 0.5 * (K + K.T)
    C = form(0.25 * (1 - v) / v, -0.25 / v**3)
    X = form(0.25 / v, -0.25 / v**3)
    Fv = form(np.ones_like(v), np.zeros_like(v))
    W = np.zeros((2 * M, 2 * M))
    for k in range(1, M + 1):
        W[2 * k - 2, 2 * k - 1] = -2 * np.pi * KAPPA * k
        W[2 * k - 1, 2 * k - 2] = 2 * np.pi * KAPPA * k
    return W, C, X, Fv


def J_s_exact(M):
    J = np.zeros((2 * M, 2 * M))
    for k in range(M):
        J[2 * k, 2 * k + 1] = 1.0; J[2 * k + 1, 2 * k] = -1.0   # c -> -s, s -> c (as clock_spectral.py)
    return J


def low_mode_basis(W, J, H, N):
    """Real basis (2N columns) of the J-invariant subspace spanned by the N lowest normal
    modes of H, where J = polar(W; H). For J_s we pass H with J_s its ground state."""
    A = np.linalg.solve(W, H)
    lam, U = eig(A)
    idx = np.argsort(np.abs(lam.imag))
    lam, U = lam[idx], U[:, idx]
    cols = []
    for k in range(0, 2 * N, 2):
        u = U[:, k]
        cols += [u.real, u.imag]
    B = np.array(cols).T
    Q, _ = np.linalg.qr(B)
    return Q


def inf_energy(W, C, J, B):
    """inf over states equal to J off span(B) of <:C:_J>, with span(B) J-invariant."""
    WN = B.T @ W @ B
    CN = B.T @ C @ B; CN = 0.5 * (CN + CN.T)
    JN = np.linalg.lstsq(B, J @ B, rcond=None)[0]
    inv_err = np.abs(B @ JN - J @ B).max()
    GN = covariance(WN, JN)
    ev = np.linalg.eigvals(np.linalg.solve(WN, CN))
    nu = np.sort(np.abs(ev.imag))[::2]
    return float(nu.sum() - np.trace(CN @ GN)), float(inv_err)


def run(eps=0.1, Ms=(600, 1200), Ns=(25, 50, 100, 200)):
    out = {}
    for M in Ms:
        W, C, X, Fv = matrices(M, eps)
        Js = J_s_exact(M)
        chk = check_J(W, Js)
        JK = polar_J(W, X); Jv = polar_J(W, Fv)
        res = {}
        for name, J, H in (('J_s', Js, None), ('J_K', JK, X), ('J_v', Jv, Fv)):
            row = []
            for N in Ns:
                if name == 'J_s':
                    B = np.eye(2 * M)[:, :2 * N]          # exact J_s modes
                else:
                    B = low_mode_basis(W, J, H, N)
                e, err = inf_energy(W, C, J, B)
                row.append((N, e, err))
            res[name] = row
            print(f'eps={eps} M={M} {name}: ' + ' '.join(f'N={N}:{e:.4f}(inv {err:.0e})' for N, e, err in row), flush=True)
        out[M] = dict(Js_check=bool(chk['ok']), res=res)
    return out


if __name__ == '__main__':
    eps = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
    out = run(eps)
    json.dump({str(k): v for k, v in out.items()}, open(os.path.dirname(os.path.abspath(__file__)) + f'/../results/clock_squeezed_refs_eps{eps}.json', 'w'), indent=1)
