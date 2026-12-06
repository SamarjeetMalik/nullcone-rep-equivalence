"""
Finite-mode model of the linearized radiative sector on one null generator /
one angular harmonic of the incoming null cone in Chandrasekaran,
arXiv:2611.34924 (eqs. D.42a-D.44, C.16b, 4.7, 4.32).

Phase space: real x(v) on [eps, 1], x(eps) = x(1) = 0, with x = v h.
Symplectic form (D.42a/D.43):   Omega(x, y) = kappa * int [(dx) y - (dy) x] dv
Focusing form (C.16b, linear z^1 part, h = x / v):
                                 Xi(x) = (1/4) int v (d_v h)^2 dv
Basis: Dirichlet sines phi_n(v) = sqrt(2/L) sin(n pi (v - eps)/L), L = 1 - eps.

Conventions (hbar = 1):
  * c = coefficient vector, Omega(x, y) = c_x^T W c_y  (W antisymmetric).
  * Pure Gaussian state <-> complex structure J with J^2 = -1,
    J^T W J = W, W J positive (Omega(x, J x) > 0).
  * Covariance Gamma = 1/2 <{c, c}> = -1/2 J W^{-1}.
  * Shale:  ||beta||_HS^2 = (1/8) tr[(J1 - J2)^2].
  * Displacement d: |alpha|^2 = (1/2) Omega(d, J d).
  * <Weyl(c^T K c)> = tr(K Gamma) + m^T K m;  inf over states = sum of
    symplectic eigenvalues of K (Williamson).
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh, sqrtm


def omega_matrix(N, eps, kappa):
    """W_mn = Omega(phi_m, phi_n) = 2 kappa int phi_m' phi_n (exact)."""
    L = 1.0 - eps
    n = np.arange(1, N + 1)
    M, Nn = np.meshgrid(n, n, indexing="ij")
    with np.errstate(divide="ignore", invalid="ignore"):
        W = 4.0 * kappa * M * Nn * (1 - (-1.0) ** (M + Nn)) / (L * (Nn**2 - M**2))
    W[M == Nn] = 0.0
    return W


_GL16 = leggauss(16)


def quad_nodes(eps, npts, breaks=(0.55,)):
    """Composite 16-point Gauss-Legendre on ~npts/16 equal panels of
    [eps, 1]; panel edges include `breaks` so weight jumps sit on edges."""
    npan = max(1, npts // 16)
    edges = np.linspace(eps, 1.0, npan + 1)
    edges = np.unique(np.concatenate([edges, [b for b in breaks if eps < b < 1]]))
    t, w = _GL16
    a, b = edges[:-1, None], edges[1:, None]
    v = (a + (b - a) * (t[None, :] + 1) / 2).ravel()
    ww = ((b - a) / 2 * w[None, :]).ravel()
    return v, ww


def basis(N, eps, v):
    L = 1.0 - eps
    n = np.arange(1, N + 1)[:, None]
    arg = n * np.pi * (v[None, :] - eps) / L
    phi = np.sqrt(2 / L) * np.sin(arg)
    dphi = np.sqrt(2 / L) * (n * np.pi / L) * np.cos(arg)
    return phi, dphi


def focusing_matrix(N, eps, npts=None, smooth=None):
    """K with Xi(x) = c^T K c, Xi = 1/4 int v (d(x/v))^2 dv.
    smooth=delta applies a heat-kernel damping exp(-delta (n pi/L)^2) to each
    mode (UV-regularized control)."""
    npts = npts or max(400, 12 * N)
    v, w = quad_nodes(eps, npts)
    phi, dphi = basis(N, eps, v)
    dh = dphi / v - phi / v**2  # d/dv (phi/v)
    K = 0.25 * (dh * (v * w)) @ dh.T
    if smooth is not None:
        L = 1 - eps
        n = np.arange(1, N + 1)
        g = np.exp(-smooth * (n * np.pi / L) ** 2)
        K = g[:, None] * K * g[None, :]
    return 0.5 * (K + K.T)


def weight_metric(N, eps, wfun, npts=None):
    """G_mn = int w(v) phi_m phi_n dv."""
    npts = npts or max(400, 12 * N)
    v, w = quad_nodes(eps, npts)
    phi, _ = basis(N, eps, v)
    G = (phi * (wfun(v) * w)) @ phi.T
    return 0.5 * (G + G.T)


def polar_J(W, G):
    """Complex structure compatible with W, from the polar decomposition of
    W relative to the positive metric G. Returns J acting on coefficient
    vectors: Omega(x, J y) = x^T W J y is symmetric positive."""
    lg, Ug = eigh(G)
    if lg.min() <= 0:
        raise ValueError("metric not positive definite")
    Gh = (Ug * lg**0.5) @ Ug.T
    Ghi = (Ug * lg**-0.5) @ Ug.T
    B = Ghi @ W @ Ghi              # antisymmetric
    lam, U = eigh(B.T @ B)         # B^T B = -B^2 >= 0
    if lam.min() <= 0:
        raise ValueError("degenerate truncated symplectic form")
    Bi = U @ np.diag(lam**-0.5) @ U.T
    JB = Bi @ B                    # orthogonal, antisymmetric, J^2 = -1
    # operator J with Omega(x, J x) > 0; sign fixed by the check below
    J = Ghi @ JB @ Gh
    if np.trace(W @ J) < 0:        # W J must be positive definite
        J = -J
    return J


def check_J(W, J, tol=1e-8):
    n = J.shape[0]
    e1 = np.abs(J @ J + np.eye(n)).max()
    e2 = np.abs(J.T @ W @ J - W).max() / np.abs(W).max()
    S = W @ J
    e3 = np.abs(S - S.T).max() / np.abs(S).max()
    mineig = np.linalg.eigvalsh(0.5 * (S + S.T)).min()
    return dict(J2=e1, symp=e2, sym=e3, pos=mineig, ok=(e1 < tol and e2 < tol and e3 < tol and mineig > 0))


def covariance(W, J):
    G = -0.5 * J @ np.linalg.inv(W)
    return 0.5 * (G + G.T)


def shale_hs2(J1, J2):
    D = J1 - J2
    return float(np.trace(D @ D).real / 8.0)


def symplectic_eigs(K, W):
    """Williamson symplectic eigenvalues nu of positive K w.r.t. W."""
    ev = np.linalg.eigvals(np.linalg.solve(W, K))
    nu = np.sort(np.abs(ev.imag))
    return nu[::2] if np.allclose(nu[::2], nu[1::2], rtol=1e-6, atol=1e-9) else nu[::2]


def project_low(J, Wfull, Kmodes):
    """Restrict a comparison to the first Kmodes basis functions."""
    return J[:Kmodes, :Kmodes]


def current_metric(N, eps, rho, npts=None):
    """G_mn = int rho(v) phi_m' phi_n' dv  (weighted L^2 metric on the current x').
    Its polar complex structure is the periodic ("glued") vacuum in the coordinate
    u with du = dv / rho(v)."""
    npts = npts or max(400, 12 * N)
    v, w = quad_nodes(eps, npts)
    _, dphi = basis(N, eps, v)
    G = (dphi * (rho(v) * w)) @ dphi.T
    return 0.5 * (G + G.T)
