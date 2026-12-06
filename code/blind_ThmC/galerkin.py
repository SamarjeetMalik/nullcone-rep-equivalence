"""Method G: Galerkin in the exact J_s eigenbasis.
Real basis on [a,1], a=eps^2, sigma=s-a, l=1-a, q_n=pi n/l:
  c_n = sin(2 q_n sigma)/2,  d_n = (1-cos(2 q_n sigma))/2,  n=1..N.
Omega(x,y)=2 kappa int x_s y ds (kappa=1). Quadratic forms (H=1/2 x^T A x):
  K: A = int x_s y_s ds
  Xi: A = int (x_s y_s - x y/(4 s^2)) ds
  L: A = int s x_s y_s ds
J from finite system: M = -S^{-1} A, J = M (-M^2)^{-1/2}.
Report (1/8) tr (J1-J2)^2.
"""
import numpy as np, sys
from numpy.polynomial.legendre import leggauss

def quad_nodes(a, b, panels, order=12):
    x, w = leggauss(order)
    e = np.linspace(a, b, panels + 1)
    h = np.diff(e)
    X = (e[:-1, None] + (x[None, :] + 1) * h[:, None] / 2).ravel()
    W = (w[None, :] * h[:, None] / 2).ravel()
    return X, W

def build(eps, N):
    a = eps**2; l = 1 - a
    q = np.pi * np.arange(1, N + 1) / l
    s, w = quad_nodes(a, 1.0, panels=max(400, 6 * N), order=16)
    sig = s - a
    ph = 2 * np.outer(q, sig)
    B = np.vstack([np.sin(ph) / 2, (1 - np.cos(ph)) / 2])          # values
    dB = np.vstack([q[:, None] * np.cos(ph), q[:, None] * np.sin(ph)])  # derivatives
    S = 2 * (dB * w) @ B.T                     # Omega(b_i,b_j)=2 int b_i' b_j
    S = (S - S.T) / 2
    AK = (dB * w) @ dB.T
    AXi = AK - (B * (w / (4 * s**2))) @ B.T
    AL = (dB * (w * s)) @ dB.T
    return S, AK, AXi, AL

def Jof(S, A):
    A = (A + A.T) / 2
    Lc = np.linalg.cholesky(A)
    Y = -Lc.T @ np.linalg.solve(S, Lc)
    Y = (Y - Y.T) / 2
    ev, U = np.linalg.eigh(1j * Y)
    JY = (-1j * (U * np.sign(ev)) @ U.conj().T).real
    return np.linalg.solve(Lc.T, JY @ Lc.T)

def t8(J1, J2):
    D = J1 - J2
    return np.trace(D @ D) / 8

if __name__ == "__main__":
    for eps in (0.1, 0.3):
        for N in (25, 50, 100, 200, 400):
            S, AK, AXi, AL = build(eps, N)
            Js, JK, JL = Jof(S, AK), Jof(S, AXi), Jof(S, AL)
            # sanity: J^2=-1, J_s exactness check
            err = max(np.abs(J @ J + np.eye(2 * N)).max() for J in (Js, JK, JL))
            print(f"eps={eps} N={N:4d}  Ks={t8(JK,Js):.6e}  sL={t8(Js,JL):.6f}  KL={t8(JK,JL):.6f}  |J^2+1|max={err:.1e}", flush=True)
