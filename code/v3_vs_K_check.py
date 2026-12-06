"""Key limit for 'v3 state vs J_K': per-mode variance ratios against the flat vacuum J_P (= J_v).
The proof needs Var_s(a_n)/Var_P(a_n) -> 1 and Var_K(a_n)/Var_P(a_n) -> 1 (same for b_n), while
v3's state has Var_3(q_n)/Var_P(q_n) = c for every n.  a_n, b_n: cos/sin coefficients of chi at
frequency 2 pi n / a in v.  hbar = kappa = 1."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from ncmodel import omega_matrix, polar_J, covariance, current_metric, focusing_matrix, quad_nodes, basis
EPS = 0.1; a = 1 - EPS; N = 1024
W = omega_matrix(N, EPS, 1.0)
GP = covariance(W, polar_J(W, current_metric(N, EPS, lambda v: np.ones_like(v))))
GS = covariance(W, polar_J(W, current_metric(N, EPS, lambda v: 1.0 / v)))
GK = covariance(W, polar_J(W, focusing_matrix(N, EPS)))
v, w = quad_nodes(EPS, 16000); phi, _ = basis(N, EPS, v)
print(" n   Var_s/Var_P(a)  (b)     Var_K/Var_P(a)  (b)")
for n in [1, 2, 4, 8, 16, 32, 64, 128]:
    th = 2 * np.pi * n * (v - EPS) / a
    la = phi @ ((2 / a) * np.cos(th) * w); lb = phi @ ((2 / a) * np.sin(th) * w)
    r = lambda G, l: float(l @ G @ l) / float(l @ GP @ l)
    print(f"{n:3d}   {r(GS, la):.5f}  {r(GS, lb):.5f}    {r(GK, la):.5f}  {r(GK, lb):.5f}", flush=True)
