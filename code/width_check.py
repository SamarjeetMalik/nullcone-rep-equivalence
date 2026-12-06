"""Width of the flat vacuum J_P (= J_v) on cosine coefficients, for the width constant ([main paper], prop:width).
chi = sum_k a_k cos(2 pi k (v-eps)/a) + b_k sin(...); prediction Var(a_k) = hbar / (4 pi kappa k)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from ncmodel import omega_matrix, polar_J, covariance, current_metric, quad_nodes, basis
for eps in [0.1, 0.3]:
    a = 1 - eps; N = 512
    W = omega_matrix(N, eps, 1.0)
    G = covariance(W, polar_J(W, current_metric(N, eps, lambda v: np.ones_like(v))))
    v, w = quad_nodes(eps, 8000); phi, _ = basis(N, eps, v)
    for k in [1, 2, 5, 10, 20]:
        ell = phi @ ((2 / a) * np.cos(2 * np.pi * k * (v - eps) / a) * w)
        print(eps, k, "Var(a_k) * 4 pi kappa k / hbar =", round(float(ell @ G @ ell) * 4 * np.pi * k, 6))
