"""Data for the Bessel-mode figure (Theorem C): k_m/q_m, |beta_mn|^2 and partial Hilbert-Schmidt sums.
Same construction as code/bessel_check.py (eps = 0.1, kappa = 1): exact Bessel modes u_m, Dirichlet sines u0_n,
|beta_mn| = |(1/8) int e^{-i(k_m+q_n)s} u_m u0_n s^{-2} ds| / (sqrt(k_m q_n)(k_m + q_n))  (Lemma `lem:exact`).
Output: figures/bessel_data.npz.  Usage: python bessel_data.py M"""
import os
import sys, numpy as np
from scipy.special import j0, y0
from scipy.optimize import brentq
EPS = 0.1; a = EPS**2; ell = 1 - a
M = int(sys.argv[1]) if len(sys.argv) > 1 else 600
D = lambda k: j0(k*a)*y0(k) - y0(k*a)*j0(k)
grid = np.linspace(0.5, np.pi*(M + 2)/ell, 400*(M + 2)); vals = D(grid); ks = []
for i in np.nonzero(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]:
    ks.append(brentq(D, grid[i], grid[i + 1], xtol=1e-14))
k = np.array(ks[:M]); q = np.pi*np.arange(1, M + 1)/ell
x, w = np.polynomial.legendre.leggauss(24); e = np.linspace(a, 1, 4001)
S = ((e[1:] - e[:-1])[:, None]*(x + 1)/2 + e[:-1, None]).ravel(); W = ((e[1:] - e[:-1])[:, None]*w/2).ravel()
B = np.zeros((M, M))
U0 = np.sqrt(2/ell)*np.sin(np.outer(q, S - a)); U0 /= np.sqrt((U0**2) @ W)[:, None]
G = (np.exp(-1j*np.outer(q, S))*U0*(W/S**2)[None, :])        # E_n-side factor with weights
for i in range(0, M, 50):
    kk = k[i:i+50]
    U = np.sqrt(S)*(j0(np.outer(kk, S))*y0(kk*a)[:, None] - y0(np.outer(kk, S))*j0(kk*a)[:, None])
    U /= np.sqrt((U**2) @ W)[:, None]
    V = (np.exp(-1j*np.outer(kk, S))*U) @ G.T/8                 # V(F_m, E_n) with e^{-i(k+q)s}
    B[i:i+50] = np.abs(V)**2/(np.outer(kk, q)*(kk[:, None] + q[None, :])**2)
SM = np.array([B[:m, :m].sum() for m in range(1, M + 1)])
np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bessel_data.npz'), k=k, q=q, B=B, SM=SM, eps=EPS)
print(f'M = {M}: k_m/q_m at m = 1, 10, 100: {k[0]/q[0]:.4f} {k[9]/q[9]:.5f} {k[99]/q[99]:.6f};  S_M at M = {min(100,M)}, {min(300,M)}, {M}: {SM[min(100,M)-1]:.7f} {SM[min(300,M)-1]:.7f} {SM[-1]:.7f}')
print(f'max over m,n <= {M} of |beta_mn| sqrt(mn)(m+n): {np.max(np.sqrt(B)*np.sqrt(np.outer(np.arange(1,M+1),np.arange(1,M+1)))*(np.arange(1,M+1)[:,None]+np.arange(1,M+1)[None,:])):.4f}')
