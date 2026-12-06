"""Fourier kernel of omega_K's current two-point difference relative to omega_s, in J_s's coordinate psi.
G(f,f) = sum_{n,n'} conj(fh(n)) Gh(n,n') fh(n'),  fh(n) = (1/2pi) int f e^{-in psi}.
Gh(n,n') = (2pi)^2 [ sum_m d_m(n)^* d_m(n') / (2 k_m)  -  (J_s part) ],  d_m(n) = (1/2pi) int dF_m e^{-in psi}... (FFT).
Checks the structure the proof needs:
  pair block (n > 0, n' < 0):  Gh(n,n') (n + |n'|) -> C real (independent of n, n')
  number block (n, n' > 0):    |Gh(n,n')| small, decaying off the diagonal."""
import os
import sys, numpy as np
from scipy.special import j0, y0
from scipy.optimize import brentq
EPS = 0.1; a = EPS**2; ell = 1 - a; M = 3000; NG = 2**15
Dfun = lambda k: j0(k*a)*y0(k) - y0(k*a)*j0(k)
grid = np.linspace(0.5, np.pi*(M + 3)/ell, 60*(M + 3)); vals = Dfun(grid); ks = []
for i in np.nonzero(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]:
    ks.append(brentq(Dfun, grid[i], grid[i + 1], xtol=1e-13, rtol=1e-15))
k = np.array(ks[:M]); q = np.pi*np.arange(1, M + 1)/ell
x, w = np.polynomial.legendre.leggauss(32); e = np.linspace(a, 1, 3001)
S = ((e[1:] - e[:-1])[:, None]*(x + 1)/2 + e[:-1, None]).ravel(); Wq = ((e[1:] - e[:-1])[:, None]*w/2).ravel()
ufun = lambda kk, s: np.sqrt(s)*(j0(np.outer(kk, s))*y0(kk*a)[:, None] - y0(np.outer(kk, s))*j0(kk*a)[:, None])
norm = np.concatenate([np.sqrt((ufun(k[i:i+200], S)**2) @ Wq) for i in range(0, M, 200)])
psi = 2*np.pi*np.arange(NG)/NG; s = a + ell*psi/(2*np.pi)
nf = np.fft.fftfreq(NG, 1/NG).astype(int)
NB = 300                                   # levels kept: n in [-NB, NB] \ {0}
sel = np.r_[1:NB + 1, NG - NB:NG]          # fft indices of n = 1..NB and -NB..-1
lev = nf[sel]
Gh = np.zeros((len(sel), len(sel)), complex)
for fam, sg in (('K', 1), ('S', -1)):
    for i in range(0, M, 100):
        if fam == 'K': kk = k[i:i+100]; U = ufun(kk, s)/norm[i:i+100, None]
        else: kk = q[i:i+100]; U = np.sqrt(2/ell)*np.sin(np.outer(kk, s - a))
        d = (np.fft.fft(np.exp(-1j*np.outer(kk, s))*U, axis=1)/NG)[:, sel]*(1j*lev)   # Fourier coeffs of dF
        Gh += sg*(2*np.pi)**2*(d.conj().T*(1/(2*kk))) @ d
# Fourier coefficient d(n) multiplies e^{+in psi}; G(f,f) pairs with fh(-n) ... report in terms of levels
W = 0.25*(1/a - 1)
print(f'W = int w ds = {W:.4f}')
print('pair block  Gh(n, -n2) * (n + n2):')
for n, n2 in ((1, 1), (5, 5), (20, 20), (50, 50), (100, 100), (200, 200), (10, 100), (100, 10), (30, 250), (250, 30)):
    i, j = np.where(lev == n)[0][0], np.where(lev == -n2)[0][0]
    print(f'  n={n:<4} n2={n2:<4} {Gh[i, j]*(n + n2):+.5f}')
print('number block Gh(n, n2):')
for n, n2 in ((1, 1), (20, 20), (100, 100), (250, 250), (20, 21), (100, 110), (100, 200)):
    i, j = np.where(lev == n)[0][0], np.where(lev == n2)[0][0]
    print(f'  n={n:<4} n2={n2:<4} {Gh[i, j]:+.3e}   n*n2*|G| = {n*n2*abs(Gh[i, j]):.3e}')
# (the original run also saved the arrays Gh and lev to a temporary directory; not needed for the printed output)
