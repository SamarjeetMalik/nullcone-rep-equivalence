"""Second regulator for omega_K's clock energy relative to J_s: sharp cutoff N in J_s's Fourier modes.

In psi (J_s's flat coordinate), a real current test function f has coefficients fhat(n) = (1/2pi) int f e^{-in psi}.
The current two-point difference of omega_K relative to omega_s is the Hermitian form
    G(f, f) = sum_{n, n'} [ fhat(n)^* A_{n n'} fhat(n') + 2 Re( fhat(n) B_{n n'} fhat(n') ) ],  n, n' >= 1,
with A (number block) and B (pair block) read off from the K mode overlaps:
    o_m(n) := int dpsi_F_m e^{+in psi} dpsi / ... (positive-frequency content of mode m at J_s level n)
Concretely, omega_J(j(f)^2) = sum_m |int f dF_m|^2/(2k_m); write dF_m = sum_n [p_m(n) e^{-in psi} + r_m(n) e^{+in psi}]
(p: J_s-positive frequency, r: negative). Then
    A_{n n'} = (2pi)^2 sum_m [ p_m(n) p_m(n')^* + r_m(n)^* r_m(n') ]/(2k_m)  - (J_s part, diagonal n/(4pi) (2pi)^2 ... )
We avoid bookkeeping errors by computing the cutoff energy directly:
    c_kin(N) = int atil(psi0) G_N(psi0) dpsi0,   G_N = sum_m |(P_N dF_m)(psi0)|^2/(2k_m) - same for E,
where P_N keeps Fourier levels |n| <= N (sharp, even regulator). This is the point-split construction with
rho_hat = 1_{|n| <= N} instead of a Gaussian. Mode sums run to M >> N.
"""
import sys, numpy as np
sys.argv += []
from scipy.special import j0, y0
from scipy.optimize import brentq
EPS = 0.1; a = EPS**2; ell = 1 - a
M = int(sys.argv[1]); NG = 2**int(sys.argv[2]); Ns = [int(t) for t in sys.argv[3].split(',')]
Dfun = lambda k: j0(k*a)*y0(k) - y0(k*a)*j0(k)
grid = np.linspace(0.5, np.pi*(M + 3)/ell, 60*(M + 3)); vals = Dfun(grid); ks = []
for i in np.nonzero(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]:
    ks.append(brentq(Dfun, grid[i], grid[i + 1], xtol=1e-13, rtol=1e-15))
k = np.array(ks[:M]); q = np.pi*np.arange(1, M + 1)/ell
x, w = np.polynomial.legendre.leggauss(32); e = np.linspace(a, 1, 3001)
S = ((e[1:] - e[:-1])[:, None]*(x + 1)/2 + e[:-1, None]).ravel(); Wq = ((e[1:] - e[:-1])[:, None]*w/2).ravel()
ufun = lambda kk, s: np.sqrt(s)*(j0(np.outer(kk, s))*y0(kk*a)[:, None] - y0(np.outer(kk, s))*j0(kk*a)[:, None])
norm = np.concatenate([np.sqrt((ufun(k[i:i+200], S)**2) @ Wq) for i in range(0, M, 200)])
psi = 2*np.pi*np.arange(NG)/NG; s = a + ell*psi/(2*np.pi); v = np.sqrt(s)
atil = np.pi*(1 - v)/(1 - EPS**2)
atil[0] = 0.5*(atil[0] + 0.0)   # trapezoid value at the jump (0+ side pi/(1+eps), 2pi- side 0); the glue spike sits here
nf = np.fft.fftfreq(NG, 1/NG)
acc = {N: np.zeros(NG) for N in Ns}
for fam in ('K', 'S'):
    sg = 1 if fam == 'K' else -1
    for i in range(0, M, 100):
        if fam == 'K': kk = k[i:i+100]; U = ufun(kk, s)/norm[i:i+100, None]
        else: kk = q[i:i+100]; U = np.sqrt(2/ell)*np.sin(np.outer(kk, s - a))
        FF = np.fft.fft(np.exp(-1j*np.outer(kk, s))*U, axis=1)
        for N in Ns:
            g = np.fft.ifft(FF*(1j*nf)*(np.abs(nf) <= N), axis=1)
            acc[N] += sg*(np.abs(g)**2/(2*kk[:, None])).sum(0)
dpsi = 2*np.pi/NG
print(f'sharp Fourier cutoff, M = {M}, grid {NG}')
for N in Ns:
    print(f'N = {N:<6} c_kin = {np.sum(atil*acc[N])*dpsi:+.6f}', flush=True)
