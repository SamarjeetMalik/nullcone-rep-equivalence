"""
Spectral test of whether the clock's quadratic part C, normal-ordered relative to J_v
(the flat vacuum in v on the glued circle; v3's state if c = 1), is bounded below.

Trial states: omega_chi = the flat vacuum in a coordinate chi(phi), where
phi = 2 pi (v - eps)/(1 - eps) and chi is a smooth diffeomorphism of the glued circle
fixing the glue point phi = 0. Such chi are implementable, so omega_chi is a vector state
in J_v's Fock space.

Two independent evaluations of <:C:_v>_chi:
 (1) SPECTRAL: Fourier basis e = cos(n phi) - 1, sin(n phi), n <= N, of V0. The covariance
     of the coefficients in omega_chi is built from Bogoliubov overlaps
     int sin/cos(n phi) chi'(phi) cos/sin(k chi(phi)) dphi, k <= KMAX, and
     <:C:> = tr(K (Gamma_chi - Gamma_v)), with K the Gram matrix of C (Gauss-Legendre
     quadrature; the weight is smooth on the open interval).
 (2) FORMULA (point splitting, kinetic part only):
     <:C_kin:>_chi = -(1/(24 pi kappa)) int a(phi) [ {chi;phi} + (chi'^2 - 1)/2 ] dphi,
     a(phi) = (1 - v)/(4 v) * 2 pi/(1 - eps),  {chi;phi} = h'' - h'^2/2,  h = ln chi'.
Conventions (hbar = 1, as ncmodel.py): Var_v(a_n) = Var_v(b_n) = 1/(4 pi kappa n),
<c^T K c> = tr(K Gamma).
"""
import os
import sys, json
import numpy as np
from numpy.polynomial.legendre import leggauss

KAPPA = 1.0


def sigma(x):
    return 0.5 * (1 + np.tanh(x))


def make_chi(hprime_fun, G=2**16):
    """chi on a uniform periodic grid from a smooth periodic h' (mean removed)."""
    ph = np.arange(G) * 2 * np.pi / G
    hp = hprime_fun(ph); hp = hp - hp.mean()
    k = np.fft.rfftfreq(G, d=1.0 / G)
    Hp = np.fft.rfft(hp)
    Hh = np.zeros_like(Hp); Hh[1:] = Hp[1:] / (1j * k[1:])
    h = np.fft.irfft(Hh, n=G)
    Hpp = Hp * 1j * k; hpp = np.fft.irfft(Hpp, n=G)
    e = np.exp(h); chip = 2 * np.pi * e / e.mean() / (2 * np.pi)   # mean of chi' = 1
    # chi(phi) = int_0^phi chi' via spectral integration of (chi' - 1)
    Cp = np.fft.rfft(chip - 1.0); Ci = np.zeros_like(Cp); Ci[1:] = Cp[1:] / (1j * k[1:])
    q = np.fft.irfft(Ci, n=G); chi = ph + q - q[0]
    return ph, chi, chip, hp, hpp


def gram_K(N, eps, nq=8000):
    x, w = leggauss(nq)
    ph = (x + 1) * np.pi; wq = w * np.pi
    v = eps + (1 - eps) * ph / (2 * np.pi); k0 = 2 * np.pi / (1 - eps)
    a = (1 - v) / (4 * v) * k0
    n = np.arange(1, N + 1)[:, None]
    E = np.empty((2 * N, nq)); D = np.empty((2 * N, nq))
    E[0::2] = np.cos(n * ph) - 1; D[0::2] = -n * np.sin(n * ph)
    E[1::2] = np.sin(n * ph);     D[1::2] = n * np.cos(n * ph)
    Kkin = (D * (wq * a)) @ D.T
    Kpot = -(E * (wq / (4 * k0 * v**3))) @ E.T
    return Kkin, Kpot


def omega_matrix(N):
    W = np.zeros((2 * N, 2 * N))
    for n in range(1, N + 1):
        W[2 * n - 2, 2 * n - 1] = -2 * np.pi * KAPPA * n
        W[2 * n - 1, 2 * n - 2] = 2 * np.pi * KAPPA * n
    return W


def gamma_v(N):
    n = np.repeat(np.arange(1, N + 1), 2)
    return np.diag(1.0 / (4 * np.pi * KAPPA * n))


def gamma_chi(N, KMAX, ph, chi, chip, chunk=256):
    """Covariance of (a_n, b_n) in the flat-chi vacuum.
    a_n = -(1/(pi n)) int x_phi sin(n phi), b_n = (1/(pi n)) int x_phi cos(n phi),
    <x_phi(1) x_phi(2)> = chi'1 chi'2 (1/4 pi kappa) sum_k k cos(k(chi1 - chi2))."""
    G = len(ph); dph = 2 * np.pi / G
    n = np.arange(1, N + 1)[:, None]
    # rows: functional for a_n and b_n against x_phi
    F = np.empty((2 * N, G))
    F[0::2] = -np.sin(n * ph) / (np.pi * n)
    F[1::2] = np.cos(n * ph) / (np.pi * n)
    F *= dph * chip[None, :]
    Gam = np.zeros((2 * N, 2 * N))
    for k0 in range(1, KMAX + 1, chunk):
        ks = np.arange(k0, min(KMAX, k0 + chunk - 1) + 1)[:, None]
        Cc = np.cos(ks * chi[None, :]); Ss = np.sin(ks * chi[None, :])
        A = F @ Cc.T; B = F @ Ss.T          # (2N, nk)
        wk = ks[:, 0] / (4 * np.pi * KAPPA)
        Gam += (A * wk) @ A.T + (B * wk) @ B.T
    return 0.5 * (Gam + Gam.T)


def formula_kin(eps, ph, chip, hp, hpp):
    v = eps + (1 - eps) * ph / (2 * np.pi); k0 = 2 * np.pi / (1 - eps)
    a = (1 - v) / (4 * v) * k0
    schw = hpp - 0.5 * hp**2
    f = a * (schw + 0.5 * (chip**2 - 1))
    return -np.sum(f) * (2 * np.pi / len(ph)) / (24 * np.pi * KAPPA)


def evaluate(hprime_fun, eps=0.1, N=300, KMAX=1500, G=2**16, Kmats=None):
    ph, chi, chip, hp, hpp = make_chi(hprime_fun, G)
    Kkin, Kpot = Kmats if Kmats is not None else gram_K(N, eps)
    Gc = gamma_chi(N, KMAX, ph, chi, chip); Gv = gamma_v(N)
    D = Gc - Gv
    return dict(spec_kin=float(np.trace(Kkin @ D)), spec_pot=float(np.trace(Kpot @ D)),
                formula_kin=float(formula_kin(eps, ph, chip, hp, hpp)),
                min_chip=float(chip.min()), max_chip=float(chip.max()))


# ---- trial families -------------------------------------------------------
def wrap(ph):
    """phi in (-pi, pi], centred on the glue point."""
    return (ph + np.pi) % (2 * np.pi) - np.pi


def glue_family(M, wl=None, wr=None):
    """h' = -M on (-wl, wr) around the glue point (left side = corner side, where a ~ 0;
    right side = the v = eps side, where a = a(0) > 0); mean removed afterwards."""
    wl = 2.0 / M if wl is None else wl
    wr = 2.0 / M**2 if wr is None else wr
    rl, rr = wl / 4, wr / 4
    def hp(ph):
        p = wrap(ph)
        return -M * (sigma((p + wl) / rl) - sigma((p - wr) / rr))
    return hp


def bump_family(A, c=1.0, w=0.4):
    """A smooth bump in h' centred at phi = c (interior), amplitude A: a control."""
    def hp(ph):
        p = wrap(ph - c)
        return A * np.exp(-(p / w)**2) * np.sin(np.pi * p / w)
    return hp


if __name__ == '__main__':
    eps = 0.1
    out = {}
    Kc = {}
    def K(N):
        if N not in Kc: Kc[N] = gram_K(N, eps)
        return Kc[N]
    # validation: identity and a smooth interior bump
    for name, f, N, KM in [('identity', lambda p: 0 * p, 100, 400),
                           ('bump A=0.5', bump_family(0.5), 150, 600),
                           ('bump A=1', bump_family(1.0), 150, 600),
                           ('bump A=1 (N=300,K=1200)', bump_family(1.0), 300, 1200)]:
        r = evaluate(f, eps, N, KM, Kmats=K(N)); out[name] = r
        print(name, json.dumps(r), flush=True)
    # glue-point family
    for M in (1, 2, 3, 4, 5, 6):
        for N, KM in ((300, 1500), (600, 3000)):
            r = evaluate(glue_family(M), eps, N, KM, Kmats=K(N)); out[f'glue M={M} N={N} K={KM}'] = r
            print('glue', M, N, KM, json.dumps(r), flush=True)
    json.dump(out, open(os.path.dirname(os.path.abspath(__file__)) + '/../results/clock_spectral.json', 'w'), indent=1)
