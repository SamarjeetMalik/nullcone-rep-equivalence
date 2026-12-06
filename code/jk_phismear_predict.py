"""Predicted phi-smearing shift of omega_K's kinetic constant (relative to J_s), from the leading kernel.

Leading pair kernel near the glue point, in J_s's coordinate psi:
    G_lead(f,f) = (L/2pi) int int f(psi) f(psi') 1[opposite sides]/|psi - psi'| + (log-singular, regulator-blind),
    L = -W ell/(4 pi kappa).  A psi-translation family has total opposite-sides mass 1, so the point mass is m = L/2pi.
phi-smearing: f(psi) = rho_h(chi(psi) - phi0), chi' = alpha_+ = (1+eps)/(2eps) on the eps side, alpha_- = (1+eps)/2 on
the corner side, r = alpha_+/alpha_- = 1/eps. The shift relative to psi-smearing is
    c_phi - c_psi = m [ atil(0+)(lam_+ - 1/2) + atil(2pi-)(lam_- - 1/2) ],
    lam_+ = int_{phi0>0} int_{u>0} int_{w<0} rho(u-phi0) rho(w-phi0) 2r/(u + r|w|),
    lam_- = int_{phi0<0} (same, with 2 in place of 2r).
For the clock atil(2pi-) = 0, so only lam_+ enters. Gaussian rho of unit width. Two quadratures:
(i) polar grid in (u,|w|) with phi0 on a grid; (ii) adaptive dblquad with the phi0 integral in closed form."""
import numpy as np
from scipy import integrate
from scipy.special import erf
rho = lambda x: np.exp(-x**2/2)/np.sqrt(2*np.pi)
def lam_grid(r, nR=4000, nT=2000, nP=400):
    R = np.linspace(0, 14, nR + 1)[1:] - 7/nR; th = (np.arange(nT) + 0.5)*(np.pi/2)/nT; P = (np.arange(nP) + 0.5)*8/nP
    c, s = np.cos(th), np.sin(th); out = 0.0
    for p in P:
        out += np.sum(rho(np.outer(R, c) - p)*rho(-np.outer(R, s) - p)*(2*r/(c + r*s))[None, :])
    return out*(14/nR)*(np.pi/2/nT)*(8/nP)
def lam_quad(r, side=+1):
    # int over phi0 of rho(u-p) rho(w-p): Gaussian in p centred at (u+w)/2; side=+1: p>0, side=-1: p<0
    def inner(u, w):
        mid = (u + w)/2; c = np.exp(-(u - w)**2/4)/(2*np.pi)
        return c*np.sqrt(np.pi)*(1 + side*erf(mid))/2
    pref = 2*r if side > 0 else 2.0
    return integrate.dblquad(lambda W, U: inner(U, -W)*pref/(U + r*W), 0, 12, 0, 12, epsabs=1e-10)[0]
print(f'check r=1: lam_+ grid {lam_grid(1.0):.6f}, quad {lam_quad(1.0):.6f}, lam_- quad {lam_quad(1.0, -1):.6f} (expect 0.5)')
for eps in (0.1, 0.3):
    ell = 1 - eps**2; W = 0.25*(1/eps**2 - 1); m = -W*ell/(8*np.pi**2); atp = np.pi/(1 + eps); r = 1/eps
    lg, lq, lm = lam_grid(r), lam_quad(r), lam_quad(r, -1)
    print(f'eps={eps}: r={r:.4f}  lam_+ grid {lg:.6f} quad {lq:.6f}  lam_- {lm:.6f}  m={m:.6f}  atil(0+)={atp:.5f}  '
          f'predicted shift (clock) = {m*atp*(lq - 0.5):+.5f};  shift for a weight continuous at glue = {m*(lq + lm - 1):+.4f} x b(glue)')
