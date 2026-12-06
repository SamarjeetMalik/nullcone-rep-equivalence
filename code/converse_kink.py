"""Converse (necessity) test states: vacua in a smooth coordinate eta, eta' = w^{-2}/mean(w^{-2}).
Energy (point splitting; verified against Bogoliubov sums in clock_spectral.py):
    E(w) = (1/(24 pi kappa)) int atil [ 2 w''/w - (eta'^2 - 1)/2 ] dphi       (kappa = 1)
Kink at the glue point p = 0 (phi in (-pi, pi]):
    w = 1 + theta [ k(phi/delta) - K rho(phi) ],  k'' = psi odd, psi >= 0 on [-1,0], <= 0 on [0,1],
convex on the left (corner side), concave on the right (eps side); rho a fixed smooth step on [pi/2, 3pi/4]
that brings w back. Expect E ~ -C/delta for the clock (jump), ~ -delta^{q-1} for a right side ~ phi^q.
Also report the theorem's upper bound  2 theta |psi|_inf M_L/delta - theta mu/(6 H(delta)) + O(1) terms."""
import numpy as np
G = 2**20
ph = -np.pi + 2*np.pi*(np.arange(G) + 0.5)/G; dph = 2*np.pi/G
def bumpfun(s):  # C^inf bump on (0,1)
    out = np.zeros_like(s); m = (s > 0) & (s < 1); u = s[m]
    out[m] = np.exp(-1/(u*(1-u)))*np.exp(4); return out
def psi(s):      # odd, >= 0 on [-1,0], <= 0 on [0,1]
    return bumpfun(s + 1) - bumpfun(s)
# k' = int psi, k = int k' ; K = total rise of k
ss = np.linspace(-1.2, 1.2, 240001); ds = ss[1]-ss[0]
kp_s = np.cumsum(psi(ss))*ds; K = np.sum(kp_s)*ds
def k_and_derivs(x):
    kp = np.interp(x, ss, kp_s, left=0, right=0)
    k = np.interp(x, ss, np.cumsum(kp_s)*ds, left=0, right=K)
    return k, kp, psi(x)
def step(x):     # smooth step 0 -> 1 on [pi/2, 3pi/4]
    a, b = np.pi/2, 3*np.pi/4; t = np.clip((x-a)/(b-a), 0, 1)
    f = lambda u: np.where(u > 0, np.exp(-1/np.where(u > 0, u, 1)), 0)
    return f(t)/(f(t)+f(1-t))
r = step(ph); r1 = np.gradient(r, dph); r2 = np.gradient(r1, dph)
def energy(atil, delta, theta):
    k, kp, kpp = k_and_derivs(ph/delta)
    w = 1 + theta*(k - K*r); w2 = theta*(kpp/delta**2 - K*r2)
    assert w.min() > 0.4
    eta_p = w**-2; eta_p /= eta_p.mean()
    E = np.sum(atil*(2*w2/w - (eta_p**2 - 1)/2))*dph/(24*np.pi)
    J = np.sum(atil*w2/w)*dph
    return E, J, w.min(), w.max()
eps = 0.1; k0 = 2*np.pi/(1-eps)
phi02 = np.mod(ph, 2*np.pi)                          # clock coordinate phi in (0, 2pi), glue at 0
v = eps + (1-eps)*phi02/(2*np.pi)
cases = {
  'clock in J_v frame (jump pi/(2eps) -> 0)': k0*(1-v)/(4*v),
  'clock in J_s frame (jump pi/(1+eps) -> 0)': np.pi*(1-v)/(1-eps**2),
  'right ~ phi^0.5, left ~ |phi| (finite flow time right)': np.where(ph > 0, np.abs(ph)**0.5, np.abs(ph)),
  'control: a = 1 (bounded)': np.ones_like(ph),
  'control: |phi| both sides (log, not covered)': np.abs(ph),
}
theta = 0.4/K
print(f'K = {K:.5f}, theta = {theta:.4f}')
for name, a in cases.items():
    row = []
    for delta in (0.2, 0.1, 0.05, 0.025, 0.0125):
        E, J, wmin, wmax = energy(a, delta, theta)
        row.append(f'd={delta}: E={E:+.4f}')
    print(name, '|', ' '.join(row), flush=True)
