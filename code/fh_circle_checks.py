"""Checks for the circle Fewster-Hollands bound ([companion paper]).
(1) Cayley identity: for b smooth, vanishing near phi = pi, G(v) = b(phi(v))^2 (1+v^2)/2, v = tan(phi/2):
    int (d sqrt(G)/dv)^2 dv  ==  int b'^2 dphi - (1/4) int b^2 dphi.
(2) c = 1 normalisation: with Var(a_n) = Var(b_n) = 1/(4 pi kappa n), the line two-point function of
    j = x_phi is -1/(4 pi kappa (v - v')^2): check sum_n n e^{-in theta} = -1/(4 sin^2(theta/2)) numerically
    (Abel-regularised), and the Cayley factor identity sin^2((phi-phi')/2) = (v-v')^2/(4 v_phi v'_phi).
(3) Elementary bound <int b^2 :x_phi^2:> >= -(1/(8 pi kappa)) int b'^2 (and the sharp one, where it applies)
    against the exact squeezed-state infima for every weight tested so far."""
import sys, numpy as np
from scipy.integrate import quad
sys.path.insert(0, __file__.rsplit('/', 1)[0]); sys.argv = [sys.argv[0], 'X']
import clock_glue_renorm as R

# (1)
def bump(phi):  # smooth, vanishes for |phi| >= 2.5 (so near pi), b(phi) = exp(-1/(1-(phi/2.5)^2)) (1+0.6 sin phi)
    u = phi / 2.5
    return np.where(np.abs(u) < 1, np.exp(-1 / np.clip(1 - u**2, 1e-300, None)) * (1 + 0.6 * np.sin(phi)), 0.0)
def db(phi, h=1e-6): return (bump(phi + h) - bump(phi - h)) / (2 * h)
lhs_line = quad(lambda v: ((np.sqrt(bump(2*np.arctan(v + 1e-7))**2 * (1 + (v+1e-7)**2) / 2)
                            - np.sqrt(bump(2*np.arctan(v - 1e-7))**2 * (1 + (v-1e-7)**2) / 2)) / 2e-7)**2,
                -60, 60, limit=800)[0]
rhs_circ = quad(lambda p: db(p)**2, -np.pi, np.pi, limit=400)[0] - 0.25 * quad(lambda p: bump(p)**2, -np.pi, np.pi, limit=400)[0]
print(f'(1) line int (sqrt G)\'^2 = {lhs_line:.8f}   circle int b\'^2 - 1/4 int b^2 = {rhs_circ:.8f}')

# (2)
th = 0.7; r = 1 - 1e-9  # closed form q/(1-q)^2 below
q = r * np.exp(-1j * th); s = q / (1 - q)**2
print(f'(2) sum n e^(-in th) at th=0.7 (Abel r={r}): {s.real:.6f}{s.imag:+.6f}i ; -1/(4 sin^2(th/2)) = {-1/(4*np.sin(th/2)**2):.6f}')
p1, p2 = 0.4, -1.1; v1, v2 = np.tan(p1/2), np.tan(p2/2)
print(f'    sin^2((p1-p2)/2) = {np.sin((p1-p2)/2)**2:.10f} ; (v1-v2)^2/(4 v1_phi v2_phi) = {(v1-v2)**2/(4*(1+v1**2)/2*(1+v2**2)/2):.10f}')

# (3)
ph, wq = R.ph, R.wq
def D(b, db_): return float(np.sum(wq * db_**2)), float(np.sum(wq * b**2))
s2, c2 = np.sin(ph/2), np.cos(ph/2)
cases = {
  'sin^4(phi/2)  [inf -0.00521]': (s2**2, s2*c2, -0.00521),
  '|sin|^3       [inf -0.00221]': (s2**1.5, 0.75*s2**0.5*c2, -0.00221),
  'sin^2         [inf 0]':        (s2, 0.5*c2, 0.0),
  'a = 1         [inf 0]':        (np.ones_like(ph), 0*ph, 0.0),
  '1+.5cos2phi   [inf -0.01675]': (np.sqrt(1+0.5*np.cos(2*ph)), -0.5*np.sin(2*ph)/np.sqrt(1+0.5*np.cos(2*ph)), -0.01675),
}
for w, val in ((1.0, -0.21462), (0.125, -3.55112)):
    g, dg = R.taper(w); a = g * R.a_clock; da = dg * R.a_clock + g * (-1/(4*R.v**2))
    b = np.sqrt(a); dbv = np.where(a > 0, da / (2*np.where(a > 0, b, 1)), 0)
    cases[f'tapered clock w={w} kin [N=800 {val}]'] = (b, dbv, val)
for d, val in ((0.5, -0.0459), (0.05, -1.2904)):
    v, k0, eps = R.v, R.k0, R.eps
    t = (v - (1 - d)) / d; S = R.smoothstep(t); dS = R.dsmoothstep(t) / d
    w_ = v*(1-v) + (1-eps)/eps*S; wv = 1 - 2*v + (1-eps)/eps*dS
    a = k0*w_/(4*v**2); da = wv/(4*v**2) - w_/(2*v**3)
    cases[f'matched clock d={d} kin [N=800 {val}]'] = (np.sqrt(a), da/(2*np.sqrt(a)), val)
print('(3) weight | exact inf | elementary -(1/8pi) int b\'^2 | sharp -(1/12pi)[int b\'^2 - 1/4 int b^2] (valid only with a zero)')
for k, (b, dbv, val) in cases.items():
    Db, Nb = D(b, dbv)
    el = -Db / (8*np.pi); sh = -(Db - 0.25*Nb) / (12*np.pi)
    print(f'  {k:42s} {val:+.5f} | {el:+.5f} {"OK" if el <= val + 1e-5 else "VIOLATED"} | {sh:+.5f}')
