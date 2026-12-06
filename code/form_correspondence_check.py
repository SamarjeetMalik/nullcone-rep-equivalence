"""Checks for the form correspondence ([companion paper]) (kappa = 1, eps = 0.1).

Part 1. The transport identity for J_s's kinked coordinate.
  phi: clock angle on (0, 2pi), glue point at 0; psi = g(phi): J_s's flat coordinate (kink at the glue).
  A test vector psi_eta (vacuum flat in a smooth eta of psi) is read in omega_s's GNS representation,
  where its state is the vacuum flat in c = eta o g. The current two-point difference relative to omega_s,
      k(phi1, phi2) = W_{eta o g}(phi1, phi2) - W_g(phi1, phi2),
      W_c(phi1, phi2) = -c'(phi1) c'(phi2) / (16 pi sin^2((c(phi1) - c(phi2))/2)),
  is evaluated directly from these closed forms in phi (no Schwarzian, no change of variables), and
  point split:  LHS(h) = int a(phi) k(phi - h/2, phi + h/2) dphi.
  Prediction: LHS(h) -> RHS = int atil(psi) t_v(psi) dpsi,  atil = (a o chi)/chi',
  t_v = -(1/24 pi)[{eta; psi} + (eta'^2 - 1)/2]  (Lemma 1 of the one-sided converse, [companion paper]).

Part 2. The 'J_s frame' row of the converse table ([companion paper]), recomputed with the correct weight
  atil(psi) = pi (1 - v)/(1 - eps^2), v = sqrt(eps^2 + (1 - eps^2) psi / 2pi).
  (converse_kink.py used v = eps + (1 - eps) psi/2pi, i.e. J_v's parametrisation, by mistake.)
  Plus the potential along the same family by Lemma 2, with Ptil = (P o chi) chi'.
"""
import sys, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
eps = 0.1; k0 = 2*np.pi/(1 - eps)

# ---------- maps ----------
def v_of_phi(ph):  return eps + (1 - eps)*ph/(2*np.pi)
def g(ph):         # psi as a function of phi, extended by g(phi + 2pi n) = g(phi) + 2pi n
    n = np.floor(ph/(2*np.pi)); r = ph - 2*np.pi*n; v = v_of_phi(r)
    return 2*np.pi*(v**2 - eps**2)/(1 - eps**2) + 2*np.pi*n
def gp(ph):
    r = np.mod(ph, 2*np.pi); return 2*v_of_phi(r)/(1 + eps)
def v_of_psi(ps):  return np.sqrt(eps**2 + (1 - eps**2)*np.mod(ps, 2*np.pi)/(2*np.pi))
def a_phi(ph):     v = v_of_phi(np.mod(ph, 2*np.pi)); return k0*(1 - v)/(4*v)
def atil_psi(ps):  return np.pi*(1 - v_of_psi(ps))/(1 - eps**2)

# ---------- Part 1 ----------
al, s0 = 0.3, 1.0
eta   = lambda s: s + al*np.sin(s - s0)
eta1  = lambda s: 1 + al*np.cos(s - s0)
eta2  = lambda s: -al*np.sin(s - s0)
eta3  = lambda s: -al*np.cos(s - s0)
def W(c, c1, p1, p2):
    return -c1(p1)*c1(p2)/(16*np.pi*np.sin((c(p1) - c(p2))/2)**2)
comp  = lambda p: eta(g(p)); comp1 = lambda p: eta1(g(p))*gp(p)
def lhs(h, n=400000):
    ph = 2*np.pi*(np.arange(n) + 0.5)/n
    p1, p2 = ph - h/2, ph + h/2
    k = W(comp, comp1, p1, p2) - W(g, gp, p1, p2)
    return np.sum(a_phi(ph)*k)*2*np.pi/n
def rhs(n=400000):
    s = 2*np.pi*(np.arange(n) + 0.5)/n
    sch = eta3(s)/eta1(s) - 1.5*(eta2(s)/eta1(s))**2
    tv = -(sch + (eta1(s)**2 - 1)/2)/(24*np.pi)
    return np.sum(atil_psi(s)*tv)*2*np.pi/n
R = rhs()
print(f'Part 1: eta = s + {al} sin(s - {s0}); RHS = int atil t_v = {R:+.8f}')
for h in (0.1, 0.03, 0.01, 0.003, 0.001):
    L = lhs(h); print(f'  h = {h:<6} LHS = {L:+.8f}   LHS - RHS = {L - R:+.2e}')
# naive J_v-style evaluation (pretend the state is omega_v, i.e. drop the kinked reference): differs
ph = 2*np.pi*(np.arange(400000) + 0.5)/400000; h = 0.001
naive = np.sum(a_phi(ph)*(W(comp, comp1, ph - h/2, ph + h/2) - W(lambda p: p, lambda p: np.ones_like(p), ph - h/2, ph + h/2)))*2*np.pi/len(ph)
print(f'  control: same vector state normal-ordered against omega_v instead of omega_s, h = 0.001: {naive:+.4f} (h-dependent, not a limit)')

# ---------- Part 2 ----------
import converse_kink as CK                      # its module-level run prints the old table; ignore it
print('\nPart 2: kink family relative to omega_s (J_s), corrected weight')
ps = CK.ph                                      # (-pi, pi], glue at 0
at = atil_psi(np.mod(ps, 2*np.pi))
theta = 0.4/CK.K
def chi_prime_psi(s): return (1 + eps)/(2*v_of_psi(s))
def P_phi(v): return -1/(4*k0*v**3)             # clock potential density in phi ([companion paper])
Pt = P_phi(v_of_psi(np.mod(ps, 2*np.pi)))*chi_prime_psi(np.mod(ps, 2*np.pi))
print(f'  int |Ptil| dpsi = {np.sum(np.abs(Pt))*CK.dph:.6f};  int |P| dphi = {(lambda q: np.sum(np.abs(P_phi(v_of_phi(q))))*2*np.pi/len(q))(2*np.pi*(np.arange(400000)+0.5)/400000):.6f}')
for delta in (0.2, 0.1, 0.05, 0.025, 0.0125):
    E, J, wmin, wmax = CK.energy(at, delta, theta)
    # potential by Lemma 2: <:x(psi)^2:> = -(1/4pi)[log eta'(psi) + log eta'(0) - 2 log(sin((eta(psi)-eta(0))/2)/sin(psi/2))]
    k, kp, kpp = CK.k_and_derivs(ps/delta)
    w = 1 + theta*(k - CK.K*CK.r); etap = w**-2; etap /= etap.mean()
    s02 = np.mod(ps, 2*np.pi); order = np.argsort(s02)
    s_sorted = s02[order]; ep_sorted = etap[order]
    et = np.cumsum(ep_sorted)*CK.dph - ep_sorted*CK.dph/2   # eta(psi) with eta(0) = 0
    e0 = ep_sorted[0]
    with np.errstate(divide='ignore', invalid='ignore'):
        D = -(np.log(ep_sorted) + np.log(e0) - 2*np.log(np.sin(et/2)/np.sin(s_sorted/2)))/(4*np.pi)
    Epot = np.sum(Pt[order]*D)*CK.dph
    print(f'  delta = {delta:<7} kinetic {E:+.4f}   potential {Epot:+.4f}   total {E + Epot:+.4f}   (eta\' in [{etap.min():.3f}, {etap.max():.3f}])')
