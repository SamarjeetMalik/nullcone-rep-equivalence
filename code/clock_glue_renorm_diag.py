"""Diagnostics for the tapered clock's potential (see clock_glue_renorm.py, part B, w = 1).
(i) quadrature (NQ 20000 vs 40000); (ii) which potential piece drives the decrease:
    P1 = -g/v^3 (the tapered original potential), P2 = g_v (1-v)/v^2 (new, from the taper);
(iii) control: constant kinetic weight 1 and a positive smooth potential bump, interior."""
import sys, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
sys.argv = [sys.argv[0], 'X'] + sys.argv[1:]
import clock_glue_renorm as R
w = 1.0
g, dg = R.taper(w)
a = g * R.a_clock
P1 = (-g / R.v**3) / (4 * R.k0); P2 = (R.k0 * dg * (1 - R.v) / R.v**2) / (4 * R.k0)
for name, pot in (('kin + P1 + P2', P1 + P2), ('kin + P2 only', P2), ('kin + P1 only', P1)):
    print(name, ' '.join('N=%d:%.4f' % (N, R.EN(a, N, pot)[0]) for N in (100, 200, 400, 800, 1600)), flush=True)
bump = np.exp(-((R.ph - 2.0) / 0.3)**2)
for lam in (1.0, 10.0):
    print('control a=1, +%g*bump x^2' % lam, ' '.join('N=%d:%.5f' % (N, R.EN(np.ones_like(R.ph), N, lam * bump)[0]) for N in (100, 200, 400, 800)), flush=True)
