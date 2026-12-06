"""Potential part of the clock along the kink family of converse_kink.py, by the independent
Fourier-Bogoliubov evaluation of clock_spectral.py (coordinate chi with chi' = e^h, h' = -2 w'/w).
Clock coordinate phi in (0, 2 pi), glue point at 0; kink convex on the corner side (phi -> 2pi-),
concave on the eps side (phi -> 0+)."""
import sys, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import clock_spectral as S
import converse_kink as CK   # reuses psi, k, step (its module-level run prints; acceptable)
eps = 0.1
def hprime_for(delta):
    theta = 0.4 / CK.K
    def hp(ph):
        x = (ph + np.pi) % (2*np.pi) - np.pi          # centred on the glue point
        k, kp, kpp = CK.k_and_derivs(x / delta)
        r = CK.step(x); r1 = np.gradient(r, x)        # x is uniform except the wrap; fine away from pi
        w = 1 + theta*(k - CK.K*r); w1 = theta*(kp/delta - CK.K*r1)
        return -2*w1/w
    return hp
Kc = {}
for delta, N, KM in ((0.2, 200, 1000), (0.1, 300, 1500), (0.05, 400, 2000), (0.025, 600, 3000)):
    if N not in Kc: Kc[N] = S.gram_K(N, eps)
    r = S.evaluate(hprime_for(delta), eps, N, KM, Kmats=Kc[N])
    print(f'delta={delta} N={N}: kinetic spectral {r["spec_kin"]:+.4f} formula {r["formula_kin"]:+.4f} | potential {r["spec_pot"]:+.5f}', flush=True)
