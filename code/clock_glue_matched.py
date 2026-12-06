"""Matched clocks: keep the clock's manifestly positive h-form C_w = (1/4) int w(v) h'^2 dv, x = v h,
but raise the weight near the corner so that the x-kinetic weight is continuous and nonzero at the
glue point:  w_d(v) = v(1-v) + ((1-eps)/eps) * smoothstep((v - (1 - d))/d).
Then a(phi) = k0 w/(4 v^2) takes the value k0 (1-eps)/(4 eps) on both sides of the glue point.
Potential (from x = v h, integrating by parts with x(eps) = x(1) = 0):
    (1/4) int (w'/v^3 - 2 w/v^4) x^2 dv;  w = v(1-v) gives -x^2/(4 v^3), as in the clock.
Exact squeezed minimisation (clock_glue_renorm.EN), kinetic only and with the potential."""
import sys, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0]); sys.argv = [sys.argv[0], 'X']
import clock_glue_renorm as R
v, k0, eps = R.v, R.k0, R.eps
for d in (0.5, 0.25, 0.1, 0.05):
    t = (v - (1 - d)) / d
    S = R.smoothstep(t); dS = R.dsmoothstep(t) / d            # d/dv
    w = v * (1 - v) + (1 - eps) / eps * S; wv = 1 - 2 * v + (1 - eps) / eps * dS
    a = k0 * w / (4 * v**2)
    da = (wv / (4 * v**2) - w / (2 * v**3))                    # d a/d phi = k0 * d/dv[w/(4v^2)] / k0
    pot = (wv / v**3 - 2 * w / v**4) / (4 * k0)
    B = R.qei_bound(a, da)
    rows = [(N, R.EN(a, N)[0], R.EN(a, N, pot)[0]) for N in (100, 200, 400, 800)]
    print(f'd={d} a_glue={a[0]:.4f}/{a[-1]:.4f} bound_kin={B:.4f} ' +
          ' '.join(f'N={N}: kin {ek:.4f} full {ef:.4f}' for N, ek, ef in rows), flush=True)
