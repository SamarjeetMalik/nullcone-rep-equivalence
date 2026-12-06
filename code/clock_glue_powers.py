"""Weights a = |sin(phi/2)|^p, which vanish like |phi|^p at the glue point from both sides.
Sharp-QEI criterion: sqrt(a) in H^1 iff p > 1. Flow hitting time int dphi/a finite iff p < 1.
Expect: p > 1 bounded (compare with the circle form of the sharp bound), p = 1 ~ ln N,
p < 1 a power-law decrease. Exact squeezed minimisation as clock_glue_renorm.EN."""
import sys, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0]); sys.argv = [sys.argv[0], 'X']
import clock_glue_renorm as R
s = np.sin(R.ph / 2); c = np.cos(R.ph / 2)
for p in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
    a = s**p; da = 0.5 * p * s**(p - 1) * c
    B = R.qei_bound(a, da) if p > 1 else float('-inf')
    Es = [R.EN(a, N)[0] for N in (50, 100, 200, 400, 800)]
    print(f'p={p} bound={B:.5f} ' + ' '.join(f'{e:.5f}' for e in Es), flush=True)
