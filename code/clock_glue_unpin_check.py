"""Unpinning check (claim raised in an independent check of the glue-point analysis): with kinetic weight vanishing at the glue point (a = sin^2(phi/2)),
a positive x^2 bump far from the glue point (at phi = pi) still gives ~ -(int P dphi /(4 pi kappa)) ln N."""
import sys, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0]); sys.argv = [sys.argv[0], 'X']
import clock_glue_renorm as R
a = np.sin(R.ph / 2)**2
P = np.exp(-((R.ph - np.pi) / 0.3)**2)
pred = np.sum(R.wq * P) / (4 * np.pi) * np.log(2)
Es = [R.EN(a, N, P)[0] for N in (100, 200, 400, 800)]
print('a=sin^2, bump at pi: E =', ' '.join(f'{e:.5f}' for e in Es),
      '| per doubling', ' '.join(f'{Es[i]-Es[i+1]:.5f}' for i in range(3)), f'| predicted {pred:.5f}')
