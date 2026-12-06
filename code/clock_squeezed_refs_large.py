"""Large-N and eps = 0.3 extension of clock_squeezed_refs.py, with a fit
E(N) = a N + b ln N + c over the largest N values."""
import os
import sys, json; sys.path.insert(0, __file__.rsplit('/', 1)[0])
import numpy as np
from clock_squeezed_refs import matrices, J_s_exact, low_mode_basis, inf_energy
from ncmodel import polar_J
out = {}
for eps, M, Ns in ((0.1, 1000, (100, 200, 400, 800)), (0.3, 1000, (50, 100, 200, 400, 800))):
    W, C, X, Fv = matrices(M, eps, nq=16000)
    Js = J_s_exact(M); JK = polar_J(W, X)
    for name, J, H in (('J_s', Js, None), ('J_K', JK, X)):
        row = []
        for N in Ns:
            if name == 'J_K' and N > 400: continue
            B = np.eye(2 * M)[:, :2 * N] if name == 'J_s' else low_mode_basis(W, J, H, N)
            row.append((N, inf_energy(W, C, J, B)[0]))
        Nn = np.array([r[0] for r in row], float); E = np.array([r[1] for r in row])
        A = np.vstack([Nn, np.log(Nn), np.ones_like(Nn)]).T
        fit = np.linalg.lstsq(A, E, rcond=None)[0] if len(row) >= 3 else [np.nan] * 3
        out[f'{name} eps={eps}'] = dict(rows=row, fit_aN_blnN_c=[float(f) for f in fit])
        print(f'eps={eps} {name}: ' + ' '.join(f'N={N}:{e:.4f}' for N, e in row) + '  fit a=%.5f b=%.4f c=%.3f' % tuple(fit), flush=True)
json.dump(out, open(os.path.dirname(os.path.abspath(__file__)) + '/../results/clock_squeezed_refs_large.json', 'w'), indent=1)
