"""Extrapolate the shape mode sums (results/jk_shapes_*.txt) and compare with the Lemma L predictions ([companion paper]).
Only 'resolved' widths are used. Estimators: Aitken on the last three resolved points, and least-squares fits
c_inf + A h^{1/2} + B h (last 4 and 5 resolved points). Reported: the spread of these estimators.
Predictions: psi limits equal for all shapes (Theorem K); phi limit = psi limit + m atil(0+)(lambda_+ - 1/2)."""
import os
import re, sys, glob, numpy as np
# lambda_+ by 2D quadrature (computed in an independent check; the grid values of jk_bspline_shapes.txt are ~5e-4 low)
LAM = {0.1: {'Gauss': 1.521584, 'A': 1.52270, 'B': 1.58434, 'C': 1.47993}, 0.3: {'Gauss': 0.951344, 'A': 0.95185, 'B': 0.98097, 'C': 0.93402}}
def load(f):
    d = {}
    for line in open(f):
        mm = re.match(r'(\w+)\s+h = ([\d.]+)\s+c_kin = ([+-][\d.]+)\s+(\w+)', line)
        if mm and mm.group(4) == 'resolved': d.setdefault(mm.group(1), []).append((float(mm.group(2)), float(mm.group(3))))
    return {k: np.array(v) for k, v in d.items()}
def estimates(hc):
    h, c = hc[:, 0], hc[:, 1]; out = []
    if len(c) >= 3:
        d1, d2 = c[-2] - c[-3], c[-1] - c[-2]
        if abs(d1) > 0 and 0 < d2/d1 < 1: r = d2/d1; out.append(c[-1] + d2*r/(1 - r))
    for n in (4, 5):
        if len(c) >= n:
            X = np.column_stack([np.ones(n), h[-n:]**0.5, h[-n:]]); out.append(np.linalg.lstsq(X, c[-n:], rcond=None)[0][0])
    return np.array(out)
if __name__ != "__main__": pass
for eps in ((0.3, 0.1) if __name__ == "__main__" else ()):
    ell = 1 - eps**2; W = .25*(1/eps**2 - 1); m = -W*ell/(8*np.pi**2); at = np.pi/(1 + eps)
    fs = {c: glob.glob(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + f'/results/jk_shapes_{c}_eps{eps}_M*.txt') for c in ('psi', 'phi')}
    if not all(fs.values()): print(f'eps={eps}: missing runs'); continue
    P, F = load(fs['psi'][0]), load(fs['phi'][0])
    if not F: print(f'eps={eps}: phi run empty'); continue
    print(f'\n=== eps = {eps}  (m atil(0+) = {m*at:.5f}) ===')
    psi_all = []
    for s in ('Gauss', 'A', 'B', 'C'):
        e = estimates(P[s]); psi_all += list(e)
        print(f'psi  {s:<6} last resolved h={P[s][-1,0]:<8} c={P[s][-1,1]:+.6f}  limit est. {e.min():+.5f} .. {e.max():+.5f}')
    cpsi = (min(psi_all), max(psi_all)); print(f'psi limits, all shapes and estimators: {cpsi[0]:+.5f} .. {cpsi[1]:+.5f}')
    for s in ('Gauss', 'A', 'B', 'C'):
        e = estimates(F[s]); sh = m*at*(LAM[eps][s] - 0.5)
        print(f'phi  {s:<6} last resolved h={F[s][-1,0]:<8} c={F[s][-1,1]:+.6f}  limit est. {e.min():+.5f} .. {e.max():+.5f}'
              f'   predicted {cpsi[0] + sh:+.5f} .. {cpsi[1] + sh:+.5f} (shift {sh:+.5f})')
    # shape differences at equal h (independent of the psi value)
    for s in ('B', 'C'):
        hs = sorted(set(F[s][:, 0]) & set(F['A'][:, 0]), reverse=True)
        dif = [F[s][F[s][:, 0] == h][0, 1] - F['A'][F['A'][:, 0] == h][0, 1] for h in hs]
        print(f'phi {s} - A at equal h: ' + ', '.join(f'{h}: {x:+.5f}' for h, x in zip(hs, dif)) +
              f'   predicted limit {m*at*(LAM[eps][s] - LAM[eps]["A"]):+.5f}')
