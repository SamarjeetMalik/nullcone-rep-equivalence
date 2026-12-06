"""Controls for clock_spectral.py, using the point-splitting formula (validated there
against the spectral computation to ~1e-4):
 (a) glue family to large M: linear decrease with slope -> a(0+)/(24 pi kappa) = 1/(48 eps)?
 (b) the same family with the sign of M reversed (expected to cost energy);
 (c) the same family for the corner focusing Xi (weight k0/(4v), which also jumps at the glue);
 (d) a flat weight (no jump): Virasoro positivity predicts E >= 0."""
import os
import sys, json; sys.path.insert(0, __file__.rsplit('/', 1)[0])
import numpy as np
from clock_spectral import make_chi, glue_family, KAPPA

def E_formula(weight, hp_fun, eps=0.1, G=2**18):
    ph, chi, chip, hp, hpp = make_chi(hp_fun, G)
    v = eps + (1 - eps) * ph / (2 * np.pi); k0 = 2 * np.pi / (1 - eps)
    a = weight(v) * k0
    return float(-np.sum(a * (hpp - 0.5 * hp**2 + 0.5 * (chip**2 - 1))) * (2 * np.pi / G) / (24 * np.pi * KAPPA))

eps = 0.1
W = dict(clock=lambda v: (1 - v) / (4 * v), Xi=lambda v: 1 / (4 * v), flat=lambda v: 0 * v + 0.25)
out = {}
for wname, wf in W.items():
    for sgn in (1, -1):
        row = []
        for M in (2, 5, 10, 20, 40):
            row.append((M, E_formula(wf, glue_family(sgn * M) if sgn > 0 else (lambda p, M=M: -glue_family(M)(p)), eps)))
        out[f'{wname} sign={sgn}'] = row
        print(wname, 'sign', sgn, ' '.join(f'M={m}:{e:.4f}' for m, e in row), flush=True)
print('prediction slope (clock, glue jump a(0+)-a(2pi-)) = %.4f' % ((1 - eps) / (4 * eps) * 2 * np.pi / (1 - eps) / (24 * np.pi)))
print('prediction slope (Xi) = %.4f' % ((1 / (4 * eps) - 0.25) * 2 * np.pi / (1 - eps) / (24 * np.pi)))
json.dump(out, open(os.path.dirname(os.path.abspath(__file__)) + '/../results/clock_spectral_controls.json', 'w'), indent=1)
