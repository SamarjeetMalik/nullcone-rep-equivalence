"""Per-shape shift c_phi(h) - c_psi(h) at equal width h (resolved in both runs), versus the Lemma-L prediction
m atil(0+)(lambda_+ - 1/2). Also the shape differences of that shift, which remove any shape-independent transient."""
import os
import glob, numpy as np, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from jk_shapes_analyse import load, LAM
for eps in (0.3, 0.1):
    ell = 1 - eps**2; W = .25*(1/eps**2 - 1); mat = -W*ell/(8*np.pi**2)*np.pi/(1 + eps)
    P = load(glob.glob(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + f'/results/jk_shapes_psi_eps{eps}_M*.txt')[0]); F = load(glob.glob(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + f'/results/jk_shapes_phi_eps{eps}_M*.txt')[0])
    print(f'\n=== eps = {eps} ===   shift(h) = c_phi(h) - c_psi(h), resolved in both')
    sh = {}
    for s in ('Gauss', 'A', 'B', 'C'):
        hs = sorted(set(P[s][:, 0]) & set(F[s][:, 0]), reverse=True)
        sh[s] = {h: F[s][F[s][:, 0] == h][0, 1] - P[s][P[s][:, 0] == h][0, 1] for h in hs}
        print(f'{s:<6} ' + '  '.join(f'{h:g}:{x:+.4f}' for h, x in sh[s].items()) + f'   predicted {mat*(LAM[eps][s] - .5):+.4f}')
    for s in ('B', 'C'):
        hs = sorted(set(sh[s]) & set(sh['A']), reverse=True)
        print(f'{s}-A    ' + '  '.join(f'{h:g}:{sh[s][h] - sh["A"][h]:+.4f}' for h in hs) + f'   predicted {mat*(LAM[eps][s] - LAM[eps]["A"]):+.4f}')
