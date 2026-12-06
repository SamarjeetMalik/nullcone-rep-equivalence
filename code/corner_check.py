"""Direct check of the corner theorem's quantity, independent of the Dirichlet sine model.
S_M(L) = sum_{0<|m|,|n|<=M} |m||n| |L_mn|^2,  L(s,t) = log| sin((phi s - phi t)/2) / sin((s-t)/2) |.
Theorem A says S(L) = inf when phi has a corner (a != b) and the proof's shell argument
predicts growth ~ const * log M. Control: smooth phi (no corner) should converge."""
import sys, os, json
import numpy as np
EPS = 0.1
def phi_sq(th):   # v -> s = v^2, both glued intervals rescaled to [0, 2pi)
    v = EPS + (1 - EPS) * th / (2 * np.pi)
    return 2 * np.pi * (v**2 - EPS**2) / (1 - EPS**2)
def dphi_sq(th):
    v = EPS + (1 - EPS) * th / (2 * np.pi)
    return 2 * v / (1 + EPS)
def phi_sm(th): return th + 0.3 * np.sin(th)
def dphi_sm(th): return 1 + 0.3 * np.cos(th)

def S_partial(phi, dphi, G, Ms):
    th = 2 * np.pi * (np.arange(G) + 0.5) / G   # cell centres; corner at 0 sits between nodes
    P = phi(th)
    d = th[:, None] - th[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.log(np.abs(np.sin((P[:, None] - P[None, :]) / 2) / np.sin(d / 2)))
    np.fill_diagonal(L, np.log(dphi(th)))
    Lh = np.fft.fft2(L) / G**2
    k = np.fft.fftfreq(G, 1.0 / G)
    W = np.abs(k)[:, None] * np.abs(k)[None, :] * np.abs(Lh) ** 2
    A = np.abs(k)
    return [float(W[(A[:, None] <= M) & (A[None, :] <= M)].sum()) for M in Ms]

# Stronger controls (suggested by the audit): a = b but phi' has a kink at p; and two
# pure corners with slope ratio 0.5 and 2 built from piecewise-linear-in-log slopes.
def make_phi(dens):
    G = 1 << 16
    th = 2 * np.pi * (np.arange(G) + 0.5) / G
    d = dens(th); c = 2 * np.pi / (d.sum() * 2 * np.pi / G)
    cum = np.concatenate([[0], np.cumsum(d * c * 2 * np.pi / G)])
    grid = 2 * np.pi * np.arange(G + 1) / G
    return (lambda x: np.interp(x, grid, cum)), (lambda x: c * dens(x))
kink = make_phi(lambda th: 1 + 0.8 * np.abs(np.sin(th / 2)))
c05 = make_phi(lambda th: np.exp(np.log(0.5) * (0.5 - th / (2 * np.pi))))   # ends ratio 0.5
c2 = make_phi(lambda th: np.exp(np.log(2.0) * (0.5 - th / (2 * np.pi))))    # ends ratio 2
out = {}
Ms = [16, 32, 64, 128, 256, 512]
for name, (f, df) in {"corner_v_to_v2": (phi_sq, dphi_sq), "smooth_control": (phi_sm, dphi_sm),
                         "kink_a_eq_b": kink, "corner_ratio_0.5": c05, "corner_ratio_2": c2}.items():
    rows = {}
    for G in [2048, 4096]:
        rows[G] = S_partial(f, df, G, Ms)
        print(name, G, np.round(rows[G], 5), "increments", np.round(np.diff(rows[G]), 5), flush=True)
    out[name] = {"M": Ms, **{str(G): r for G, r in rows.items()}}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "corner_check.json"), "w"), indent=1)
