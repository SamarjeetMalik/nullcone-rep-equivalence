"""Numerical checks of the statements to be proved.
J_v   = periodic vacuum in v      : polar(W; int x'^2 dv)
J_s   = periodic vacuum in s=v^2  : polar(W; int x'^2/v dv)
J_K   = focusing ground state     : polar(W; K)
J_K0  = principal part only       : polar(W; 1/2 int x_s^2 ds) == J_s exactly
J_0   = L^2-polar (truncation-only object)"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from ncmodel import *
EPS = 0.1
rows = []
for N in [32, 64, 128, 256, 512, 1024]:
    W = omega_matrix(N, EPS, 1.0)
    Jv = polar_J(W, current_metric(N, EPS, lambda v: np.ones_like(v)))
    Js = polar_J(W, current_metric(N, EPS, lambda v: 1.0 / v))
    JK = polar_J(W, focusing_matrix(N, EPS))
    J0 = polar_J(W, weight_metric(N, EPS, lambda v: np.ones_like(v)))
    r = dict(N=N, K_vs_s=shale_hs2(JK, Js), K_vs_v=shale_hs2(JK, Jv), s_vs_v=shale_hs2(Js, Jv),
             J0_vs_v=shale_hs2(J0, Jv), J0_vs_K=shale_hs2(J0, JK),
             ok=all(check_J(W, J)["ok"] for J in (Jv, Js, JK, J0)))
    rows.append(r); print({k: (round(x, 5) if isinstance(x, float) else x) for k, x in r.items()}, flush=True)
for key in ["K_vs_s", "K_vs_v", "s_vs_v", "J0_vs_v", "J0_vs_K"]:
    y = np.array([r[key] for r in rows]); print(key, "increments per doubling", np.round(np.diff(y), 5))
json.dump(rows, open(os.path.join(os.path.dirname(__file__), "..", "results", "proofcheck.json"), "w"), indent=1)
