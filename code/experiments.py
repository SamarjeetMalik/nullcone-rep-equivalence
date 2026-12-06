"""Run E1-E5 of the computational programme; writes results/*.json.
Usage: python -I experiments.py  (from the code/ directory)"""
import json, sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from ncmodel import (omega_matrix, focusing_matrix, weight_metric, polar_J,
                     check_J, covariance, shale_hs2, symplectic_eigs)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(OUT, exist_ok=True)
EPS, KAPPA = 0.1, 1.0
NS = [16, 32, 64, 128, 256, 512]
ONE = lambda v: np.ones_like(v)


def dump(name, obj):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1)


# ---------------------------------------------------------------- E1
def e1():
    """Symplectic spectrum of the focusing form; zero-point; UV control."""
    res = {"eps": EPS, "kappa": KAPPA, "rows": []}
    for N in NS:
        W = omega_matrix(N, EPS, KAPPA)
        K = focusing_matrix(N, EPS)
        nu = symplectic_eigs(K, W)
        J0 = polar_J(W, weight_metric(N, EPS, ONE))
        JK = polar_J(W, K)            # ground state of Weyl(Xi)
        chk = check_J(W, J0)["ok"] and check_J(W, JK)["ok"]
        G0, GK = covariance(W, J0), covariance(W, JK)
        Kreg = focusing_matrix(N, EPS, smooth=1e-3)
        nureg = symplectic_eigs(Kreg, W)
        q = N // 4                    # converged bulk only
        res["rows"].append(dict(
            N=N, checks_ok=bool(chk),
            nu_low=nu[:8].tolist(),
            ratio_to_weyl_law_at_N8=float(nu[N // 8] / (np.pi * (N // 8 + 1) / (2 * KAPPA * (1 - EPS**2)))),
            zero_point_all=float(nu.sum()),
            zero_point_bulk=float(nu[:q].sum()),
            focus_in_J0=float(np.trace(K @ G0)),
            focus_in_JK=float(np.trace(K @ GK)),
            zero_point_reg=float(nureg.sum()),
            hs2_J0_JK=shale_hs2(J0, JK)))
        print("E1", N, res["rows"][-1]["zero_point_bulk"], res["rows"][-1]["zero_point_reg"], flush=True)
    dump("E1_focusing_spectrum.json", res)


# ---------------------------------------------------------------- E2
def e2():
    """Reference states from affine reparametrisations u = f(v):
    J_f = polar part of Omega w.r.t. L^2(f'(v) dv). Shale norm vs N."""
    mid = 0.55
    fams = {
        "control_w=1": ONE,
        "control_w=const2": lambda v: 2.0 * np.ones_like(v),
        "smooth": lambda v: 1.0 + 0.5 * np.sin(2 * np.pi * (v - EPS) / (1 - EPS)),
        "holder_0.5": lambda v: 1.0 + 0.5 * np.abs(v - mid) ** 0.5,
        "holder_0.25": lambda v: 1.0 + 0.5 * np.abs(v - mid) ** 0.25,
        "kink_step": lambda v: np.where(v < mid, 1.0, 2.0),
        "kink_step_small": lambda v: np.where(v < mid, 1.0, 1.2),
    }
    res = {"mid": mid, "fams": {}}
    for name, wf in fams.items():
        rows = []
        for N in NS:
            W = omega_matrix(N, EPS, KAPPA)
            J0 = polar_J(W, weight_metric(N, EPS, ONE))
            Jw = polar_J(W, weight_metric(N, EPS, wf, npts=max(2000, 40 * N)))
            rows.append(dict(N=N, hs2=shale_hs2(J0, Jw), ok=bool(check_J(W, Jw)["ok"])))
        res["fams"][name] = rows
        print("E2", name, [round(r["hs2"], 5) for r in rows], flush=True)
    dump("E2_reparametrisation_shale.json", res)


# ---------------------------------------------------------------- E3
def e3():
    """Same short-wavelength law, different constant: widths (Delta q)^2 -> c (Delta q)^2
    in every normal mode of J0 (uniform squeeze r = log(c)/2)."""
    res = {"rows": []}
    for c in [1.0, 1.1, 2.0]:
        for N in NS:
            W = omega_matrix(N, EPS, KAPPA)
            J0 = polar_J(W, weight_metric(N, EPS, ONE))
            S = symplectic_frame(W, J0)
            r = 0.5 * np.log(c)
            D = np.diag(np.concatenate([np.full(N // 2, np.exp(r)), np.full(N // 2, np.exp(-r))]))
            T = S @ D @ np.linalg.inv(S)
            Jc = T @ J0 @ np.linalg.inv(T)
            res["rows"].append(dict(c=c, N=N, hs2=shale_hs2(J0, Jc),
                                    pred=(N // 2) * np.sinh(r) ** 2,
                                    ok=bool(check_J(W, Jc)["ok"])))
    print("E3", [(r["c"], r["N"], round(r["hs2"], 4), round(r["pred"], 4)) for r in res["rows"]])
    dump("E3_constant_rescaling.json", res)


def symplectic_frame(W, J):
    """Columns (e_1..e_n, f_1..f_n) with f_k = J e_k, W(e_i, f_j) = delta_ij,
    W(e_i, e_j) = W(f_i, f_j) = 0."""
    g = W @ J
    g = 0.5 * (g + g.T)               # J-inner product (positive)
    lam, U = np.linalg.eigh(g)
    gh = U @ np.diag(lam**0.5) @ U.T
    ghi = U @ np.diag(lam**-0.5) @ U.T
    # In g-orthonormal coordinates J is orthogonal antisymmetric; real Schur form
    from scipy.linalg import schur
    Jt = gh @ J @ ghi
    T, Z = schur(Jt, output="real")
    n = J.shape[0] // 2
    E, F = [], []
    for k in range(n):
        a, b = Z[:, 2 * k], Z[:, 2 * k + 1]
        e = ghi @ a
        f = J @ e
        E.append(e); F.append(f)
    S = np.column_stack(E + F)
    M = S.T @ W @ S
    sc = np.sqrt(np.abs(np.diag(M[:n, n:])))
    S[:, :n] /= sc; S[:, n:] /= sc
    M = S.T @ W @ S
    sgn = np.sign(np.diag(M[:n, n:]))
    S[:, n:] *= sgn
    return S


# ---------------------------------------------------------------- E4
def e4():
    """Displaced Gaussians: centre profiles x_c(v). Equivalent iff
    |alpha|^2 = 1/2 Omega(d, J0 d) stays bounded as N grows."""
    from ncmodel import quad_nodes, basis
    mid = 0.55
    profs = {
        "smooth": lambda v: np.sin(np.pi * (v - EPS) / (1 - EPS)) ** 2,
        "kink": lambda v: np.minimum(v - EPS, 1 - v),
        "step": lambda v: np.where(v < mid, 0.0, 1.0) * np.sin(np.pi * (v - EPS) / (1 - EPS)),
    }
    res = {"rows": []}
    for name, pf in profs.items():
        for N in NS:
            W = omega_matrix(N, EPS, KAPPA)
            J0 = polar_J(W, weight_metric(N, EPS, ONE))
            v, w = quad_nodes(EPS, max(4000, 40 * N))
            phi, _ = basis(N, EPS, v)
            d = phi @ (pf(v) * w)
            a2 = 0.5 * d @ W @ J0 @ d
            res["rows"].append(dict(profile=name, N=N, alpha2=float(a2)))
    print("E4", [(r["profile"], r["N"], round(r["alpha2"], 4)) for r in res["rows"]])
    dump("E4_displacement.json", res)


# ---------------------------------------------------------------- E5
def williamson_frame(K, W):
    """Columns (e_1..e_n, f_1..f_n): W(e_i,f_j)=delta_ij, W(e,e)=W(f,f)=0 and
    S^T K S = diag(nu, nu). Unique up to phases when the nu are distinct."""
    ev, U = np.linalg.eig(np.linalg.solve(W, K))
    idx = [i for i in np.argsort(np.abs(ev.imag)) if ev[i].imag > 0]
    E, F, nus = [], [], []
    for i in idx:
        a, b = U[:, i].real, U[:, i].imag
        c = a @ W @ b
        a, b = a / np.sqrt(abs(c)), b / np.sqrt(abs(c))
        if c < 0:
            b = -b
        E.append(a); F.append(b); nus.append(ev[i].imag)
    S = np.column_stack(E + F)
    n = len(E)
    Jstd = np.block([[np.zeros((n, n)), np.eye(n)], [-np.eye(n), np.zeros((n, n))]])
    err_w = np.abs(S.T @ W @ S - Jstd).max()
    D = S.T @ K @ S
    nu = np.array(nus)
    err_k = np.abs(D - np.diag(np.concatenate([nu, nu]))).max() / nu.max()
    return S, nu, err_w, err_k


def e5():
    """Renormalised clock vs Shale. Squeeze the Williamson (K-normal) modes of the
    Weyl(Xi) ground state J_K by r_n = theta n^-a (n ordered by nu). Report HS^2,
    the excess focusing tr K(Gamma_r - Gamma_K) and its closed form sum 2 nu sinh^2 r."""
    res = {"rows": []}
    theta = 0.3
    for a in [0.4, 0.75, 1.25]:
        for N in NS:
            W = omega_matrix(N, EPS, KAPPA)
            K = focusing_matrix(N, EPS)
            JK = polar_J(W, K)
            S, nu, ew, ek = williamson_frame(K, W)
            n = len(nu)
            Si = np.linalg.inv(S)
            # J_K in this frame must be the standard one (ground state Gamma = I/2)
            JK_frame_err = np.abs(Si @ JK @ S - np.block([[np.zeros((n, n)), -np.eye(n)], [np.eye(n), np.zeros((n, n))]])).max()
            rk = theta * np.arange(1, n + 1, dtype=float) ** (-a)
            T = S @ np.diag(np.concatenate([np.exp(rk), np.exp(-rk)])) @ Si
            Jr = T @ JK @ np.linalg.inv(T)
            excess = np.trace(K @ (covariance(W, Jr) - covariance(W, JK)))
            res["rows"].append(dict(a=a, N=N, hs2=shale_hs2(JK, Jr), hs2_closed=float(np.sum(np.sinh(rk) ** 2)),
                                    focus_excess=float(excess), excess_closed=float(np.sum(2 * nu * np.sinh(rk) ** 2)),
                                    excess_closed_bulk=float(np.sum((2 * nu * np.sinh(rk) ** 2)[: n // 2])),
                                    frame_err=[float(ew), float(ek), float(JK_frame_err)],
                                    ok=bool(check_J(W, Jr)["ok"])))
    print("E5", [(r["a"], r["N"], round(r["hs2"], 4), round(r["hs2_closed"], 4), round(r["focus_excess"], 3), round(r["excess_closed"], 3), round(r["excess_closed_bulk"], 3), [f"{e:.0e}" for e in r["frame_err"]]) for r in res["rows"]])
    dump("E5_renormalised_clock.json", res)


if __name__ == "__main__":
    which = sys.argv[1:] or ["e1", "e2", "e3", "e4", "e5"]
    for w in which:
        t = time.time(); globals()[w](); print(w, "done in", round(time.time() - t, 1), "s", flush=True)
