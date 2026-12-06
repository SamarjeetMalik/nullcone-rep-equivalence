"""Is C (clock quadratic part) equivalent to its kinetic part H0 = (1/4) int x_t^2 / v dt?
Prints min and max of the generalized eigenvalues C x = lam H0 x on the FEM space
(Dirichlet at t_eps and at the regulator T). C <= H0 holds exactly (the potential is <= 0)."""
import sys; sys.path.insert(0, __file__.rsplit('/', 1)[0])
import numpy as np, scipy.linalg as sl
from clock_form_fem import assemble
for eps in (0.1, 0.3, 0.01):
    for T, h in ((6, 0.02), (12, 0.02), (24, 0.02), (12, 0.01)):
        tn, W, C, X, S = assemble(eps, T, h)
        P = C - 0  # full form
        # rebuild H0 = C minus potential: potential = C - H0, H0 = kinetic only
        # kinetic part of C equals S * (1-v) weighting; recompute directly:
        t0 = -np.log(1 - eps); ne = int(round((T - t0) / h)); nodes = np.linspace(t0, T, ne + 1); n = ne - 1
        from numpy.polynomial.legendre import leggauss
        gx, gw = leggauss(6); H0 = np.zeros((n, n))
        for e in range(ne):
            a, b = nodes[e], nodes[e + 1]; L = b - a; tq = a + (gx + 1) / 2 * L; wq = gw * L / 2; v = 1 - np.exp(-tq)
            k = 0.25 * np.sum(wq / v) / L**2 * np.array([[1, -1], [-1, 1]])
            for i, I in enumerate((e - 1, e)):
                for j, J in enumerate((e - 1, e)):
                    if 0 <= I < n and 0 <= J < n: H0[I, J] += k[i, j]
        lam = sl.eigh(C, H0, eigvals_only=True)
        print(f"eps={eps} T={T} h={h}: min lam={lam.min():.6f}  max lam={lam.max():.6f}")
