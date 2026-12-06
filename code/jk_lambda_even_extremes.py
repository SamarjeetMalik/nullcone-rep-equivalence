"""Extremes of lambda_+ over ALL even probability measures on [-1,1] (hence over even Lipschitz mollifiers, by approximation).
lambda_+[rho] = int int rho(x) rho(y) K(x,y), with (closed form, [companion paper]; see jk_lambda_even_shapes.py)
  x > 0 > y:        K = 2r log((x - r y)/(x - y))/(r - 1)        (between 0 and 2r log r/(r-1))
  y < x < 0:        K = 2r log r/(r - 1)                          (constant)
  otherwise:        K = 0.
K is bounded and homogeneous of degree 0. A narrow hump of mass p at a point x < 0 contributes its self-pairs
p^2 * r log r/(r-1) (half the pairs have y < x), independent of its width; a hump at x > 0 contributes none.
So lambda_+ on even measures sum_j v_j (delta_{c_j} + delta_{-c_j})/2 (c_j > 0, v in the simplex) is a quadratic form
v^T M v with M computed from K on the four sign combinations; an atom at 0 is a scale-invariant limit, so it is
represented by the self-similar shapes of jk_lambda_even_shapes.py instead. We maximise and minimise over v."""
import numpy as np
from scipy.optimize import minimize
def M_of(c, r):
    Kc = 2*r*np.log(r)/(r - 1)
    x = c[:, None]; y = -c[None, :]                                  # +c_i with -c_j
    Kpm = 2*r*np.log((x - r*y)/(x - y))/(r - 1)
    # pairs (-c_i, -c_j): K = Kc if -c_j < -c_i (c_j > c_i), and for i = j the self-pair value Kc/2
    Kmm = np.where(c[None, :] > c[:, None], Kc, 0.0); Kmm = (Kmm + Kmm.T)/2; np.fill_diagonal(Kmm, Kc/2)
    # pairs (+c_i, +c_j): 0.  Mixed: ordered (x,y) = (+c_i,-c_j) gives Kpm; (-c_i,+c_j) gives 0 (x<0<y).
    # rho = sum v_i (delta_{c_i} + delta_{-c_i})/2: lambda = (1/4) sum v_i v_j [K(c_i,-c_j) + K(-c_i,-c_j)]
    return 0.125*(Kpm + Kpm.T) + 0.25*Kmm      # (1/4) v^T Kpm v symmetrised, plus the (-,-) block
for eps in (0.1, 0.3):
    r = 1/eps; c = np.unique(np.concatenate([np.geomspace(1e-4, 1, 80), np.linspace(0.01, 1, 100)])); M = M_of(c, r); n = len(c)
    cons = ({'type': 'eq', 'fun': lambda v: v.sum() - 1},); bnds = [(0, 1)]*n
    best = {}
    rng = np.random.default_rng(0)
    for sense in (1, -1):
        vals = []
        for trial in range(20):
            v0 = rng.dirichlet(np.ones(n)*0.3)
            res = minimize(lambda v: sense*v @ M @ v, v0, jac=lambda v: sense*2*M @ v, bounds=bnds, constraints=cons, method='SLSQP', options={'maxiter': 500})
            vals.append((sense*res.fun, res.x))
        f, v = (min if sense == 1 else max)(vals, key=lambda t: t[0])
        top = np.argsort(v)[::-1][:3]
        best[sense] = f
        print(f'eps={eps}: {"min" if sense == 1 else "max"} over even point-pair measures: lambda_+ = {f:.4f}; support c = {np.round(c[top], 3)}, weights {np.round(v[top], 3)}')
    print(f'   bound from |K| alone: 0 <= lambda_+ <= {2*r*np.log(r)/(r-1):.4f};  r ln r/(r-1) = {r*np.log(r)/(r-1):.4f}')
# Analytic bounds (Lemma L, [companion paper]): for even absolutely continuous rho,
#   r ln r/(2(r-1)) < lambda_+ < r ln r/(4(r-1)) + r ln((1+r)/2)/(2(r-1)),
# the infimum approached by measures spread over ever more scales, the supremum by two narrow humps at +-c.
print('\nanalytic bounds (Lemma L):')
for eps in (0.1, 0.3):
    r = 1/eps; lo = r*np.log(r)/(2*(r - 1)); hi = r*np.log(r)/(4*(r - 1)) + r*np.log((1 + r)/2)/(2*(r - 1))
    print(f'  eps={eps}: {lo:.4f} < lambda_+ < {hi:.4f}')
# Scale sweep: local minimum of lambda_+ (SLSQP, 12 starts) over weights on a 160-point geometric grid in [lo, 1].
# These are upper bounds on the grid infimum; the lemma's infimum is approached only as the scale range grows.
print('\nscale sweep (local SLSQP minimum over a 160-point geometric grid in [lo, 1]):')
for eps in (0.1, 0.3):
    r = 1/eps
    for lo in (1e-2, 1e-4, 1e-8, 1e-16, 1e-32):
        c = np.geomspace(lo, 1, 160); M = M_of(c, r); n = len(c); rng = np.random.default_rng(1); best = 9
        for t in range(12):
            res = minimize(lambda v: v @ M @ v, rng.dirichlet(np.ones(n)*0.3), jac=lambda v: 2*M @ v, bounds=[(0, 1)]*n,
                           constraints=({'type': 'eq', 'fun': lambda v: v.sum() - 1},), method='SLSQP', options={'maxiter': 800})
            best = min(best, res.fun)
        print(f'  eps={eps} scale range 1:{1/lo:.0e}  min lambda_+ = {best:.4f}', flush=True)
