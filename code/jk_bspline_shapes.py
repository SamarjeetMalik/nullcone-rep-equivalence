"""Even, compactly supported, Lipschitz test mollifiers built from cubic B-spline humps, and their lambda_+ ([companion paper], Lemma L).
Cubic B-spline of half-width s: hat_{s/2} * hat_{s/2}; Fourier transform sinc^4(k s/4), sinc(x) = sin x/x.
Shapes (unit-scale; the mode code dilates by h):
  A  single B-spline, half-width 1                     rhohat = sinc^4(k/4)
  B  two B-splines at +-0.65, half-width 0.35          rhohat = cos(0.65k) sinc^4(0.35k/4)
  C  centre (mass 1/2) + humps at +-0.7 (1/4 each), all half-width 0.3
                                                       rhohat = (1/2 + cos(0.7k)/2) sinc^4(0.3k/4)
Predicted shift relative to psi-smearing: m * atil(0+) * (lambda_+ - 1/2)."""
import numpy as np
SHAPES = {'A': [(0.0, 1.0, 1.0)], 'B': [(0.65, 0.35, 0.5), (-0.65, 0.35, 0.5)],
          'C': [(0.0, 0.3, 0.5), (0.7, 0.3, 0.25), (-0.7, 0.3, 0.25)]}      # (centre, half-width, mass)
def sinc(x): return np.sinc(x/np.pi)
def rhohat(name, k):
    return sum(w*np.cos(c*k)*sinc(k*s/4)**4 for c, s, w in SHAPES[name])
def bspline(x, s):   # cubic B-spline with support [-s, s], unit mass
    t = np.abs(x)/s*2   # in units of a = s/2: support |t| <= 2
    out = np.where(t < 1, 2/3 - t**2 + t**3/2, np.where(t < 2, (2 - t)**3/6, 0.0))
    return out/(s/2)
def density(name, X): return sum(w*bspline(X - c, s) for c, s, w in SHAPES[name])
if __name__ == '__main__':
    src = open(__file__.replace('jk_bspline_shapes.py', 'jk_lambda_even_shapes.py')).read().split('n = 3001')[0]; ns = {}; exec(src, ns)
    X = np.linspace(-1, 1, 6001) + 1e-7
    kk = np.linspace(0, 40, 9); 
    for nm in SHAPES:   # FT check: numerical transform of the density against rhohat
        d = density(nm, X); ft = np.array([np.trapezoid(d*np.cos(k*X), X) for k in kk])
        print(f'{nm}: mass {np.trapezoid(d, X):.6f}, max |FT - rhohat| on k in [0,40]: {np.abs(ft - rhohat(nm, kk)).max():.2e}')
    for eps in (0.1, 0.3):
        r = 1/eps; ell = 1 - eps**2; W = .25*(1/eps**2 - 1); m = -W*ell/(8*np.pi**2); at = np.pi/(1 + eps)
        for nm in SHAPES:
            L = ns['lam'](density(nm, X), X, r)
            print(f'eps={eps} shape {nm}: lambda_+ = {L:.4f}  predicted shift = {m*at*(L - 0.5):+.4f}')
        print(f'eps={eps} Gaussian: lambda_+ = {1.521584 if eps == 0.1 else 0.951344}  predicted shift = {m*at*((1.521584 if eps == 0.1 else 0.951344) - 0.5):+.4f}')
