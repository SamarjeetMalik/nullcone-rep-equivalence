"""How much does lambda_+ ([companion paper], Lemma L) vary over EVEN mollifiers?  r = alpha_+/alpha_- = 1/eps.
lambda_+[rho] = int_{p>0} dp int_{u>0} int_{w<0} rho(u-p) rho(w-p) 2r/(u + r|w|).
Substituting x = u-p, y = w-p:  = int int rho(x) rho(y) K(x,y) dx dy,  K(x,y) = int_{max(0,-x)}^{-y} 2r dp/(x+p + r|y+p|)
(nonzero only for y < 0 < ... ; p ranges over p>0, p>-x, p<-y). K is computed in closed form:
for p in (lo, hi): x+p>0, y+p<0, denominator = x + p - r(y + p) = (x - r y) + (1 - r) p.
Even shapes tested: Gaussian, hat, Epanechnikov, cosine, box-smoothed, two-hump families with varying hump width s at +-c."""
import numpy as np
def Kmat(X, r):
    x = X[:, None]; y = X[None, :]
    lo = np.maximum(0.0, -x); hi = -y
    A = x - r*y; B = 1 - r
    with np.errstate(divide='ignore', invalid='ignore'):
        val = np.where(abs(B) > 1e-12, 2*r*(np.log(np.abs(A + B*hi)) - np.log(np.abs(A + B*lo)))/B, 2*r*(hi - lo)/A)
    return np.where(hi > lo, val, 0.0)
def lam(rho_vals, X, r):
    w = rho_vals/np.trapezoid(rho_vals, X); dx = X[1] - X[0]
    return w @ Kmat(X, r) @ w * dx*dx
n = 3001; X = np.linspace(-1, 1, n) + 1e-7   # offset avoids the singular corner x = y = 0 on the grid
shapes = {
 'hat': np.maximum(0, 1 - abs(X)),
 'Epanechnikov': np.maximum(0, 1 - X**2),
 'cosine': np.where(abs(X) < 1, np.cos(np.pi*X/2)**2, 0),
 'Gaussian (sd 0.25, cut at 1)': np.exp(-X**2/(2*0.25**2)),
 'smoothed box (flat |x|<0.8)': np.clip((1 - abs(X))/0.2, 0, 1),
}
for s in (0.4, 0.2, 0.1, 0.05):
    shapes[f'two humps at +-0.5, half-width {s}'] = np.maximum(0, 1 - abs(abs(X) - 0.5)/s)
for c in (0.2, 0.8):
    shapes[f'two humps at +-{c}, half-width 0.1'] = np.maximum(0, 1 - abs(abs(X) - c)/0.1)
shapes['hump at 0 + humps at +-0.8 (mass 1/3 each)'] = np.maximum(0, 1 - abs(X)/0.1) + np.maximum(0, 1 - abs(abs(X) - 0.8)/0.1)
print('check r=1 (expect 0.5 for every even shape):', round(lam(shapes['hat'], X, 1.0), 5), round(lam(shapes['two humps at +-0.5, half-width 0.1'], X, 1.0), 5))
for eps in (0.1, 0.3):
    r = 1/eps; print(f'\neps = {eps}, r = {r:.3f}')
    for k, v in shapes.items(): print(f'  {k:<45} lambda_+ = {lam(v, X, r):.4f}')
