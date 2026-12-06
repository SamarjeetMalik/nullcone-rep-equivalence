"""Symbolic check of the identities used in the log-s discussion of [main paper].
Starts from v3's clock form Xi = 1/4 int v ((x/v)')^2 dv and Omega = kappa int (x'y - y'x) dv."""
import sympy as sp
v, s, k = sp.symbols('v s kappa', positive=True)
X = sp.Function('X'); Y = sp.Function('Y')
def tot(expr_diff, var, F):
    """return F such that expr_diff == dF/dvar, checked"""
    return sp.simplify(expr_diff - sp.diff(F, var))
# 1. v3 form vs (x'^2/v - x^2/v^3): difference is d/dv(-x^2/v^2)
x = X(v)
lhs = sp.Rational(1,4)*v*sp.diff(x/v, v)**2
mid = sp.Rational(1,4)*(sp.diff(x,v)**2/v - x**2/v**3)
print('1. v3 integrand - (x\'^2/v - x^2/v^3)/4 - d/dv(-x^2/(4v^2)):', tot(lhs-mid, v, -x**2/(4*v**2)))
# 2. change to s=v^2: x(v)=xs(s); dv = ds/(2 sqrt s)
xs = X(s)
xv_s = 2*sp.sqrt(s)*sp.diff(xs, s)            # dx/dv in terms of s
mid_s = sp.Rational(1,4)*(xv_s**2/sp.sqrt(s) - xs**2/s**sp.Rational(3,2)) / (2*sp.sqrt(s))  # integrand per ds
target = sp.Rational(1,2)*sp.diff(xs,s)**2 - sp.Rational(1,8)*xs**2/s**2
print('2. per-ds integrand minus [1/2 xdot^2 - 1/8 x^2/s^2]:', sp.simplify(mid_s - target))
# 3. y = x/sqrt s: 1/2 xdot^2 - 1/8 x^2/s^2 = 1/2 s ydot^2 + d/ds(y^2/4)
y = Y(s); xy = sp.sqrt(s)*y
t3 = sp.Rational(1,2)*sp.diff(xy,s)**2 - sp.Rational(1,8)*xy**2/s**2
print('3. canonical-x integrand - [1/2 s ydot^2] - d/ds(y^2/4):', tot(t3 - sp.Rational(1,2)*s*sp.diff(y,s)**2, s, y**2/4))
# 4. Omega in y: (x1' x2 - x2' x1) with x_i = sqrt s y_i equals s (y1' y2 - y2' y1)
y1, y2 = sp.Function('y1')(s), sp.Function('y2')(s)
x1, x2 = sp.sqrt(s)*y1, sp.sqrt(s)*y2
print('4. Omega density in y minus s(y1\'y2 - y2\'y1):', sp.simplify(sp.diff(x1,s)*x2 - sp.diff(x2,s)*x1 - s*(sp.diff(y1,s)*y2 - sp.diff(y2,s)*y1)))
# 4b. Omega density in v vs s is the same one-form: (dx1/dv x2 - ...) dv = (dx1/ds x2 - ...) ds  (chain rule, trivially)
# 5. general rho,w: psi = sqrt(rho) phi; flat Omega; energy principal weight w/rho
rho, w = sp.Function('rho')(s), sp.Function('w')(s)
p1, p2 = sp.Function('p1')(s), sp.Function('p2')(s)
print('5a. (sqrt(rho)p1)\'sqrt(rho)p2 - (..) - rho(p1\'p2-p2\'p1):', sp.simplify(sp.diff(sp.sqrt(rho)*p1,s)*sp.sqrt(rho)*p2 - sp.diff(sp.sqrt(rho)*p2,s)*sp.sqrt(rho)*p1 - rho*(sp.diff(p1,s)*p2-sp.diff(p2,s)*p1)))
psi = sp.Function('psi')(s); phi = psi/sp.sqrt(rho)
E = sp.expand(w*sp.diff(phi,s)**2)
print('5b. coefficient of psi\'^2 in w*phi\'^2:', sp.simplify(E.coeff(sp.diff(psi,s)**2)))
# 6. Boundary values: Dirichlet x(eps)=x(1)=0 in v  <=> x=0 at s=eps^2,1 ; y=x/sqrt(s) -> 0 since s>=eps^2>0
print('6. boundary terms: -x^2/(4v^2) and y^2/4 = x^2/(4s) both vanish where x=0 (s>0 on [eps^2,1]).')
