"""Local width mismatch of v3's state (c != 1) against the flat vacuum J_P.

v3's state differs from J_P in block n by Var ratio c on one quadrature and 1/c on
the other, with the quadratures fixed relative to the glue point theta=0 (shear t_n
~ 1/n dropped: it vanishes at high frequency).  For a high-frequency packet
x = phi(theta-theta0) cos(N theta) localised away from the glue point, the ratio
g_3(x)/g_P(x) should tend to (c + 1/c)/2, which is != 1 for c != 1.  For c = 1 it is 1.
g_P(x) is the flat H^{1/2} norm, sum_n n(|A_n|^2+|B_n|^2).
"""
import numpy as np
M = 2**16
th = 2*np.pi*np.arange(M)/M
def ratio(c, N, th0, w=0.3):
    d = (th - th0 + np.pi) % (2*np.pi) - np.pi
    phi = np.where(np.abs(d) < w, np.exp(-1/(1-(d/w)**2 + 1e-300)), 0.0)
    x = phi*np.cos(N*th)
    F = np.fft.rfft(x)/M
    A, B = 2*F.real, -2*F.imag            # cos and sin coefficients
    n = np.arange(len(F)); A[0] = B[0] = 0
    gP = np.sum(n*(A**2 + B**2))
    g3 = np.sum(n*(c*B**2 + A**2/c))      # sin-dual ratio c, cos-dual ratio 1/c
    return g3/gP
for c in [1.0, 0.5, 2.0, 1e-4]:
    for th0 in [1.0, 2.5]:
        r = [ratio(c, N, th0) for N in (64, 256, 1024, 4096)]
        print(f"c={c:g} theta0={th0}: " + " ".join(f"{v:.6f}" for v in r),
              f" target (c+1/c)/2={(c+1/c)/2:.6f}")
