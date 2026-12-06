# Independent route: integrated-Legendre basis in v (not psi-Fourier), J from the
# generalized Hermitian eigenproblem (iW) u = mu H u (not polar sqrt), restriction by
# Omega-projection (not lstsq on J), Williamson via eigh(iW_N, C_N).
import numpy as np, sys
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh
eps=float(sys.argv[1]); K=int(sys.argv[2]); Ns=[int(a) for a in sys.argv[3].split(',')]
kap=1.0; nq=2*K+400
t,w=leggauss(nq); L=1-eps; v=eps+L*(t+1)/2; dvdt=L/2
# Legendre P_0..P_{K+1}
P=np.empty((K+2,nq)); P[0]=1; P[1]=t
for n in range(1,K+1): P[n+1]=((2*n+1)*t*P[n]-n*P[n-1])/(n+1)
k=np.arange(1,K+1)[:,None]
phi=(P[2:K+2]-P[0:K])/np.sqrt(2*(2*k+1))         # vanishes at t=+-1
dphi_t=np.sqrt((2*k+1)/2)*P[1:K+1]
dv=w*dvdt; Dv=dphi_t/dvdt
def form(kin,pot):
    A=(Dv*(dv*kin))@Dv.T+(phi*(dv*pot))@phi.T; return 0.5*(A+A.T)
C=form(0.25*(1-v)/v,-0.25/v**3)
X=form(0.25/v,-0.25/v**3)
S=form(1/v,0*v)                                   # int x_v^2/v dv  ~ flat in s=v^2
W=kap*((Dv*dv)@phi.T-(phi*dv)@Dv.T)               # Omega(x,y)=kap int (x' y - y' x)
print('min eig C,X',eigh(C,eigvals_only=True)[0],eigh(X,eigvals_only=True)[0])
def modes(H):
    mu,U=eigh(1j*W,H)          # (iW)u = mu H u ; freq = 1/|mu|
    return mu,U
def inf_E(H,N):
    mu,U=modes(H)
    # J: on each eigvector u with mu>0 vs mu<0 ; build J = U diag(s) U^-1 with s=+-i, fix sign by W J >0
    Uinv=np.linalg.inv(U)
    J=(U*np.where(mu>0,1j,-1j))@Uinv; J=J.real
    if np.linalg.eigvalsh(0.5*(W@J+(W@J).T)).min()<0: J=-J
    G=-0.5*J@np.linalg.inv(W); G=0.5*(G+G.T)
    idx=np.argsort(-mu)[:N]   # largest positive mu = lowest frequencies
    B=np.hstack([U[:,idx].real,U[:,idx].imag])
    WN=B.T@W@B; CN=B.T@C@B; CN=0.5*(CN+CN.T)
    P=np.linalg.solve(WN,B.T@W)                     # alpha = P c
    GN=P@G@P.T; GN=0.5*(GN+GN.T)
    # cross block check: complement coords via I - B P
    Q=np.eye(len(W))-B@P
    cross=np.abs(P@G@Q.T).max()/np.abs(G).max()
    nu=eigh(1j*WN,CN,eigvals_only=True); nu=1/nu[nu>0]
    return nu.sum()-np.trace(CN@GN), cross
Fv=form(1+0*v,0*v)
for name,H in (('J_v',Fv),):
    for N in Ns:
        e,cr=inf_E(H,N); print(f'eps={eps} K={K} {name} N={N}: {e:.4f}  cross/|G|={cr:.1e}',flush=True)
