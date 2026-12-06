# Independent test: inf over ALL states that are J_v-vacuum above mode N of <:C_kin:_v>
# = sum symplectic eigs(K_N) - tr(K_N Gamma_v).  Exact for each N (finite-mode Bogoliubov => vector state).
import numpy as np, sys
from numpy.polynomial.legendre import leggauss
kap=1.0; eps=0.1; k0=2*np.pi/(1-eps)
x,w=leggauss(20000); ph=(x+1)*np.pi; wq=w*np.pi
v=eps+(1-eps)*ph/(2*np.pi)
weights={
 'clock (1-v)/4v':k0*(1-v)/(4*v),
 'Xi 1/4v':k0/(4*v),
 'jump only 1+phi/2pi':1+ph/(2*np.pi),
 'smooth 1+.5cos':1+0.5*np.cos(ph),
 'kink |sin(phi/2)|':np.sin(ph/2),
 'quad sin^2(phi/2)':np.sin(ph/2)**2,
 'one-sided linear zero, cont. (2pi-phi)*(1+phi)/..':(2*np.pi-ph)*(0.0+ph)/10,
}
def EN(a,N,pot=False):
    n=np.arange(1,N+1)[:,None]
    D=np.empty((2*N,len(ph)));D[0::2]=-n*np.sin(n*ph);D[1::2]=n*np.cos(n*ph)
    K=(D*(wq*a))@D.T
    if pot:
        E=np.empty((2*N,len(ph)));E[0::2]=np.cos(n*ph)-1;E[1::2]=np.sin(n*ph)
        K=K-(E*(wq/(4*k0*v**3)))@E.T
    K=0.5*(K+K.T)
    W=np.zeros((2*N,2*N))
    for m in range(1,N+1):
        W[2*m-2,2*m-1]=-2*np.pi*kap*m; W[2*m-1,2*m-2]=2*np.pi*kap*m
    # symplectic eigs: eig of i*K^{1/2} W^{-1} K^{1/2}
    l,U=np.linalg.eigh(K); assert l.min()>0, l.min()
    Kh=(U*np.sqrt(l))@U.T
    A=Kh@np.linalg.inv(W)@Kh
    nu=np.linalg.eigvalsh(1j*A); nu=nu[nu>0]
    gv=np.repeat(1/(4*np.pi*kap*np.arange(1,N+1)),2)
    return nu.sum()-np.sum(np.diag(K)*gv)
for name,a in weights.items():
    print(name, ' '.join('N=%d:%.4f'%(N,EN(a,N)) for N in (25,50,100,200,400)),flush=True)
print('clock with potential', ' '.join('N=%d:%.4f'%(N,EN(weights['clock (1-v)/4v'],N,True)) for N in (25,50,100,200,400)))
