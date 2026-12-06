import os
import sys; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from numpy.polynomial.legendre import leggauss
from clock_squeezed_refs import J_s_exact, inf_energy
from ncmodel import covariance
eps=0.1; M=400; nq=6000
x,w=leggauss(nq); ps=(x+1)*np.pi; wq=w*np.pi
n=np.arange(1,M+1)[:,None]
Dp=np.empty((2*M,nq)); Dp[0::2]=-n*np.sin(n*ps); Dp[1::2]=n*np.cos(n*ps)
W=np.zeros((2*M,2*M))
for k in range(1,M+1): W[2*k-2,2*k-1]=-2*np.pi*k; W[2*k-1,2*k-2]=2*np.pi*k
Js=J_s_exact(M)
s=eps**2+(1-eps**2)*ps/(2*np.pi); v=np.sqrt(s)
ws={'smooth exp(sin+.3cos2)':np.exp(np.sin(ps)+0.3*np.cos(2*ps)),'smooth 1+.5cos3':1+0.5*np.cos(3*ps), 'jump-only 1+psi/2pi':1+ps/(2*np.pi)}
for name,a in ws.items():
    Kf=(Dp*(wq*a))@Dp.T; Kf=0.5*(Kf+Kf.T)
    row=[inf_energy(W,Kf,Js,np.eye(2*M)[:,:2*N])[0] for N in (25,50,100,200,400)]
    print(f'{name:50s}',' '.join(f'{e:.5f}' for e in row),' slope200-400=%.5f'%((row[4]-row[3])/200))
