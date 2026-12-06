import os
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from numpy.polynomial.legendre import leggauss
from ncmodel import polar_J, covariance
eps=0.1
for K in (300,600,1200):
    nq=2*K+400; t,w=leggauss(nq); L=1-eps; v=eps+L*(t+1)/2; dvdt=L/2
    P=np.empty((K+2,nq)); P[0]=1; P[1]=t
    for n in range(1,K+1): P[n+1]=((2*n+1)*t*P[n]-n*P[n-1])/(n+1)
    k=np.arange(1,K+1)[:,None]
    phi=(P[2:]-P[:K])/np.sqrt(2*(2*k+1)); Dv=np.sqrt((2*k+1)/2)*P[1:K+1]/dvdt; dv=w*dvdt
    form=lambda kin,pot: 0.5*((Dv*(dv*kin))@Dv.T+(phi*(dv*pot))@phi.T+((Dv*(dv*kin))@Dv.T+(phi*(dv*pot))@phi.T).T)
    Ck=form(0.25*(1-v)/v,0*v); Cp=form(0*v,-0.25/v**3); X=form(0.25/v,-0.25/v**3); S=form(1/v,0*v)
    W=(Dv*dv)@phi.T-(phi*dv)@Dv.T
    D=covariance(W,polar_J(W,X))-covariance(W,polar_J(W,S))
    print(K,'kin %.6f pot %.6f total %.6f'%(np.trace(Ck@D),np.trace(Cp@D),np.trace((Ck+Cp)@D)),flush=True)
