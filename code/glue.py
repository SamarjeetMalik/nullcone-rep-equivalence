import os
import sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ncmodel import omega_matrix, focusing_matrix, polar_J, shale_hs2, quad_nodes, basis
def K0mat(N,eps):  # int x'^2 dv, diagonal in sine basis
    L=1-eps; n=np.arange(1,N+1); return np.diag((n*np.pi/L)**2)
def Kweighted(N,eps,wf):  # 1/4 int x'^2 w(v) dv
    v,w=quad_nodes(eps,max(400,12*N)); _,d=basis(N,eps,v); K=0.25*(d*(wf(v)*w))@d.T; return (K+K.T)/2
for eps in [0.1,0.3]:
    prev=None
    for N in [32,64,128,256,512]:
        W=omega_matrix(N,eps,1.0)
        JP=polar_J(W,K0mat(N,eps)); JK=polar_J(W,focusing_matrix(N,eps))
        Jlead=polar_J(W,Kweighted(N,eps,lambda v:1/v))
        a=shale_hs2(JP,JK); b=shale_hs2(Jlead,JK); c=shale_hs2(JP,Jlead)
        s="" if prev is None else "slope=%.4f"%((a-prev)/np.log(2))
        print("eps",eps,"N",N,"HS2(P,K)=%.4f HS2(lead,K)=%.4f HS2(P,lead)=%.4f %s  pred ln(1/eps)^2/(24pi^2)=%.4f"%(a,b,c,s,np.log(1/eps)**2/(24*np.pi**2)),flush=True)
        prev=a
