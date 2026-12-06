import os
import sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ncmodel import omega_matrix, focusing_matrix, weight_metric, polar_J, shale_hs2, quad_nodes, basis
EPS=0.1; ONE=lambda v: np.ones_like(v)
for N in [32,64,128,256,512]:
    W=omega_matrix(N,EPS,1.0); K=focusing_matrix(N,EPS)
    J0=polar_J(W,weight_metric(N,EPS,ONE)); JK=polar_J(W,K)
    g0=W@J0; g0=(g0+g0.T)/2; gK=W@JK; gK=(gK+gK.T)/2
    mu=np.sort(np.linalg.eigvals(np.linalg.solve(gK,g0)).real)[::-1]
    M=N//2; L=np.log(M)
    # soft test vector 1-psi, psi = log ramp to 1 within distance d of either end (glue point)
    v,w=quad_nodes(EPS,max(4000,40*N)); phi,_=basis(N,EPS,v)
    G=phi@(phi*w).T
    dist=np.minimum(v-EPS,1-v); din=(1-EPS)/N; dout=np.sqrt(din*(1-EPS))
    psi=np.clip(np.log(dout/np.maximum(dist,1e-300))/np.log(dout/din),0,1)
    c=np.linalg.solve(G,phi@((1-psi)*w))
    r=(c@g0@c)/(c@gK@c)
    print(N, "hs2=%.3f"%shale_hs2(J0,JK), "mu_top=%s"%np.round(mu[:4],1), "sum mu/4 approx=%.3f"%np.sum(np.maximum(mu,1/mu)/4-0.5+0.25*0),
          "testratio=%.2f"%r, "(lnM)^2/(2pi^2)=%.2f"%(L**2/(2*np.pi**2)), flush=True)
