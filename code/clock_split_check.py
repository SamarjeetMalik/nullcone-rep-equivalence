"""Check the clock-split transfer ([main paper], split adapted to Xi) numerically.
Chebyshev collocation on [eps,1]; Omega(x,y)=kappa*int(x'y - y'x) dv,
Xi(x,y)=1/4 int v (x/v)'(y/v)' dv. kappa=1."""
import numpy as np
from numpy.polynomial import chebyshev as C

def run(eps, N=80):
    # Chebyshev-Lobatto nodes and Clenshaw-Curtis weights on [eps,1]
    k = np.arange(N+1); t = np.cos(np.pi*k/N)
    v = eps + (1-eps)*(t+1)/2
    # differentiation matrix (Trefethen)
    c = np.ones(N+1); c[0]=c[-1]=2; c *= (-1)**k
    X = np.tile(t,(N+1,1)).T; dX = X - X.T
    D = np.outer(c,1/c)/(dX+np.eye(N+1)); D -= np.diag(D.sum(1))
    D *= 2/(1-eps)
    # CC weights
    w = np.zeros(N+1)
    for j in range(N+1):
        e = np.zeros(N+1); e[j]=1
        cf = C.chebfit(t, e, N); ci = C.chebint(cf)
        w[j] = (C.chebval(1,ci)-C.chebval(-1,ci))*(1-eps)/2
    W = np.diag(w)
    Om = D.T@W - W@D                       # Omega(x,y)=x^T Om y
    Dv = D@np.diag(1/v)                    # x -> (x/v)'
    Xi = 0.25*Dv.T@np.diag(w*v)@Dv
    one = np.ones(N+1); vv = v.copy(); lv = 1-eps
    om = lambda a,b: a@Om@b; xi = lambda a,b: a@Xi@b
    out = {}
    out['Omega(1,v)+lv'] = om(one,vv)+lv
    out['Xi(v,v)'] = xi(vv,vv)
    out['Xi(1,1)-(eps^-2-1)/8'] = xi(one,one)-(eps**-2-1)/8
    # W+ = {Y: Om(Y,1)=0, Om(Y,v)=0}; basis = nullspace of 2xN constraint
    A = np.vstack([Om@one, Om@vv])         # rows: Omega(.,1), Omega(.,v)
    _,_,Vt = np.linalg.svd(A); B = Vt[2:].T   # columns span W+
    e = one/lv
    # g0 in W+ with Xi(g0,G)=Xi(e,G) for all G in W+
    M = B.T@Xi@B; rhs = B.T@Xi@e
    g0 = B@np.linalg.solve(M, rhs)
    out['|g0|_max'] = np.abs(g0).max()
    out['Om(g0,1)'] = om(g0,one); out['Om(g0,v)'] = om(g0,vv)
    out['Om(v,e-g0)'] = om(vv,e-g0)
    # Phi x = x + Om(x,v) g0 + Om(x,g0) v
    Phi = np.eye(N+1) + np.outer(g0, Om.T@vv*0 + (Om@vv)) * 0
    Phi = np.eye(N+1) + np.outer(g0, Om@vv) + np.outer(vv, Om@g0)
    # Om(x,v) = x^T Om v  -> row vector (Om v)^T ; similarly Om(x,g0)
    Phi = np.eye(N+1) + np.outer(g0, (Om@vv)) + np.outer(vv, (Om@g0))
    out['symplectic |Phi^T Om Phi - Om|'] = np.abs(Phi.T@Om@Phi - Om).max()/np.abs(Om).max()
    out['Phi e - (e-g0)'] = np.abs(Phi@e-(e-g0)).max()
    rng = np.random.default_rng(0)
    G = B@rng.standard_normal(B.shape[1]); G2 = B@rng.standard_normal(B.shape[1])
    SG = Phi@G
    out['Phi G - (G - Om(g0,G) v)'] = np.abs(SG-(G-om(g0,G)*vv)).max()
    out['Xi(G,1) (v3 split, nonzero)'] = xi(G,one)
    out['Xi(e-g0, SG) (clock split)'] = xi(e-g0,SG)
    out['Xi(v, SG)'] = xi(vv,SG)
    out['Om(e-g0, SG)'] = om(e-g0,SG); out['Om(v,SG)'] = om(vv,SG)
    out['Xi(SG,SG2)-Xi(G,G2)'] = xi(SG,Phi@G2)-xi(G,G2)
    out['g0 in W+prime: Om(g0,g0)'] = om(g0,g0)
    out['Om(v,g0)'] = om(vv,g0)
    return out

if __name__ == '__main__':
    for eps in (0.1, 0.3):
        for N in (40, 80):
            print(f'eps={eps} N={N}')
            for k_,val in run(eps,N).items(): print(f'  {k_:38s} {val: .3e}')
