import numpy as np, scipy.linalg as sl
for eps in [0.1,0.3,0.01]:
    a=eps**2; N=4000
    # FEM P1 on log-graded mesh in s
    s=np.exp(np.linspace(np.log(a),0,N+1)); h=np.diff(s)
    n=N-1; K=np.zeros((n,n)); V=np.zeros((n,n))
    for e in range(N):
        idx=[e-1,e]; 
        ke=np.array([[1,-1],[-1,1]])/h[e]*0.5
        # mass with weight 1/(8 s^2): Gauss 3pt
        g,w=np.polynomial.legendre.leggauss(4); xs=s[e]+(g+1)/2*h[e]; ww=w*h[e]/2
        phi=np.vstack([(s[e+1]-xs)/h[e],(xs-s[e])/h[e]])
        ve=(phi*ww/(8*xs**2))@phi.T
        for i in range(2):
            for j in range(2):
                I,J=idx[i],idx[j]
                if 0<=I<n and 0<=J<n: K[I,J]+=ke[i,j]; V[I,J]+=ve[i,j]
    lam=sl.eigh(V,K,eigvals_only=True)[-1]   # sup V/K0
    cH_num=1-lam; L=np.log(eps)**2
    print(eps, cH_num, np.pi**2/(np.pi**2+L))
