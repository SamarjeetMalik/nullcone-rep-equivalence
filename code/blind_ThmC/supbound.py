import os
import numpy as np, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modes import roots
from scipy.special import j0,y0
for eps in (0.1,0.3):
    a=eps**2; l=1-a; k=roots(a,200); s=np.linspace(a,1,200001)
    r=[]
    for km in k:
        F=np.sqrt(s)*(j0(km*s)*y0(km*a)-y0(km*s)*j0(km*a))
        r.append(np.abs(F).max()/np.sqrt(np.trapezoid(F**2,s)))
    r=np.array(r); C2=1+np.log(eps)**2/np.pi**2
    print(eps,"max ||F||inf/||F||2 =",r.max(),"(sqrt(2/l)=",np.sqrt(2/l),") k1=",k[0]," lower bnd pi/(l C)=",np.pi/(l*np.sqrt(C2))," C^2=",C2)
