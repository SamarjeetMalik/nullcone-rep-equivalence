import numpy as np
from scipy.integrate import quad
for eps in (0.1,0.3):
    a=eps**2; l=1-a; lt=-np.log(a)
    def g(th):
        j,n=np.cos(th),np.sin(th); p=np.pi*j/lt; q=np.pi*n/l
        return (1-a)**2/4*(p/lt)*(q/l)/((p+q)**2*(p+q*a)**2)
    c=quad(g,0,np.pi/2,limit=200)[0]
    print(eps, "c=",c, " predicted increment per doubling c*ln2=",c*np.log(2))
