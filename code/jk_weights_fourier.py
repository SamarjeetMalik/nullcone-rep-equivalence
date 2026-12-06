import os
import sys; sys.argv=['x','3000','16','200,400,800,1600']
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'jk_modesum.py')).read()
src=src.split("dpsi = 2*np.pi/NG")[0]
exec(src)
dpsi=2*np.pi/NG
def jumpfix(b, left_limit):   # value at psi=0: mean of b(0+) and b(2pi-)
    b=b.copy(); b[0]=0.5*(b[0]+left_limit); return b
weights={'b=1':1+0*psi,'b=1-cos':1-np.cos(psi),'b=atil':atil,'b=psi/2pi':jumpfix(psi/(2*np.pi),1.0)}
for N in Ns:
    print(f'Fourier N={N} '+' | '.join(f'{nm}: {np.sum(b*acc[N])*dpsi:+.6f}' for nm,b in weights.items()),flush=True)
