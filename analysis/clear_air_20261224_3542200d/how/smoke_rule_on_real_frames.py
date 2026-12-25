import sys; S='SCRATCH/'; sys.path[:0]=[S+'dev']; import cv2,numpy as np; cv2.setNumThreads(1); import clear_air_atmosphere as A
from concurrent.futures import ProcessPoolExecutor
def run(f):
    v=cv2.VideoCapture(f); n=0; hit=[]
    while 1:
        ok,x=v.read()
        if not ok: return f,n,hit
        c=A.lost_in_air(A._Cells(x))[1]; n+=1
        if c>0:
            sk=A.find_sky(A._Cells(x).small)[1]; hit.append((n-1,round(c,2),round(sk,2)))
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        for f,n,h in ex.map(run,[f'real/{c}_clean.mkv' for c in('skyline','lake','cove')]): print(f,n,'fires',len(h),'without a certain sky',[q for q in h if q[2]<1][:12])
