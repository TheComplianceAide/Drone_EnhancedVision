import sys; S='SCRATCH/'; sys.path.insert(0,S+'now'); import numpy as np,pickle,math,itertools; import clear_air_atmosphere as M
C=pickle.load(open('sure.pkl','rb')); AX=np.array([[1,-1],[1,1]])/math.sqrt(2)      # cool to warm; green to magenta
P=[]
for c in C:
    m,s=M.veil_colour(c['low'],c['light']); own=c['light']-c['low']; g=np.median(np.log(np.maximum(own[:,[0,2]],1e-6)/np.maximum(own[:,1:2],1e-6)),0); P.append(dict(n=c['n'],m=m,s=s,g=g,v=c['typical'],true=c['true'],known=c['known'],low=c['low'],light=c['light']))
ex=np.linspace(0,2.6,27); add=lambda v:np.array([M.added_colour(np.zeros(2),a,v) for a in ex])
def colour(p,k):
    err,sd,so,green,po,pc,sc,lam=k; T=add(p['v']); m=p['m']; tot=np.zeros(3); ch=0
    L=[(AX@M.AIR_COLOUR[[0,2]],np.array([sd,sd])**2,1-po,.4),(np.zeros(2),np.array([so,green])**2,po,.7)]
    if p['known'] is not None: L=[(AX@p['known'],np.array([.03,.03])**2,1.,.7)]
    y=AX@m; Ty=T@AX.T; g=AX@p['g']
    for cen,var,sh,bend in L:
        pa=np.exp(-.5*((ex-M.ALPHA_PRIOR)/bend)**2)/bend; mu=cen+Ty
        V=var+err**2; w=sh*(1-pc)*pa*np.exp(-.5*((y-mu)**2/V).sum(1))/np.sqrt(V.prod()); post=cen+(y-mu)*var/V; tot+=w@np.column_stack([post,ex]); ch+=w.sum()
        if pc:                      # the ground, not the air: says nothing about the air
            V=var*(1-lam)**2+sc**2; w=sh*pc*pa*np.exp(-.5*((y-(1-lam)*mu-lam*g)**2/V).sum(1))/np.sqrt(V.prod()); tot+=w@np.column_stack([np.tile(cen,(len(ex),1)),ex]); ch+=w.sum()
    c=AX.T@(tot[:2]/ch) if ch>1e-250 else m-add(p['v'])[13]; a=tot[2]/ch if ch>1e-250 else 1.3
    return (c if p['known'] is None else p['known'])+M.added_colour(np.zeros(2),a,p['v'])
def E_(k,Q=P): return np.array([np.abs(colour(p,k)-p['true']).max() for p in Q])
rms=lambda x:float(np.sqrt((x**2).mean()))
old=np.array([np.abs((M.air_colour(p['m'],p['s'],p['v'],p['known'])[0] if p['known'] is None else p['known'])+M.added_colour(np.zeros(2),M.air_colour(p['m'],p['s'],p['v'],p['known'])[1],p['v'])-p['true']).max() for p in P]); prior=np.array([np.abs((M.AIR_COLOUR[[0,2]] if p['known'] is None else p['known'])+M.added_colour(np.zeros(2),1.3,p['v'])-p['true']).max() for p in P])
pl=np.array([p['n'].split('_')[0] for p in P]); new5=np.isin(pl,['pitch','earth','track','palms','reef']); print('cases',len(P),'code now: rms',round(rms(old),4),'on the nine places',round(rms(old[~new5]),4),'on the five',round(rms(old[new5]),4),'| prior alone',round(rms(prior),4),round(rms(prior[~new5]),4),round(rms(prior[new5]),4))
if __name__=='__main__':
    K=list(itertools.product((.08,.12),(.05,),(.2,.3),(.04,.08,.3),(.05,.1,.2),(0.,.2,.4,.6),(.15,.25,.4),(.5,1.))); K=[k for k in K if k[5] or (k[6]==.15 and k[7]==.5)]; from multiprocessing import Pool
    with Pool(4) as q: T=np.array(q.map(E_,K))
    o=np.argsort([rms(t) for t in T]); [print([float(x) for x in K[i]],'rms',round(rms(T[i]),4),'nine',round(rms(T[i][~new5]),4),'five',round(rms(T[i][new5]),4),'p90',np.quantile(T[i],.9).round(3),'max',T[i].max().round(2)) for i in o[:8]]
    print('without the ground component'); [print(K[i],round(rms(T[i]),4),round(rms(T[i][~new5]),4),round(rms(T[i][new5]),4)) for i in o if K[i][5]==0][:1]
    lo=np.zeros(len(P))
    for q in sorted(set(pl)): i=min(range(len(K)),key=lambda i:rms(T[i][pl!=q])); lo[pl==q]=T[i][pl==q]; print(q,'chosen without it',[float(x) for x in K[i]],'rms',round(rms(T[i][pl==q]),3),'code now',round(rms(old[pl==q]),3),'prior',round(rms(prior[pl==q]),3))
    print('left out, all',round(rms(lo),4))
