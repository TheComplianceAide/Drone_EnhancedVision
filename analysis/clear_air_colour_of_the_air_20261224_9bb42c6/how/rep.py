import json,numpy as np,sys
V=sys.argv[2:]; D={v:json.load(open(f'{sys.argv[1]}/{v}.json')) for v in V}
def rep(sel,name):
    print(name)
    for v,d in D.items():
        r=[]
        for view in('wide','zoom'):
            for z in('near','middle','far'):
                x=[q[z] for n,q in d.items() if z in q and sel(n) and n.endswith(view)]
                r.append(f'{np.mean([a[0] for a in x]):.2f}/{np.mean([a[1] for a in x]):.2f}' if x else '-')
        al=[q[z] for n,q in d.items() if sel(n) for z in q if z!='edge']; print(f'  {v:12}',*r,'| behind untouched, of',len(al),':',sum(a[0]<a[3] for a in al),sum(a[1]>a[4] for a in al),'| all',np.mean([a[0] for a in al]).round(2),np.mean([a[1] for a in al]).round(2),'matched',np.mean([a[2] for a in al]).round(2))
rep(lambda n:True,'all'); [rep(lambda n:n.startswith(p),p) for p in sorted({n.split('_')[0] for n in D[V[0]]})]
