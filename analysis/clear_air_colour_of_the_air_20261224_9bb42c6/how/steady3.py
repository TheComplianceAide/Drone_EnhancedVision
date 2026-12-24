import json,numpy as np,cv2,sys
for src,a in(('skyline',0),('cove',700)):
    o,n=(np.array(json.load(open(f'seq/{v}_{src}_{a}.json'))) for v in('base','v3')); assert (o[:,1]==n[:,1]).all()
    d=lambda x:np.abs(np.diff(x,axis=0)); r=d(n[:,1])
    print(src,len(o),'frames, same input. mean brightness: untouched',o[:,1].mean().round(1),'before',o[:,2].mean().round(1),'now',n[:,2].mean().round(1),'| beyond the source, sum of steps before',np.maximum(d(o[:,2])-r,0).sum().round(0),'now',np.maximum(d(n[:,2])-r,0).sum().round(0),'| largest step source',r.max().round(1),'before',d(o[:,2]).max().round(1),'now',d(n[:,2]).max().round(1))
    c=lambda x:np.hypot(*d(x[:,5:7]).T); cr=np.hypot(*d(o[:,3:5]).T); print('   colour step per frame: untouched median',np.median(cr).round(3),'max',cr.max().round(2),'| before',np.median(c(o)).round(3),c(o).max().round(2),'| now',np.median(c(n)).round(3),c(n).max().round(2),'at',int(c(n).argmax())+1+a,'| mean colour a b untouched',o[:,3:5].mean(0).round(1),'before',o[:,5:7].mean(0).round(1),'now',n[:,5:7].mean(0).round(1))
    print('   air blue/red before',np.quantile(o[:,7]/o[:,9],(0,.5,1)).round(2),'now',np.quantile(n[:,7]/n[:,9],(0,.5,1)).round(2),'exponent before',np.quantile(o[:,10],(0,.5,1)).round(2),'now',np.quantile(n[:,10],(0,.5,1)).round(2),'frames with sky',(n[:,11]>.02).sum())
