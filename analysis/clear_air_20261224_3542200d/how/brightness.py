import json,numpy as np
old=json.load(open('REPO/analysis/clear_air_20261224_65ba2cec/scores/brightness_frame_by_frame.json')); new={}
for k,f in(('skyline, frames 0-899','sk10'),('lake, frames 690-1099','lk10'),('cove, frames 700-1199','cv10')):
    L=json.load(open(f'seq/{f}.json')); fr=[int(r[0]) for r in L]; c=np.array([r[-3] for r in L]); d=np.array([r[-2] for r in L]); o=np.array(old[k]['mean_brightness_cleared']); sd,so,sn=np.abs(np.diff(d)),np.abs(np.diff(o)),np.abs(np.diff(c))
    i=np.argsort(-sn)[:8]; new[k]=dict(mean_brightness_cleared=c.round(2).tolist(),mean_brightness_decoded=d.round(2).tolist(),largest_steps=[dict(frame=fr[j+1],cleared=round(float(sn[j]),1),decoded=round(float(sd[j]),1)) for j in i])
    print(k,len(c),'largest: '+', '.join(f'{fr[j+1]}: {sn[j]:.1f} (before {so[j]:.1f}, source {sd[j]:.1f})' for j in i)); print('   sum of steps beyond the source: new',np.maximum(sn-sd,0).sum().round(0),'before',np.maximum(so-sd,0).sum().round(0),'mean level new',c.mean().round(1),'before',o.mean().round(1),'source',d.mean().round(1))
json.dump(new,open('final5/brightness_frame_by_frame.json','w'))
