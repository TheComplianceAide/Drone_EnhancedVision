import json,sys
a,b=({(c['clip'].split('/')[-1].split('.')[0],c['air'],c['view']):c['scores'] for c in json.load(open(f'dark/{v}/scores.json'))['cases']} for v in('old','new')); assert all(a[q]['decoded']==b[q]['decoded'] for q in b)
for v in('wide','zoom'):
    for z in('near','middle','far'):
        Q=[q for q in b if q[2]==v and z in b[q]['clear_air']]
        if not Q: continue
        f=lambda d,m,w:sum(d[q][m][z][w] for q in Q)/len(Q); L=lambda d:sum(d[q]['clear_air'][z]['psnr_as_shown']<d[q]['decoded'][z]['psnr_as_shown'] for q in Q); W=lambda w,s:sum(s*(b[q]['clear_air'][z][w]-a[q]['clear_air'][z][w])>0.05 for q in Q)
        print(f"{v} {z}: {len(Q)} cases, untouched {f(b,'decoded','psnr_as_shown'):.1f}, old {f(a,'clear_air','psnr_as_shown'):.1f}, new {f(b,'clear_air','psnr_as_shown'):.1f} dB; colour error {f(b,'decoded','colour_error_as_shown'):.1f}, {f(a,'clear_air','colour_error_as_shown'):.1f}, {f(b,'clear_air','colour_error_as_shown'):.1f}; tone matched {f(a,'clear_air','psnr'):.1f} -> {f(b,'clear_air','psnr'):.1f}; worse than untouched {L(a)} -> {L(b)}; new closer / further than old: {W('psnr_as_shown',1)} / {W('psnr_as_shown',-1)}, in colour {W('colour_error_as_shown',-1)} / {W('colour_error_as_shown',1)}")
print()
for q in b:
    print(*q,' '.join(f"{z} {a[q]['clear_air'][z]['psnr_as_shown']-b[q]['decoded'][z]['psnr_as_shown']:+.1f} -> {b[q]['clear_air'][z]['psnr_as_shown']-b[q]['decoded'][z]['psnr_as_shown']:+.1f} dB, colour {a[q]['clear_air'][z]['colour_error_as_shown']:.0f} -> {b[q]['clear_air'][z]['colour_error_as_shown']:.0f} (untouched {b[q]['decoded'][z]['colour_error_as_shown']:.0f});" for z in('near','middle','far') if z in b[q]['clear_air']))
