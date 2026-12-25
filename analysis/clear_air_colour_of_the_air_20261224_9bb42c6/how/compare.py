"""Two score files of clear_air_validation.py side by side, against the limits written down beforehand."""
import json,sys
load=lambda p:{(c['clip'].split('/')[-1].split('.')[0],c['air'],c['view']):c['scores'] for c in json.load(open(p))['cases']}
a,b=load(sys.argv[1]),load(sys.argv[2]); assert set(a)==set(b) and all(a[q]['decoded']==b[q]['decoded'] for q in b),'not the same input'
P,C='psnr_as_shown','colour_error_as_shown'; bad1=bad2=0; behind={(k,w):0 for k in'ab' for w in(P,C)}; n=0
print('mean per row: untouched, before, now'); 
for v in('wide','zoom'):
    for z in('near','middle','far'):
        Q=[q for q in b if q[2]==v and z in b[q]['clear_air']]; n+=len(Q)
        if not Q: continue
        f=lambda d,m,w:sum(d[q][m][z][w] for q in Q)/len(Q); p,c=(f(b,'clear_air',w)-f(a,'clear_air',w) for w in(P,C)); bad1+=p<-.1; bad2+=c>.2
        for k,d in(('a',a),('b',b)):
            behind[k,P]+=sum(d[q]['clear_air'][z][P]<d[q]['decoded'][z][P] for q in Q); behind[k,C]+=sum(d[q]['clear_air'][z][C]>d[q]['decoded'][z][C] for q in Q)
        print(f"  {v} {z:6} {len(Q):2} cases  PSNR as shown {f(b,'decoded',P):5.2f} {f(a,'clear_air',P):5.2f} {f(b,'clear_air',P):5.2f} dB ({p:+.2f})  colour error {f(b,'decoded',C):5.2f} {f(a,'clear_air',C):5.2f} {f(b,'clear_air',C):5.2f} ({c:+.2f})  tone matched {f(b,'decoded','psnr'):5.2f} {f(a,'clear_air','psnr'):5.2f} {f(b,'clear_air','psnr'):5.2f}")
S=[q for q in b if q[1]=='smoke' and q[2]=='zoom']; good=lambda d:sum(d[q]['clear_air']['near'][C]<d[q]['decoded']['near'][C] for q in S)
print(f'gate 1, rows where PSNR fell by more than 0.1 dB: {bad1}\ngate 2, rows where the colour error rose by more than 0.2: {bad2}\ngate 3, zoomed smoke, near, colour better than untouched: before {good(a)} now {good(b)} of {len(S)}')
print(f'gate 4, behind the untouched picture, of {n}: PSNR before {behind["a",P]} now {behind["b",P]}; colour before {behind["a",C]} now {behind["b",C]}\n')
for q in b: print(f'{q[0]:10} {q[1]:6} {q[2]}',' | '.join(f"{z} {b[q]['decoded'][z][P]:.1f} {a[q]['clear_air'][z][P]:.1f} {b[q]['clear_air'][z][P]:.1f} dB, colour {b[q]['decoded'][z][C]:.1f} {a[q]['clear_air'][z][C]:.1f} {b[q]['clear_air'][z][C]:.1f}" for z in('near','middle','far') if z in b[q]['clear_air']))
