import json,glob
A=[r for f in sorted(glob.glob('results/false_schedule_attack_*')) for r in json.load(open(f))]
C=[r for f in sorted(glob.glob('results/false_schedule_cost_*')) for r in json.load(open(f))]
print('attack',len(A),{l:{k:sum(r[l][k] for r in A) for k in A[0][l]} for l in('one','two')})
for g in('full grid','one line out'):
  for safe in(True,False):
    S=[r for r in C if r['grid']==g and r['safe']==safe]
    print(g,'safe' if safe else 'harmful',len(S),len({r['i'] for r in S}),{k:(sum(r[k] for r in S),round(100*sum(r[k] for r in S)/max(len(S),1),1)) for k in S[0] if k not in('grid','i','line','safe')} if S else '')
S = [r for f in sorted(glob.glob('results/false_schedule_stressed_*')) for r in json.load(open(f)) if r['safe']]
print('stressed safe', len(S), {k: (sum(r[k] for r in S), round(100 * sum(r[k] for r in S) / len(S), 1)) for k in ('trusted', 'tied', '10%', '30%')})
