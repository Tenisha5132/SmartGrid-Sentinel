import json,glob
L=lambda w:[r for f in sorted(glob.glob(f'results/false_schedule_recovery_{w}_*')) for r in json.load(open(f))]
A,C=L('attack'),L('cost')
if A: print('attack cases', len(A),{h:{k:sum(r[h][k] for r in A) for k in A[0][h]} for h in('alone','with a site')},'load steps',sum(r['step']=='load' for r in A))
for sf in(True,False):
  for st in('line','load'):
    S=[r for r in C if r['safe']==sf and r['step']==st]
    if S: print(sf,st,len(S),{k:sum(r[k] for r in S) for k in S[0] if isinstance(S[0][k],bool)})
print('cases',len({(r['i']) for r in C}))
