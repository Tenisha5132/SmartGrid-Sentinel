"""DC grid model read from a MATPOWER case, split into connected substation domains."""
import re, numpy as np, networkx as nx
def mat(t,n):
    m=re.search(rf"mpc\.{n}\s*=\s*\[(.*?)\];",t,re.S); R=[]
    for l in m.group(1).splitlines():
        l=l.split('%')[0].strip().rstrip(';')
        if l: R.append([float(x) for x in l.split()])
    return np.array(R)
class Grid:
    def __init__(s,path,nd=10,seed=0):
        t=open(path).read(); s.base=float(re.search(r"baseMVA\s*=\s*([\d.]+)",t).group(1))
        bus,gen,br=mat(t,'bus'),mat(t,'gen'),mat(t,'branch')
        br=br[br[:,10]>0]; ix={int(b):i for i,b in enumerate(bus[:,0])}
        s.n=len(bus); s.F=np.array([ix[int(x)] for x in br[:,0]]); s.T=np.array([ix[int(x)] for x in br[:,1]]); s.L=len(br)
        tap=np.where(br[:,8]>0,br[:,8],1); b=1/(br[:,3]*tap)
        s.A=np.zeros((s.L,s.n)); s.A[np.arange(s.L),s.F]=1; s.A[np.arange(s.L),s.T]=-1
        s.Bf=b[:,None]*s.A; s.Bb=s.A.T@s.Bf
        s.slack=int(np.where(bus[:,1]==3)[0][0]); s.ns=[i for i in range(s.n) if i!=s.slack]
        s.pd=bus[:,2]/s.base; s.pg=np.zeros(s.n); s.gmax=np.zeros(s.n); s.gmin=np.zeros(s.n)
        for g in gen:
            if g[7]>0: i=ix[int(g[0])]; s.pg[i]+=g[1]/s.base; s.gmax[i]+=g[8]/s.base; s.gmin[i]+=g[9]/s.base
        s.rate=br[:,5]/s.base; s.rate0=s.rate.copy(); s.rate[s.rate<=0]=np.inf
        X=np.zeros((s.n,s.n)); X[np.ix_(s.ns,s.ns)]=np.linalg.inv(s.Bb[np.ix_(s.ns,s.ns)]); s.X=X
        s.PTDF=s.Bf@X; H=s.PTDF@s.A.T; d=1-np.diag(H)
        s.bridge=d<1e-7
        with np.errstate(all='ignore'): s.LODF=H/d[None,:]
        s.LODF[:,s.bridge]=np.nan; s.LODF[np.arange(s.L),np.arange(s.L)]=-1
        s.part(nd,seed)
        # meters: injections (owner=bus domain), from-end flow, to-end flow
        s.H=np.vstack([s.Bb,s.Bf,s.Bf])[:,s.ns]; s.own=np.r_[s.dom,s.dom[s.F],s.dom[s.T]]
    def part(s,nd,seed):
        # connected, balanced domains: best of many seeded region growths
        G=nx.Graph(); G.add_nodes_from(range(s.n)); G.add_edges_from(zip(s.F,s.T)); best=None
        for r in range(400):
            rng=np.random.default_rng(seed+r); lab=-np.ones(s.n,int)
            for d,i in enumerate(rng.choice(s.n,nd,False)): lab[i]=d
            while (lab<0).any():
                sz=np.bincount(lab[lab>=0],minlength=nd); ok=False
                for d in np.argsort(sz+rng.random(nd)*.1):
                    fr=[v for u in np.where(lab==d)[0] for v in G[u] if lab[v]<0]
                    if fr: lab[rng.choice(fr)]=d; ok=True; break
                if not ok: break
            sz=np.bincount(lab,minlength=nd); cut=int((lab[s.F]!=lab[s.T]).sum()); sc=(sz.max()-sz.min())*10+cut
            if best is None or sc<best[0]: best=(sc,lab,cut)
        s.dom,s.cut=best[1],best[2]
    def flows(s,p): return s.PTDF@p
