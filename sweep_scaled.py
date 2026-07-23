"""Scaled, pre-registered sweep. Design frozen in PREREGISTRATION.md.
n=300, rugged task, error-correcting C, both social rules, four network families."""
import numpy as np
from deacon_walker import Agent, Population, watts_strogatz, KAPPA, N_OUTCOMES
from rugged import RuggedWorld
from networks import erdos_renyi, barabasi_albert
from imitation import ImitAgent, ImitPopulation

def make_net(kind, n, k, p, rng):
    if kind=='ring':        return watts_strogatz(n,k,0.0,rng)
    if kind=='sw':          return watts_strogatz(n,k,p,rng)
    if kind=='random':      return erdos_renyi(n,k,rng)
    if kind=='scalefree':   return barabasi_albert(n,k//2,rng)
    raise ValueError(kind)

def net_stats(adj):
    n=len(adj); deg=np.array([len(a) for a in adj])
    cs=[]
    for i in range(n):
        nb=adj[i]
        if len(nb)<2: cs.append(0); continue
        l=sum(1 for a in nb for b in nb if a<b and b in adj[a])
        cs.append(2*l/(len(nb)*(len(nb)-1)))
    # path length via BFS from a sample of sources (n=300 full is fine)
    tot=cnt=0
    srcs = range(n) if n<=300 else np.random.default_rng(0).choice(n,120,replace=False)
    for s in srcs:
        d={int(s):0}; q=[int(s)]
        while q:
            u=q.pop(0)
            for v in adj[u]:
                if v not in d: d[v]=d[u]+1; q.append(v)
        for v,dd in d.items():
            if v!=s: tot+=dd; cnt+=1
    return dict(clustering=float(np.mean(cs)),
                path=float(tot/cnt),
                deg_hetero=float(deg.std()/deg.mean()))

def run_cell(kind, social, n=300, k=6, p=0.10, lam=0.30, eta=0.30,
             T=500, seeds=40, rugged=True, base_seed=0):
    """Return list of E[kappa] over seeds for one design cell."""
    out=[]
    for s in range(seeds):
        rng=np.random.default_rng(base_seed+s)
        w=RuggedWorld(rng=rng)
        adj=make_net(kind,n,k,p,rng)
        kw=dict(learn_C=True, c_rule='ema', eta=eta)
        if social=='imitate':
            pop=ImitPopulation(w,adj,agent_kwargs=kw,lam=lam,rng=rng,rule='imitate')
        else:
            pop=ImitPopulation(w,adj,agent_kwargs=kw,lam=lam,rng=rng,rule='pool')
        for _ in range(T): pop.step()
        out.append(pop.mean_expected_kappa())
    return out

if __name__=='__main__':
    import json, sys
    rng=np.random.default_rng(0)
    print("network sanity at n=300 (k=6):",flush=True)
    for kind in ('ring','sw','random','scalefree'):
        st=net_stats(make_net(kind,300,6,0.10,rng))
        print(f"  {kind:10s} clustering={st['clustering']:.3f} path={st['path']:.2f} "
              f"deg_hetero={st['deg_hetero']:.2f}",flush=True)
