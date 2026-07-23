"""Run the pre-registered sweep exactly as frozen in PREREGISTRATION.md.
Vectorised model (verified equivalent to per-agent). One pass, results saved raw."""
import numpy as np, json, time
from rugged import RuggedWorld
from deacon_walker import watts_strogatz, GraspWorld
from networks import erdos_renyi, barabasi_albert
from vec import VecPopulation

def make_net(kind,n,k,p,rng):
    if kind=='ring':      return watts_strogatz(n,k,0.0,rng)
    if kind=='sw05':      return watts_strogatz(n,k,0.05,rng)
    if kind=='sw10':      return watts_strogatz(n,k,0.10,rng)
    if kind=='sw20':      return watts_strogatz(n,k,0.20,rng)
    if kind=='random':    return erdos_renyi(n,k,rng)
    if kind=='scalefree': return barabasi_albert(n,k//2,rng)

def net_stats(adj):
    n=len(adj); deg=np.array([len(a) for a in adj]); cs=[]
    for i in range(n):
        nb=adj[i]
        if len(nb)<2: cs.append(0); continue
        l=sum(1 for a in nb for b in nb if a<b and b in adj[a])
        cs.append(2*l/(len(nb)*(len(nb)-1)))
    tot=cnt=0
    for s in range(n):
        d={s:0}; q=[s]
        while q:
            u=q.pop(0)
            for v in adj[u]:
                if v not in d: d[v]=d[u]+1; q.append(v)
        for v,dd in d.items():
            if v!=s: tot+=dd; cnt+=1
    return dict(clustering=float(np.mean(cs)),path=float(tot/cnt),
                deg_hetero=float(deg.std()/deg.mean()))

def cell(kind,social,n=300,k=6,lam=0.30,eta=0.30,T=500,seeds=40,
         rugged=True,base=0):
    ks=[]; stats=None
    for s in range(seeds):
        rng=np.random.default_rng(base+s)
        w=RuggedWorld(rng=rng) if rugged else GraspWorld(rng=rng)
        adj=make_net(kind,n,k,0.10,rng)
        if stats is None and s==0: stats=net_stats(adj)
        pop=VecPopulation(w,adj,rule=social,lam=lam,eta=eta,rng=rng)
        for _ in range(T): pop.step()
        ks.append(pop.mean_expected_kappa())
    return ks, stats

if __name__=='__main__':
    t0=time.time(); R={}
    FAM=['ring','sw05','sw10','sw20','random','scalefree']

    # ---- PRIMARY: family x social rule (P2) ----
    for social in ('pool','imitate'):
        for kind in FAM:
            ks,st=cell(kind,social)
            R[f'P2|{social}|{kind}']={'kappa':ks,'net':st}
            print(f"P2 {social:8s} {kind:10s} E[k]={np.mean(ks):+.4f} "
                  f"path={st['path']:.1f} clus={st['clustering']:.2f} "
                  f"[{time.time()-t0:.0f}s]",flush=True)

    # ---- P1: learned vs designer C (confirmatory) ----
    kd=np.array([-0.2,0.4,1.0]); kdesign=-(np.array([-0.2,1.0,0.4])-np.mean([-0.2,1.0,0.4]))
    for cond in ('learned','designer'):
        ks=[]
        for s in range(40):
            rng=np.random.default_rng(500+s); w=RuggedWorld(kappa=kd,rng=rng)
            adj=watts_strogatz(300,6,0.10,rng)
            if cond=='learned':
                pop=VecPopulation(w,adj,rule='pool',lam=0.3,kappa=kd,rng=rng)
            else:
                pop=VecPopulation(w,adj,rule='pool',lam=0.3,learn_C=False,
                                  C_init=kdesign,kappa=kd,rng=rng)
            for _ in range(500): pop.step()
            ks.append(pop.mean_expected_kappa())
        R[f'P1|{cond}']={'kappa':ks}
        print(f"P1 {cond:8s} E[k]={np.mean(ks):+.4f} [{time.time()-t0:.0f}s]",flush=True)

    # ---- ROBUSTNESS: vary k, lam, eta singly (sw10, pool) ----
    for k in (4,10):
        ks,_=cell('sw10','pool',k=k); R[f'ROB|k={k}']={'kappa':ks}
        print(f"ROB k={k} E[k]={np.mean(ks):+.4f} [{time.time()-t0:.0f}s]",flush=True)
    for lam in (0.15,0.50):
        ks,_=cell('sw10','pool',lam=lam); R[f'ROB|lam={lam}']={'kappa':ks}
        print(f"ROB lam={lam} E[k]={np.mean(ks):+.4f} [{time.time()-t0:.0f}s]",flush=True)
    for eta in (0.15,):
        ks,_=cell('sw10','pool',eta=eta); R[f'ROB|eta={eta}']={'kappa':ks}
        print(f"ROB eta={eta} E[k]={np.mean(ks):+.4f} [{time.time()-t0:.0f}s]",flush=True)

    np.save('prereg_results.npy',R,allow_pickle=True)
    print(f"ALL DONE in {(time.time()-t0)/60:.1f} min",flush=True)
