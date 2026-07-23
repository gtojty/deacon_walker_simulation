"""Derived prediction test: under Eq.(5), topology should affect the transient
but not the asymptote. Measure E[kappa] over time across topologies."""
import numpy as np
from rugged import RuggedWorld
from deacon_walker import watts_strogatz
from networks import erdos_renyi, barabasi_albert
from vec import VecPopulation

CHECK=[10,25,50,100,200,350,500]
def net(kind,n,rng):
    if kind=='ring': return watts_strogatz(n,6,0.0,rng)
    if kind=='sw10': return watts_strogatz(n,6,0.10,rng)
    if kind=='random': return erdos_renyi(n,6,rng)
    if kind=='scalefree': return barabasi_albert(n,3,rng)

def run(rule,seeds=40,n=300):
    fam=['ring','sw10','random','scalefree']
    out={k:{t:[] for t in CHECK} for k in fam}
    for s in range(seeds):
        for k in fam:
            rng=np.random.default_rng(41000+s)
            w=RuggedWorld(rng=rng); adj=net(k,n,rng)
            pop=VecPopulation(w,adj,rule=rule,lam=0.30,rng=rng)
            for t in range(1,max(CHECK)+1):
                pop.step()
                if t in CHECK: out[k][t].append(pop.mean_expected_kappa())
    return out

if __name__=='__main__':
    import time;t0=time.time()
    R={}
    for rule in ('pool','imitate'):
        R[rule]=run(rule); print(rule,'done',round(time.time()-t0),flush=True)
    np.save('timecourse.npy',R,allow_pickle=True); print('SAVED',flush=True)
