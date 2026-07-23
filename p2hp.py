import numpy as np
from deacon_walker import *
from rugged import RuggedWorld
def sweep(n_agents=32,T=300,seeds=90,rewire=(0.0,0.05,0.10,0.20,1.0)):
    res={p:[] for p in rewire}
    for s in range(seeds):
        for p in rewire:
            rng=np.random.default_rng(20000+s)
            w=RuggedWorld(rng=rng); adj=watts_strogatz(n_agents,6,p,rng)
            pop=Population(w,adj,agent_kwargs=dict(learn_C=True,c_rule='ema'),lam=0.30,rng=rng)
            for _ in range(T): pop.step()
            res[p].append(pop.mean_expected_kappa())
        if (s+1)%15==0: print(f"seed {s+1}",flush=True)
    return res
np.save('e2_hp.npy',sweep(),allow_pickle=True); print('DONE',flush=True)
