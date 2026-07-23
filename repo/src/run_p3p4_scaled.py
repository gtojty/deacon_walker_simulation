"""P3 and P4 at the pre-registered scale (n=300), plus the Eq.(4) diagnostics,
so every number reported in the paper comes from one consistent design."""
import numpy as np
from rugged import RuggedWorld
from deacon_walker import watts_strogatz, N_OUTCOMES, SUCCESS
from vec import VecPopulation

SEEDS=40; T=500; N=300

# ---------- P3: aligned vs misaligned recipient (population-level) ----------
def p3(seeds=SEEDS):
    """Demonstrator population trains; naive recipients aggregate from it.
    Recipients differ only in whether their C is aligned with the true costs."""
    kap=np.array([-0.2,1.0,0.4])
    mis=np.array([0.5,0.5,-1.0])          # indifferent to breaking
    out={'aligned':{'kl':[],'kappa':[]},'misaligned':{'kl':[],'kappa':[]}}
    for s in range(seeds):
        rng=np.random.default_rng(7000+s)
        w=RuggedWorld(kappa=kap,rng=rng)
        adj=watts_strogatz(N,6,0.10,rng)
        demo=VecPopulation(w,adj,rule='pool',lam=0.30,kappa=kap,rng=rng)
        for _ in range(T): demo.step()
        for cond,C0 in (('aligned',None),('misaligned',mis)):
            rng2=np.random.default_rng(70000+s)
            recv=VecPopulation(w,adj,rule='pool',lam=0.30,
                               learn_C=(C0 is None),C_init=C0,kappa=kap,rng=rng2)
            for _ in range(150):
                # aggregate from the trained demonstrator population
                recv.lnP=(1-0.30)*recv.lnP+0.30*demo.lnP
                recv._renorm()
                recv.step(social=False)
            P_r=np.exp(recv.lnP); P_r/=P_r.sum(axis=2,keepdims=True)
            P_d=np.exp(demo.lnP); P_d/=P_d.sum(axis=2,keepdims=True)
            kl=float(np.mean(np.sum(P_r*np.log(np.clip(P_r,1e-12,None)/np.clip(P_d,1e-12,None)),axis=2)))
            out[cond]['kl'].append(kl)
            out[cond]['kappa'].append(recv.mean_expected_kappa())
    return out

# ---------- P4: successive cohorts ----------
def p4(seeds=SEEDS):
    out={'c1':{'rich':[],'kappa':[]},'c2':{'rich':[],'kappa':[]}}
    for s in range(seeds):
        rng=np.random.default_rng(8000+s)
        w=RuggedWorld(rng=rng); adj=watts_strogatz(N,6,0.10,rng)
        p1=VecPopulation(w,adj,rule='pool',lam=0.30,rng=rng)
        for _ in range(T): p1.step()
        out['c1']['rich'].append(p1.mean_C_richness())
        out['c1']['kappa'].append(p1.mean_expected_kappa())
        inherited=p1.lnP.copy()
        p2=VecPopulation(w,adj,rule='pool',lam=0.30,rng=rng)
        p2.lnP=inherited.copy()            # inherit the reshaped niche
        for _ in range(T): p2.step()
        out['c2']['rich'].append(p2.mean_C_richness())
        out['c2']['kappa'].append(p2.mean_expected_kappa())
    return out

# ---------- Eq.(4) diagnostics at scale ----------
def eq4(seeds=12):
    """Unboundedness (accumulate vs ema) and the frequency confound."""
    traj={'accumulate':[],'ema':[]}; corr={'kappa':[],'freq':[]}
    for s in range(seeds):
        for rule in ('accumulate','ema'):
            rng=np.random.default_rng(9000+s)
            w=RuggedWorld(rng=rng); adj=watts_strogatz(N,6,0.10,rng)
            pop=VecPopulation(w,adj,rule='pool',lam=0.30,c_rule=rule,rng=rng)
            tr=[]
            for t in range(T+1):
                if t: pop.step()
                if t%50==0: tr.append(pop.mean_C_richness())
            traj[rule].append(tr)
            if rule=='accumulate':
                counts=np.zeros(N_OUTCOMES)
                for _ in range(60):
                    types=pop.rng.integers(0,pop.T,pop.A)
                    Q=pop._Q(types); pol=Q.argmax(axis=1)
                    pr=pop.L[types,pol]
                    for o in range(N_OUTCOMES): counts[o]+=pr[:,o].sum()
                f=counts/counts.sum()
                C=pop.C.mean(axis=0)
                corr['kappa'].append(float(np.corrcoef(C,-pop.kappa)[0,1]))
                corr['freq'].append(float(np.corrcoef(C,-pop.kappa*f)[0,1]))
    return traj,corr

if __name__=='__main__':
    import time; t0=time.time()
    R={}
    R['p3']=p3(); print('p3 done',time.time()-t0,flush=True)
    R['p4']=p4(); print('p4 done',time.time()-t0,flush=True)
    tr,co=eq4(); R['eq4_traj']=tr; R['eq4_corr']=co
    print('eq4 done',time.time()-t0,flush=True)
    np.save('scaled_p3p4.npy',R,allow_pickle=True)
    print('SAVED',flush=True)
