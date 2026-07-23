"""P3, cleanly specified.

Confound in the previous version: the 'aligned' condition LEARNED C while the
'misaligned' condition had C FIXED, so the two differed in learning as well as
alignment. And the misaligned tensor happened to penalise drops, which is close
to the dominant strategy in this world.

Clean design, fixed before running:
  both conditions hold C FIXED (no C learning), differing only in alignment.
    aligned    : C = -(kappa - mean(kappa))            [true cost structure]
    misaligned : same vector with success and break entries swapped
                 [a principled inversion: the agent prefers breaking to succeeding]
Everything else identical. Decision rule unchanged from the pre-registration:
P3 supported iff misaligned achieves worse E[kappa], p < 0.05.
"""
import numpy as np
from scipy import stats
from rugged import RuggedWorld
from deacon_walker import watts_strogatz
from vec import VecPopulation

N,T,SEEDS=300,500,40
kap=np.array([-0.2,1.0,0.4])
C_true=-(kap-kap.mean())
C_mis=C_true.copy(); C_mis[[0,1]]=C_mis[[1,0]]      # swap success/break

def run():
    out={'aligned':{'kl':[],'kappa':[]},'misaligned':{'kl':[],'kappa':[]}}
    for s in range(SEEDS):
        rng=np.random.default_rng(11000+s)
        w=RuggedWorld(kappa=kap,rng=rng)
        adj=watts_strogatz(N,6,0.10,rng)
        demo=VecPopulation(w,adj,rule='pool',lam=0.30,kappa=kap,
                           learn_C=False,C_init=C_true,rng=rng)
        for _ in range(T): demo.step()
        for cond,C0 in (('aligned',C_true),('misaligned',C_mis)):
            rng2=np.random.default_rng(110000+s)
            recv=VecPopulation(w,adj,rule='pool',lam=0.30,kappa=kap,
                               learn_C=False,C_init=C0,rng=rng2)
            for _ in range(150):
                recv.lnP=(1-0.30)*recv.lnP+0.30*demo.lnP
                recv._renorm(); recv.step(social=False)
            Pr=np.exp(recv.lnP); Pr/=Pr.sum(axis=2,keepdims=True)
            Pd=np.exp(demo.lnP); Pd/=Pd.sum(axis=2,keepdims=True)
            out[cond]['kl'].append(float(np.mean(np.sum(
                Pr*np.log(np.clip(Pr,1e-12,None)/np.clip(Pd,1e-12,None)),axis=2))))
            out[cond]['kappa'].append(recv.mean_expected_kappa())
    return out

if __name__=='__main__':
    r=run(); np.save('p3_clean.npy',r,allow_pickle=True)
    a,m=r['aligned'],r['misaligned']
    print(f"aligned    KL={np.mean(a['kl']):.5f}  E[k]={np.mean(a['kappa']):+.4f}")
    print(f"misaligned KL={np.mean(m['kl']):.5f}  E[k]={np.mean(m['kappa']):+.4f}")
    tk,pk=stats.ttest_rel(m['kl'],a['kl'])
    tc,pc=stats.ttest_rel(m['kappa'],a['kappa'])
    print(f"KL   diff p={pk:.3g}")
    print(f"E[k] diff {np.mean(m['kappa'])-np.mean(a['kappa']):+.4f} t={tc:.2f} p={pc:.3g}")
    print(f"P3 SUPPORTED: {np.mean(m['kappa'])>np.mean(a['kappa']) and pc<0.05}")
