"""Vectorised population: all agents stepped together. Numerically equivalent to
the per-agent Population/ImitPopulation, but ~50x faster at n=300.
State arrays are indexed [agent, type, policy] or [agent, outcome]."""
import numpy as np
from deacon_walker import KAPPA, N_OUTCOMES, SUCCESS

class VecPopulation:
    def __init__(self, world, adjacency, rule='pool', lam=0.30,
                 eta=0.30, gamma_prec=4.0, dirichlet_prior=1.0,
                 c_rule='ema', learn_C=True, C_init=None, kappa=None,
                 fit_tau=0.02, rng=None):
        self.w=world; self.adj=adjacency; self.rule=rule; self.lam=lam
        self.eta=eta; self.gp=gamma_prec; self.c_rule=c_rule; self.learn_C=learn_C
        self.fit_tau=fit_tau
        self.rng=rng or np.random.default_rng()
        self.kappa=np.array(KAPPA if kappa is None else kappa,float)
        A=len(adjacency); T=world.n_types; P=world.n_policies
        self.A,self.T,self.P=A,T,P
        self.a=np.full((A,T,P,N_OUTCOMES),dirichlet_prior)
        self.C=np.zeros((A,N_OUTCOMES)) if C_init is None else np.tile(C_init,(A,1)).astype(float)
        self.lnP=np.zeros((A,T,P))
        self._renorm()
        self.fitness=np.zeros(A)
        self.L=world._likelihood            # (T,P,N_OUTCOMES) ground truth
        # neighbour index lists as padded array for vectorised gather
        self.deg=np.array([len(n) for n in adjacency])
        self.maxdeg=int(self.deg.max())
        self.nbpad=np.full((A,self.maxdeg),-1)
        for i,n in enumerate(adjacency):
            self.nbpad[i,:len(n)]=n

    def _renorm(self):
        self.lnP-=self.lnP.max(axis=2,keepdims=True)
        p=np.exp(self.lnP); p/=p.sum(axis=2,keepdims=True)
        self.lnP=np.log(np.clip(p,1e-12,None))

    def _Aexp(self):
        return self.a/self.a.sum(axis=3,keepdims=True)   # (A,T,P,O)

    def _G(self, types):
        # G for each agent at its drawn type. types: (A,)
        idx=np.arange(self.A)
        Aexp=self._Aexp()[idx,types]                     # (A,P,O)
        lnPo=self.C-np.log(np.exp(self.C).sum(axis=1,keepdims=True))  # (A,O)
        pragmatic=-(Aexp*lnPo[:,None,:]).sum(axis=2)     # (A,P)
        a=self.a[idx,types]                              # (A,P,O)
        novelty=0.5*(1.0/a-1.0/a.sum(axis=2,keepdims=True))
        epistemic=-(Aexp*novelty).sum(axis=2)
        return pragmatic+epistemic

    def _Q(self, types):
        idx=np.arange(self.A)
        u=self.lnP[idx,types]-self.gp*self._G(types)
        u-=u.max(axis=1,keepdims=True)
        q=np.exp(u); q/=q.sum(axis=1,keepdims=True)
        return q                                          # (A,P)

    def step(self, active_types=None, social=True):
        idx=np.arange(self.A)
        types=self.rng.integers(0,self.T,self.A) if active_types is None \
              else self.rng.choice(active_types,self.A)
        Q=self._Q(types)
        # sample policy per agent
        cdf=np.cumsum(Q,axis=1); r=self.rng.random((self.A,1))
        pol=(r<cdf).argmax(axis=1)
        # sample outcome per agent from ground-truth likelihood
        probs=self.L[types,pol]                           # (A,O)
        cdfo=np.cumsum(probs,axis=1); ro=self.rng.random((self.A,1))
        out=(ro<cdfo).argmax(axis=1)
        # update Dirichlet counts
        self.a[idx,types,pol,out]+=1.0
        # C update
        if self.learn_C:
            if self.c_rule=='ema':
                self.C[idx,out]+=self.eta*(-self.kappa[out]-self.C[idx,out])
            else:
                self.C[idx,out]-=self.eta*self.kappa[out]
            self.C-=self.C.mean(axis=1,keepdims=True)
        # habitual consolidation
        self.lnP[idx,types,pol]+=0.25*(-self.kappa[out])
        self._renorm()
        # fitness (for imitation)
        self.fitness+=self.fit_tau*((-self.kappa[out])-self.fitness)
        if social:
            self._social()

    def _social(self):
        if self.rule=='pool':
            # mean of neighbour lnP
            valid=(self.nbpad>=0)
            gathered=np.where(valid[:,:,None,None],
                              self.lnP[self.nbpad.clip(min=0)],0.0)
            pooled=gathered.sum(axis=1)/np.maximum(self.deg[:,None,None],1)
            self.lnP=(1-self.lam)*self.lnP+self.lam*pooled
        else:  # imitate-the-best neighbour by fitness
            fit_nb=np.where(self.nbpad>=0,self.fitness[self.nbpad.clip(min=0)],-np.inf)
            best=self.nbpad[np.arange(self.A),fit_nb.argmax(axis=1)]
            take=self.fitness[best]>self.fitness
            tgt=self.lnP[best]
            new=(1-self.lam)*self.lnP+self.lam*tgt
            self.lnP=np.where(take[:,None,None],new,self.lnP)
        self._renorm()

    # ---- measures ----
    def mean_expected_kappa(self, active_types=None):
        types=range(self.T) if active_types is None else active_types
        Ek=self.L@self.kappa                              # (T,P)
        vals=[]
        for t in types:
            pol=self._Q(np.full(self.A,t)).argmax(axis=1)
            vals.append(Ek[t,pol])
        return float(np.mean(vals))

    def mean_C_richness(self):
        p=np.exp(self.C-self.C.max(axis=1,keepdims=True))
        p/=p.sum(axis=1,keepdims=True)
        u=1.0/N_OUTCOMES
        return float(np.mean(np.sum(p*np.log(np.clip(p,1e-12,None)/u),axis=1)))
