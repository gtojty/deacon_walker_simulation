"""Rugged variant: many policies, narrow global optimum, broad local optimum.
Premature consensus on the local optimum is now a real risk, which is the
condition under which network topology is known to matter."""
import numpy as np
from deacon_walker import *

class RuggedWorld(GraspWorld):
    def __init__(self, n_policies=12, rng=None, kappa=None):
        self.rng = rng or np.random.default_rng()
        self.kappa = np.array(KAPPA if kappa is None else kappa, float)
        self.n_types = 4
        self.n_policies = n_policies
        self.forces = np.linspace(0.05, 0.95, n_policies)
        self.fragilities = np.array([0.15,0.40,0.65,0.90])
        self._likelihood = self._build()
    def _build(self):
        L=np.zeros((self.n_types,self.n_policies,N_OUTCOMES))
        for t in range(self.n_types):
            # broad, mediocre basin + narrow, excellent peak at a different force
            broad_c, peak_c = 0.30+0.05*t, 0.75-0.15*t
            for k,g in enumerate(self.forces):
                broad = 0.55*np.exp(-((g-broad_c)**2)/(2*0.22**2))
                peak  = 0.92*np.exp(-((g-peak_c)**2)/(2*0.055**2))
                ps=min(0.97,max(broad,peak))
                rest=1-ps
                pb=rest*(0.75 if g>0.5 else 0.25); pd=rest-pb
                L[t,k]=[ps,pb,pd]
        return L
