"""
Deacon-Walker cycle: a minimal multi-agent active-inference simulation.

Implements the formalism of the manuscript directly:

  Eq. (2)  G_i(pi) = -E_Q(o|pi)[ln P(o|C_i)]  -  epistemic value
  Eq. (3)  Q_i(pi) proportional to P_i(pi) * exp(-gamma_prec * G_i(pi))
  Eq. (4)  Delta C_i(o) = -eta * kappa(o) * 1[o realised]
  Eq. (5)  ln P_i^{t+1}(pi) = (1-lam) ln P_i^t(pi) + lam * sum_j w_ij ln P_j^t(pi)

Task
----
Agents grasp objects. Each object type t has a fragility f_t. Each policy pi is a
grasp force level. Outcomes are {SUCCESS, BREAK, DROP}. Too much force on a
fragile object breaks it; too little force drops it. The thermodynamic cost
kappa is positive for BREAK and DROP (work wasted, task failed) and negative for
SUCCESS (task achieved at low expenditure).

Nothing about the correct force-to-fragility mapping is given to the agent. It
must be discovered from realised cost (Eq. 4) and can be inherited from
neighbours (Eq. 5).

Note on symbols: gamma_prec is policy precision, the conventional use of gamma
in active inference. The thermodynamic cost is kappa, per the manuscript.
"""

import numpy as np

SUCCESS, BREAK, DROP = 0, 1, 2
N_OUTCOMES = 3
OUTCOME_NAMES = ["success", "break", "drop"]

# Signed thermodynamic value kappa(o): positive = cost, negative = benefit.
KAPPA = np.array([-0.2, 1.0, 0.4])


# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------
class GraspWorld:
    """Object types with differing fragility; policies are grasp force levels."""

    def __init__(self, fragilities=(0.15, 0.40, 0.65, 0.90),
                 forces=(0.10, 0.30, 0.50, 0.70, 0.90),
                 steepness=12.0, min_grip=0.25, kappa=None, rng=None):
        self.kappa = np.array(KAPPA if kappa is None else kappa, dtype=float)
        self.fragilities = np.asarray(fragilities, dtype=float)
        self.forces = np.asarray(forces, dtype=float)
        self.n_types = len(self.fragilities)
        self.n_policies = len(self.forces)
        self.steepness = steepness
        self.min_grip = min_grip
        self.rng = rng if rng is not None else np.random.default_rng()
        self._likelihood = self._build_likelihood()

    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    def _build_likelihood(self):
        """True P(o | t, pi). Shape (n_types, n_policies, N_OUTCOMES)."""
        L = np.zeros((self.n_types, self.n_policies, N_OUTCOMES))
        for t, f in enumerate(self.fragilities):
            tolerance = 1.0 - f          # fragile objects tolerate less force
            for k, g in enumerate(self.forces):
                p_break = self._sigmoid((g - tolerance) * self.steepness)
                p_drop = self._sigmoid((self.min_grip - g) * self.steepness)
                # break and drop compete; remainder is success
                p_break, p_drop = p_break * (1 - p_drop), p_drop * (1 - p_break)
                p_success = max(0.0, 1.0 - p_break - p_drop)
                v = np.array([p_success, p_break, p_drop])
                L[t, k] = v / v.sum()
        return L

    def step(self, obj_type, policy):
        """Sample a realised outcome."""
        return self.rng.choice(N_OUTCOMES, p=self._likelihood[obj_type, policy])

    def optimal_policy(self, obj_type):
        """Policy minimising expected kappa — used only for reporting."""
        return int(np.argmin(self._likelihood[obj_type] @ self.kappa))

    def expected_kappa(self, obj_type, policy):
        return float(self._likelihood[obj_type, policy] @ self.kappa)


# --------------------------------------------------------------------------
# Agent
# --------------------------------------------------------------------------
class Agent:
    """An active-inference agent with a learnable C tensor and habitual prior."""

    def __init__(self, n_types, n_policies, eta=0.30, gamma_prec=4.0,
                 learn_C=True, C_init=None, dirichlet_prior=1.0,
                 c_decay=0.02, c_rule='ema', kappa=None, rng=None):
        self.n_types = n_types
        self.n_policies = n_policies
        self.eta = eta                    # learning rate, Eq. (4)
        self.gamma_prec = gamma_prec      # policy precision, Eq. (3)
        self.learn_C = learn_C
        self.kappa = np.array(KAPPA if kappa is None else kappa, dtype=float)
        # Eq. (4) as stated in the manuscript is unbounded: C(o) accumulates
        # without limit for any outcome that keeps recurring, and the softmax
        # saturates. A leak term is required for C to reach a fixed point.
        # c_decay = 0 recovers the literal update rule.
        # c_rule: 'accumulate' = literal Eq. (4); 'ema' = error-correcting form
        #   Delta C(o) = eta * (-kappa(o) - C(o)) * 1[o realised],
        # which has the fixed point C(o) = -kappa(o), is bounded without a leak,
        # and is independent of how often o occurs.
        self.c_decay = c_decay
        self.c_rule = c_rule
        self.rng = rng if rng is not None else np.random.default_rng()

        # C: unnormalised log-preference over outcomes (manuscript sec 3.2a).
        # P(o) = softmax(C). Initialised flat unless a designer C is supplied.
        self.C = np.zeros(N_OUTCOMES) if C_init is None else np.array(C_init, float)

        # Dirichlet counts for the likelihood P(o | t, pi)  (the "A" tensor).
        self.a = np.full((n_types, n_policies, N_OUTCOMES), dirichlet_prior)

        # ln P(pi): habitual prior over policies, per object type.
        self.lnP = np.zeros((n_types, n_policies))
        self._renormalise_prior()

    # ---------------- beliefs ----------------
    def A(self):
        """Expected likelihood from Dirichlet counts."""
        return self.a / self.a.sum(axis=2, keepdims=True)

    def _renormalise_prior(self):
        self.lnP -= self.lnP.max(axis=1, keepdims=True)
        p = np.exp(self.lnP)
        p /= p.sum(axis=1, keepdims=True)
        self.lnP = np.log(np.clip(p, 1e-12, None))

    def prior(self):
        p = np.exp(self.lnP)
        return p / p.sum(axis=1, keepdims=True)

    # ---------------- Eq. (2): expected free energy ----------------
    def G(self, obj_type):
        A = self.A()[obj_type]                       # (n_policies, N_OUTCOMES)
        lnPo = self.C - np.log(np.exp(self.C).sum())  # ln softmax(C)
        pragmatic = -(A @ lnPo)
        # Epistemic value: standard Dirichlet novelty term (Friston et al. 2017).
        a = self.a[obj_type]
        novelty = 0.5 * (1.0 / a - 1.0 / a.sum(axis=1, keepdims=True))
        epistemic = -(A * novelty).sum(axis=1)
        return pragmatic + epistemic

    # ---------------- Eq. (3): policy posterior ----------------
    def Q(self, obj_type):
        u = self.lnP[obj_type] - self.gamma_prec * self.G(obj_type)
        u -= u.max()
        q = np.exp(u)
        return q / q.sum()

    def act(self, obj_type):
        return int(self.rng.choice(self.n_policies, p=self.Q(obj_type)))

    # ---------------- learning ----------------
    def observe(self, obj_type, policy, outcome, habit_rate=0.25):
        """Update likelihood counts, C (Eq. 4), and the habitual prior."""
        self.a[obj_type, policy, outcome] += 1.0

        if self.learn_C:
            # Only the realised outcome's entry moves (Eq. 4).
            if self.c_rule == 'accumulate':
                self.C[outcome] -= self.eta * self.kappa[outcome]
                if self.c_decay:
                    self.C *= (1.0 - self.c_decay)   # leak needed for a fixed point
            else:  # 'ema' — error-correcting, fixed point at C(o) = -kappa(o)
                self.C[outcome] += self.eta * (-self.kappa[outcome] - self.C[outcome])
            self.C -= self.C.mean()          # C is defined up to a constant

        # Habitual consolidation: policies that yielded benefit gain prior weight.
        self.lnP[obj_type, policy] += habit_rate * (-self.kappa[outcome])
        self._renormalise_prior()

    # ---------------- Eq. (5): social aggregation ----------------
    def aggregate(self, neighbours, weights, lam=0.30):
        if not neighbours:
            return
        pooled = np.zeros_like(self.lnP)
        for w, nb in zip(weights, neighbours):
            pooled += w * nb.lnP
        self.lnP = (1.0 - lam) * self.lnP + lam * pooled
        self._renormalise_prior()           # log-linear pool needs renormalising

    # ---------------- diagnostics ----------------
    def C_richness(self):
        """KL(softmax(C) || uniform): how structured the preference tensor is."""
        p = np.exp(self.C - self.C.max())
        p /= p.sum()
        u = 1.0 / N_OUTCOMES
        return float(np.sum(p * np.log(np.clip(p, 1e-12, None) / u)))


# --------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------
def watts_strogatz(n, k, p, rng):
    """Ring lattice with k neighbours, each edge rewired with probability p."""
    adj = [set() for _ in range(n)]
    for i in range(n):
        for j in range(1, k // 2 + 1):
            adj[i].add((i + j) % n)
            adj[(i + j) % n].add(i)
    for i in range(n):
        for j in list(adj[i]):
            if j > i and rng.random() < p:
                cand = rng.integers(0, n)
                if cand != i and cand not in adj[i]:
                    adj[i].discard(j); adj[j].discard(i)
                    adj[i].add(int(cand)); adj[int(cand)].add(i)
    return [sorted(a) for a in adj]


def bands_network(n_bands, band_size, liaison_frac, rng):
    """Bands of `band_size` fully connected internally, sparse inter-band ties."""
    n = n_bands * band_size
    adj = [set() for _ in range(n)]
    for b in range(n_bands):
        members = range(b * band_size, (b + 1) * band_size)
        for i in members:
            for j in members:
                if i != j:
                    adj[i].add(j)
    n_liaison = max(0, int(round(liaison_frac * n)))
    for _ in range(n_liaison):
        b1, b2 = rng.choice(n_bands, size=2, replace=False)
        i = int(rng.integers(b1 * band_size, (b1 + 1) * band_size))
        j = int(rng.integers(b2 * band_size, (b2 + 1) * band_size))
        adj[i].add(j); adj[j].add(i)
    return [sorted(a) for a in adj]


# --------------------------------------------------------------------------
# Population
# --------------------------------------------------------------------------
class Population:
    def __init__(self, world, adjacency, agent_kwargs=None, lam=0.30, rng=None):
        self.world = world
        self.adj = adjacency
        self.lam = lam
        self.rng = rng if rng is not None else np.random.default_rng()
        kw = dict(agent_kwargs or {})
        self.agents = [Agent(world.n_types, world.n_policies, rng=self.rng, **kw)
                       for _ in range(len(adjacency))]

    def step(self, active_types=None, social=True):
        types = active_types if active_types is not None else range(self.world.n_types)
        for ag in self.agents:
            t = int(self.rng.choice(list(types)))
            pi = ag.act(t)
            o = self.world.step(t, pi)
            ag.observe(t, pi, o)
        if social:
            snapshot = [a.lnP.copy() for a in self.agents]
            for i, ag in enumerate(self.agents):
                nb = self.adj[i]
                if not nb:
                    continue
                w = np.full(len(nb), 1.0 / len(nb))    # sum_j w_ij = 1
                proxies = []
                for j in nb:
                    stub = object.__new__(Agent)
                    stub.lnP = snapshot[j]
                    proxies.append(stub)
                ag.aggregate(proxies, w, lam=self.lam)

    # ---------------- measures ----------------
    def success_rate(self, active_types=None, n_trials=400):
        types = list(active_types if active_types is not None
                     else range(self.world.n_types))
        hits = 0
        for _ in range(n_trials):
            ag = self.agents[int(self.rng.integers(len(self.agents)))]
            t = int(self.rng.choice(types))
            o = self.world.step(t, ag.act(t))
            hits += (o == SUCCESS)
        return hits / n_trials

    def mean_expected_kappa(self, active_types=None):
        """Band-mean expected thermodynamic cost of the modal policy."""
        types = list(active_types if active_types is not None
                     else range(self.world.n_types))
        vals = []
        for ag in self.agents:
            for t in types:
                pi = int(np.argmax(ag.Q(t)))
                vals.append(self.world.expected_kappa(t, pi))
        return float(np.mean(vals))

    def mean_C_richness(self):
        return float(np.mean([a.C_richness() for a in self.agents]))

    def policy_entropy(self, active_types=None):
        """Band-level Shannon entropy of P(pi): innovation diversity."""
        types = list(active_types if active_types is not None
                     else range(self.world.n_types))
        ent = []
        for t in types:
            p = np.mean([a.prior()[t] for a in self.agents], axis=0)
            ent.append(-np.sum(p * np.log(np.clip(p, 1e-12, None))))
        return float(np.mean(ent))
