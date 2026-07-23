"""
Experiments E1-E4, testing predictions P1-P4 of the manuscript.

Every experiment is run over multiple random seeds; we report means with
bootstrap 95% confidence intervals and, where a directional claim is made, a
paired test. Results are reported as they come out, including null results.
"""

import numpy as np
from deacon_walker import (GraspWorld, Population, Agent, watts_strogatz,
                           bands_network, KAPPA, SUCCESS, N_OUTCOMES)

N_SEEDS = 20


def boot_ci(x, n=4000, rng=None):
    rng = rng or np.random.default_rng(0)
    x = np.asarray(x, float)
    bs = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


# ==========================================================================
# E1  ->  P1  Cost-coupling effect
# ==========================================================================
def E1_cost_coupling(n_agents=30, T=400, seeds=N_SEEDS):
    """Learned C vs designer-specified C under platform mismatch.

    The designer calibrates C for one cost regime (breakage worst, e.g. an
    expensive gripper). The agents are deployed on a platform with a different
    regime (dropping worst, e.g. dropped items are lost down a chute). Both
    conditions learn the likelihood identically; they differ only in whether
    the preference tensor can be acquired from realised cost.
    """
    kappa_design = np.array([-0.2, 1.0, 0.4])    # what the designer assumed
    kappa_deploy = np.array([-0.2, 0.4, 1.0])    # what the platform actually is
    designer_C = -(kappa_design - kappa_design.mean())

    out = {"learned": {"succ": [], "kappa": []},
           "designer": {"succ": [], "kappa": []}}
    for s in range(seeds):
        for cond, kw in (("learned", dict(learn_C=True, c_rule='ema')),
                         ("designer", dict(learn_C=False, C_init=designer_C))):
            rng = np.random.default_rng(1000 + s)
            w = GraspWorld(kappa=kappa_deploy, rng=rng)
            adj = watts_strogatz(n_agents, 6, 0.1, rng)
            kw = dict(kw); kw["kappa"] = kappa_deploy
            pop = Population(w, adj, agent_kwargs=kw, lam=0.30, rng=rng)
            for _ in range(T):
                pop.step()
            out[cond]["succ"].append(pop.success_rate(n_trials=600))
            out[cond]["kappa"].append(pop.mean_expected_kappa())
    return out


# ==========================================================================
# E2  ->  P2  Topology effect
# ==========================================================================
def E2_topology(n_agents=32, T=400, seeds=N_SEEDS,
                rewire=(0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 0.70, 1.0)):
    """Sweep small-world rewiring probability p.

    p = 0 is a ring lattice (high clustering, long path lengths); p = 1 is a
    random graph. P2 predicts a performance optimum at intermediate p.
    """
    res = {p: {"kappa": [], "succ": [], "ent": []} for p in rewire}
    for s in range(seeds):
        for p in rewire:
            rng = np.random.default_rng(2000 + s)
            w = GraspWorld(rng=rng)
            adj = watts_strogatz(n_agents, 6, p, rng)
            pop = Population(w, adj, agent_kwargs=dict(learn_C=True),
                             lam=0.30, rng=rng)
            for _ in range(T):
                pop.step()
            res[p]["kappa"].append(pop.mean_expected_kappa())
            res[p]["succ"].append(pop.success_rate(n_trials=600))
            res[p]["ent"].append(pop.policy_entropy())
    return res


def E2b_band_size(T=400, seeds=N_SEEDS,
                  sizes=(4, 6, 8, 10, 12, 15, 20, 30)):
    """Sweep band size at fixed population and fixed liaison fraction."""
    res = {b: {"kappa": [], "succ": []} for b in sizes}
    for s in range(seeds):
        for b in sizes:
            rng = np.random.default_rng(3000 + s)
            n_bands = max(2, 60 // b)
            w = GraspWorld(rng=rng)
            adj = bands_network(n_bands, b, 0.15, rng)
            pop = Population(w, adj, agent_kwargs=dict(learn_C=True),
                             lam=0.30, rng=rng)
            for _ in range(T):
                pop.step()
            res[b]["kappa"].append(pop.mean_expected_kappa())
            res[b]["succ"].append(pop.success_rate(n_trials=600))
    return res


# ==========================================================================
# E3  ->  P3  Inheritance asymmetry
# ==========================================================================
def E3_inheritance(T_demo=400, k_demos=60, seeds=N_SEEDS):
    """Transfer from a trained demonstrator to a naive receiver.

    Receivers differ only in their C tensor. The aligned receiver holds the
    true cost structure; the misaligned receiver holds one in which breakage
    is not penalised. P3 predicts transfer succeeds only when the receiver's C
    supports the predicted outcomes of the demonstrated policy.
    """
    misaligned_C = np.array([0.5, 0.5, -1.0])   # indifferent to breaking
    res = {"aligned": {"kl": [], "kappa": []},
           "misaligned": {"kl": [], "kappa": []}}

    for s in range(seeds):
        rng = np.random.default_rng(4000 + s)
        w = GraspWorld(rng=rng)

        demo = Agent(w.n_types, w.n_policies, learn_C=True, rng=rng)
        for _ in range(T_demo):
            t = int(rng.integers(w.n_types))
            pi = demo.act(t)
            demo.observe(t, pi, w.step(t, pi))

        for cond, C0 in (("aligned", None), ("misaligned", misaligned_C)):
            rng2 = np.random.default_rng(40000 + s)
            recv = Agent(w.n_types, w.n_policies,
                         learn_C=(C0 is None), C_init=C0, rng=rng2)
            for _ in range(k_demos):
                # Eq. (5): single-neighbour aggregation from the demonstrator
                recv.aggregate([demo], [1.0], lam=0.30)
                # the receiver also acts, so its own C/A keep updating
                t = int(rng2.integers(w.n_types))
                pi = recv.act(t)
                recv.observe(t, pi, w.step(t, pi))
            P_r, P_d = recv.prior(), demo.prior()
            kl = float(np.mean([np.sum(P_r[t] * np.log(np.clip(P_r[t], 1e-12, None) /
                                                       np.clip(P_d[t], 1e-12, None)))
                                for t in range(w.n_types)]))
            res[cond]["kl"].append(kl)
            res[cond]["kappa"].append(float(np.mean(
                [w.expected_kappa(t, int(np.argmax(recv.Q(t))))
                 for t in range(w.n_types)])))
    return res


# ==========================================================================
# E4  ->  P4  Niche effect
# ==========================================================================
def E4_niche(n_agents=30, T_cohort=250, seeds=N_SEEDS):
    """Successive cohorts.

    Cohort 1 learns from a flat habitual prior. Cohort 2 is instantiated into
    the niche the first cohort leaves behind: it inherits the band's habitual
    prior P(pi) but has a flat C tensor of its own. P4 predicts the second
    cohort acquires a richer C in the same wall-clock time.
    """
    res = {"cohort1": {"rich": [], "succ": [], "kappa": []},
           "cohort2": {"rich": [], "succ": [], "kappa": []}}
    for s in range(seeds):
        rng = np.random.default_rng(5000 + s)
        w = GraspWorld(rng=rng)
        adj = watts_strogatz(n_agents, 6, 0.1, rng)

        pop1 = Population(w, adj, agent_kwargs=dict(learn_C=True), lam=0.30, rng=rng)
        for _ in range(T_cohort):
            pop1.step()
        res["cohort1"]["rich"].append(pop1.mean_C_richness())
        res["cohort1"]["succ"].append(pop1.success_rate(n_trials=600))
        res["cohort1"]["kappa"].append(pop1.mean_expected_kappa())
        inherited = [a.lnP.copy() for a in pop1.agents]

        pop2 = Population(w, adj, agent_kwargs=dict(learn_C=True), lam=0.30, rng=rng)
        for a, lnP in zip(pop2.agents, inherited):
            a.lnP = lnP.copy()          # inherit the reshaped niche
        for _ in range(T_cohort):
            pop2.step()
        res["cohort2"]["rich"].append(pop2.mean_C_richness())
        res["cohort2"]["succ"].append(pop2.success_rate(n_trials=600))
        res["cohort2"]["kappa"].append(pop2.mean_expected_kappa())
    return res


# ==========================================================================
# E5  ->  stability of Eq. (4)
# ==========================================================================
def E5_stability(n_agents=20, T=600, seeds=8, decays=(0.0, 0.005, 0.02, 0.05)):
    """Does the literal Eq. (4) admit a fixed point? Sweep the leak term."""
    res = {d: [] for d in decays}
    for s in range(seeds):
        for d in decays:
            rng = np.random.default_rng(6000 + s)
            w = GraspWorld(rng=rng)
            adj = watts_strogatz(n_agents, 6, 0.1, rng)
            pop = Population(w, adj,
                             agent_kwargs=dict(learn_C=True, c_rule='accumulate', c_decay=d),
                             lam=0.30, rng=rng)
            traj = []
            for t in range(T + 1):
                if t:
                    pop.step()
                if t % 50 == 0:
                    traj.append(pop.mean_C_richness())
            res[d].append(traj)
    return res
