# Deacon–Walker cycle: minimal multi-agent simulation

Reference implementation and experiments accompanying *Beyond Foundation Models:
A Deacon–Walker Synthesis for Embodied AI Within Active Inference*.

The code implements Eqs. (1)–(5) of the manuscript directly and tests the four
predictions P1–P4. **Two of the four are not supported as stated.** Results are
reported as they came out.

## Contents

| file | purpose |
|---|---|
| `deacon_walker.py` | core model: `GraspWorld`, `Agent`, `Population`, network generators |
| `rugged.py` | rugged-landscape variant (broad mediocre basin + narrow optimum) |
| `experiments.py` | experiments E1–E5 |
| `p2hp.py` | high-power (90-seed) rerun of the P2 topology sweep |
| `make_fig.py` | produces `Figure_3_simulation.png` |
| `*.npy` | saved results |

Requires `numpy`, `scipy`, `matplotlib`. No GPU, no external data.

```
python3 experiments.py     # import and call E1_cost_coupling(), E2_topology(), ...
python3 p2hp.py            # high-power P2 sweep (~15 min)
python3 make_fig.py        # regenerate the figure
```

## Task

Agents grasp objects of differing fragility. Policies are grasp-force levels.
Outcomes are `{success, break, drop}`: too much force on a fragile object breaks
it, too little drops it. The signed thermodynamic value κ is positive for costly
outcomes and negative for beneficial ones. The force-to-fragility mapping is not
given to the agent; it must be discovered from realised cost (Eq. 4) or
inherited from neighbours (Eq. 5).

Note on symbols: `gamma_prec` is policy precision, the conventional use of γ in
active inference. The thermodynamic cost is κ, per the manuscript.

## Findings

### 1. Eq. (4) is unbounded (Fig. 3a)

The literal update `ΔC(o) ∝ −η·κ(o)·1[o realised]` has no fixed point. Preference
richness `D_KL(σ(C) ‖ U)` saturates at exactly ln 3 = 1.0986 — the degenerate
ceiling for three outcomes — and C becomes a point mass carrying no gradable cost
information. A leak term is required:

| `c_decay` | C richness at t = 600 |
|---|---|
| 0.000 | 1.0986 (ceiling) |
| 0.005 | 1.0985 (ceiling) |
| 0.020 | 0.8470 |
| 0.050 | 0.2565 |

### 2. Eq. (4) confounds cost with frequency (Fig. 3b)

Because the rule accumulates per event, C converges to a frequency-weighted cost
rather than to cost. Across runs, C correlates **0.999 with −κ·frequency** but
only **0.966 with −κ**. A mildly costly but common outcome accrues a larger
preference shift than a severely costly but rare one, which is backwards for a
preference tensor.

A minimal correction is an error-correcting form,

```
ΔC(o) = η·(−κ(o) − C(o))·1[o realised]
```

which has the fixed point `C(o) = −κ(o)`, is bounded without a leak, and is
independent of how often o occurs. It improves recovery of the true cost
structure (corr with −κ rises to 0.983) and is used for all subsequent
experiments.

### 3. P1 — cost-coupling: **supported** (Fig. 3c)

Designer calibrates C for one cost regime (breakage worst); agents deploy on a
platform with another (dropping worst). Both conditions learn the likelihood
identically.

| condition | achieved E[κ] | success rate |
|---|---|---|
| learned C | **+0.0682** [+0.0670, +0.0693] | 0.491 |
| designer C | +0.0737 [+0.0718, +0.0754] | 0.526 |

Paired difference on cost −0.0055, t = −6.64, p = 2.4×10⁻⁶ (n = 20).

Note the split: the designer C achieves *higher raw success* while achieving
*worse cost*. The learned C correctly accepts some breakages in order to avoid
costlier drops. Success rate is the wrong metric for this prediction.

### 4. P2 — topology: **not supported** (Fig. 3d)

Sweeping Watts–Strogatz rewiring probability produces no interior optimum.

Unimodal task (32 agents, 20 seeds): profile flat, best-vs-worst p = 0.13.

Rugged task, 14 seeds: point estimate fell at p = 0.10, consistent with the
predicted 10–20% liaison rate — but a power analysis (Cohen's dz = 0.31) showed
80 seeds were needed. At **90 seeds the optimum moves to p = 0** and no interior
optimum survives; all pairwise differences are ≤0.0012 and mostly non-significant.
The earlier estimate was noise.

Social learning itself does work: λ = 0.30 versus λ = 0 improves cost from
+0.0781 to +0.0634, a 19% reduction. What fails is the claim that *topology*
matters.

A plausible diagnosis: Eq. (5) is log-linear opinion pooling, an *averaging*
operator, and averaging drives consensus on any connected graph. The
small-world advantage reported in the network literature arises from
*imitate-the-best* dynamics, which preserve the exploration/exploitation tension
that creates a topology effect. If so, P2 may be a prediction about a social
learning rule the manuscript does not actually adopt.

### 5. P3 — inheritance asymmetry: **mechanism wrong, claim right** (Fig. 3e)

P3 predicts that when the receiver's C is misaligned, the KL divergence between
receiver and demonstrator policy priors "remains bounded away from zero." It does
not:

| condition | KL(receiver ‖ demonstrator) | achieved E[κ] |
|---|---|---|
| aligned C | 0.0009 | **+0.0916** |
| misaligned C | 0.0012 (n.s., p = 0.15) | +0.3899 |

Policies transfer essentially perfectly in both conditions. What differs is the
*value* of what was transferred: the misaligned receiver ends up 4.3× worse on
cost (difference +0.298, t = +7.73, p = 3.3×10⁻⁶).

The underlying claim — that C-alignment is necessary for social learning to be
beneficial — is strongly supported. The stated mechanism is not: it is not
transmission that fails but its payoff.

### 6. P4 — niche effect: **partly supported** (Fig. 3f)

A second cohort inheriting the first cohort's habitual priors achieves lower cost
(−0.0028, t = −2.64, p = 0.020) but does **not** acquire a richer C
(−0.0028 richness, p = 0.116, direction opposite to the prediction). The
performance half of P4 holds; the "richer C tensor" half does not.

## Scope and limitations

This is a minimal model, and negative results should be read against its
simplicity. Three outcome categories, four object types, five to twelve policies,
a stationary environment, and no genuine niche construction — the second cohort
inherits priors but the physical environment is unchanged. Agents share a single
C over outcome categories rather than context-dependent preferences. The epistemic
term uses the standard Dirichlet novelty approximation.

None of these simplifications obviously rescues P2, which failed on both a
unimodal and a rugged landscape at adequate power.
