# Pre-registration — Deacon–Walker testbed, scaled sweep

Written and frozen **before** running. The analysis plan, the decision rules,
and the interpretation of every possible outcome are fixed here. Whatever the
run returns is what we report.

## Rationale for the rebuild

The pilot testbed used n = 30–32 agents. Direct measurement showed the
small-world regime does not exist at that scale: ring→random path length falls
only 34%, versus the 80–90% collapse required for topology to affect information
flow. The pilot P2 null is therefore not a valid test of P2. This sweep fixes
scale and pre-commits the analysis.

## Fixed design

**Population.** n = 300 agents (organised as bands where relevant), giving an
~85% path-length collapse — the regime in which topology can matter.

**Task.** Rugged `RuggedWorld` (broad mediocre basin + narrow optimum), the
condition under which premature consensus is a genuine risk and social structure
can help or hurt. Unimodal task run once as a control.

**Update rules (frozen).**
- C update: error-correcting form `ΔC(o) = η·(−κ(o) − C(o))·1[o realised]`,
  fixed point C(o) = −κ(o). (The pilot established the literal accumulate form is
  unbounded and frequency-confounded; that finding is reported but the corrected
  rule is used here.)
- Social update: log-linear pooling (Eq. 5) **and** imitate-the-best, run as two
  levels of a factor. We are explicit that the manuscript's Eq. (5) is pooling;
  imitation is tested as an alternative, not substituted silently.

**Seeds.** 40 per cell (raised to 100 only for the single headline P2 contrast
if |dz| from the 40-seed run implies 40 is underpowered; this rule is fixed now
and the re-run, if triggered, changes n only — not the test).

## Pre-committed sweep

Primary factor (P2): network family × topology.
1. ring (p=0)
2. small-world (p=0.05, 0.10, 0.20)
3. random / Erdős–Rényi
4. scale-free / Barabási–Albert

All matched on mean degree k=6. Social rule ∈ {pool, imitate}.

Robustness factors (each varied singly, others at default):
- mean degree k ∈ {4, 6, 10}
- social-learning rate λ ∈ {0.15, 0.30, 0.50}
- learning rate η ∈ {0.15, 0.30}

Default cell: n=300, k=6, λ=0.30, η=0.30, T=500 steps.

## Primary metric

E[κ]: population-mean expected thermodynamic cost of the modal policy
(lower = better). Fixed as primary before running. Secondary: success rate,
policy-prior entropy (diversity), time-to-convergence.

## Decision rules (frozen)

**P1 (cost-coupling).** Supported iff learned C achieves lower E[κ] than
miscalibrated designer C, paired t-test p < 0.05, effect in the predicted
direction. (Pilot: supported, p=2.4e-06. Confirmatory here.)

**P2 (topology).** Three-way decision, fixed now:
- (a) **Property claim.** Regress E[κ] on network summary statistics (mean path
  length, clustering, degree heterogeneity) across all families. If a network
  *property* predicts performance (regression coefficient p < 0.05, holds under
  both social rules), report P2 as a claim about that property.
- (b) **Named-topology claim.** If instead a specific family/rewiring is
  optimal with an interior peak significant against BOTH the ring and the random
  extremes (both p < 0.05), report the named-topology version.
- (c) **Null.** If neither (a) nor (b) holds at n=300, report P2 as not
  supported by the model, with the property analysis shown. No further scaling.

**P2 × social rule.** If topology matters under imitate-the-best but not under
pooling, that is a finding about Eq. (5) being an averaging operator, reported as
such — not grounds to silently swap the manuscript's social rule.

**P3.** Supported iff misaligned-C receivers achieve worse E[κ] than aligned,
p < 0.05, regardless of whether policy-prior KL differs. (Pilot: the payoff
version holds strongly; the transmission-divergence version does not. We report
the payoff version.)

**P4.** Two separate claims, each decided on its own: (i) later cohort achieves
lower E[κ]; (ii) later cohort acquires richer C. Report each as supported or not
on its own p < 0.05. (Pilot: (i) yes p=0.02, (ii) no.)

## What we will NOT do

- Not add seeds until significance appears (n fixed in advance per rule above).
- Not select the network family or parameter cell that gives the nicest P2 and
  present it as the design.
- Not relabel imitation as Eq. (5).
- Not drop a prediction that fails; a failed prediction with the property
  analysis is the reported result.

## Interpretation commitment

The model can establish facts about the *formalism*, not about robots. Every
claim will be stated as "in the model, …". Empirical adequacy is out of scope and
will be named as a limitation.
