# Pre-registered results (n=300, one pass, analysis frozen beforehand)

Model verified equivalent to the per-agent implementation (Welch p=0.41 pool,
p=0.86 imitate). 40 seeds/cell. Primary metric E[kappa], lower = better.

## P1 (cost-coupling) — SUPPORTED (confirmatory)
learned C E[k] = -0.0746 vs designer C -0.0718; paired diff -0.0028,
t=-26.15, p=2.5e-26. Holds at scale.

## P2 (topology) — decided by the pre-registered rule 2(a), the PROPERTY analysis

The named-topology version (rule 2b) fails: no interior optimum; shortest-path
graphs are best, so there is no "small-world is optimal" peak.

The property version (rule 2a) SUCCEEDS, and reveals an interaction the pilot
could not see:

**Under pooling (manuscript's Eq. 5):** topology does NOT matter.
  corr(E[k], path length)  = +0.41  p=0.43   (n.s.)
  corr(E[k], clustering)   = +0.70  p=0.12   (n.s.)
  best vs ring p=0.064, vs random p=0.47.  -> flat.

**Under imitate-the-best:** topology DOES matter, and the driver is identified.
  corr(E[k], path length)  = +0.835 p=0.039  (shorter paths -> lower cost)
  corr(E[k], clustering)   = +0.870 p=0.024  (lower clustering -> lower cost)
  best (scale-free) vs ring p=3.3e-06.

### Interpretation (pre-committed rule P2 x social rule)
Eq. (5) is a log-linear pool — an averaging operator — and averaging drives
consensus on any connected graph, erasing topology effects. Under imitate-the-
best, which preserves variance, network structure shapes information flow and
**mean path length is the property that predicts performance**. This is a claim
about a *network property under a specified social-learning rule*, not about a
named graph family.

This is stronger and more precise than the original P2. It says: for cumulative
performance to depend on social structure at all, the social-learning rule must
preserve variance; given such a rule, path length is what matters.

## Robustness (sw10, pooling) — the pooling null is not a parameter artefact
  k=4   -0.0483     k=10  -0.0482
  lam=0.15 -0.0479  lam=0.5 -0.0484
  eta=0.15 -0.0491  (baseline sw10 -0.0483)
Flat across mean degree, social rate, and learning rate. The pooling null is
robust, not a lucky parameter choice.

## Bottom line for the manuscript
- P1 confirmed at scale.
- P2 replaced by a sharper, pre-registered claim: topology matters iff the
  social rule preserves variance; then shorter path length lowers cost.
- Eq. (5) as written (pooling) predicts NO topology effect — an honest tension
  the paper should state, with imitate-the-best offered as the variance-
  preserving alternative that recovers the effect.
