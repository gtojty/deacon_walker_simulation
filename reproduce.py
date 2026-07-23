#!/usr/bin/env python3
"""Regenerate every quantitative claim made in the paper from the stored results.

Usage:  python3 reproduce.py

Reads only files in results/ and prints each number alongside the section of the
manuscript that reports it. Nothing is recomputed here; to re-run the simulations
from scratch see README.md.
"""
import os
import numpy as np
from scipy import stats

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
load = lambda n: np.load(os.path.join(R, n), allow_pickle=True).item()

P  = load("prereg_results.npy")
S  = load("scaled_p3p4.npy")
P3 = load("p3_clean.npy")
T  = load("timecourse.npy")

FAM = ["ring", "sw05", "sw10", "sw20", "random", "scalefree"]
rule = lambda s: [np.mean(P[f"P2|{s}|{k}"]["kappa"]) for k in FAM]
net = lambda k, f: P[f"P2|pool|{k}"]["net"][f]

print("=" * 72)
print("REPRODUCTION OF REPORTED VALUES")
print("=" * 72)

# ---------------------------------------------------------------- Section 5.2
print("\n[Section 5.2]  P1: acquired vs designer-specified preferences")
L, D = P["P1|learned"]["kappa"], P["P1|designer"]["kappa"]
t, p = stats.ttest_rel(L, D)
print(f"  acquired C   E[kappa] = {np.mean(L):+.4f}")
print(f"  designer C   E[kappa] = {np.mean(D):+.4f}")
print(f"  paired t({len(L)-1}) = {t:.2f},  p = {p:.3g}")

# ---------------------------------------------------------------- Section 5.3
print("\n[Section 5.3]  Aggregation and topology")
paths = [net(k, "path") for k in FAM]
clus = [net(k, "clustering") for k in FAM]
for s in ("pool", "imitate"):
    y = rule(s)
    r1, p1 = stats.pearsonr(paths, y)
    r2, p2 = stats.pearsonr(clus, y)
    print(f"  {s:8s} corr(E[kappa], path length) = {r1:+.3f}, p = {p1:.3f}")
    print(f"  {s:8s} corr(E[kappa], clustering)  = {r2:+.3f}, p = {p2:.3f}")
    print(f"  {s:8s} spread across topologies    = {max(y)-min(y):.5f}")
print(f"  path length varies {max(paths)/min(paths):.1f}-fold "
      f"({min(paths):.1f} to {max(paths):.1f})")
_, psf = stats.ttest_rel(P["P2|imitate|scalefree"]["kappa"], P["P2|imitate|ring"]["kappa"])
print(f"  imitate: scale-free vs ring, p = {psf:.3g}")

print("\n[Section 5.3]  Derived transient prediction")
for s in ("pool", "imitate"):
    sp = {t_: max(np.mean(T[s][k][t_]) for k in T[s]) - min(np.mean(T[s][k][t_]) for k in T[s])
          for t_ in (10, 500)}
    print(f"  {s:8s} spread t=10: {sp[10]:.4f}   t=500: {sp[500]:.4f}   "
          f"ratio {sp[10]/sp[500]:.0f}x")

print("\n[Section 5.3]  Robustness of the pooling null (sw10)")
base = np.mean(P["P2|pool|sw10"]["kappa"])
for k in ("ROB|k=4", "ROB|k=10", "ROB|lam=0.15", "ROB|lam=0.5", "ROB|eta=0.15"):
    print(f"  {k:16s} E[kappa] = {np.mean(P[k]['kappa']):+.4f}   (baseline {base:+.4f})")

# ---------------------------------------------------------------- Section 5.4
print("\n[Section 5.4]  Accumulative preference update")
acc = np.array(S["eq4_traj"]["accumulate"]).mean(axis=0)
ema = np.array(S["eq4_traj"]["ema"]).mean(axis=0)
print(f"  accumulative richness at t=500 = {acc[-1]:.4f}   (ln 3 = {np.log(3):.4f})")
print(f"  error-correcting richness      = {ema[-1]:.4f}")
print(f"  corr(C, -kappa)            = {np.mean(S['eq4_corr']['kappa']):.3f}")
print(f"  corr(C, -kappa x frequency) = {np.mean(S['eq4_corr']['freq']):.3f}")

# ---------------------------------------------------------------- Section 5.5
print("\n[Section 5.5]  P4: successive cohorts")
c1, c2 = S["p4"]["c1"], S["p4"]["c2"]
tk, pk = stats.ttest_rel(c2["kappa"], c1["kappa"])
tr, pr = stats.ttest_rel(c2["rich"], c1["rich"])
print(f"  cohort 1  E[kappa] = {np.mean(c1['kappa']):+.4f}   richness = {np.mean(c1['rich']):.4f}")
print(f"  cohort 2  E[kappa] = {np.mean(c2['kappa']):+.4f}   richness = {np.mean(c2['rich']):.4f}")
print(f"  cost      t({len(c1['kappa'])-1}) = {tk:.1f}, p = {pk:.3g}")
print(f"  richness  t({len(c1['rich'])-1}) = {tr:.1f}, p = {pr:.3g}")

print("\n[Section 5.5]  P3: inheritance under preference misalignment")
a, m = P3["aligned"], P3["misaligned"]
tc, pc = stats.ttest_rel(m["kappa"], a["kappa"])
tkl, pkl = stats.ttest_rel(m["kl"], a["kl"])
print(f"  aligned     KL = {np.mean(a['kl']):.5f}   E[kappa] = {np.mean(a['kappa']):+.4f}")
print(f"  misaligned  KL = {np.mean(m['kl']):.5f}   E[kappa] = {np.mean(m['kappa']):+.4f}")
print(f"  KL        t({len(a['kl'])-1}) = {tkl:.2f}, p = {pkl:.3g}")
print(f"  cost      t({len(a['kappa'])-1}) = {tc:.0f}, p = {pc:.3g}")

print("\n" + "=" * 72)
print("All values above appear in the manuscript sections indicated.")
print("=" * 72)
