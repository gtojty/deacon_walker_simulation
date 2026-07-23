"""Network generators beyond Watts-Strogatz, for testing which *property* of a
social network (not which named family) drives cumulative performance."""
import numpy as np

def ring(n,k,rng):
    from deacon_walker import watts_strogatz
    return watts_strogatz(n,k,0.0,rng)

def small_world(n,k,p,rng):
    from deacon_walker import watts_strogatz
    return watts_strogatz(n,k,p,rng)

def erdos_renyi(n,k,rng):
    m=n*k//2; adj=[set() for _ in range(n)]; e=0
    while e<m:
        i,j=rng.integers(0,n,2)
        if i!=j and j not in adj[i]:
            adj[i].add(int(j)); adj[j].add(int(i)); e+=1
    return [sorted(a) for a in adj]

def barabasi_albert(n,m,rng):
    """Scale-free: hubs, heavy-tailed degree."""
    adj=[set() for _ in range(n)]
    targets=list(range(m))
    repeated=[]
    for src in range(m,n):
        for t in set(targets):
            adj[src].add(t); adj[t].add(src)
        repeated += list(targets)+[src]*m
        targets=[repeated[int(rng.integers(len(repeated)))] for _ in range(m)]
    return [sorted(a) for a in adj]

# All calibrated to mean degree ~ k for a fair comparison.
