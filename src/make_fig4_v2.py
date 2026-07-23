import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
P=np.load('prereg_results.npy',allow_pickle=True).item()
T=np.load('timecourse.npy',allow_pickle=True).item()
FAM=['ring','sw05','sw10','sw20','random','scalefree']
def ci(x):
    x=np.asarray(x,float); b=np.random.default_rng(0).choice(x,(4000,len(x))).mean(1)
    return x.mean(),x.mean()-np.percentile(b,2.5),np.percentile(b,97.5)-x.mean()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
fig,ax=plt.subplots(1,3,figsize=(14.4,4.5),facecolor='white')
C_P='#7B2A1F'; C_I='#1F4E79'

# (a) asymptotic E[k] vs path length
A=ax[0]
for rule,col,mk,lab in (('pool',C_P,'o','Eq. (5) pooling'),('imitate',C_I,'s','Eq. (6) imitation')):
    paths=[P[f'P2|{rule}|{k}']['net']['path'] for k in FAM]
    ms=[ci(P[f'P2|{rule}|{k}']['kappa']) for k in FAM]
    y=[m[0] for m in ms]; er=np.array([[m[1] for m in ms],[m[2] for m in ms]])
    A.errorbar(paths,y,yerr=er,marker=mk,color=col,capsize=3,lw=1.6,ms=6,label=lab)
A.set_xscale('log'); A.set_xlabel('mean path length'); A.set_ylabel('E[$\\kappa$] at t = 500')
A.set_title('(a) At convergence, topology predicts cost\nonly under variance-preserving aggregation',fontsize=9.5,fontweight='bold')
A.legend(fontsize=8,frameon=False)

# (b) transient: cross-topology spread over time
B=ax[1]
CHECK=[10,25,50,100,200,350,500]
for rule,col,lab in (('pool',C_P,'Eq. (5) pooling'),('imitate',C_I,'Eq. (6) imitation')):
    sp=[max(np.mean(T[rule][k][t]) for k in T[rule])-min(np.mean(T[rule][k][t]) for k in T[rule]) for t in CHECK]
    B.plot(CHECK,sp,marker='o',color=col,lw=1.8,ms=5,label=lab)
B.set_yscale('log'); B.set_xlabel('time step'); B.set_ylabel('cross-topology spread in E[$\\kappa$]')
B.set_title('(b) Under pooling the topology effect is a\ntransient and decays; under imitation it persists',fontsize=9.5,fontweight='bold')
B.legend(fontsize=8,frameon=False)

# (c) second eigenvalue vs early effect
C=ax[2]
lam2={'ring':0.9997,'sw10':0.9875,'random':0.9269,'scalefree':0.9140}
early=[np.mean(T['pool'][k][10]) for k in lam2]
C.scatter(list(lam2.values()),early,s=70,color=C_P,edgecolor='k',zorder=3)
for k,x in lam2.items():
    C.annotate(k,(x,np.mean(T['pool'][k][10])),textcoords='offset points',xytext=(6,4),fontsize=8)
r=np.corrcoef(list(lam2.values()),early)[0,1]
C.set_xlabel('$|\\lambda_2(M)|$  (slower mixing $\\rightarrow$)'); C.set_ylabel('E[$\\kappa$] at t = 10')
C.set_title(f'(c) Early cost tracks the mixing rate of the\nconsensus operator (r = {r:.2f})',fontsize=9.5,fontweight='bold')

for a_ in ax: a_.spines[['top','right']].set_visible(False)
plt.tight_layout(); plt.savefig('Figure_4_v2.png',dpi=300,bbox_inches='tight',facecolor='white')
print('saved Figure_4_v2.png')
