import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
R=np.load('scaled_p3p4.npy',allow_pickle=True).item()
P=np.load('prereg_results.npy',allow_pickle=True).item()
P3=np.load('p3_clean.npy',allow_pickle=True).item()
def ci(x):
    x=np.asarray(x,float); b=np.random.default_rng(0).choice(x,(4000,len(x))).mean(1)
    return x.mean(),x.mean()-np.percentile(b,2.5),np.percentile(b,97.5)-x.mean()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
fig,ax=plt.subplots(2,2,figsize=(10.4,7.4),facecolor='white')
C_L='#1F4E79'; C_D='#7B2A1F'; C_G='#2A6B3A'; C_A='#B8860B'

# (a) unboundedness — accumulate vs error-correcting
A=ax[0,0]
acc=np.array(R['eq4_traj']['accumulate']); ema=np.array(R['eq4_traj']['ema'])
t=np.arange(acc.shape[1])*50
A.plot(t,acc.mean(0),color=C_A,lw=2.0,label='accumulative rule')
A.plot(t,ema.mean(0),color=C_L,lw=2.0,label='error-correcting (Eq. 4)')
A.axhline(np.log(3),ls='--',c='#888',lw=1.1)
A.text(200,np.log(3)+.03,'ln 3 (degenerate ceiling)',fontsize=7.5,color='#666')
A.set_xlabel('time step'); A.set_ylabel('preference richness  $D_{KL}(\\sigma(C)\\,\\|\\,U)$')
A.set_title('(a) The accumulative update saturates;\nEq. (4) does not',fontsize=9.5,fontweight='bold')
A.legend(fontsize=7.5,frameon=False)

# (b) frequency confound
B=ax[0,1]
ck=np.mean(R['eq4_corr']['kappa']); cf=np.mean(R['eq4_corr']['freq'])
B.bar([0,1],[ck,cf],color=['#9AB8D6',C_D],width=.5,edgecolor='k',linewidth=.6)
B.set_xticks([0,1]); B.set_xticklabels(['corr($C$, $-\\kappa$)','corr($C$, $-\\kappa\\times$freq)'],fontsize=8)
B.set_ylim(0.85,1.02); B.set_ylabel('correlation')
for i,v in enumerate([ck,cf]): B.text(i,v+.004,f'{v:.3f}',ha='center',fontsize=8)
B.set_title('(b) The accumulative update learns cost\nweighted by frequency, not cost',fontsize=9.5,fontweight='bold')

# (c) P1
Cx=ax[1,0]
L=P['P1|learned']['kappa']; D=P['P1|designer']['kappa']
m=[];e=[]
for x in (L,D):
    a,lo,hi=ci(x); m.append(a); e.append([lo,hi])
Cx.bar([0,1],m,yerr=np.array(e).T,color=[C_L,C_D],width=.55,capsize=4,edgecolor='k',linewidth=.6)
Cx.set_xticks([0,1]); Cx.set_xticklabels(['acquired C','designer C'])
Cx.set_ylabel('E[$\\kappa$]  (lower is better)')
_,pv=stats.ttest_rel(L,D)
Cx.text(.5,max(m)*0.93,f'p = {pv:.0e}',ha='center',fontsize=8)
Cx.set_title('(c) P1 supported: acquired preferences win\nunder platform mismatch',fontsize=9.5,fontweight='bold',color=C_G)

# (d) P4
D4=ax[1,1]
c1k,c2k=P4k=[R['p4']['c1']['kappa'],R['p4']['c2']['kappa']]
c1r,c2r=[R['p4']['c1']['rich'],R['p4']['c2']['rich']]
x=np.arange(2); w=.35; D4b=D4.twinx()
mk=[np.mean(c1k),np.mean(c2k)]; mr=[np.mean(c1r),np.mean(c2r)]
D4.bar(x-w/2,mk,w,color=C_G,edgecolor='k',linewidth=.6,label='E[$\\kappa$]')
D4b.bar(x+w/2,mr,w,color='#9AB8D6',edgecolor='k',linewidth=.6,label='C richness')
D4.set_xticks(x); D4.set_xticklabels(['cohort 1','cohort 2'])
D4.set_ylabel('E[$\\kappa$]  (lower better)',color=C_G,fontsize=8)
D4b.set_ylabel('preference richness',color='#4A7FB5',fontsize=8)
D4.set_title('(d) P4 half supported: cohort 2 performs\nbetter but its C is less rich',fontsize=9.5,fontweight='bold')

for a_ in list(ax.flat): a_.spines[['top']].set_visible(False)
ax[0,0].spines[['right']].set_visible(False); ax[0,1].spines[['right']].set_visible(False)
ax[1,0].spines[['right']].set_visible(False)
plt.tight_layout(); plt.savefig('Figure_3_scaled.png',dpi=300,bbox_inches='tight',facecolor='white')
print('saved Figure_3_scaled.png')
