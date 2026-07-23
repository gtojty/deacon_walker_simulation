import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from experiments import boot_ci
C_L='#1F4E79'; C_D='#7B2A1F'; C_G='#2A6B3A'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
fig,ax=plt.subplots(2,3,figsize=(14.2,7.4),facecolor='white')

# (a) stability
e5=np.load('e5.npy',allow_pickle=True).item(); A=ax[0,0]
for d,c in zip(sorted(e5),['#B8860B','#C9922E','#4A7FB5','#1F4E79']):
    tr=np.array(e5[d]).mean(axis=0); A.plot(np.arange(len(tr))*50,tr,color=c,lw=1.9,label=f'decay={d}')
A.axhline(np.log(3),ls='--',c='#888',lw=1.1)
A.text(300,np.log(3)+.025,'ln 3 (degenerate)',fontsize=7,color='#666')
A.set_xlabel('time step'); A.set_ylabel('$D_{KL}(\\sigma(C)\\|U)$')
A.set_title('(a) Eq. (4) unbounded without leak',fontsize=9.5,fontweight='bold')
A.legend(fontsize=7,frameon=False)

# (b) frequency confound
B=ax[0,1]
B.bar([0,1],[0.966,0.999],color=['#9AB8D6',C_D],width=.5,edgecolor='k',linewidth=.6)
B.set_xticks([0,1]); B.set_xticklabels(['corr($C$, $-\\kappa$)','corr($C$, $-\\kappa\\cdot$freq)'],fontsize=8)
B.set_ylim(0.9,1.01); B.set_ylabel('correlation')
B.set_title('(b) Eq. (4) learns cost$\\times$frequency,\nnot cost',fontsize=9.5,fontweight='bold')

# (c) P1
e1=np.load('e1.npy',allow_pickle=True).item(); Cx=ax[0,2]
m=[];e=[]
for c in ('learned','designer'):
    a,lo,hi=boot_ci(e1[c]['kappa']); m.append(a); e.append([a-lo,hi-a])
Cx.bar([0,1],m,yerr=np.array(e).T,color=[C_L,C_D],width=.55,capsize=4,edgecolor='k',linewidth=.6)
Cx.set_xticks([0,1]); Cx.set_xticklabels(['learned C','designer C'])
Cx.set_ylabel('achieved E[$\\kappa$]'); Cx.text(.5,max(m)*1.004,'p=2.4e-06',ha='center',fontsize=8)
Cx.set_title('(c) P1 supported',fontsize=9.5,fontweight='bold',color=C_G)

# (d) P2
r=np.load('e2_hp.npy',allow_pickle=True).item(); D=ax[1,0]
ps=sorted(r); mm=[];lo=[];hi=[]
for p in ps:
    a,l,h=boot_ci(r[p]); mm.append(a); lo.append(a-l); hi.append(h-a)
D.errorbar(range(len(ps)),mm,yerr=[lo,hi],marker='o',color=C_D,capsize=3,lw=1.6)
D.set_xticks(range(len(ps))); D.set_xticklabels([str(p) for p in ps])
D.set_xlabel('rewiring probability $p$'); D.set_ylabel('E[$\\kappa$]')
D.set_title('(d) P2 NOT supported\n(no interior optimum, 90 seeds)',fontsize=9.5,fontweight='bold',color=C_D)

# (e) P3
e3=np.load('e3.npy',allow_pickle=True).item(); E=ax[1,1]
x=np.arange(2); w=.35; E2=E.twinx()
E.bar(x-w/2,[np.mean(e3[c]['kl']) for c in('aligned','misaligned')],w,
      color='#9AB8D6',edgecolor='k',linewidth=.6)
E2.bar(x+w/2,[np.mean(e3[c]['kappa']) for c in('aligned','misaligned')],w,
       color=C_D,edgecolor='k',linewidth=.6)
E.set_xticks(x); E.set_xticklabels(['aligned C','misaligned C'])
E.set_ylabel('KL between policy priors',color='#4A7FB5',fontsize=8)
E2.set_ylabel('achieved E[$\\kappa$]',color=C_D,fontsize=8)
E.set_title('(e) P3 mechanism wrong, claim right:\npolicies transfer; value does not',fontsize=9.5,fontweight='bold')

# (f) P4
e4=np.load('e4.npy',allow_pickle=True).item(); F=ax[1,2]
m1,l1,h1=boot_ci(e4['cohort1']['kappa']); m2,l2,h2=boot_ci(e4['cohort2']['kappa'])
F.bar([0,1],[m1,m2],yerr=np.array([[m1-l1,m2-l2],[h1-m1,h2-m2]]),
      color=['#9AB8D6',C_G],width=.55,capsize=4,edgecolor='k',linewidth=.6)
F.set_xticks([0,1]); F.set_xticklabels(['cohort 1','cohort 2'])
F.set_ylabel('E[$\\kappa$]'); F.text(.5,max(m1,m2)*1.004,'p=0.020',ha='center',fontsize=8)
F.set_title('(f) P4 partly supported:\nbetter cost, C not richer',fontsize=9.5,fontweight='bold')

for a_ in ax.flat: a_.spines[['top','right']].set_visible(False)
plt.tight_layout(); plt.savefig('Figure_3_simulation.png',dpi=300,bbox_inches='tight',facecolor='white')
print('saved')
