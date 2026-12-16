"""From paper/applied_energy_v2 run python3 artwork/plot.py with the archived data mounted.
The 2022 scores are the recorded July--December static benchmark results.
The 2023--24 scores and forecasts come from the versioned archive.
EPF_ARCHIVE can point to the unpacked epf-drift-adaptation-v1 repository.
EPF_CHINESE_FONT can point to a local Chinese TrueType font.
"""
import os, numpy as np, json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
base=str(Path(os.environ.get('EPF_ARCHIVE', '../../../hugging-face/epf-drift-adaptation-v1')))+'/'
dat=json.load(open(base+'evaluation/test_results.json'))
models=list(dat['methods'].values())
ink='#142f43'; dark='#203749'; teal='#00796e'; blue='#1b65a2'; orange='#bf5318'; grey='#536b7a'; light='#d8e0e5'
mpl.rcParams.update({'pdf.fonttype':42,'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#8395a0','axes.linewidth':.7,'text.color':ink,'xtick.color':grey,'ytick.color':grey,'axes.labelcolor':ink,'axes.axisbelow':True})
def l(a,b):return b if zh else a
def ft(z=10):return FontProperties(fname=os.environ.get('EPF_CHINESE_FONT', '/Library/Fonts/Arial Unicode.ttf') if zh else None,size=z)
def save(kind):
 filename={'rank':'Figure_1','episodes':'Figure_3','scale':'Figure_D1'}[kind]
 fig.savefig('figures/'+filename+('_zh' if zh else '')+'.pdf',bbox_inches='tight',pad_inches=.05)
 plt.close(fig)
def setup(ax):
 ax.tick_params(length=0,pad=4)
 ax.grid(axis='y',color=light,lw=.55)
 ax.spines['left'].set_visible(False)
# Reproduce the appendix graphic from the price quantiles without fitting a model.
pairs=[('Route1_RollLGBM','Route1_RollLGBM+LS-ACI'),
       ('DualTimesField_R3','DualTimesField_R3+LS-ACI'),
       ('Unified_Full_NoACI','Unified_Full+LS-ACI')]
daily=np.zeros((2,3,731))
for r in ('NSW1','QLD1','TAS1'):
 with np.load(base+'predictions_2023_2024/'+r+'_test_predictions.npz') as ar:
  hrs=ar['origin_unix']
  assert len(hrs)==17521 and np.all(np.diff(hrs)==3600)
  day=((hrs-hrs[0])//86400).astype(int)
  for seed in (2026,2027,2028):
   for k,(raw,cal) in enumerate(pairs):
    a=np.sort(ar[raw+'__seed'+str(seed)].astype(float),axis=-1)
    b=ar[cal+'__seed'+str(seed)].astype(float)
    for j,z in enumerate([1,3]):
     ratio=np.abs(b[:,:,z]-b[:,:,2])/np.maximum(2.,np.abs(a[:,:,z]-a[:,:,2]))
     assert ratio.min()>=.649 and ratio.max()<=2.201
     daily[j,k]+=np.bincount(day,weights=ratio.mean(axis=1))/np.bincount(day)/9
for lang in ['en','zh']:
 zh=lang=='zh'
 # The nine static baselines alone have equal search budgets.
 fig,ax=plt.subplots(figsize=(8.55,3.36));fig.subplots_adjust(left=.02,bottom=.015,top=.98,right=.98)
 ax.set(xlim=(0,1),ylim=(-.5,9.76));ax.axis('off')
 names=['LightGBM','XGBoost','DLinear','Linear','GateTS','PatchTST','MLP','TimeXer','DDNN-JSU']
 dev=[38.59,39.51,36.57,36.24,40.83,34.38,40.96,34.16,42.33]
 test=[models[i]['macro_mean']['qs'] for i in [0,2,4,6,7,8,10,11,13]]
 for x,label in [(.175,l('Jul–Dec 2022','2022 年下半年')),(.825,l('2023–2024','2023–2024 年'))]:
  ax.text(x,9.18,label,ha='center',va='center',fontproperties=ft(12),color=ink)
  ax.plot([x-.167,x+.167],[8.56]*2,color=light)
 for i in [2,3,4,6,8,1,5,0,7]:
  y1=8-list(np.argsort(dev)).index(i);y2=8-list(np.argsort(test)).index(i)
  c=teal if i in [0,1] else orange if i in [5,7] else grey
  ax.plot([.341,.659],[y1,y2],'-o',c=c,lw=1.9 if c!=grey else .8,alpha=1 if c!=grey else .4,ms=4.7)
  for x,y,txt,ha in [(.01,y1,names[i],'left'),(.31,y1,f'{dev[i]:.2f}','right'),(.69,y2,f'{test[i]:.2f}','left'),(.99,y2,names[i],'right')]:
   ax.text(x,y,txt,ha=ha,va='center',fontsize=10.85,color=c,weight='bold' if c!=grey else 'normal')
 save('rank')
 fig,axs=plt.subplots(1,2,figsize=(9.5,3.32));fig.subplots_adjust(left=.03,bottom=.27,top=.87,right=.97,wspace=.24)
 for ax,r,day,title in zip(axs,['NSW1','QLD1'],['2024-07-31','2024-12-22'],[l('(a) New South Wales','(a) 新南威尔士州'),l('(b) Queensland','(b) 昆士兰州')]):
  f=np.load(base+'predictions_2023_2024/'+r+'_test_predictions.npz')
  t=(f['origin_unix']+36000).astype('datetime64[s]');i=np.searchsorted(t,np.datetime64(day));idx=slice(i,i+120,24)
  y=f['actual'][idx].flatten(); dates=(f['target_time_unix'][idx]+36000).astype('datetime64[s]').flatten()
  assert len(y)==120 and np.all(np.diff(dates)==np.timedelta64(1,'h'))
  x=np.arange(120)
  for k,c,lab,ls in [('Route1_RollLGBM+LS-ACI',orange,l('Calibrated rolling tree','校准后滚动树'),'--'),('Unified_Full+LS-ACI',teal,l('Calibrated blend','校准后融合模型'),'-')]:
   q=f[k+'__seed2026'][idx].reshape(-1,5)
   assert np.all(np.diff(q,axis=1)>=0) and np.isfinite(q).all()
   hit=(q[:,1]<=y)&(y<=q[:,3])
   if not zh: print(r,lab, 'covered',int(hit.sum()), 'of',len(hit),'highest two covered',hit[np.argsort(y)[-2:]].tolist())
   ax.fill_between(x,q[:,1],q[:,3],color=c,alpha=.16)
   ax.plot(x,q[:,3],ls,color=c,lw=.72,alpha=.76)
   ax.plot(x,q[:,1],ls,color=c,lw=.72,alpha=.76)
   ax.plot(x,q[:,2],ls,color=c,lw=1.3,label=lab)
  ax.plot(x,y,color='#111c26',lw=1.35,label=l('Observed price','实际电价'))
  ax.set_xlim(0,119);ax.set_xticks(range(0,120,24),[str(v)[5:10] for v in dates[::24]])
  ax.set_title(title,fontproperties=ft(11),loc='left',pad=8)
  if r=='NSW1':ax.set_ylabel("AUD/MWh",fontsize=10)
  if r=='QLD1':ax.axhline(0,color=grey,ls=':',lw=.8)
  setup(ax)
 fig.legend(*axs[1].get_legend_handles_labels(),prop=ft(10),loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,-.01))
 save('episodes')
 # Recover the inner multipliers plotted for the existing 80% intervals.
 # Only the outer limits can be moved by the final nesting operation.
 fig,axs=plt.subplots(2,1,figsize=(9.1,4.22),sharex=True)
 fig.subplots_adjust(top=.84,bottom=.10,hspace=.38,left=.08,right=.985)
 for j,ax in enumerate(axs):
  for k in range(6):
   x=np.arange(731)
   y=daily[j,k//2].copy()
   if k%2:
    w=np.ones(7)
    y=np.convolve(y,w,mode='full')[:731]/np.convolve(np.ones(731),w,mode='full')[:731]
   ax.plot(x,y,color=[orange,blue,teal][k//2],lw=1.5 if k%2 else .55,alpha=1 if k%2 else .22,ls=['-','--','-.'][k//2] if k%2 else '-',label=None if not k%2 else [l('Rolling tree','滚动树'),l('Anchored DualTimesField','锚定 DualTimesField'),l('DualTimesField blend','DualTimesField 融合模型')][k//2])
  ax.axhline(1,color=grey,ls=':',lw=1)
  ax.set_title([l('(a) Lower tail','(a) 下尾'),l('(b) Upper tail','(b) 上尾')][j],loc='left',fontproperties=ft(11),pad=3)
  ticks=['2023-01','2023-04','2023-07','2023-10','2024-01','2024-04','2024-07','2024-10','2025-01']
  ax.set_xticks([(np.datetime64(t+'-01')-np.datetime64('2023-01-01')).astype(int) for t in ticks],ticks)
  ax.set(xlim=(-3,734),ylim=(.6,2.24),yticks=[.7,1.,1.3,1.6,1.9,2.2])
  setup(ax)
 fig.legend(*axs[0].get_legend_handles_labels(),prop=ft(10),loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.01))
 save('scale')
