"""Make a rolling validation-AP plot for the two-by-two comparison."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
import pandas as pd
from pathlib import Path

here=Path(__file__).resolve().parent
runs=here.parent/'ultralytics/runs/blade_r3'
for f in Path('/usr/share/fonts/opentype/noto').glob('NotoSansCJK-*.ttc'):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({'font.family':['Noto Sans CJK JP','DejaVu Sans'],'font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
                     'text.color':'#263951','axes.labelcolor':'#263951','xtick.color':'#425671','ytick.color':'#425671'})
fig,axes=plt.subplots(1,2,figsize=(8.3,3.3),gridspec_kw={'width_ratios':[1.25,1]})
groups=['crop_a0','crop_a3','yolo26s-hsfpn-lfm','yolo26s-hsfpn-lfm-a3']
for group,label,color,style in zip(groups,['A0 基线','A3 裁剪','HS-FPN-LFM','联合组'],['#68798B','#C26D14','#007778','#3447AD'],['--','-.','-','-']):
    df=pd.read_csv(runs/group/'results.csv')
    assert list(df.epoch)==list(range(1,201))
    y=df['metrics/mAP50-95(B)'].rolling(10,min_periods=10).mean()*100
    for ax in axes:
        ax.plot(df.epoch,y,lw=1.65 if group==groups[-1] else 1.35,ls=style,label=label,color=color)
for i,ax in enumerate(axes):
    ax.grid(axis='y',lw=.65,color='#D9E1EC')
    ax.set_xlim([(10,200),(151,200)][i])
    ax.set_xticks([[10,50,100,150,200],[151,160,170,180,190,200]][i])
    ax.set_xlabel('训练轮次')
    ax.set_title(['训练过程','最后 50 轮'][i],fontsize=11,fontweight='bold')
    ax.tick_params(length=0,pad=4)
    if i:
        ax.axvline(191,color='#7B8998',lw=1.1,ls=':')
        values=[line.get_ydata()[-50:] for line in ax.lines[:4]]
        ax.set_ylim(min(map(min,values))-.25,max(map(max,values))+.25)
axes[0].set_ylabel('验证 AP（%）')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=4,bbox_to_anchor=(.52,-.01))
fig.subplots_adjust(left=.084,right=.978,bottom=.285,top=.86,wspace=.235)
fig.savefig(here/'curves.png',dpi=240)
