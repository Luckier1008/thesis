"""Regenerate every table and figure from exported predictions, without using the GPU."""
from evaluate import *
import csv,subprocess,os,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
R=ROOT/'reports';figures=R/'figures';cases=R/'cases'
for d in (figures,cases):d.mkdir(parents=True,exist_ok=True)
rows=[r for k in NAMES if (ROOT/'runs'/k/'benchmark.json').exists() for r in evaluate(k)]
overall=[r for r in rows if r['group']=='all']
assert overall[0]['key']=='yolo26s'
base={r['group']:r for r in rows if r['key']=='yolo26s'}
fields=list(rows[0])[5:]
ratios=[c for c in fields if c.startswith(('AP','mAP','P','R','F1'))]
def dump(name,items):
 with open(R/name,'w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
dump('metrics.csv',rows)
deltas=[]
for r in rows:
 ref=base[r['group']]
 deltas.append(dict(model=r['model'],group=r['group'],**{f+('_pp' if f in ratios else ''):(r[f]-ref[f])*(100 if f in ratios else 1) if r[f]!=None and ref[f]!=None else None for f in fields}))
dump('delta_vs_yolo26s.csv',deltas)
(R/'metrics.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2,allow_nan=False))
def fmt(v,f):
 if v is None:return '—'
 if f in ratios:return f'{100*v:.2f}'
 return str(v) if isinstance(v,(str,int)) else f'{v:.3f}'
def table(data,cols,names):
 return ['| '+' | '.join(names)+' |','|'+'---|'*len(cols)]+['| '+' | '.join(fmt(r[f],f) for f in cols)+' |' for r in data]+['']
lines=['# 风机叶片缺陷检测模型对比','',f'已完成 {sum(r["key"] in SPECS for r in overall)}/8 个新增模型的 200 轮训练和独立复评。表内只列出已完成复评的模型。','',
'训练集 459 张，验证集 166 张。最佳权重由验证集选出，以下数值仅反映验证集表现。各项 AP、精确率、召回率和 F1 均以百分数表示，差值以百分点表示。','']
for g,label in [('all','全量验证集'),('real','原始图像'),('synthetic','含合成缺陷的图像')]:
 data=[dict(r,delta=100*(r['mAP50_95']-base[g]['mAP50_95'])) for r in rows if r['group']==g]
 lines+=[f'## {label}（{data[0]["images"]} 张，{data[0]["boxes"]} 个目标）','']
 lines+=table(data,['model','mAP50','mAP75','mAP50_95','delta','AP_S','AP_M','AP_L','P25','R25','F125'],['模型','AP50','AP75','AP50–95','较基线','AP_S','AP_M','AP_L','P','R','F1'])
lines+=['## 各类缺陷的检测效果','']
lines+=table(overall,['model']+[f+'_'+c for c in CLASSES for f in ('AP50','AP','R')],['模型']+[c+' '+f for c in ('前缘侵蚀','涂层脱落','裂纹') for f in ('AP50','AP','R')])
lines+=['## 误检、漏检和最佳 F1 工作点','','前三列计数采用置信度 0.25，其余列采用各模型在全量验证集上的最佳 F1 阈值。','']
lines+=table(overall,['model','TP','FP','FN','best_conf','Pbest','Rbest','F1best'],['模型','正确','误检','漏检','最佳阈值','P','R','F1'])
lines+=['## 推理效率与训练成本','']
lines+=table(overall,['model','params_M','GFLOPs','weights_MiB','ms','fps','e2e_ms','training_min','peak_MiB','best_epoch'],['模型','推理参数量 (M)','GFLOPs','检查点 (MiB)','前向 (ms)','FPS','端到端 (ms)','训练 (min)','显存 (MiB)','最佳轮次'])
lines+=['## 评测说明','','- 同一组 COCO 水平框标注，类别编号保持 0、1、2。仅在副本中将 annotation ID 改为从 1 开始。单张最低置信度 0.001，最多保留 100 框。采用原生后处理。','- P、R 和 F1 采用同类 IoU ≥ 0.5 的逐图贪心匹配，按置信度降序，每个真值只匹配一次，汇总后计算微平均。各子集独立扫描最佳 F1 阈值。','- 推理等比例缩放并填充至 1024 × 1024。YOLO、D-FINE 和 RT-DETR 居中填充，MMDetection 使用右侧、底部填充。与历史实验的矩形推理或拉伸输入存在差异。','- RTX 5070，FP32，batch 1，关闭 TF32。各轮预热 50 次、同步计时 300 次，取三轮平均延迟的中位数。端到端从已解码的同一张 1024 图片开始，包含预处理、网络、后处理和结果回传。两阶段网络前向含候选框筛选。','- 参数量按前向实际调用的模块统计，另存全部参数量。GFLOPs 用 PyTorch FlopCounterMode 估算，乘加计两次，未注册的自定义算子会低估。检查点大小包含各框架保存的附加状态。','- 原有模型沿用第三轮记录的训练时长及原生验证曲线，历史峰值显存缺失。新模型记录训练与验证耗时，训练显存取 PyTorch 峰值。各模型只用一个种子。','','[分组明细](metrics.csv)　[与 YOLO26s 的差值](delta_vs_yolo26s.csv)　[漏检误检案例](cases/README.md)']
(R/'comparison.md').write_text('\n'.join(lines)+'\n')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9FAEB9','text.color':'#20384A','axes.labelcolor':'#20384A','figure.facecolor':'white'})
colors=['#AF492C','#206580','#39866E','#9573AE','#DD923B','#6086A8','#8A5C45','#AE4B7B','#739743','#584BA2','#A7994B','#166B63']
def save(fig,name):
 fig.tight_layout();fig.savefig(figures/(name+'.png'),dpi=200,bbox_inches='tight');fig.savefig(figures/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
labels=[r['model'] for r in overall];n=len(labels);y=np.arange(n)
fig,ax=plt.subplots(figsize=(10,5))
for j,r in enumerate(overall):
 m=json.load(open(ROOT/'runs'/r['key']/'benchmark.json'));curve=np.array(m['curve'])
 if len(curve):
  ax.plot(curve[:,0],curve[:,1]*100,color=colors[j],lw=1.7 if j==0 else 1.1,label=r['model'],alpha=.95)
ax.grid(axis='y',alpha=.2);ax.set(xlabel='Epoch',ylabel='Validation AP50–95 (%)',xlim=(1,200),title='Training curves by native validation protocol');ax.legend(frameon=False,bbox_to_anchor=(1.01,1),loc='upper left')
save(fig,'convergence')
fig,ax=plt.subplots(figsize=(9,max(4,.65*n)))
for j,c in enumerate(CLASSES):
 vals=[r['AP_'+c]*100 for r in overall];bars=ax.barh(y+(j-1)*.25,vals,.22,color=['#24577A','#329383','#C97439'][j],label=c.replace('_',' ').title())
 ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=8)
ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,max(r['AP_'+c] for r in overall for c in CLASSES)*115);ax.legend(ncol=3,frameon=False,loc='lower center',bbox_to_anchor=(.5,1));ax.set_xlabel('AP50–95 (%)');save(fig,'class_ap')
fig,axs=plt.subplots(1,2,figsize=(10,max(3.5,.42*n)),sharey=True)
for ax,f,l in zip(axs,['params_M','GFLOPs'],['Inference parameters (M)','Estimated GFLOPs']):
 vals=[r[f] for r in overall];bars=ax.barh(y,vals,.55,color=['#AF492C']+['#336B87']*(n-1));ax.bar_label(bars,fmt='%.1f',padding=4);ax.set_xlim(0,max(vals)*1.2);ax.set_xlabel(l)
axs[0].set_yticks(y,labels);axs[0].invert_yaxis();save(fig,'complexity')
fig,ax=plt.subplots(figsize=(9,5))
for j,r in enumerate(overall):
 ax.scatter(r['fps'],r['mAP50_95']*100,s=80,marker='D' if not j else 'o',color=colors[j],label=r['model'])
ax.grid(alpha=.2);ax.margins(.15);ax.set(xlabel='Forward throughput (FPS)',ylabel='AP50–95 (%)',title='Validation accuracy and speed on RTX 5070');ax.legend(frameon=False,loc='upper left',bbox_to_anchor=(1,1));save(fig,'speed_accuracy')
records={r['key']:json.load(open(ROOT/'runs'/r['key']/'cases.json')) for r in overall}
abbrev=['Erosion','Coating','Crack']
def failures(k,i,flag):
 return [d for tag,d in records[k][str(i)] if tag==flag]
def error_kind(i,d):
 best=max(byim[i],key=lambda a:iou(a['bbox'],d['bbox']))
 overlap=iou(best['bbox'],d['bbox'])
 if overlap>=.5:return '重复检测' if best['category_id']==d['category_id'] else '类别混淆'
 return '定位偏差' if overlap>=.1 else '与标注几乎无重叠'
errors=[];md=['# 验证集误检与漏检','','置信度 0.25，同类 IoU 至少 0.5。误检原因按照与最近标注框的最大 IoU 归类。IoU 小于 0.1 视为几乎无重叠，0.1 至 0.5 之间归为定位偏差。该分类只描述框的匹配关系。','','| 模型 | 漏检侵蚀 | 漏检涂层 | 漏检裂纹 | 重复检测 | 类别混淆 | 定位偏差 | 几乎无重叠 |','|---|---|---|---|---|---|---|---|']
for k in records:
 fp=collections.Counter();fn=collections.Counter()
 for i in ims:
  for tag,a in records[k][str(i)]:
   if tag=='TP':continue
   reason='漏检' if tag=='FN' else error_kind(i,a)
   if tag=='FN':fn[a['category_id']]+=1
   else:fp[reason]+=1
   errors.append(dict(model=NAMES[k],file=ims[i]['file_name'],group='real' if i in groups['real'] else 'synthetic',kind=tag,reason=reason,category=CLASSES[a['category_id']],score=a.get('score'),**dict(zip(['x','y','w','h'],a['bbox']))))
 md.append('| '+' | '.join(map(str,[NAMES[k],*[fn[j] for j in range(3)],*[fp[x] for x in ['重复检测','类别混淆','定位偏差','与标注几乎无重叠']]]))+' |')
dump('errors.csv',errors)
md+=['','## 同图对比','','原始图和含合成缺陷的图各选三张，按缺陷类别分别选择基线漏检较多的图像，并另选一张基线误检较多的图像。并列时使用最小图片编号。绿框为正确检出，红框为误检，橙框为漏检，蓝框为人工标注。','']
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
bold=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',19)
for g in ('real','synthetic'):
 used=set()
 for j in range(4):
  eligible=[i for i in sorted(groups[g]-used) if j==3 or any(a['category_id']==j for a in byim[i])]
  i=max(eligible,key=lambda i:len(failures('yolo26s',i,'FP')) if j==3 else sum(d['category_id']==j for d in failures('yolo26s',i,'FN')))
  used.add(i);name=ims[i]['file_name'];pic=Image.open(DATA/'images/val'/name).convert('RGB');w,h=pic.size
  pic.thumbnail((620,430));rx,ry=pic.width/w,pic.height/h
  cols=min(3,len(records)+1);height=480;board=Image.new('RGB',(640*cols,height*math.ceil((len(records)+1)/cols)),'#F3F6F8');draw=ImageDraw.Draw(board)
  for idx,k in enumerate([None,*records]):
   x=idx%cols*640;y=idx//cols*height
   draw.text((x+12,y+8),NAMES[k] if k else 'Ground truth',font=bold,fill='#233B50')
   x+=(640-pic.width)//2;y+=39+(430-pic.height)//2;board.paste(pic,(x,y))
   occupied=[]
   for tag,d in (records[k][str(i)] if k else [('GT',a) for a in byim[i]]):
    a,b,c,e=d['bbox'];x1=x+a*rx;y1=y+b*ry
    color={'GT':'#2474CE','TP':'#007E52','FP':'#C22F3A','FN':'#CB6300'}[tag]
    draw.rectangle((x1,y1,x1+c*rx,y1+e*ry),outline=color,width=3)
    label=tag+' '+abbrev[d['category_id']]+(' %.2f'%d['score'] if 'score' in d else '')
    tw=draw.textlength(label,font=font)+8;tx=min(x1,x+pic.width-tw);ty=max(y,y1-22)
    # Place overlapping labels on separate lines, with a leader for distant boxes.
    def clear(px,py):
     return all(px>=u+ww+2 or px+tw+2<=u or py>=v+24 or py+24<=v for u,v,ww in occupied)
    options=[(xx,yy) for xx in (tx,max(x,tx-tw-6),min(tx+tw+6,x+pic.width-tw)) for delta in range(0,pic.height,24) for yy in (ty-delta,ty+delta) if y<=yy<=y+pic.height-22 and clear(xx,yy)]
    if options:tx,ty=min(options,key=lambda q:abs(q[0]-tx)+abs(q[1]-ty))
    occupied.append((tx,ty,tw))
    if abs(ty-y1)>24 or abs(tx-x1)>tw:draw.line((x1,y1,tx+tw/2,ty+10),fill=color,width=1)
    draw.rectangle((tx,ty,tx+tw,ty+21),fill=color);draw.text((tx+3,ty+1),label,font=font,fill='white')
  dest=f'{g}_{j+1}.jpg';board.save(cases/dest,quality=93)
  md.append(f'- [{name}]({dest})　YOLO26s 漏检 {len(failures("yolo26s",i,"FN"))} 个，误检 {len(failures("yolo26s",i,"FP"))} 个。')
(cases/'README.md').write_text('\n'.join(md)+'\n')
if (ROOT/'workbook.mjs').exists():subprocess.run(['bash',str(ROOT/'workbook.sh')],cwd=ROOT,check=True)
