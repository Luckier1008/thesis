"""Print progress on request or wait for a milestone, fault or stale log."""
from models import *
import sys,os,datetime,time,statistics
q=ROOT/'logs/queue.log'
def snapshot():
 lines=q.read_text().splitlines();recent=[l for l in lines if (' START ' in l or ' FINISH ' in l or ' ERROR ' in l or ' EVALUATED ' in l)]
 stage=recent[-1] if recent else 'initializing'
 rows=[];stamp=datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
 for k in SPECS:
  dest=ROOT/'runs'/k;f=dest/'history.json';h=json.loads(f.read_text()) if f.exists() else {}
  best=max(h,key=lambda i:h[i]['ap']) if h else None;secs=statistics.median(v['seconds'] for v in list(h.values())[-12:]) if h else None
  state='已复评' if (dest/'metrics.json').exists() else '训练中' if 'train.py '+k+' ' in stage else '复评中' if len(h)==200 else '等待'
  rows.append([NAMES[k],state,len(h),best or '—',f"{h[best]['ap']*100:.2f}" if best else '—',round(secs,1) if h else '—',f'{(200-len(h))*secs/3600:.2f}' if h else '—'])
 total=sum(r[2] for r in rows)
 report=['# 叶片缺陷模型训练进度','',f'截至 {stamp}，已完成 {total}/1600 轮。每个模型使用 459 张训练图和 166 张验证图。','','| 模型 | 状态 | 完成轮数 | 最佳轮次 | 最佳验证 AP (%) | 近期秒/轮 | 本模型预计剩余 (小时) |','|---|---|---:|---:|---:|---:|---:|']
 report+=['| '+' | '.join(map(str,row))+' |' for row in rows]
 report+=['','训练中的 AP 为全量验证集上当前最佳轮次的记录。正式对比采用训练结束后从最佳权重重新导出的预测。','','[验证集对比表](comparison.md)　[训练队列日志](../logs/queue.log)']
 f=ROOT/'reports/progress.md';tmp=f.with_suffix(f'.{os.getpid()}.tmp');tmp.write_text('\n'.join(report)+'\n');tmp.replace(f)
 return total,stage,stamp
if __name__=='__main__':
 cap=int(sys.argv[1]) if len(sys.argv)>1 else 0
 checkpoint=len(q.read_text());first=True
 while True:
  total,stage,stamp=snapshot()
  if first:print(stamp,total,stage,flush=True);first=False
  change=q.read_text()[checkpoint:]
  if total>=cap or ' ERROR ' in change or ' EVALUATED ' in change or ' FINISH ' in change or subprocess.run(['systemctl','--user','is-active','--quiet','blade-mmdet.service']).returncode:break
  if max(p.stat().st_mtime for p in (ROOT/'logs').glob('*.log'))<time.time()-420:print('No log for 7 minutes');break
  time.sleep(30)
 print(stamp,total,stage,flush=True)
