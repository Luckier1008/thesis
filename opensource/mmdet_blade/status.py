import time,statistics,datetime
from models import *
def status():
 counts=[]
 for k in SPECS:
  run=ROOT/'runs'/k;h=run/'history.json'
  hist=json.load(h.open()) if h.exists() else {}
  count=len(hist);counts.append(count)
  seconds=statistics.median([x['seconds'] for x in list(hist.values())[-10:]]) if hist else None
  print('%-18s %3d/200  '%(NAMES[k],count),end='')
  if seconds:
   best=max(hist,key=lambda i:hist[i]['ap'])
   print('best AP %.2f%% @%s   %.1fs/epoch   ~%.2fh left'%(hist[best]['ap']*100,best,seconds,(200-count)*seconds/3600),end='  ')
  print('evaluated' if (run/'metrics.json').exists() else ('probe passed' if (run/'batch.json').exists() else 'pending'))
 print(datetime.datetime.now().isoformat(timespec='seconds'),sum(counts),'/ 1600')
 print('\n'.join((ROOT/'logs/queue.log').read_text().splitlines()[-5:]))
if __name__=='__main__':status()
