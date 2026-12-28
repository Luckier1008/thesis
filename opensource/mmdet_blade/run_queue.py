from models import *
import fcntl,os,time,sys,datetime,traceback
lock=(ROOT/'logs/queue.lock').open('w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def stamp(*args):
 line=datetime.datetime.now().isoformat(timespec='seconds')+' '+' '.join(map(str,args));print(line,flush=True)
 with (ROOT/'logs/queue.log').open('a') as fp:print(line,file=fp)
def call(log,*args):
 stamp('START',*args)
 f=ROOT/'logs'/f'{log}.log'
 with f.open('a') as h:
  print('\n===',datetime.datetime.now(),*args,'===',file=h,flush=True)
  pos=h.tell()
  rc=subprocess.call([sys.executable,'-u',*args],stdout=h,stderr=subprocess.STDOUT,cwd=ROOT)
 stamp('EXIT',log,rc)
 if rc:
  with f.open('rb') as h:
   h.seek(pos);tail=h.read()[-5000:].decode(errors='replace')
  stamp('ERROR',log,tail[-450:])
  raise RuntimeError(tail)
def save(f,obj):
 tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(f)
def run_train(k,smoke,bs):
 dest=ROOT/('build/smoke' if smoke else 'runs')/k;dest.mkdir(exist_ok=True,parents=True)
 while True:
  try:
   call(k+('_probe' if smoke else '_train'),'train.py',k,'--batch',str(bs),*(['--smoke'] if smoke else []))
   return bs
  except RuntimeError as e:
   if 'out of memory' not in str(e).lower() or bs<=1:raise
   bs//=2;stamp('REDUCE',k,bs)
   if not smoke:save(ROOT/'runs'/k/'batch.json',bs)
def probe(k):
 folder=ROOT/'runs'/k;folder.mkdir(exist_ok=True,parents=True);b=folder/'batch.json'
 if b.exists():return
 bs=run_train(k,True,SPECS[k][2])
 call(k+'_probe','infer.py',k,str(ROOT/'build/smoke'/k/'best.pth'))
 save(b,bs);stamp('PROBE_OK',k,bs)
def formal(k):
 folder=ROOT/'runs'/k
 if (folder/'metrics.json').exists():return
 probe(k)
 if not (folder/'best.pth').exists():
  run_train(k,False,json.loads((folder/'batch.json').read_text()))
 assert (folder/'epoch_200.pth').exists()
 if not (folder/'benchmark.json').exists():call(k+'_eval','infer.py',k)
 call(k+'_eval','evaluate.py',k)
 stamp('EVALUATED',k)
 if (ROOT/'report.py').is_file():
  try:call('report','report.py')
  except Exception:stamp('REPORT_RETRY_AT_END',k)
def run(fn,keys):
 failed=[]
 for k in keys:
  try:fn(k)
  except Exception:
   traceback.print_exc();failed.append(k)
 return failed
stamp('QUEUE',os.getpid())
fail=run(probe,SPECS);stamp('PROBE_FAILURES',fail)
if '--probes' in sys.argv:sys.exit(int(bool(fail)))
fail=run(formal,SPECS)
if fail:stamp('RETRY',fail);fail=run(formal,fail)
call('report','report.py')
stamp('FINISH','failed',fail)
sys.exit(int(bool(fail)))
