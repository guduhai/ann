
from pathlib import Path
import subprocess,argparse,json,shlex,selectors,time
a=argparse.ArgumentParser();a.add_argument('--serial',required=True);a.add_argument('--binary-dir',required=True);a.add_argument('--fixtures',required=True)
a.add_argument('--device-output',required=True);a.add_argument('--output',required=True,type=Path)
args=a.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False);records=[];cases=[]
def adb(*cmd,**kw):return subprocess.run(['adb','-s',args.serial,*map(str,cmd)],check=True,**kw)
def shell(text):
 v=adb('shell',text,capture_output=True,text=True);records.append(dict(command=text,stdout=v.stdout,stderr=v.stderr,exit=v.returncode))
 (out/'commands.json').write_text(json.dumps(records,indent=2));return v.stdout
def run(exe,*values):return shell('OMP_NUM_THREADS=1 '+shlex.join([args.binary_dir+'/'+exe,*map(str,values)]))
def fetch(path):return adb('exec-out','cat',path,capture_output=True).stdout
base=args.device_output;f=args.fixtures
shell(shlex.join(['mkdir','-p',base]))
additions=out/'additions.fvecs';additions.write_bytes(fetch(f+'/queries.fvecs')+fetch(f+'/base.fvecs')[:4*129*4])
adb('push',additions,base+'/additions.fvecs',capture_output=True)
run('edge_verify_coexist',f);run('edge_verify_acceleration',f)
for algo in ['HNSW','NSG','NSSG','VAMANA','CAGRA']:
 for kind,size in [('exact',0),('int8',128),('pca',80),('pq',64),('local',129)]:
  stem=algo+'-'+kind;dest=base+'/'+stem;graph=f+'/'+algo+('.compact'if algo=='HNSW'and kind!='exact'else'.graph');x=f+('/base.fbin'if algo=='VAMANA'else'/base.fvecs')
  run('edge_verify_dynamic',algo,kind,graph,x,f+'/'+kind,f+'/'+kind,320,size,f+'/queries.fvecs',base+'/additions.fvecs',dest)
  run('edge_reload',dest+'.hypervec',f+'/queries.fvecs',dest+'.reload')
  if fetch(dest+'.reload')!=fetch(dest+'.bin'):raise RuntimeError('reload mismatch '+stem)
  cases.append(dict(case='dynamic-'+stem,status='pass'))
  if kind not in ['exact','pq']:continue
  directory=base+'/wal-'+stem;shell(shlex.join(['mkdir','-p',directory]))
  for mode,op in [('prepare','none'),('reference','add'),('mutate','add')]:run('edge_wal_driver',algo,kind,f,directory,mode,op,'none')
  expected=fetch(directory+'/reference-add.bin')
  for mode in ['recover','recover-checkpoint']:
   run('edge_wal_driver',algo,kind,f,directory,mode,'none','none')
   if fetch(directory+'/recovered.bin')!=expected:raise RuntimeError('WAL mismatch '+stem)
  cases.append(dict(case='wal-'+stem,status='pass'))
# Three controlled interruptions covering the unchanged shared persistence layer.
for operation,point in [('add','after_partial_record'),('erase','after_log_sync'),('checkpoint','metadata_before_switch')]:
 directory=base+'/crash-'+operation;shell(shlex.join(['mkdir','-p',directory]))
 run('edge_wal_driver','HNSW','exact',f,directory,'prepare','none','none')
 run('edge_wal_driver','HNSW','exact',f,directory,'reference','add'if operation=='checkpoint'else operation,'none')
 before=fetch(directory+'/baseline.bin');expected=fetch(directory+'/reference-'+('add'if operation=='checkpoint'else operation)+'.bin')
 cmd='OMP_NUM_THREADS=1 '+shlex.join([args.binary_dir+'/edge_wal_driver','HNSW','exact',f,directory,'mutate',operation,point])
 proc=subprocess.Popen(['adb','-s',args.serial,'shell',cmd],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 lines=[];selector=selectors.DefaultSelector();selector.register(proc.stdout,selectors.EVENT_READ);deadline=time.monotonic()+30
 try:
  while True:
   if time.monotonic()>deadline:raise RuntimeError('fault point timeout')
   if not selector.select(1):continue
   line=proc.stdout.readline()
   if not line:raise RuntimeError('process exited before fault point '+proc.stderr.read())
   lines.append(line.strip())
   if line.startswith('STOP '):
    pid=int(line.split()[-1]);shell('kill -9 '+str(pid));break
  proc.wait(timeout=10)
 finally:
  selector.close()
  if proc.poll()is None:proc.kill();proc.wait()
 run('edge_wal_driver','HNSW','exact',f,directory,'recover-checkpoint','none','none')
 wanted=before if point=='after_partial_record'else expected
 if fetch(directory+'/recovered.bin')!=wanted:raise RuntimeError('interruption recovery mismatch')
 cases.append(dict(case='crash-'+operation,status='pass',trigger=point,events=lines))
(out/'summary.json').write_text(json.dumps(dict(cases=cases,dynamic=25,wal=10,interruptions=3,pass_all=True),indent=2))
print('PASS Android dynamic25 + WAL10 + controlled interruptions3 + native coexist + NEON')
