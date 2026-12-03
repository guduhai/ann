from pathlib import Path
import os,sys,subprocess,time,json,signal,selectors,shutil,hashlib,platform
p=Path(__file__).resolve().parent;fixtures=p/'fixtures';exe=Path(os.environ.get('EDGE_WAL_DRIVER',str(p/'build-external/edge_wal_driver')))
run=p/'results'/('wal-'+time.strftime('%Y%m%d-%H%M%S')+'-'+str(os.getpid()));run.mkdir(parents=True)
log=(run/'commands.jsonl').open('w');cases=[];env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
def command(algo,kind,directory,mode,op='none',point='none'):
 return list(map(str,[exe,algo,kind,fixtures,directory,mode,op,point]))
def call(algo,kind,directory,mode,op='none',point='none',ok=True):
 args=command(algo,kind,directory,mode,op,point);start=time.perf_counter();v=subprocess.run(args,capture_output=True,text=True,env=env,timeout=30)
 row=dict(args=args,exit=v.returncode,stdout=v.stdout,stderr=v.stderr,wall_ms=(time.perf_counter()-start)*1000);log.write(json.dumps(row)+'\n');log.flush()
 if ok and v.returncode:raise RuntimeError(row)
 if not ok:assert v.returncode!=0,row
 values=[json.loads(line)for line in v.stdout.splitlines()if line.startswith('{')]
 return values[-1]if values else row
def prepare(name,algo='HNSW',kind='exact'):
 d=run/name;d.mkdir();call(algo,kind,d,'prepare');return d
def reference(d,op,algo='HNSW',kind='exact'):
 call(algo,kind,d,'reference',op);return (d/('reference-'+op+'.bin')).read_bytes()
def recover(d,expected,algo='HNSW',kind='exact',checkpoint=False):
 value=call(algo,kind,d,'recover-checkpoint'if checkpoint else'recover');actual=(d/'recovered.bin').read_bytes();assert actual in expected,(d,'wrong recovered live IDs/query values')
 return value

def crash(d,algo,kind,op,point):
 args=command(algo,kind,d,'mutate',op,point);proc=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env);lines=[]
 # Driver flushes every acknowledgement/stop marker; use readline with a bounded alarm.
 def timeout(*_):raise TimeoutError('fault point not reached')
 old=signal.signal(signal.SIGALRM,timeout);signal.alarm(20)
 try:
  while True:
   line=proc.stdout.readline()
   if not line:raise RuntimeError('driver exited before fault point: '+proc.stderr.read())
   lines.append(line.strip())
   if line.startswith('STOP '):break
  proc.kill();proc.wait(timeout=10);assert proc.returncode==-signal.SIGKILL
 finally:
  signal.alarm(0);signal.signal(signal.SIGALRM,old)
  if proc.poll()is None:proc.kill();proc.wait()
 log.write(json.dumps(dict(args=args,exit=proc.returncode,events=lines,trigger=point))+'\n');log.flush();return lines

# Each backend/codec restores through both the original base and a checkpoint.
for algo in ['HNSW','NSG','NSSG','VAMANA','CAGRA']:
 for kind in ['exact','int8','pca','pq','local']:
  d=prepare('normal-'+algo+'-'+kind,algo,kind);expected=reference(d,'add',algo,kind);call(algo,kind,d,'mutate','add');size=(d/'updates.wal').stat().st_size
  a=recover(d,[expected],algo,kind);b=recover(d,[expected],algo,kind,True);recover(d,[expected],algo,kind,True);assert size==(d/'updates.wal').stat().st_size
  cases.append(dict(case=d.name,status='pass',replay_ms=a['recovery_ms'],checkpoint_replay_ms=b['recovery_ms'],wal_bytes=size,idempotent=True))
print('25 backend/codec WAL recovery combinations passed',flush=True)

# Same recovery layer, all five graph backends, representative int8 representation.
points=['before_append','after_partial_record','after_record_write','after_log_sync','after_publish']
for algo in ['HNSW','NSG','NSSG','VAMANA','CAGRA']:
 for op in ['add','erase','reset']:
  for point in points:
   d=prepare('crash-'+algo+'-'+op+'-'+point,algo,'int8');before=(d/'baseline.bin').read_bytes();after=reference(d,op,algo,'int8');events=crash(d,algo,'int8',op,point)
   allowed=[before]if point in ['before_append','after_partial_record']else[before,after]if point=='after_record_write'else[after]
   stats=recover(d,allowed,algo,'int8',True);actual=(d/'recovered.bin').read_bytes();recover(d,[actual],algo,'int8',True)
   cases.append(dict(case=d.name,status='pass',trigger=point,events=events,recovery_ms=stats['recovery_ms'],generation=stats['generation'],wal_sequence=stats['wal_sequence'],query_and_live_ids_equal=True,manual_intervention=False))
print('75 controlled SIGKILL update interruption cases passed',flush=True)

for point in ['snapshot_after_write','snapshot_after_sync','snapshot_after_publish','snapshot_after_dirsync','metadata_after_write','metadata_before_switch','metadata_after_switch','metadata_after_dirsync']:
 d=prepare('checkpoint-'+point);expected=reference(d,'add');events=crash(d,'HNSW','exact','checkpoint',point);stats=recover(d,[expected],checkpoint=True)
 cases.append(dict(case=d.name,status='pass',trigger=point,events=events,recovery_ms=stats['recovery_ms'],generation=stats['generation'],manual_intervention=False))
print('8 checkpoint publication interruption cases passed',flush=True)

# Exhaustive boundary categories of a truncated last batch (never partial visibility).
source=prepare('tail-source');baseline=(source/'baseline.bin').read_bytes();base_bytes=(source/'updates.wal').read_bytes();call('HNSW','exact',source,'mutate','add');full=(source/'updates.wal').read_bytes();extra=len(full)-len(base_bytes)
for amount in [0,1,20,31,32,39,40,41,100,extra-1]:
 d=run/('tail-'+str(amount));shutil.copytree(source,d);(d/'updates.wal').write_bytes(full[:len(base_bytes)+amount]);stats=recover(d,[baseline]);assert(d/'updates.wal').read_bytes()==base_bytes
 call('HNSW','exact',d,'mutate','add');expected=reference(d,'add');recover(d,[expected]);cases.append(dict(case=d.name,status='pass',tail_bytes=amount,recovery_ms=stats['recovery_ms'],append_after_recovery=True))

# Complete record corruption must fail closed, not silently discard acknowledged data.
for offset,name in [(56+16,'header'),(96,'payload'),(len(full)-1,'last-payload')]:
 d=run/('corruption-'+name);shutil.copytree(source,d);bad=bytearray(full);bad[offset]^=1;(d/'updates.wal').write_bytes(bad);call('HNSW','exact',d,'recover',ok=False);assert(d/'updates.wal').read_bytes()==bad;cases.append(dict(case=d.name,status='pass',expected='explicit error; original WAL preserved',manual_intervention=True))

# Newest metadata or snapshot damaged => old generation plus WAL restores all updates.
for target in ['metadata','snapshot']:
 d=prepare('fallback-'+target);expected=reference(d,'add');call('HNSW','exact',d,'mutate','checkpoint');meta=d/'checkpoints/checkpoint.0.meta'
 damaged=meta if target=='metadata'else d/'checkpoints'/meta.read_bytes()[16:144].split(b'\0')[0].decode()
 raw=bytearray(damaged.read_bytes());raw[0]^=1;damaged.write_bytes(raw);stats=recover(d,[expected],checkpoint=True);assert stats['generation']==1 and stats['fallback_warnings']==1
 cases.append(dict(case=d.name,status='pass',generation=stats['generation'],fallback=True,recovery_ms=stats['recovery_ms']))

# Missing/wrong WAL must not be replaced with a new empty journal.
d=prepare('missing-wal');(d/'updates.wal').rename(d/'updates.wal.saved');call('HNSW','exact',d,'recover-checkpoint',ok=False);assert not(d/'updates.wal').exists();cases.append(dict(case=d.name,status='pass',expected='reject missing journal'))
d=prepare('wrong-wal');other=prepare('other-journal');shutil.copy2(other/'updates.wal',d/'updates.wal');call('HNSW','exact',d,'recover-checkpoint',ok=False);cases.append(dict(case=d.name,status='pass',expected='reject wrong journal identity'))
# Same shape, different graph must fail fingerprint validation.
d=prepare('wrong-base');call('NSG','exact',d,'recover',ok=False);cases.append(dict(case=d.name,status='pass',expected='reject mismatched base'))

# Two processes cannot append/recover the same WAL concurrently.
d=prepare('writer-lock');proc=subprocess.Popen(command('HNSW','exact',d,'hold'),stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
try:
 assert proc.stdout.readline().startswith('STOP locked');call('HNSW','exact',d,'recover',ok=False)
finally:proc.kill();proc.wait()
recover(d,[(d/'baseline.bin').read_bytes()]);cases.append(dict(case=d.name,status='pass',exclusive_writer=True))

# Validation failure is not logged; ambiguous I/O failure poisons the writer until recovery.
d=prepare('write-error');expected=reference(d,'add');call('HNSW','exact',d,'errors');assert(d/'recovered.bin').read_bytes()==expected;cases.append(dict(case=d.name,status='pass',failed_writer_blocked=True))
d=run/'capacity';d.mkdir();call('HNSW','exact',d,'capacity');cases.append(dict(case=d.name,status='pass',capacity_refusal=True))
d=prepare('concurrent');call('HNSW','exact',d,'concurrent');recover(d,[(d/'concurrent.bin').read_bytes()],checkpoint=True);cases.append(dict(case=d.name,status='pass',concurrent_query_update_checkpoint=True))

# Current dynamic-v2 snapshots remain readable after introducing WAL-v3 metadata.
legacy_v2=0
for folder in [fixtures/'legacy/v2']+sorted((p/'results').glob('dynamic-*')):
 snaps=[x for x in folder.glob('*.hypervec')if '.'not in x.stem]
 if len(snaps)!=25:continue
 import struct
 if struct.unpack_from('<I',snaps[0].read_bytes(),37)[0]!=2:continue
 for snap in snaps:
  out=run/(snap.stem+'.v2-reloaded');subprocess.run([str(exe.parent/'edge_reload'),str(snap),str(fixtures/'queries.fvecs'),str(out)],check=True,env=env);import numpy as np
  actual=out.read_bytes();expected=snap.with_suffix('.bin').read_bytes();assert len(actual)==len(expected)==8*10*12
  np.testing.assert_array_equal(np.frombuffer(actual[:640],'<i8'),np.frombuffer(expected[:640],'<i8'))
  np.testing.assert_allclose(np.frombuffer(actual[640:],'<f4'),np.frombuffer(expected[640:],'<f4'),rtol=3e-5,atol=5e-4);legacy_v2+=1
 break
assert legacy_v2==25
manifest={str(x.relative_to(p)):hashlib.sha256(x.read_bytes()).hexdigest()for x in p.glob('*.cpp')}
summary={'status':'pass','case_count':len(cases),'cases':cases,'legacy_v2_count':legacy_v2,'platform':platform.platform(),'python':sys.version,'source_sha256':manifest,'fault_model':'controlled SIGKILL, truncated tail, checksum corruption; NOT physical power cut','contract_mapping':['3.5.12 (PDF504 / printed500)','3.6.3 (PDF507 / printed503)']}
(run/'summary.json').write_text(json.dumps(summary,indent=2));(p/'latest_wal_results.txt').write_text(str(run)+'\n');print('WAL ALL',len(cases),'CASES PASSED; v2 archives',legacy_v2,run,flush=True)
