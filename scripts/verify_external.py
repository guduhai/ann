
from pathlib import Path
import argparse,subprocess,json,os,time,struct
a=argparse.ArgumentParser();a.add_argument('--build',required=True,type=Path);a.add_argument('--fixtures',required=True,type=Path);a.add_argument('--output',required=True,type=Path)
args=a.parse_args();b=args.build.resolve();f=args.fixtures.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');records=[]
q=f/'queries.fvecs';raw=q.read_bytes();base=(f/'base.fvecs').read_bytes()
additions=out/'additions.fvecs';additions.write_bytes(raw+base[:4*129*4])
def call(exe,*values):
 cmd=[str(b/exe),*map(str,values)];v=subprocess.run(cmd,capture_output=True,text=True,env=env)
 records.append(dict(args=cmd,exit=v.returncode,stdout=v.stdout,stderr=v.stderr))
 (out/'commands.json').write_text(json.dumps(records,indent=2))
 if v.returncode:raise RuntimeError(v.stdout+v.stderr)
for algorithm in ['HNSW','NSG','NSSG','VAMANA','CAGRA']:
 for kind,size in [('exact',0),('int8',128),('pca',80),('pq',64),('local',129)]:
  stem=algorithm+'-'+kind;graph=f/(algorithm+('.compact' if algorithm=='HNSW' and kind!='exact' else '.graph'));x=f/('base.fbin' if algorithm=='VAMANA' else 'base.fvecs')
  dest=out/stem;call('edge_verify_dynamic',algorithm,kind,graph,x,f/kind,f/kind,320,size,q,additions,dest)
  call('edge_reload',str(dest)+'.hypervec',q,str(dest)+'.reloaded')
  if Path(str(dest)+'.reloaded').read_bytes()!=Path(str(dest)+'.bin').read_bytes():raise RuntimeError('Reload mismatch '+stem)
  case=out/('wal-'+stem);case.mkdir()
  call('edge_wal_driver',algorithm,kind,f,case,'prepare','none','none')
  call('edge_wal_driver',algorithm,kind,f,case,'reference','add','none')
  call('edge_wal_driver',algorithm,kind,f,case,'mutate','add','none')
  for mode in ['recover','recover-checkpoint']:
   call('edge_wal_driver',algorithm,kind,f,case,mode,'none','none')
   if (case/'recovered.bin').read_bytes()!=(case/'reference-add.bin').read_bytes():raise RuntimeError('WAL mismatch '+stem)
(out/'summary.json').write_text(json.dumps(dict(dynamic=25,wal=25,pass_all=True),indent=2))
print('PASS dynamic 25 + checkpoint/base WAL 25')
