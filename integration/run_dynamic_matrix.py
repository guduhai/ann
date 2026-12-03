from pathlib import Path
import subprocess,sys,json,os,time,struct
import numpy as np
p=Path(__file__).resolve().parent;f=p/'fixtures';sys.path.insert(0,str(p.parent))
from ann_quantization.codecs import ExactFloat,SymmetricInt8,PCA,ProductQuantization,LocalAdaptiveInt8
build=Path(os.environ.get('EDGE_BUILD_DIR',str(p/'build-external'))).resolve()
run=p/'results'/('dynamic-'+time.strftime('%Y%m%d-%H%M%S')+'-'+str(os.getpid()));run.mkdir(parents=True)
log=(run/'commands.log').open('w')
def call(args):
 args=list(map(str,args));log.write(' '.join(args)+'\n');log.flush();v=subprocess.run(args,capture_output=True,text=True);log.write(v.stdout+v.stderr);log.flush()
 if v.returncode:raise RuntimeError(v.stdout+v.stderr)
 return v.stdout
def fvec(path):return np.fromfile(path,dtype='<f4').reshape(-1,129)[:,1:].copy()
q=fvec(f/'queries.fvecs');x=np.concatenate([q,fvec(f/'base.fvecs')[:4]])
with (run/'additions.fvecs').open('wb')as fp:
 for row in x:fp.write(struct.pack('<I',128));fp.write(row.astype('<f4').tobytes())
def output(path,n,k):
 b=path.read_bytes();assert len(b)==n*k*12;return np.frombuffer(b[:n*k*8],'<i8').reshape(n,k),np.frombuffer(b[n*k*8:],'<f4').reshape(n,k)
removed=set(range(10))|{1001,1005,1009};summary=[]
for algo in ['HNSW','NSG','NSSG','VAMANA','CAGRA']:
 for kind,size in [('exact',0),('int8',128),('pca',80),('pq',64),('local',129)]:
  stem=algo+'-'+kind;dest=run/stem;graph=f/(algo+('.compact'if algo=='HNSW'and kind!='exact'else'.graph'));base=f/('base.fbin'if algo=='VAMANA'else'base.fvecs')
  print(call([build/'edge_verify_dynamic',algo,kind,graph,base,f/kind,f/kind,320,size,f/'queries.fvecs',run/'additions.fvecs',dest]).strip(),flush=True)
  codec={'exact':lambda:ExactFloat(128),'int8':lambda:SymmetricInt8(128),'pca':lambda:PCA(128,80),'pq':lambda:ProductQuantization(128,64),'local':lambda:LocalAdaptiveInt8(128,32)}[kind]()
  shapes={'scale':(32,128)if kind=='local'else(128,),'centers':(32,128),'mean':(128,),'basis':(128,80),'codebooks':(64,256,2)}
  if kind!='exact':codec.restore({file.stem:np.fromfile(file,'<f4').reshape(shapes[file.stem]) for file in (f/kind).glob('*.bin')})
  codes=codec.encode(x);actual=(run/(stem+'.codes')).read_bytes()
  if kind=='pca':np.testing.assert_allclose(np.frombuffer(actual,'<f4').reshape(codes.shape),codes,rtol=2e-5,atol=2e-5)
  else:assert actual==codes.tobytes(),stem+' native encoding differs from Python'
  delta_scores=np.stack([codec.distances(codec.query_state(z),codes)for z in q])
  base_ids,base_scores=output(run/(stem+'.base-candidates'),len(q),50)
  ids,scores=output(run/(stem+'.bin'),len(q),10)
  filtered_ids,filtered_scores=output(run/(stem+'.filtered'),len(q),10)
  for i in range(len(q)):
   added=[(float(delta_scores[i,j]),1000+j)for j in range(12)if 1000+j not in removed]
   expected=sorted([(float(ds),int(id))for id,ds in zip(base_ids[i],base_scores[i])if id not in removed]+added)[:10]
   np.testing.assert_array_equal(ids[i],[id for ds,id in expected]);np.testing.assert_allclose(scores[i],[ds for ds,id in expected],rtol=3e-5,atol=5e-4)
   expected_added=sorted(added);np.testing.assert_array_equal(filtered_ids[i],[id for ds,id in expected_added]+[-1]);np.testing.assert_allclose(filtered_scores[i,:9],[ds for ds,id in expected_added],rtol=3e-5,atol=5e-4);assert np.isinf(filtered_scores[i,9])
  summary.append({'algorithm':algo,'codec':kind,'status':'pass','independent_encoding_and_scores':True,'live_after_updates':319,'batch_atomicity':True,'stable_ids':True,'capacity':True,'concurrency':True,'empty_reset_reload':True})
# Recover modified indexes with no access to original graph/model/codes.
hidden=f.with_name('fixtures-dynamic-hidden');f.rename(hidden)
try:
 for row in summary:
  stem=row['algorithm']+'-'+row['codec'];out=run/(stem+'.reloaded');call([build/'edge_reload',run/(stem+'.hypervec'),hidden/'queries.fvecs',out]);assert out.read_bytes()==(run/(stem+'.bin')).read_bytes();row['source_independent_reload']=True
finally:hidden.rename(f)
# Read the original v1 static archives produced before dynamic support.
legacy=[]
for folder in [f/'legacy/v1']+sorted((p/'results').glob('20*')):
 for snap in folder.glob('*.hypervec'):
  if len(legacy)==25:break
  if snap.stem in legacy:continue
  # Standard HyperVec header is 37 bytes in this fixed version; identify v1 body.
  raw=snap.read_bytes()
  if struct.unpack_from('<I',raw,37)[0]!=1:continue
  result=run/(snap.stem+'.legacy');call([build/'edge_reload',snap,f/'queries.fvecs',result]);actual_ids,actual_scores=output(result,len(q),10);old_ids,old_scores=output(snap.with_suffix('.bin'),len(q),10);np.testing.assert_array_equal(actual_ids,old_ids,err_msg=snap.stem);np.testing.assert_allclose(actual_scores,old_scores,rtol=3e-5,atol=5e-4,err_msg=snap.stem);legacy.append(snap.stem)
 if len(legacy)==25:break
assert len(legacy)==25,('missing legacy fixtures',len(legacy))
(run/'summary.json').write_text(json.dumps({'configurations':summary,'legacy_v1_archives':len(legacy)},indent=2));(p/'latest_dynamic_results.txt').write_text(str(run)+'\n');print('DYNAMIC 25/25 PASS; LEGACY 25/25 PASS',run,flush=True)
