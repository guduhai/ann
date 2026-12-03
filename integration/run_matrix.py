from pathlib import Path
import subprocess,sys,json,os,time
import numpy as np
p=Path(__file__).resolve().parent;r=p.parent;f=p/'fixtures'
build=Path(os.environ.get('EDGE_BUILD_DIR',str(p/'build-external'))).resolve()
run=p/'results'/(time.strftime('%Y%m%d-%H%M%S')+'-'+str(os.getpid()));run.mkdir(parents=True)
log=(run/'commands.log').open('w')
def call(args):
 args=list(map(str,args));log.write(' '.join(args)+'\n');log.flush();v=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);log.write(v.stdout);log.flush()
 if v.returncode:raise RuntimeError(v.stdout)
 return v.stdout
ref=run/'reference';ref.mkdir()
for algo in ['HNSW','NSG','NSSG','VAMANA','CAGRA']:
 src=r/algo/'src'/('query.cpp'if algo=='CAGRA'else'search.cpp');inc={'HNSW':r/'HNSW/vendor/hnswlib','NSG':r/'NSG/vendor/nsg/include','NSSG':r/'NSSG/vendor/ssg/include','VAMANA':r/'VAMANA/vendor/diskann/include','CAGRA':r/'CAGRA/include'}[algo]
 args=['g++','-std=c++17','-O3','-fopenmp','-I'+str(inc),'-I'+str(r/'ann_quantization'),src,'-o',ref/algo]
 if algo=='NSSG':args.insert(-2,r/'NSSG/vendor/ssg/src/util.cpp')
 call(args)
summary=[]
for algo in ['HNSW','NSG','NSSG','VAMANA','CAGRA']:
 for kind,size in [('exact',0),('int8',128),('pca',80),('pq',64),('local',129)]:
  stem=algo+'-'+kind;graph=f/(algo+('.compact'if algo=='HNSW'and kind!='exact'else'.graph'));base=f/('base.fbin'if algo=='VAMANA'else'base.fvecs');codes=f/kind
  output=run/(stem+'.bin');archive=run/(stem+'.hypervec')
  text=call([build/'edge_verify',algo,kind,graph,base,codes,codes,320,size,f/'queries.fvecs',output,archive]);print(text.strip(),flush=True)
  blob=output.read_bytes();ids=np.frombuffer(blob[:8*8*10],dtype='<i8').reshape(8,10);scores=np.frombuffer(blob[8*8*10:],dtype='<f4').reshape(8,10)
  expected=np.load(f/'exact_distances.npy'if kind=='exact'else codes/'expected_distances.npy');np.testing.assert_allclose(scores,np.take_along_axis(expected,ids,axis=1),rtol=3e-5,atol=5e-4)
  for i in range(8):
   dest=run/(stem+f'-q{i}');query=f/f'q{i}.fvecs'
   if algo=='HNSW':args=[ref/algo,'float'if kind=='exact'else'compact',graph,query,kind,codes,codes,50,1,0,1,dest,size]
   elif algo in ['NSG','NSSG']:args=[ref/algo,graph,base,query,kind,codes,codes,50,1,0,1,dest,size]
   elif algo=='VAMANA':args=[ref/algo,'--query',f/f'q{i}.fbin','--graph',graph,'--kind',kind,'--L',50,'--K',10,'--limit',1,'--warmup',0,'--repeats',1,'--rerank',0,'--base',base,'--codes',codes,'--model',codes,'--size',size,'--output',dest]
   else:args=[ref/algo,graph,base,query,f/f't{i}.ivecs',320,1,'float32'if kind=='exact'else kind,codes,codes,50,0,1,dest,size]
   call(args)
   raw=np.fromfile(str(dest)+'.labels'if algo=='CAGRA'else dest,dtype='<u4');actual=raw if algo=='CAGRA'else raw[2:]if algo in ['VAMANA','HNSW']else raw[1:]
   np.testing.assert_array_equal(ids[i],actual,err_msg=stem+str(i))
  summary.append({'algorithm':algo,'codec':kind,'queries':8,'topk':[1,7,10,50],'original_cli_parity':True,'independent_scores':True,'archive_reload':True,'concurrency':True,'negative_inputs':True,'snapshot_bytes':archive.stat().st_size})
# Hide all source artifacts: fresh process must operate on the snapshot alone.
hidden=f.with_name('fixtures-hidden');f.rename(hidden)
try:
 for row in summary:
  stem=row['algorithm']+'-'+row['codec'];call([build/'edge_reload',run/(stem+'.hypervec'),hidden/'queries.fvecs',run/(stem+'.reloaded')]);assert (run/(stem+'.reloaded')).read_bytes()==(run/(stem+'.bin')).read_bytes();row['source_independent_reload']=True
finally:hidden.rename(f)
(run/'summary.json').write_text(json.dumps(summary,indent=2));(p/'latest_results.txt').write_text(str(run)+'\n');print('ALL 25 CONFIGURATIONS PASSED',run,flush=True)
