from pathlib import Path
import argparse
import sys,struct,subprocess,json,hashlib
import numpy as np
import hnswlib
root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root));sys.path.insert(0,str(root/'HNSW/src'))
from ann_quantization.codecs import SymmetricInt8,PCA,ProductQuantization,LocalAdaptiveInt8
from export_compact_graph import export
parser=argparse.ArgumentParser()
parser.add_argument('--output',type=Path,default=root/'integration/fixtures')
parser.add_argument('--dimension',type=int,default=128)
parser.add_argument('--pq-m',type=int)
args=parser.parse_args()
d=args.dimension
m=args.pq_m if args.pq_m is not None else d//2
if d<=0 or m<=0 or d%m:parser.error('specify a positive PQ size dividing dimension')
out=args.output;out.mkdir(exist_ok=False)
rng=np.random.default_rng(892);n=320;x=rng.normal(size=(n,d)).astype('float32');q=rng.normal(size=(8,d)).astype('float32')
def fvec(path,a):
 with path.open('wb')as f:
  for row in a:f.write(struct.pack('<I',d));f.write(row.tobytes())
fvec(out/'base.fvecs',x);fvec(out/'queries.fvecs',q)
for i in range(len(q)):fvec(out/f'q{i}.fvecs',q[i:i+1])
with (out/'base.fbin').open('wb')as f:f.write(struct.pack('<II',n,d));f.write(x.tobytes())
for i in range(len(q)):
 with (out/f'q{i}.fbin').open('wb')as f:f.write(struct.pack('<II',1,d));f.write(q[i].tobytes())
truth=np.argsort(((x[None]-q[:,None])**2).sum(2),axis=1)[:,:10].astype('<u4')
for i in range(len(q)):
 with(out/f't{i}.ivecs').open('wb')as f:f.write(struct.pack('<I',10));f.write(truth[i].tobytes())
# Deterministic connected fixture graph, not a performance/quality benchmark.
dist=((x[:,None]-x[None])**2).sum(2);np.fill_diagonal(dist,np.inf)
neighbors=np.argsort(dist,axis=1)[:,:30]
rows=[]
for i in range(n):rows.append(list(dict.fromkeys([(i+1)%n,(i+n-1)%n]+neighbors[i].tolist())))
width=max(map(len,rows));payload=b''.join(struct.pack('<I',len(row))+np.array(row,dtype='<u4').tobytes()for row in rows)
(out/'NSG.graph').write_bytes(struct.pack('<II',width,0)+payload)
(out/'CAGRA.graph').write_bytes((out/'NSG.graph').read_bytes())
(out/'NSSG.graph').write_bytes(struct.pack('<IIII',width,2,0,17)+payload)
(out/'VAMANA.graph').write_bytes(struct.pack('<QIIQ',24+len(payload),width,0,0)+payload)
h=hnswlib.Index(space='l2',dim=d);h.init_index(max_elements=n,ef_construction=100,M=16,random_seed=42);h.add_items(x,np.arange(n),num_threads=1);h.save_index(str(out/'HNSW.graph'))
export(out/'HNSW.graph',out/'HNSW.compact',hashlib.sha256((out/'HNSW.graph').read_bytes()).hexdigest(), dimension=d)
# Sequential insertion guarantees internal codec order equals dataset ID; verify via binary labels.
from export_compact_graph import HEADER
raw=(out/'HNSW.graph').read_bytes();header=HEADER.unpack(raw[:HEADER.size]);stride,label=header[3:5]
assert [struct.unpack_from('<Q',raw,HEADER.size+i*stride+label)[0]for i in range(n)]==list(range(n))
for kind,codec in [('int8',SymmetricInt8(d)),('pca',PCA(d,min(80,d))),('pq',ProductQuantization(d,m,iterations=2)),('local',LocalAdaptiveInt8(d,32,iterations=2))]:
 folder=out/kind;folder.mkdir();codec.fit(x);codes=codec.encode(x);np.save(folder/'codes.npy',codes)
 for name,array in codec.arrays().items():np.asarray(array,dtype='<f4',order='C').tofile(folder/(name+'.bin'))
 np.save(folder/'expected_distances.npy',np.stack([codec.distances(codec.query_state(z),codes)for z in q]))
np.save(out/'exact_distances.npy',((q[:,None]-x[None])**2).sum(2))
(out/'description.json').write_text(json.dumps({'n':n,'d':d,'pq_m':m,'queries':len(q),'seed':892,'graph':'connected synthetic test fixture; not benchmark','ann_commit':'17328aa94b0c9a4b4ad4a8d6ac504b19b5da1d3f'},indent=2))
print('fixtures ready',out)
