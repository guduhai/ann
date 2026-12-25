"""Prepare the four no-rerank representations using the unchanged shared codecs.

Training uses the original HNSW internal vector order, as in the size study.
Write both internal-ID codes and original-dataset-ID codes for the other graphs.
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ann_quantization import make_codec, save_codec
from hnsw_graph import HnswGraph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dimension', type=int, default=128)
    parser.add_argument('--pq-m', type=int, help='PQ subspaces, defaults to D/2 for even D')
    parser.add_argument('--pca-components', type=int, help='defaults to min(80, D)')
    args = parser.parse_args()
    d = args.dimension
    m = args.pq_m if args.pq_m is not None else (d // 2 if d % 2 == 0 else 0)
    p = args.pca_components if args.pca_components is not None else min(80, d)
    if not 1 <= d <= 65536 or not 1 <= p <= d:
        parser.error('Expected 1 <= PCA components <= dimension <= 65536')
    if m <= 0 or d % m:
        parser.error('Specify a positive --pq-m dividing dimension')
    if args.output.exists():
        parser.error('Use a new output directory; existing prepared models will not be overwritten.')
    graph = HnswGraph(args.index, dimension=d)
    if graph.count < 256:
        parser.error('Expected at least 256 vectors.')
    labels = graph.labels.astype(np.int64)
    if not np.array_equal(np.sort(labels), np.arange(graph.count)):
        raise ValueError('Graph labels must be a permutation of original dataset IDs.')
    with args.index.open('rb') as stream:
        graph_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    plans = [('int8','int8',100000,{}), (f'pq{m}','pq',8192,{'subspaces':m,'centroids':256,'iterations':10}),
             (f'pca{p}','pca',30000,{'components':p}), ('local','local',20000,{})]
    args.output.mkdir(parents=True)
    for name,kind,sample_count,options in plans:
        codec = make_codec(kind,d,**options)
        sample_count = min(sample_count, graph.count)
        ids = np.linspace(0,graph.count-1,sample_count,dtype=np.int32)
        codec.fit(np.asarray(graph.vectors[ids]))
        directory = args.output/name
        save_codec(codec,directory)
        internal_dir=args.output/'hnsw-order'/name
        internal_dir.mkdir(parents=True)
        shape=(graph.count,)+codec.code_shape()
        ordered=np.lib.format.open_memmap(directory/'codes.npy',mode='w+',dtype=codec.code_dtype(),shape=shape)
        internal=np.lib.format.open_memmap(internal_dir/'codes.npy',mode='w+',dtype=codec.code_dtype(),shape=shape)
        for start in range(0,graph.count,8192):
            end=min(start+8192,graph.count)
            batch=codec.encode(np.asarray(graph.vectors[start:end]))
            internal[start:end]=batch
            ordered[labels[start:end]]=batch
        ordered.flush();internal.flush()
        native=directory/'native';native.mkdir()
        for key,array in codec.arrays().items():
            np.asarray(array,dtype='<f4',order='C').tofile(native/(key+'.bin'))
        print(json.dumps({'name':name,'training_graph_sha256':graph_hash,'sample_count':sample_count,
                          'config':codec.config(),'bytes':int(ordered.nbytes),'rerank':False}),flush=True)
        del ordered,internal


if __name__ == '__main__':
    main()
