
from pathlib import Path
import argparse,subprocess
a=argparse.ArgumentParser()
a.add_argument('--hypervector-root',required=True,type=Path)
a.add_argument('--hypervector-library',type=Path,help='Use an existing customer library instead of building upstream')
a.add_argument('--build-dir',type=Path)
a.add_argument('--boost-include',type=Path)
a.add_argument('--jobs',default=3,type=int)
args=a.parse_args();root=Path(__file__).resolve().parents[1]
b=(args.build_dir or root/'artifacts/build/native').resolve();hv=args.hypervector_root.resolve()
def call(cmd):subprocess.run(list(map(str,cmd)),check=True)
lib=args.hypervector_library
if lib is None:
 upstream=b/'hypervector'
 cmd=['cmake','-S',hv,'-B',upstream,'-DCMAKE_BUILD_TYPE=Release','-DBUILD_TESTING=OFF','-DHYPERVEC_ENABLE_BM25_ANALYZER=OFF']
 if args.boost_include:cmd.append('-DCMAKE_CXX_FLAGS=-I'+str(args.boost_include.resolve()))
 call(cmd);call(['cmake','--build',upstream,'-j',args.jobs]);lib=upstream/'src/libhypervec.a'
cmd=['cmake','-S',root/'integration','-B',b/'adapter','-DCMAKE_BUILD_TYPE=Release','-DHYPERVECTOR_ROOT='+str(hv),'-DHYPERVECTOR_LIBRARY='+str(lib.resolve())]
if args.boost_include:cmd.append('-DEDGE_BOOST_INCLUDE_DIR='+str(args.boost_include.resolve()))
call(cmd);call(['cmake','--build',b/'adapter','-j',args.jobs])
print('External adapter:',b/'adapter/libann_edge.a')
