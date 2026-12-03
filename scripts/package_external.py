
from pathlib import Path
import argparse,shutil,json,hashlib
a=argparse.ArgumentParser()
a.add_argument('--library',required=True,type=Path)
a.add_argument('--out',required=True,type=Path)
args=a.parse_args();r=Path(__file__).resolve().parents[1];out=args.out.resolve()
if out.exists():raise SystemExit('Output must be a new directory; preserve previous releases')
(out/'include').mkdir(parents=True);(out/'lib').mkdir()
for n in ['edge_index.hpp','hypervec_edge.hpp','recovery_store.hpp']:shutil.copy2(r/'integration'/n,out/'include'/n)
shutil.copy2(r/'ann_quantization/hardware_distance.hpp',out/'include/hardware_distance.hpp')
shutil.copy2(args.library,out/'lib/libann_edge.a')
shutil.copy2(r/'cmake/AnnEdgeConfig.cmake',out/'AnnEdgeConfig.cmake')
shutil.copytree(r/'examples/hypervector_usage',out/'example')
# Packaged example uses imported adapter instead of source tree.
(out/'example/CMakeLists.txt').write_text('''cmake_minimum_required(VERSION 3.24)
project(customer_example LANGUAGES CXX)
include(${CMAKE_CURRENT_SOURCE_DIR}/../AnnEdgeConfig.cmake)
add_executable(customer_example main.cpp)
target_link_libraries(customer_example PRIVATE AnnEdge::Adapter)
''')
shutil.copy2(r/'docs/SDK_README.md',out/'README.md')
(out/'MANIFEST.json').write_text(json.dumps({str(f.relative_to(out)):hashlib.sha256(f.read_bytes()).hexdigest() for f in out.rglob('*')if f.is_file()},indent=2))
print(out)
