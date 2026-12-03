
from pathlib import Path
import argparse,subprocess,urllib.request,tarfile,shutil,os
a=argparse.ArgumentParser()
a.add_argument('--ndk',required=True,type=Path);a.add_argument('--hypervector-root',required=True,type=Path);a.add_argument('--boost-include',required=True,type=Path)
a.add_argument('--adb-serial',required=True,help='Needed once to generate f2c target arithmetic configuration')
a.add_argument('--build-dir',type=Path);a.add_argument('--jobs',type=int,default=4)
args=a.parse_args();r=Path(__file__).resolve().parents[1];b=(args.build_dir or r/'artifacts/build/android').resolve();b.mkdir(parents=True,exist_ok=True)
ndk=args.ndk.resolve();hv=args.hypervector_root.resolve();tool=ndk/'build/cmake/android.toolchain.cmake'
compiler=ndk/'toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang'
omp=next((ndk/'toolchains/llvm/prebuilt/linux-x86_64/lib/clang').glob('*/lib/linux/aarch64/libomp.a'))
def call(cmd,**kw):return subprocess.run(list(map(str,cmd)),check=True,**kw)
common=['-DCMAKE_TOOLCHAIN_FILE='+str(tool),'-DANDROID_ABI=arm64-v8a','-DANDROID_PLATFORM=android-28','-DCMAKE_BUILD_TYPE=Release']
archive=b/'clapack.tgz';source=b/'clapack-3.2.1-CMAKE';mathbuild=b/'clapack-build'
if not source.exists():
 if not archive.exists():urllib.request.urlretrieve('https://www.netlib.org/clapack/clapack-3.2.1-CMAKE.tgz',archive)
 with tarfile.open(archive)as t:
  for member in t.getmembers():
   dest=(b/member.name).resolve()
   if b not in dest.parents:raise RuntimeError('unsafe dependency archive')
  t.extractall(b,filter='data')
for n in ['CMakeLists.txt','BLAS/CMakeLists.txt']:
 f=source/n;s=f.read_text()
 if 'if(BUILD_TESTING)' not in s:s=s.replace('add_subdirectory(TESTING)',chr(10).join(['if(BUILD_TESTING)','add_subdirectory(TESTING)','endif()']))
 f.write_text(s)
for n in ['INCLUDE/f2c.h','F2CLIBS/libf2c/f2c.h']:
 f=source/n;f.write_text(f.read_text().replace('typedef long int integer;','typedef int integer;').replace('typedef unsigned long int uinteger;','typedef unsigned int uinteger;').replace('typedef long int logical;','typedef int logical;'))
f=source/'F2CLIBS/libf2c/CMakeLists.txt';s=f.read_text()
if 'add_executable(arithchk' in s:
 start=s.index('add_executable(arithchk');end=s.index('set(OFILES',start);s=s[:start]+s[end:];f.write_text(s)
f=source/'F2CLIBS/libf2c/uninit.c';f.write_text(f.read_text().replace('#ifdef __linux__','#if defined(__linux__) && !defined(__ANDROID__)'))
f=source/'F2CLIBS/libf2c/sysdep1.h';f.write_text(f.read_text().replace('__off64_t','off64_t'))
arith=mathbuild/'F2CLIBS/libf2c/arith.h';arith.parent.mkdir(parents=True,exist_ok=True)
if not arith.exists():
 call([compiler,'-Wno-format-security','-DNO_FPINIT','-DNO_LONG_LONG',source/'F2CLIBS/libf2c/arithchk.c','-lm','-o',b/'arithchk'])
 device='/data/local/tmp/ann-integration/bin-external'
 call(['adb','-s',args.adb_serial,'shell','mkdir','-p',device]);call(['adb','-s',args.adb_serial,'push',b/'arithchk',device+'/'])
 with arith.open('w')as f:call(['adb','-s',args.adb_serial,'shell',device+'/arithchk'],stdout=f)
call(['cmake','-S',source,'-B',mathbuild,*common,'-DBUILD_TESTING=OFF','-DCMAKE_POSITION_INDEPENDENT_CODE=ON','-DCMAKE_C_FLAGS=-DNO_FPINIT -Wno-error=format-security -Wno-implicit-function-declaration -Wno-int-conversion -Wno-incompatible-pointer-types'])
call(['cmake','--build',mathbuild,'--target','blas','lapack','f2c','-j',args.jobs])
mathdir=b/'math';mathdir.mkdir(exist_ok=True)
for n in ['liblapack.a','libblas.a','libf2c.a']:shutil.copy2(next(mathbuild.rglob(n)),mathdir/n)
flags=[*common,'-DANDROID_STL=c++_static','-DCMAKE_MODULE_PATH='+str(r/'cmake/android-math'),'-DEDGE_ANDROID_MATH_ROOT='+str(mathdir),'-DOpenMP_CXX_FLAGS=-fopenmp','-DOpenMP_CXX_LIB_NAMES=omp','-DOpenMP_omp_LIBRARY='+str(omp)]
call(['cmake','-S',hv,'-B',b/'hypervector',*flags,'-DBUILD_TESTING=OFF','-DHYPERVEC_ENABLE_BM25_ANALYZER=OFF','-DCMAKE_CXX_FLAGS=-D_LIBCPP_ENABLE_CXX17_REMOVED_UNARY_BINARY_FUNCTION -ffunction-sections -fdata-sections'])
call(['cmake','--build',b/'hypervector','-j',args.jobs])
call(['cmake','-S',r/'integration','-B',b/'adapter',*flags,'-DHYPERVECTOR_ROOT='+str(hv),'-DHYPERVECTOR_LIBRARY='+str(b/'hypervector/src/libhypervec.a'),'-DEDGE_BOOST_INCLUDE_DIR='+str(args.boost_include.resolve())])
call(['cmake','--build',b/'adapter','-j',args.jobs])
