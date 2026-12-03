from pathlib import Path
import subprocess,json,os
p=Path(__file__).resolve().parent
sdk=Path(os.environ['HEXAGON_SDK_ROOT'])
tools=Path(os.environ.get('HEXAGON_TOOLS_ROOT',str(sdk/'tools/HEXAGON_Tools/19.0.04/Tools')));ndk=Path(os.environ['ANDROID_NDK_ROOT'])/'toolchains/llvm/prebuilt/linux-x86_64/bin'
b=p/'build';b.mkdir(exist_ok=True);log=[]
def call(args):
 args=list(map(str,args));v=subprocess.run(args,capture_output=True,text=True);log.append(dict(args=args,exit=v.returncode,stdout=v.stdout,stderr=v.stderr));(b/'commands.json').write_text(json.dumps(log,indent=2))
 if v.returncode:raise RuntimeError(v.stdout+v.stderr)
incs=[sdk/'incs',sdk/'incs/stddef',sdk/'ipc/fastrpc/incs',b]
call([sdk/'ipc/fastrpc/qaic/bin/qaic','-mdll','-o',b]+['-I'+str(x)for x in incs]+[p/'edge_hvx.idl'])
dsp_inc=incs+[sdk/'rtos/qurt/computev75/include',sdk/'rtos/qurt/computev75/include/qurt',sdk/'rtos/qurt/computev75/include/posix',sdk/'utils/examples']
objs=[]
for src in [p/'dsp.c',p/'version.c',b/'edge_hvx_skel.c']:
 obj=b/(src.stem+'.o');call([tools/'bin/hexagon-clang','-mv75','-mhvx','-mhvx-length=128B','-O3','-G0','-fPIC','-fno-vectorize','-fno-slp-vectorize','-ffp-contract=off']+['-I'+str(x)for x in dsp_inc]+['-c',src,'-o',obj]);objs.append(obj)
call([tools/'bin/hexagon-clang','-mv75','-G0','-fPIC','-shared','-Wl,-Bsymbolic','-Wl,--no-threads','-Wl,--wrap=malloc','-Wl,--wrap=calloc','-Wl,--wrap=free','-Wl,--wrap=memalign','-Wl,-soname,libedge_hvx_skel.so']+objs+['-lc','-o',b/'libedge_hvx_skel.so'])
call([ndk/'aarch64-linux-android28-clang','-O3','-fPIC']+['-I'+str(x)for x in incs]+['-c',b/'edge_hvx_stub.c','-o',b/'edge_hvx_stub.o'])
rpc=sdk/'ipc/fastrpc/remote/ship/android_aarch64/libcdsprpc.so'
call([ndk/'aarch64-linux-android28-clang++','-std=c++17','-O3','-fno-vectorize','-fno-slp-vectorize','-ffp-contract=off','-static-libstdc++']+['-I'+str(x)for x in incs+[sdk/'ipc/fastrpc/rpcmem/inc']]+[p/'host.cpp',b/'edge_hvx_stub.o',rpc,'-llog','-ldl','-o',b/'edge_hvx_bench'])
call([tools/'bin/hexagon-llvm-objdump','-d',b/'libedge_hvx_skel.so'])
(b/'dsp-disassembly.txt').write_text(log[-1]['stdout']);print('Built host + v75 DSP binaries',b)
