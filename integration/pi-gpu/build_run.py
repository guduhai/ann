from pathlib import Path
import subprocess,os,json
p=Path(__file__).resolve().parent
b=p/'build';b.mkdir(exist_ok=True)
env=os.environ.copy()
env['LD_LIBRARY_PATH']=str(p/'deps/usr/lib/aarch64-linux-gnu')
env['VK_ICD_FILENAMES']=str(p/'deps/usr/share/vulkan/icd.d/broadcom_icd.json')
records=[]
def call(args,name):
 r=subprocess.run(list(map(str,args)),cwd=p,env=env,capture_output=True,text=True)
 (b/name).write_text(r.stdout+r.stderr)
 records.append(dict(args=list(map(str,args)),exit=r.returncode))
 (b/'commands.json').write_text(json.dumps(records,indent=2))
 if r.returncode:raise RuntimeError(r.stdout+r.stderr)
 return r.stdout
call([p/'deps/usr/bin/glslangValidator','-V','distance.comp','-o','build/distance.spv'],'shader-build.txt')
call(['g++','-O3','-std=c++17','-ffp-contract=off','-I','deps/usr/include','main.cpp','-L','deps/usr/lib/aarch64-linux-gnu','-lvulkan','-Wl,-rpath,$ORIGIN/../deps/usr/lib/aarch64-linux-gnu','-o','build/pi_gpu_bench'],'host-build.txt')
result=call([b/'pi_gpu_bench',b/'distance.spv'],'repeat.txt')
if '# hardware_gpu=YES correctness=PASS' not in result:raise RuntimeError('hardware GPU validation failed')
print(result)
