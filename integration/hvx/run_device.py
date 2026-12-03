from pathlib import Path
import subprocess, json, argparse, shlex
p=Path(__file__).resolve().parent
b=p/'build'
parser=argparse.ArgumentParser();parser.add_argument('--serial',required=True);parser.add_argument('--device-dir',default='/data/local/tmp/ann-edge-hvx');args=parser.parse_args()
serial=args.serial
device=args.device_dir
if not device.startswith('/') or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/._-' for c in device):raise SystemExit('Invalid device directory')
def adb(*args):return subprocess.run(['adb','-s',serial,*args],check=True,capture_output=True,text=True).stdout
adb('shell','mkdir','-p',device)
for name in ['edge_hvx_bench','libedge_hvx_skel.so']:adb('push',str(b/name),device+'/')
adb('shell','chmod','755',device+'/edge_hvx_bench')
records=[]
for i in range(1,2):
 r=subprocess.run(['adb','-s',serial,'shell',f'cd {device} && ADSP_LIBRARY_PATH={device} LD_LIBRARY_PATH=/vendor/lib64 ./edge_hvx_bench'],capture_output=True,text=True)
 # Distinct filenames preserve the initial measurement evidence.
 (b/f'repeat{i}.txt').write_text(r.stdout)
 (b/f'repeat{i}.stderr.txt').write_text(r.stderr)
 records.append(dict(run=i,exit=r.returncode,correctness_pass='# correctness=PASS' in r.stdout))
 (b/'repeat-status.json').write_text(json.dumps(records,indent=2))
 if r.returncode or not records[-1]['correctness_pass']:raise RuntimeError(f'Run {i} failed')
print(json.dumps(records,indent=2))
