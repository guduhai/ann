
from pathlib import Path
import subprocess,argparse,tarfile,json,hashlib,io
a=argparse.ArgumentParser();a.add_argument('--out',required=True,type=Path);args=a.parse_args()
r=Path(__file__).resolve().parents[1]
paths={r/x for x in subprocess.check_output(['git','-C',str(r),'ls-files'],text=True).splitlines()if(r/x).is_file()}
skip={'artifacts','results','backups','sdk','sdk-hardware','__pycache__','baseline','previous','deps','packages','test-results','reference'}
for sub in ['integration','scripts','docs','cmake','examples','ann_quantization']:
 for f in (r/sub).rglob('*'):
  rel=f.relative_to(r)
  if not f.is_file()or any(x.startswith('build')or x in skip or x.startswith('sdk-external') for x in rel.parts[:-1]):continue
  if f.suffix in ['.cpp','.h','.hpp','.py','.cmake','.md','.comp','.idl']or f.name=='CMakeLists.txt' or 'fixtures' in rel.parts:paths.add(f)
for n in ['CMakeLists.txt','DEPENDENCIES.json','.gitignore']:paths.add(r/n)
paths={f for f in paths if f.suffix not in ['.log','.a','.so','.o','.pyc']and not any(x in {'.git','artifacts'}for x in f.relative_to(r).parts)}
required=['scripts/build_external.py','scripts/build_android.py','scripts/package_external.py','cmake/AnnEdgeConfig.cmake','README.md','examples/hypervector_usage/main.cpp']
missing=[n for n in required if r/n not in paths]
if missing:raise SystemExit('Missing required source release files: '+str(missing))
manifest={str(f.relative_to(r)):hashlib.sha256(f.read_bytes()).hexdigest()for f in sorted(paths)}
out=args.out.resolve();out.parent.mkdir(parents=True,exist_ok=True)
with tarfile.open(out,'w:gz')as t:
 for f in sorted(paths):t.add(f,arcname='ann/'+str(f.relative_to(r)))
 data=json.dumps(manifest,indent=2).encode();info=tarfile.TarInfo('ann/SOURCE_MANIFEST.json');info.size=len(data);t.addfile(info,io.BytesIO(data))
(out.with_suffix(out.suffix+'.sha256')).write_text(hashlib.sha256(out.read_bytes()).hexdigest()+'  '+out.name+chr(10))
print(json.dumps(dict(source_files=len(paths),bytes=out.stat().st_size,path=str(out)),indent=2))
