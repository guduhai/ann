from pathlib import Path
import subprocess
p=Path(__file__).resolve().parent
(p/'packages').mkdir(exist_ok=True);(p/'deps').mkdir(exist_ok=True)
packages=['mesa-vulkan-drivers','libvulkan1','libvulkan-dev','glslang-tools','libx11-xcb1','libxcb-dri3-0','libxcb-present0','libxcb-xfixes0','libxcb-sync1','libxcb-randr0','libxcb-shm0','libxshmfence1','libwayland-client0']
subprocess.run(['apt-get','download',*packages],cwd=p/'packages',check=True)
for f in (p/'packages').glob('*.deb'):subprocess.run(['dpkg-deb','-x',str(f),str(p/'deps')],check=True)
