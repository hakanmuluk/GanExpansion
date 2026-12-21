#!/usr/bin/env bash
set -euo pipefail
checkout=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
root=${GANEXPANSION_LATENT_ROOT:-"$checkout/data/latent_sensitivity/replay"}
mkdir -p "$root"
cd "$root"
root=$(pwd)
commit=083c322e833ec4c952e9838be0eca592faf46c55
if [ ! -d repo/.git ]; then
 git init repo
 git -C repo remote add origin https://github.com/hakanmuluk/GanExpansion.git
 git -C repo fetch --depth=1 origin "$commit"
 git -C repo checkout --detach FETCH_HEAD
fi
cd repo
test "$(git rev-parse HEAD)" = "$commit"
uv venv --system-site-packages --python python3 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install --no-deps 'dm-control==1.0.44' 'ogbench==1.2.2'
uv pip install --no-deps 'stable-worldmodel @ git+https://github.com/galilai-group/stable-worldmodel.git@21446f1ede6d5284e981bd7b47f432b994e6d812'
uv pip install -e . --no-deps
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -c 'import json; print(json.dumps({"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}))' > "$root/10_nvidia.json"
export __EGL_VENDOR_LIBRARY_FILENAMES="$root/10_nvidia.json"
python - <<'PY'
import json
from pathlib import Path
from tworoom_rgb.fetch import fetch_asset,verify
import torch,mujoco
assert torch.cuda.is_available()
for catalog in ('rgb_cube/assets.json','tworoom_rgb/assets.json'):
 spec=json.loads(Path(catalog).read_text())
 for asset in spec['assets']:
  if catalog.startswith('rgb_cube'):
   if asset['name'] not in ('base.pt','waypoint.pt'): continue
   path=Path('models')/asset['name']
  else:
   if asset['name'] not in ('base.pt','waypoint.pt','keepout.pt','tworoom-256-confirmation.json'): continue
   path=Path(asset['path'])
  if path.exists():verify(path,asset)
  else:fetch_asset(f"{spec['download_root']}/{asset['name']}",path,asset)
  print('Verified released asset',path, flush=True)
from cube_addons.env import make_env
from cube.cube_gan.env import close_env
from visual_cube.render import Cameras
env=make_env(256);camera=Cameras(env,256,single_sample=True);camera.close();close_env(env)
from tworoom_rgb.environment import make_env
env=make_env();env.close()
print('Native simulators and GPU verified',torch.__version__,torch.cuda.get_device_name(0))
PY
touch "$root/BOOTSTRAP_READY"
