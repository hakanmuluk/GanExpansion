#!/usr/bin/env bash
set -euo pipefail
checkout=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
root=${GANEXPANSION_LATENT_ROOT:-"$checkout/data/latent_sensitivity/replay"}
root=$(cd "$root" && pwd)
cd "$root/repo"
source .venv/bin/activate
export PYTHONPATH="$root/repo:$checkout" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl __EGL_VENDOR_LIBRARY_FILENAMES="$root/10_nvidia.json"
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
test -f "$root/BOOTSTRAP_READY"
domain="$1";workers="$2";mode="$3";shift 3
if [ "$mode" = preflight ]; then
 python -m latent_analysis.preflight --repo "$root/repo" --inputs "$root/inputs" --out "$root/preflight.json"
else
 plan="$root/plan.json";out="$root/runs/initial"
 if [ "$mode" = interpolation ]; then plan="$root/interpolation_${domain}_plan.json";out="$root/runs/interpolation";fi
 python -u -m latent_analysis.run --domain "$domain" --workers "$workers" --repo "$root/repo" --inputs "$root/inputs" --plan "$plan" --out "$out" --stage "$mode" "$@"
fi
