#!/usr/bin/env bash
# One-time environment setup on NYU HPC (Singularity + overlay + conda), run from the repository root:
#     PDE_SIF=/share/apps/images/<cuda image>.sif bash scripts/slurm/setup_env.sh
# Pick the image with:  ls /share/apps/images    (any recent cuda 12 "devel" or "runtime" Ubuntu image)
# and the overlay template with:  ls /share/apps/overlay-fs-ext3
set -euo pipefail
source scripts/slurm/env.sh
[ -n "$PDE_SIF" ] || { echo "set PDE_SIF to a Singularity image from /share/apps/images"; exit 1; }
TEMPLATE="${TEMPLATE:-/share/apps/overlay-fs-ext3/overlay-15GB-500K.ext3.gz}"
mkdir -p "$(dirname "$PDE_OVERLAY")" "$HF_HOME"
if [ ! -f "$PDE_OVERLAY" ]; then
  cp "$TEMPLATE" "$PDE_OVERLAY.gz"
  gunzip "$PDE_OVERLAY.gz"
fi
# download the conda installer on the host (the container image may have neither wget nor curl)
MF="$(dirname "$PDE_OVERLAY")/Miniforge3-Linux-x86_64.sh"
[ -s "$MF" ] || curl -fL -o "$MF" https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
export MF
singularity exec --overlay "${PDE_OVERLAY}:rw" "$PDE_SIF" /bin/bash -c '
  set -e
  if [ ! -d /ext3/miniforge3 ]; then
    bash "$MF" -b -p /ext3/miniforge3
    printf "%s\n" "source /ext3/miniforge3/etc/profile.d/conda.sh" "export PATH=/ext3/miniforge3/bin:\$PATH" > /ext3/env.sh
  fi
  source /ext3/env.sh
  pip install -q -r requirements.txt
  pip install -q -e .
  python -c "import torch, transformers; print(\"torch\", torch.__version__, \"transformers\", transformers.__version__)"
'
echo "environment ready: $PDE_OVERLAY"
echo "add these lines to ~/.bashrc so every job finds it:"
echo "  export PDE_SIF=$PDE_SIF"
echo "  export PDE_OVERLAY=$PDE_OVERLAY"
