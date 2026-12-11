#!/usr/bin/env bash
# One-command environment setup (no root, no container): Miniforge in ~/miniforge3, a conda env "pde" with
# Python 3.11, then PyTorch and the project requirements. Takes ~10 minutes; safe to re-run.
#     bash scripts/setup_env.sh
# Afterwards every new terminal only needs:  source scripts/slurm/env.sh   (activates the env automatically)
set -euo pipefail
cd "$(dirname "$0")/.."
MF="${PDE_CONDA:-$HOME/miniforge3}"
if [ ! -x "$MF/bin/conda" ]; then
  echo "installing Miniforge into $MF"
  curl -fsSL -o "$HOME/Miniforge3-Linux-x86_64.sh" \
    https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash "$HOME/Miniforge3-Linux-x86_64.sh" -b -p "$MF"
  rm -f "$HOME/Miniforge3-Linux-x86_64.sh"
fi
set +u
source "$MF/etc/profile.d/conda.sh"
if ! conda env list | awk '{print $1}' | grep -qx pde; then
  conda create -y -q -n pde python=3.11
fi
conda activate pde
set -u
pip install -q -U pip
pip install -q -r requirements.txt
pip install -q -e .
python - <<'PY'
import sys, torch, transformers
print("python", sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__)
print("CUDA available:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")
PY
echo "done. In every new terminal run:  source scripts/slurm/env.sh"
