# Sourced by every script that runs Python on NYU HPC (and by hand in each new terminal):
#     source scripts/slurm/env.sh
# Activates the conda env "pde" created by scripts/setup_env.sh and sets the cache / memory variables.
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"                       # model checkpoints (~3.5 GB for the 9 used)
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"   # less fragmentation

if [ -f "${PDE_CONDA:-$HOME/miniforge3}/etc/profile.d/conda.sh" ]; then
  case $- in *u*) _pde_u=1; set +u ;; *) _pde_u=0 ;; esac   # conda's scripts are not "set -u" safe
  source "${PDE_CONDA:-$HOME/miniforge3}/etc/profile.d/conda.sh"
  conda activate pde 2>/dev/null || echo "conda env 'pde' not found: run  bash scripts/setup_env.sh"
  [ "$_pde_u" = 1 ] && set -u
  unset _pde_u
fi

# pde_run CMD ARGS... : run a command in the activated environment (kept so all scripts share one entry point)
pde_run() {
  "$@"
}
