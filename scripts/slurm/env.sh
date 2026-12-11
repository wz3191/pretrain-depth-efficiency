# Sourced by every Slurm script. Edit the two paths once (see scripts/slurm/README.md).
#
# PDE_SIF / PDE_OVERLAY: Singularity image + overlay that hold the conda environment (NYU HPC setup).
# Leave PDE_SIF empty to run python directly in the current environment instead.
export PDE_SIF="${PDE_SIF:-}"                                     # e.g. /share/apps/images/<cuda image>.sif
export PDE_OVERLAY="${PDE_OVERLAY:-$HOME/pde-env/overlay-15GB-500K.ext3}"
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"                       # model checkpoints (~6 GB)

# pde_run CMD ARGS... : run a command inside the container (read-only overlay) or directly
pde_run() {
  if [ -n "$PDE_SIF" ]; then
    local cmd
    cmd="$(printf '%q ' "$@")"
    singularity exec --nv --overlay "${PDE_OVERLAY}:ro" "$PDE_SIF" \
      /bin/bash -c "source /ext3/env.sh && cd $(printf '%q' "$PWD") && export HF_HOME=$(printf '%q' "$HF_HOME") && $cmd"
  else
    "$@"
  fi
}
