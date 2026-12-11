"""Pre-download the Pythia-160M-deduped checkpoints of config.CHECKPOINTS into the Hugging Face cache.

    python scripts/data/download_checkpoints.py                      # all 9 (about 3.5 GB)
    python scripts/data/download_checkpoints.py --ckpt 0 4000 143000 # only these
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from huggingface_hub import snapshot_download  # noqa: E402

from pde import config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", type=int, nargs="+")
a = ap.parse_args()
steps = a.ckpt or config.CHECKPOINTS
for s in steps:
    rev = config.revision(s)
    path = snapshot_download(config.MODEL_NAME, revision=rev, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    if not list(Path(path).glob("*.safetensors")):  # some revisions only ship pytorch_model.bin
        path = snapshot_download(config.MODEL_NAME, revision=rev, allow_patterns=["*.bin"])
    print(f"step{s}: {path}")
