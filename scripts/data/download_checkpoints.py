"""Pre-download the 15 Pythia-160M-deduped checkpoints into the Hugging Face cache (about 6 GB in total).

    python scripts/data/download_checkpoints.py              # all 15
    python scripts/data/download_checkpoints.py --card 2     # only the checkpoints assigned to GPU card 2
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from huggingface_hub import snapshot_download  # noqa: E402

from pde import config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--card", type=int, choices=sorted(config.CARDS))
a = ap.parse_args()
steps = config.CARDS[a.card] if a.card else config.CHECKPOINTS
for s in steps:
    rev = config.revision(s)
    path = snapshot_download(config.MODEL_NAME, revision=rev, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    if not list(Path(path).glob("*.safetensors")):  # some revisions only ship pytorch_model.bin
        path = snapshot_download(config.MODEL_NAME, revision=rev, allow_patterns=["*.bin"])
    print(f"step{s}: {path}")
