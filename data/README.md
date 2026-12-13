# Data

`data/babi/` holds the nine bAbI files used in every experiment: tasks 1-3 of the 10k English version of
bAbI v1.2 (Weston et al., 2015). If the downloaded archive has the `en-valid-10k` folder, its train/valid/test
files are used as they are; otherwise (as with the S3 mirror) the `en-10k` training file is split by stories,
with the last 10% of stories held out as `valid`, and the official test file is kept unchanged
(`scripts/data/prepare_babi.py`).

| File | Contents |
|---|---|
| `qa{1,2,3}_train.txt` | training pool; SFT subsets of N = 16 / 64 / 256 / 1024 questions per task are sampled from it |
| `qa{1,2,3}_valid.txt` | a fixed 150-question subset per task is the dev set: it picks the best training step of every run and the learning rate of every cell |
| `qa{1,2,3}_test.txt` | official test set, 1000 questions per task |

To (re)create the folder:

```bash
bash scripts/data/download_babi.sh      # downloads the archive into data/raw/ (git-ignored) and copies the 9 files
python scripts/data/check_data.py       # sanity checks; must report 100% tracker agreement
```

The files are small (a few MB), so they are committed to the repository for reproducibility.
Model weights are **not** stored here: the Pythia checkpoints are downloaded from Hugging Face
(`EleutherAI/pythia-160m-deduped`, one git branch per checkpoint) by `scripts/data/download_checkpoints.py`.
