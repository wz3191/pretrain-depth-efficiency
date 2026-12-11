"""Copy bAbI tasks 1-3 from an extracted archive into data/babi/ as qa{t}_{train,valid,test}.txt.

Uses the en-valid-10k folder if the archive has one (10k training set with a held-out validation split).
Otherwise it uses en-10k and holds out the last 10% of training *stories* (not questions, so no story is split
across train and valid) as the validation split; the test files are copied unchanged.

    python scripts/data/prepare_babi.py data/raw
"""
import shutil
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "data" / "babi"
TASKS = (1, 2, 3)
VALID_FRACTION = 0.1


def stories(path: Path) -> list[list[str]]:
    out, cur = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if line.split(" ", 1)[0] == "1" and cur:
            out.append(cur)
            cur = []
        cur.append(line)
    if cur:
        out.append(cur)
    return out


def write(path: Path, blocks: list[list[str]]) -> None:
    path.write_text("".join(line + "\n" for b in blocks for line in b), encoding="utf-8")


def one(folder: Path, pattern: str) -> Path:
    hits = sorted(folder.glob(pattern))
    if len(hits) != 1:
        sys.exit(f"expected one file matching {pattern} in {folder}, found {[h.name for h in hits]}")
    return hits[0]


def main():
    raw = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
    OUT.mkdir(parents=True, exist_ok=True)
    valid_dirs = sorted(raw.rglob("en-valid-10k"))
    if valid_dirs:
        src = valid_dirs[0]
        print(f"using {src}")
        for t in TASKS:
            for s in ("train", "valid", "test"):
                shutil.copy(one(src, f"qa{t}_{s}.txt"), OUT / f"qa{t}_{s}.txt")
    else:
        dirs = sorted(d for d in raw.rglob("en-10k") if d.is_dir())
        if not dirs:
            found = sorted({p.name for p in raw.rglob("*") if p.is_dir()})
            sys.exit(f"neither en-valid-10k nor en-10k found under {raw}; folders present: {found}")
        src = dirs[0]
        print(f"en-valid-10k not in the archive; using {src} and holding out the last "
              f"{VALID_FRACTION:.0%} of training stories as validation")
        for t in TASKS:
            train = stories(one(src, f"qa{t}_*_train.txt"))
            k = round(len(train) * VALID_FRACTION)
            write(OUT / f"qa{t}_train.txt", train[:-k])
            write(OUT / f"qa{t}_valid.txt", train[-k:])
            shutil.copy(one(src, f"qa{t}_*_test.txt"), OUT / f"qa{t}_test.txt")
            print(f"  task {t}: {len(train) - k} train stories, {k} valid stories")
    for p in sorted(OUT.glob("qa*.txt")):
        n_q = sum("\t" in line for line in p.read_text(encoding="utf-8").splitlines())
        print(f"  {p.name}: {n_q} questions")


if __name__ == "__main__":
    main()
