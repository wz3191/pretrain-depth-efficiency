#!/usr/bin/env bash
# Download bAbI v1.2 and copy tasks 1-3 of the en-valid-10k split into data/babi/.
# en-valid-10k = the 10k training set with 10% held out as a validation split.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p data/raw data/babi
URLS=(
  "https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz"
  "http://www.thespermwhale.com/jaseweston/babi/tasks_1-20_v1-2.tar.gz"
)
ARCHIVE=data/raw/babi_tasks_1-20_v1-2.tar.gz
if [ ! -s "$ARCHIVE" ]; then
  for u in "${URLS[@]}"; do
    echo "trying $u"
    if curl -fL --retry 2 -o "$ARCHIVE" "$u"; then break; fi
  done
fi
[ -s "$ARCHIVE" ] || { echo "download failed; put tasks_1-20_v1-2.tar.gz in data/raw/ by hand"; exit 1; }
tar -xzf "$ARCHIVE" -C data/raw
SRC=$(find data/raw -type d -name en-valid-10k | head -n 1)
[ -n "$SRC" ] || { echo "en-valid-10k folder not found in the archive"; exit 1; }
for t in 1 2 3; do
  for s in train valid test; do
    cp "$SRC/qa${t}_${s}.txt" data/babi/
  done
done
# keep the dataset's own license / readme next to the data if the archive ships one
find "$(dirname "$SRC")" -maxdepth 1 -iname 'license*' -exec cp {} data/babi/ \; 2>/dev/null || true
ls -l data/babi
