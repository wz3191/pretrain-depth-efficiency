#!/usr/bin/env bash
# Download bAbI v1.2 and write tasks 1-3 into data/babi/ (see scripts/data/prepare_babi.py for the split).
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
PY=$(command -v python || command -v python3)
"$PY" scripts/data/prepare_babi.py data/raw
# keep the dataset's own license next to the data if the archive ships one
find data/raw -maxdepth 3 -iname 'license*' -type f -exec cp {} data/babi/ \; 2>/dev/null || true
ls -l data/babi
