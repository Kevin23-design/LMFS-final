#!/usr/bin/env bash
# Build a fresh dataset in a clean checkout. Existing experiment outputs are never overwritten.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${BASE_MODEL:?Set BASE_MODEL to a local Qwen3.5-4B-Base directory}"
for target in data/lmfs-v{1,2,3} data/{poem,chart}; do
    if [[ -e "$target" ]]; then echo "Already exists: $target" >&2; exit 1; fi
done
python -m preparation.fetch
python -m preparation.verify_code
python -m preparation.build
LMFS_DATA=data/lmfs-v1 python -m preparation.validate
python -m preparation.fetch_v2
python -m preparation.build_v2
LMFS_DATA=data/lmfs-v2 python -m preparation.validate
python -m preparation.build_v3
LMFS_DATA=data/lmfs-v3 python -m preparation.validate
python -m preparation.poem
python -m preparation.chart
