#!/usr/bin/env bash
set -euo pipefail
tools=$(cd "$(dirname "$0")/.." && pwd)
dir=$(mktemp -d)
trap 'rm -rf -- "$dir"' EXIT
export N2_TEMP="$dir" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export PYTHONPATH="$tools${PYTHONPATH:+:$PYTHONPATH}"
python3 "$tools/comparison/fetch.py"
python3 "$tools/comparison/extract.py" > "$dir/n2.npz"
python3 "$tools/comparison/compare.py" | tee weight_diff.txt
