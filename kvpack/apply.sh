#!/usr/bin/env bash
# Apply to a clean upstream llama.cpp b12568 tree. Never overwrite an existing header.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "${1:?Usage: bash kvpack/apply.sh /path/to/llama.cpp}"
test -f src/llama-kv-cache.cpp && test -d ggml/src/ggml-cuda || { echo 'Expected llama.cpp source tree' >&2; exit 1; }
for f in ggml/include/kvpack.h ggml/src/ggml-cuda/kvpack.cuh; do
    if [[ -e "$f" || -L "$f" ]]; then echo "Already exists: $f" >&2; exit 1; fi
done
patch --dry-run -s -F0 --batch --forward -p1 < "$here/llama.cpp.patch"
patch -s -F0 --batch --forward -p1 < "$here/llama.cpp.patch"
cp "$here/kvpack.h" ggml/include/
cp "$here/kvpack.cuh" ggml/src/ggml-cuda/
