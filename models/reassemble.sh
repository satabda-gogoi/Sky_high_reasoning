#!/usr/bin/env bash
set -euo pipefail
for base in "Qwen3-VL-2B-Instruct.Q4_K_M.gguf" "mmproj-Qwen3-VL-2B-Instruct.F16.gguf"; do
  if ls "${base}".part* >/dev/null 2>&1; then
    echo "Reassembling ${base}..."
    cat "${base}".part* > "${base}"
  fi
done
if [ -f "SHA256SUMS.txt" ]; then
  sha256sum -c --ignore-missing SHA256SUMS.txt
fi
