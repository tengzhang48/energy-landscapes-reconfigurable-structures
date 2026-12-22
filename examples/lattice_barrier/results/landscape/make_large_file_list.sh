#!/bin/bash
# List the landscape result files over 1 MiB with SHA-256 and size (run from this folder).
cd "$(dirname "$0")"
{
  echo "Landscape result files over 1 MiB (not in Git), listed $(date -u)."
  echo "Folder: examples/lattice_barrier/results/landscape. Columns: SHA-256, size in bytes, file name."
  echo
  find . -maxdepth 1 -type f -size +1M -printf '%f\n' | sort | while read -r f; do
    echo "$(sha256sum "$f" | cut -d' ' -f1)  $(stat -c %s "$f")  $f"
  done
} > LARGE_FILES.txt
cat LARGE_FILES.txt
