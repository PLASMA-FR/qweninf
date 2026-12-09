#!/usr/bin/env bash
set -euo pipefail
stage=${1:?supply a staged CMake installation prefix with optional avx512 binaries}
out=${2:?supply the output directory}
mkdir -p "$out"
file=plasma-linux-x86_64-avx2.tar.gz
tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner \
    --exclude=__pycache__ --exclude='*.pyc' -czf "$out/$file.tmp" -C "$stage" bin lib share
mv "$out/$file.tmp" "$out/$file"
(cd "$out" && sha256sum "$file" >SHA256SUMS)

