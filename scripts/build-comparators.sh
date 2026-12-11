#!/usr/bin/env bash
# Private trees with fixed revisions. Existing user checkouts are never modified.
set -euo pipefail
dest=${1:-"$HOME/.cache/plasma/comparators"}
part=${2:-all}
case "$part" in stock|modchip|all) ;; *) exit 2;; esac
mkdir -p "$dest"
exec 9>"$dest/.prepare.lock"
flock 9
if [[ "$part" != modchip ]]; then
source_dir="$dest/llama-756aea7"
if [[ ! -f "$source_dir/CMakeLists.txt" ]]; then
    archive=$(mktemp)
    trap 'rm -f "$archive"' EXIT
    curl -fLsS --retry 3 https://codeload.github.com/ggml-org/llama.cpp/tar.gz/756aea708a097e27c1aa437c4f1a2059c592ab8a -o "$archive"
    echo "fed4cf1378cd6df36e48f4cd529c6128fb42221fe3d75fd84e858a8865348142  $archive" | sha256sum -c -
    mkdir -p "$source_dir"
    tar --strip-components=1 -xf "$archive" -C "$source_dir"
fi
cmake -S "$source_dir" -B "$dest/stock-build" -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$dest/stock-build" --target llama-server -j "${PLASMA_JOBS:-4}"
echo "Stock server: $dest/stock-build/bin/llama-server"
fi
if [[ "$part" == stock ]]; then exit 0; fi
dest="$dest/modchip-4.1.0"
mkdir -p "$dest"
variant=avx2
if grep -qw avx512_vnni /proc/cpuinfo && grep -qw avx512vbmi /proc/cpuinfo; then variant=avx512; fi
name="llama-server-modchip-linux-x86_64-$variant"
url=https://github.com/synchopate/llama-modchip/releases/download/v4.1.0
(cd "$dest" && curl -fLsS --retry 3 "$url/$name" -o "$name.partial")
python3 - "$dest" "$name" <<'PY'
from pathlib import Path
import hashlib,sys
folder,name=Path(sys.argv[1]),sys.argv[2]
pins={'llama-server-modchip-linux-x86_64-avx2': '1fc7be19459d23e164ac3aa2f7b130d3230e75f462a5454ef21ccf9ee95e06ce', 'llama-server-modchip-linux-x86_64-avx512': '71e9a5fc868811feead5796a2385afed39d3f50485bbae258299f8e9dd8ca889'}
part=folder/(name+".partial")
if hashlib.sha256(part.read_bytes()).hexdigest()!=pins[name]: sys.exit("modchip binary hash mismatch")
part.chmod(0o755)
part.replace(folder/name)
PY
echo "Modchip server: $dest/$name"

