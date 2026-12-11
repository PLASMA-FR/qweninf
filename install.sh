#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
prefix=${PLASMA_PREFIX:-"$HOME/.local"}
mkdir -p "$prefix"
prefix=$(cd "$prefix" && pwd)
opt="$prefix/opt/plasma-inference"
link="$prefix/bin/plasma"
mkdir -p "$prefix/bin" "$opt"
if [[ -e "$link" || -L "$link" ]]; then
    case "$(readlink "$link" || true)" in "$opt"/release.*/bin/plasma) ;; *) echo "Existing $link belongs to another installation" >&2; exit 1;; esac
fi
stage=$(mktemp -d "$opt/release.XXXXXXXX")
trap 'if [[ -n ${stage:-} ]]; then rm -rf -- "$stage"; fi' EXIT
archive="$root/dist/plasma-linux-x86_64-avx2.tar.gz"
install_source() {
    local build=${PLASMA_BUILD_DIR:-"$root/build"}
    cmake -S "$root" -B "$build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_VULKAN=OFF -DGGML_AVX512=OFF -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_VNNI=OFF
    cmake --build "$build" --target application plasma-expert-test -j "${PLASMA_JOBS:-4}"
    ctest --test-dir "$build" --output-on-failure
    cmake --install "$build" --prefix "$stage"
    if grep -qw avx512_vnni /proc/cpuinfo && grep -qw avx512vbmi /proc/cpuinfo; then
        cmake -S "$root" -B "$build-wide" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_VULKAN=OFF -DGGML_AVX512=ON -DGGML_AVX512_VBMI=ON -DGGML_AVX512_VNNI=ON
        cmake --build "$build-wide" --target llama-cli llama-server -j "${PLASMA_JOBS:-4}"
        mkdir -p "$stage/lib/plasma/avx512"
        install -m755 "$build-wide/bin/llama-cli" "$build-wide/bin/llama-server" "$stage/lib/plasma/avx512/"
    fi
    if [[ ${PLASMA_BUILD_VULKAN:-0} == 1 ]]; then
        cmake -S "$root" -B "$build-vulkan" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_VULKAN=ON
        cmake --build "$build-vulkan" --target llama-cli llama-server -j "${PLASMA_JOBS:-4}"
        mkdir -p "$stage/lib/plasma/vulkan"
        install -m755 "$build-vulkan/bin/llama-cli" "$build-vulkan/bin/llama-server" "$stage/lib/plasma/vulkan/"
    fi
}
if [[ ${1:-} == --source || ! -f "$archive" ]]; then
    install_source
else
    (cd "$root/dist" && sha256sum -c SHA256SUMS)
    tar -xzf "$archive" -C "$stage"
    if ! ("$stage/lib/plasma/plasma-kernels" >/dev/null && "$stage/lib/plasma/llama-server" --version >/dev/null 2>&1); then
        install_source
    fi
fi
cp "$root/uninstall.sh" "$stage/"
touch "$stage/.plasma-release"
"$stage/bin/plasma" --help >/dev/null
ln -s "$stage/bin/plasma" "$stage/.new-link"
mv -Tf "$stage/.new-link" "$link"
stage=""
echo "Installed $link"

