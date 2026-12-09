#!/usr/bin/env bash
set -euo pipefail
prefix=${PLASMA_PREFIX:-"$HOME/.local"}
[[ -d "$prefix" ]] || exit 0
prefix=$(cd "$prefix" && pwd)
opt="$prefix/opt/plasma-inference"
link="$prefix/bin/plasma"
case "$(readlink "$link" 2>/dev/null || true)" in "$opt"/release.*/bin/plasma) rm -- "$link";; esac
for release in "$opt"/release.*; do
    if [[ -d "$release" && ! -L "$release" && -f "$release/.plasma-release" ]]; then
        rm -rf -- "$release"
    fi
done
rmdir "$opt" 2>/dev/null || true
echo "Uninstalled PLASMA binaries from $prefix"

