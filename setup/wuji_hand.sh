#!/usr/bin/env bash
# Fetch the Wuji Hand MuJoCo model (MIT licence, ~6 MB) at a fixed version into models/wuji-hand. No registration.
#
#   bash setup/wuji_hand.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/models/wuji-hand"
COMMIT=bbc2f64eec834aae616eacc2db1f69016f860c2d  # github.com/wuji-technology/wuji-hand-description, 2026-04-27

[ -e "$DEST" ] && { echo "$DEST exists; remove it first" >&2; exit 1; }
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
git clone -q --filter=blob:none --no-checkout https://github.com/wuji-technology/wuji-hand-description.git "$TMP/repo"
git -C "$TMP/repo" sparse-checkout set --no-cone /LICENSE /README.md /mjcf/ /meshes/
git -C "$TMP/repo" -c advice.detachedHead=false checkout -q "$COMMIT"
mkdir -p "$DEST"
cp -r "$TMP"/repo/{LICENSE,README.md,mjcf,meshes} "$DEST"/
echo "$COMMIT" > "$DEST/COMMIT"
echo "$DEST ready"
