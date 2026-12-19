#!/usr/bin/env bash
# Fetch the BrainCo Revo2 hand model (Apache-2.0) and Unitree's G1 adapter for it (BSD-3-Clause) at fixed versions
# into models/revo2-hand, ~20 MB. No registration.
#
#   bash setup/revo2_hand.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/models/revo2-hand"
HAND=92cc697c7fa691db59404ce52344f3969a5ef7a6   # github.com/BrainCoTech/revo2_description
G1=42af0795621533717003885bdcbe1c88266a1ce4     # github.com/unitreerobotics/unitree_ros

[ -e "$DEST" ] && { echo "$DEST exists; remove it first" >&2; exit 1; }
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
fetch() {  # url commit dir paths...
  git clone -q --filter=blob:none --no-checkout "$1" "$3"
  git -C "$3" sparse-checkout set --no-cone "${@:4}"
  git -C "$3" -c advice.detachedHead=false checkout -q "$2"
}
fetch https://github.com/BrainCoTech/revo2_description.git "$HAND" "$TMP/hand" /LICENSE /README.md '/urdf/*.urdf' /meshes/
fetch https://github.com/unitreerobotics/unitree_ros.git "$G1" "$TMP/g1" /LICENSE '/robots/g1_with_brainco_hand/meshes/*_base2_link.STL'
mkdir -p "$DEST/g1_adapter"
cp -r "$TMP"/hand/{LICENSE,README.md,urdf,meshes} "$DEST"/
cp "$TMP"/g1/LICENSE "$TMP"/g1/robots/g1_with_brainco_hand/meshes/*_base2_link.STL "$DEST/g1_adapter"/
printf 'revo2_description %s\nunitree_ros %s\n' "$HAND" "$G1" > "$DEST/COMMIT"
echo "$DEST ready"
