#!/usr/bin/env bash
# Apply minimal ShareDraft patches to installed SGLang and SpecForge packages.
# Usage:
#   bash scripts/apply_patches.sh [--specforge-dir /path/to/SpecForge] [--dry-run]
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SPECFORGE_DIR=""
DRY_RUN=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --specforge-dir) SPECFORGE_DIR="$2"; shift 2 ;;
    --dry-run) DRY_RUN="--dry-run"; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

SGLANG_DIR="$(python3 -c 'import sglang, pathlib; print(pathlib.Path(sglang.__file__).resolve().parent)')"
echo "[Patch] SGLang directory: $SGLANG_DIR"
patch -p0 -d "$SGLANG_DIR" --batch --forward $DRY_RUN < "$REPO_DIR/patches/sglang_sharedraft.patch"

if [[ -z "$SPECFORGE_DIR" ]]; then
  SPECFORGE_DIR="$(python3 -c 'import specforge, pathlib; print(pathlib.Path(specforge.__file__).resolve().parent.parent)' 2>/dev/null || true)"
fi
if [[ -n "$SPECFORGE_DIR" && -d "$SPECFORGE_DIR/specforge" ]]; then
  echo "[Patch] SpecForge directory: $SPECFORGE_DIR"
  if [[ ! -f "$SPECFORGE_DIR/specforge/modeling/draft/dflash.py" ]]; then
    echo "[Error] Expected $SPECFORGE_DIR/specforge/modeling/draft/dflash.py (SpecForge v0.2.x layout)." >&2
    echo "        See README.md 'Installation' for the tested SpecForge version." >&2
    exit 1
  fi
  if ! grep -rq "dpace" "$SPECFORGE_DIR/specforge" 2>/dev/null; then
    echo "[Note] Native 'dpace' loss not detected in $SPECFORGE_DIR/specforge; pass LOSS_TYPE=dflash when running scripts/run_dflash.sh (or upgrade SpecForge)."
  fi
  patch -p1 -d "$SPECFORGE_DIR" --batch --forward $DRY_RUN < "$REPO_DIR/patches/specforge_sharedraft.patch"
else
  echo "[Warn] SpecForge not found. Pass --specforge-dir /path/to/SpecForge to patch SpecForge."
fi

echo "[Patch] Done."
