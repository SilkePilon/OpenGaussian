#!/usr/bin/env bash
# Fetches COLMAP + GLOMAP (CUDA-free builds) from conda-forge into vendor/sfm
# using micromamba. Idempotent: safe to re-run (re-solves/re-links in place).
#
# Result: vendor/sfm/bin/colmap and vendor/sfm/bin/glomap, runnable directly.
# `vendor/` is gitignored; only this script (and docs referencing it) are
# committed to the repo.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/vendor/sfm"
MAMBA="$DEST/micromamba"
MAMBA_ROOT="$DEST/mamba"
ENV_PREFIX="$DEST/env"
BIN_DIR="$DEST/bin"

mkdir -p "$DEST"

if [ ! -x "$MAMBA" ]; then
  echo "==> Fetching micromamba bootstrap binary..."
  case "$(uname -m)" in
    x86_64) MM_PLATFORM="linux-64" ;;
    aarch64 | arm64) MM_PLATFORM="linux-aarch64" ;;
    *)
      echo "fetch-sfm.sh: unsupported architecture '$(uname -m)'" >&2
      exit 1
      ;;
  esac

  # The micro.mamba.pm API redirects to a conda package (.tar.bz2) whose
  # payload layout is a standard conda package: bin/micromamba plus info/*
  # metadata. --strip-components=1 on the "bin/micromamba" member drops the
  # "bin/" prefix so it lands directly at $DEST/micromamba.
  if ! curl -Ls "https://micro.mamba.pm/api/micromamba/${MM_PLATFORM}/latest" \
      | tar -xj -C "$DEST" --strip-components=1 bin/micromamba; then
    echo "fetch-sfm.sh: micromamba API download/extract failed." >&2
    echo "Falling back to the documented installer script..." >&2
    curl -Ls https://micro.mamba.pm/install.sh -o "$DEST/install-micromamba.sh"
    echo "fetch-sfm.sh: please inspect and run $DEST/install-micromamba.sh" \
      "manually, then re-run this script." >&2
    exit 1
  fi
  chmod +x "$MAMBA"
fi

echo "==> Solving/installing colmap + glomap from conda-forge (CPU builds)..."
# Pin the build string to the "cpu_*" variant explicitly. conda-forge also
# ships CUDA builds of colmap/glomap (much larger, and requiring a matching
# CUDA runtime); micromamba's solver prefers those automatically whenever an
# NVIDIA driver is detected on the host. OpenGaussian only needs a portable,
# CUDA-free SfM toolchain here (splat training's GPU path is separate), so we
# pin explicitly rather than relying on solver defaults.
"$MAMBA" create -y -r "$MAMBA_ROOT" -p "$ENV_PREFIX" -c conda-forge \
  'colmap=*=cpu*' 'glomap=*=cpu*'

mkdir -p "$BIN_DIR"
ln -sf "$ENV_PREFIX/bin/colmap" "$BIN_DIR/colmap"
ln -sf "$ENV_PREFIX/bin/glomap" "$BIN_DIR/glomap"

"$BIN_DIR/colmap" --help >/dev/null && echo "colmap OK"
"$BIN_DIR/glomap" --help >/dev/null && echo "glomap OK"
