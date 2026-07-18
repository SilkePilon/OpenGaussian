#!/usr/bin/env bash
# Fetches COLMAP + GLOMAP from conda-forge into vendor/sfm using micromamba.
# Idempotent: safe to re-run (re-solves/re-links in place).
#
# The COLMAP variant is picked to match the machine's GPU:
#   - NVIDIA proprietary driver present -> CUDA build ("gpu_*"). Its SIFT
#     extraction/matching runs as pure CUDA compute on the discrete GPU —
#     no OpenGL involved, so it works headless and never lands on the
#     integrated GPU of a hybrid laptop.
#   - otherwise -> CPU/OpenGL build ("cpu_*"). On hybrid machines with a
#     Mesa-driven discrete GPU (AMD/Intel/nouveau) the app routes SiftGPU
#     onto it via DRI_PRIME (see crates/og-sfm/src/gpu.rs).
# Override with OPENGAUSSIAN_SFM_VARIANT=cpu|gpu|auto (default: auto).
# A failed gpu solve (e.g. driver too old for the CUDA build) falls back
# to the cpu variant automatically.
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

# Pick the COLMAP variant. /proc/driver/nvidia/version exists iff the
# NVIDIA proprietary kernel driver is loaded (nouveau machines fall through
# to the Mesa/DRI_PRIME path, which the cpu build's OpenGL SiftGPU uses).
VARIANT="${OPENGAUSSIAN_SFM_VARIANT:-auto}"
if [ "$VARIANT" = "auto" ]; then
  if [ -e /proc/driver/nvidia/version ]; then
    VARIANT=gpu
  else
    VARIANT=cpu
  fi
fi

install_env() {
  # GLOMAP follows the variant: its global-positioning bundle adjustment
  # uses CUDA when available (conda-forge build strings: cuda_* / cpu_*).
  local glomap_variant=cpu
  [ "$1" = "gpu" ] && glomap_variant=cuda
  "$MAMBA" create -y -r "$MAMBA_ROOT" -p "$ENV_PREFIX" -c conda-forge \
    "colmap=*=${1}*" "glomap=*=${glomap_variant}*"
}

echo "==> Solving/installing colmap (${VARIANT} build) + glomap from conda-forge..."
if ! install_env "$VARIANT"; then
  if [ "$VARIANT" = "gpu" ]; then
    echo "==> gpu build solve failed (driver too old for the CUDA build?);" \
      "falling back to cpu build..." >&2
    VARIANT=cpu
    install_env cpu
  else
    exit 1
  fi
fi

mkdir -p "$BIN_DIR"
ln -sf "$ENV_PREFIX/bin/colmap" "$BIN_DIR/colmap"
ln -sf "$ENV_PREFIX/bin/glomap" "$BIN_DIR/glomap"

"$BIN_DIR/colmap" --help >/dev/null && echo "colmap OK"
"$BIN_DIR/glomap" --help >/dev/null && echo "glomap OK"
