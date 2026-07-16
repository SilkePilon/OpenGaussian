#!/usr/bin/env bash
# Fetches a small real-photo test dataset into vendor/testdata/kitchen for
# the end-to-end pipeline test (tests-e2e). Idempotent: already-downloaded
# images are kept, partial/corrupt files are re-fetched.
#
# Dataset: 30 frames (every 2nd of DSCF0656..DSCF0714) of the "kitchen"
# scene from the Mip-NeRF 360 dataset (Barron et al., "Mip-NeRF 360:
# Unbounded Anti-Aliased Neural Radiance Fields", CVPR 2022,
# https://jonbarron.info/mipnerf360/), at the 2x-downsampled resolution
# (1558x1039). The frames come from one contiguous handheld capture arc, so
# COLMAP registers them reliably. (The capture has a discontinuity around
# frame 0722 — frames beyond it fail to register against this arc, so stay
# below it if you retune the sampling.) Downloaded per-file (~34 MB total)
# from the public Hugging Face mirror KhanCan/mipnerf360 (repo tagged MIT; the
# underlying capture is published by its authors for research use). Nothing
# is redistributed in this repository — vendor/testdata is gitignored.
#
# Result: vendor/testdata/kitchen/images/DSCF????.JPG (30 files), then
# prints "dataset OK".
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/vendor/testdata/kitchen"
IMAGES="$DEST/images"
BASE_URL="https://huggingface.co/datasets/KhanCan/mipnerf360/resolve/main/kitchen/images"

# DSCF0656..DSCF0714, step 2 -> 30 consecutive-capture frames.
FIRST=656
STEP=2
COUNT=30

mkdir -p "$IMAGES"

# Drop anything that isn't in the expected set (e.g. leftovers from an
# older sampling scheme), so the dataset is exactly the declared 30 frames.
expected() {
  for ((i = 0; i < COUNT; i++)); do
    printf 'DSCF%04d.JPG\n' $((FIRST + i * STEP))
  done
}
while IFS= read -r stale; do
  echo "==> Removing stale $stale"
  rm -f "$IMAGES/$stale"
done < <(comm -23 <(ls "$IMAGES" 2>/dev/null | sort) <(expected | sort))

fetched=0
kept=0
for ((i = 0; i < COUNT; i++)); do
  name="$(printf 'DSCF%04d.JPG' $((FIRST + i * STEP)))"
  out="$IMAGES/$name"
  # Keep files that already look like a complete JPEG (magic bytes + a
  # plausible size); re-fetch anything partial or corrupt.
  if [ -s "$out" ] \
    && [ "$(head -c 2 "$out" | od -An -tx1 | tr -d ' \n')" = "ffd8" ] \
    && [ "$(stat -c %s "$out")" -gt 100000 ]; then
    kept=$((kept + 1))
    continue
  fi
  echo "==> Fetching $name"
  curl -fsSL --retry 3 -o "$out.part" "$BASE_URL/$name"
  mv "$out.part" "$out"
  fetched=$((fetched + 1))
done

total="$(find "$IMAGES" -name 'DSCF*.JPG' | wc -l)"
if [ "$total" -lt "$COUNT" ]; then
  echo "fetch-test-dataset.sh: expected $COUNT images, found $total" >&2
  exit 1
fi

echo "==> $fetched fetched, $kept already present ($total images total)"
echo "dataset OK"
echo "export OPENGAUSSIAN_TEST_DATASET=$DEST"
