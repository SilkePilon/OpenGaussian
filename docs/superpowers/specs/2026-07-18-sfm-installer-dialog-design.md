# In-App SfM Installer Dialog — Design

Date: 2026-07-18
Status: approved

## Goal

Users never run `scripts/fetch-sfm.sh` by hand. The app detects missing
COLMAP/GLOMAP tools, pops an installer dialog (first launch, Poses-step
fallback, and a menu entry), detects the GPU, and installs the matching
build into the user data directory. The flow must keep working when the app
ships as a flatpak.

## Trigger & UX flow

- On startup, if `og_sfm::discover::find_binaries()` fails, the installer
  dialog is presented over the welcome screen. There is no separate
  first-launch flag: "first launch" is simply "no tools found anywhere",
  so users with colmap+glomap already on PATH are never prompted.
- The Poses step's existing tools-missing state opens the same dialog
  instead of telling the user to run a script.
- A main-menu entry "Install SfM Tools…" always opens the dialog. When an
  install already exists it shows the current variant/location and offers
  Reinstall (this is how a stale CPU install is upgraded to CUDA).
- Skip is always available; the app runs normally until pose estimation
  needs the tools, at which point the Poses fallback re-offers the dialog.

## Dialog

Adw dialog with three stacked pages:

1. **Choose** — detected GPU line plus a build choice:
   - NVIDIA proprietary driver present → radio "NVIDIA GPU (CUDA build)"
     preselected + radio "CPU build". Subtitle explains CUDA SIFT and
     CUDA bundle adjustment run on the discrete GPU.
   - No NVIDIA but Mesa discrete GPU (AMD/Intel) → single "CPU build with
     OpenGL GPU acceleration" option; subtitle explains SIFT is routed to
     the discrete GPU via DRI_PRIME (existing `og-sfm::gpu` behavior).
   - No discrete GPU → single "CPU build" option.
   - Download-size hint (~400 MB CPU / ~1 GB CUDA), Install and Skip
     buttons. When reopened over an existing install, shows variant +
     location and the Install button reads Reinstall.
2. **Progress** — progress bar (pulse) plus streaming status lines from
   the installer, Cancel button.
3. **Done / Failed** — success summary (variant, location) or the error
   with a Retry button. A CUDA solve failure automatically retries the
   CPU variant and says so.

## Installer engine — `og-sfm::install` (new module, no GTK)

Rust port of `scripts/fetch-sfm.sh`:

1. Download the micromamba static binary via `ureq` from
   `https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-{64|aarch64}`,
   write it to `<dest>/micromamba`, mark executable.
2. Run `micromamba create -y -r <root> -p <env> -c conda-forge
   colmap=*=<variant>* glomap=*=<cuda|cpu>*`  (GLOMAP follows the variant:
   cuda builds accelerate its global-positioning bundle adjustment),
   streaming stdout/stderr lines to a
   progress callback.
3. Symlink `bin/colmap` and `bin/glomap` to the env binaries.
4. Verify both run `--help` successfully.
5. Write `meta.json` (variant, install date) for the menu entry's
   current-install display.

- Variant: `Cuda` ("gpu") or `Cpu` ("cpu"), matching the script's
  conda-forge build-string globs.
- Destination: `<user data dir>/opengaussian/sfm/{micromamba,mamba,env,bin}`
  (`glib::user_data_dir()` at the app layer; the engine takes the dest as a
  parameter and stays glib-free).
- Cancellation kills the micromamba child process.
- A failed CUDA solve reports a distinct error kind so the UI can retry
  with `Cpu` automatically.
- `OPENGAUSSIAN_SFM_VARIANT=cpu|gpu` overrides detection (parity with the
  script).

## GPU detection — `og-sfm::install::detect`

- NVIDIA: `/proc/driver/nvidia/version` exists (same check as the script;
  injectable path for tests).
- AMD/Intel discrete: reuse `og-sfm::gpu`'s existing Mesa/DRI_PRIME
  detection for the explanatory text; the dialog names the GPU when
  available.

## Discovery change — `og-sfm::discover`

Candidate order becomes: `OPENGAUSSIAN_SFM_DIR` > user data dir >
`vendor/sfm` (cwd + exe ancestors) > PATH. The data dir is passed into the
discovery context (injectable for tests); an in-app install therefore
shadows a stale repo `vendor/sfm` install.

## Flatpak readiness

- Install dir is XDG data (writable by default in flatpak); downloads use
  plain HTTPS (network allowed by default). conda-forge binaries execute
  inside the freedesktop runtime sandbox without host access.
- Packaging-time follow-up (not this feature): the flatpak manifest must
  pull the NVIDIA GL extension so `libcuda` is visible to the CUDA build.
- `scripts/fetch-sfm.sh` remains for CI and developers; behavior stays
  aligned (same variant globs, same layout).

## Error handling

- micromamba download failure: Failed page with the HTTP error and
  Retry.
- Solve failure on CPU variant: Failed page (no further fallback).
- Cancel: child killed, partial env left on disk; a later install re-runs
  `micromamba create` in place (idempotent, same as the script).
- Verification failure (`--help` non-zero): Failed page, and the `bin/`
  symlinks are removed so discovery never reports a broken install.

## Testing

- Unit (og-sfm): variant selection with injected detection context;
  micromamba URL arch mapping; meta.json round-trip; discovery ordering
  with the new data-dir candidate; bin-symlink cleanup on verification
  failure.
- Integration (ignored by default, needs network + ~400 MB): real CPU-variant
  install into a temp dir, verify binaries run.
- Manual: move `vendor/sfm` aside, launch app → dialog appears; install
  CUDA build; run Poses on a real project; confirm the
  "compiled without CUDA support" bundle-adjustment warning is gone.

## Out of scope (v1)

- ROCm/HIP COLMAP builds (conda-forge does not ship them; AMD uses the
  OpenGL SiftGPU path).
- Automatic update checks for newer COLMAP/GLOMAP versions.
- Windows/macOS installer paths.
- Flatpak manifest itself (packaging task).
