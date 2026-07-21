# App icon in the GNOME style

Date: 2026-07-21

## Problem

The first icon was a dark rounded-square card holding blurred neon blobs. It
looked nothing like the icons around it in a GNOME dock, and it broke most of
the HIG app-icon rules: an off-palette neon scheme, radial blurs instead of
flat colour, no bottom profile, and no symbolic variant at all. Flathub does
not reject an icon for this, but the app reads as foreign on the desktop it
targets.

## Rules the design follows

Taken from the GNOME HIG app-icon and UI-icon guidelines:

- 128x128 canvas, drawn to be read at 64px and to survive 32px.
- GNOME palette colours only.
- Flat fills on straight surfaces; gradients reserved for curved ones.
- Depth comes from a darker profile ("chin") along the bottom, no taller than
  four nominal pixels.
- No drop shadow — GTK renders one around the icon itself.
- A symbolic variant at 16x16, one pixel of margin, same metaphor,
  `currentColor`.

## The icon

Three anisotropic gaussians — the primitive the app reconstructs — each with
its own orientation, overlapping into one solid free-form mass. No baseplate,
so the silhouette itself carries the identity.

| Element | Fill | Chin |
| --- | --- | --- |
| Left lobe | Purple 2 to Purple 3 | Purple 5 |
| Right lobe | Blue 3 to Blue 4 | Blue 5 |
| Front lobe | Blue 2 to Blue 3 | Blue 5 |
| Specular lobe | White to Blue 1 | none |

The chin is drawn as a copy of each lobe offset four pixels down in the darker
shade, so only a rim shows below the form. The specular lobe sits top-left,
consistent with a light source above.

The symbolic variant reduces the same cluster to three ellipses at graded
opacity with a solid dot for the highlight.

## Files

- `packaging/icons/io.github.silkepilon.OpenGaussian.svg` — replaced.
- `packaging/icons/io.github.silkepilon.OpenGaussian-symbolic.svg` — new.
- The flatpak manifest installs the symbolic icon into
  `/app/share/icons/hicolor/symbolic/apps/`.

## Rejected alternatives

- **Ascent** — three gaussians receding up-right. Dynamic, but the diagonal
  read as motion rather than as an object.
- **Burst** — lobes radiating from a white core. Too close to the generic "AI
  sparkle" that every other tool now uses.
- **Tower** — centred stack with a pyramid silhouette. Calmest at 32px but the
  least honest about what the app actually produces.
- **Keeping a rounded-square baseplate** — safest edit, but baseplate icons
  read as generic next to the free-form official icons.
