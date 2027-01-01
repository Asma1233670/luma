# Luma brand — warm orb

The visual identity of Luma: a warm amber orb with three listening arcs, paired with
the tagline **"Seeing with you."** The orb is Luma's presence; the three arcs are
listening and voice. The colors and type were chosen for warmth, high contrast, and
readability. Vector sources (`.svg`) and matching raster exports (`.png`) live together
in this folder.

## Logo and app assets

Each asset is provided as an SVG and a matching PNG. Default variants use warm cream
arcs (`#F7F3EA`) on dark backgrounds; `*-light` variants use dark arcs (`#14181F`) on
light backgrounds.

| SVG source | PNG export | Size (SVG viewBox / PNG px) | Background | Contents |
|---|---|---|---|---|
| `luma-mark.svg` | `luma-mark.png` | 512×512 / 1024×1024 | Transparent | Primary mark alone, cream arcs for dark backgrounds |
| `luma-mark-light.svg` | `luma-mark-light.png` | 512×512 / 1024×1024 | Transparent | Primary mark with dark arcs for light backgrounds |
| `luma-logo.svg` | `luma-logo.png` | 760×260 / 760×260 | Transparent | Horizontal lockup: mark + "Luma" wordmark, cream for dark backgrounds |
| `luma-logo-light.svg` | `luma-logo-light.png` | 760×260 / 760×260 | Transparent | Horizontal lockup with dark mark and wordmark for light backgrounds |
| `luma-app-icon.svg` | `luma-app-icon.png` | 1024×1024 / 1024×1024 | Solid midnight, rounded square | Luma's app icon |
| `luma-splash.svg` | `luma-splash.png` | 1080×1920 / 1080×1920 | Solid midnight `#0B0D10` | Splash screen with centered mark, "Luma" wordmark, and "SEEING WITH YOU" tagline |

## Previews

These preview PNGs show each asset rendered on its matching background color.

| File | Size (px) | Background |
|---|---|---|
| `preview-mark.png` | 512×512 | Midnight `#0B0D10` |
| `preview-mark-light.png` | 512×512 | Warm cream `#F7F3EA` |
| `preview-logo.png` | 760×260 | Midnight `#0B0D10` |
| `preview-logo-light.png` | 760×260 | Warm cream `#F7F3EA` |
| `preview-app-icon.png` | 512×512 | Midnight `#0B0D10` |

## Brand board

`brand-board.html` is a visual overview of the identity: the mark and horizontal
lockups on dark and light backgrounds, the app icon and splash screen, the palette,
the typography, and the voice-first home screen design. It displays the local SVG
files from this folder and uses system font fallbacks when offline.

## Palette

| Name | Hex | Where it appears in Luma |
|---|---|---|
| Midnight | `#0B0D10` | Dark background, app icon, and splash screen |
| Surface | `#14181F` | Dark cards and surfaces; mark arcs on light backgrounds |
| Warm cream | `#F7F3EA` | Light background; mark arcs and wordmark on dark backgrounds |
| Amber | `#FFB45C` | The warm orb at the center of the mark |
| Coral | `#FF6B6B` | Warm secondary accent |
| Muted | `#9AA4B2` | Secondary text and the "SEEING WITH YOU" tagline |

## Typography

- **Atkinson Hyperlegible** — used in Luma for body text, spoken answers, and the
  "Luma" wordmark, chosen for its legibility.
- **Manrope** — used for headings, controls, and the "SEEING WITH YOU" tagline.

In the logo and splash SVGs the wordmark is live text set in Atkinson Hyperlegible
(with Manrope and Segoe UI fallbacks); the PNG exports have the type rendered.
