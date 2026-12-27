# App Icons

Icons for the FDTD Simulator desktop application. All files in this directory
stay committed: `tauri.conf.json` references them and nothing regenerates them
during a build.

## Design

An acoustic pulse travelling over layered media: a bright 1.5-period sine wave
crossing a dark rounded tile above two faint strata lines. The tile follows the
macOS app icon grid (824 px body on a 1024 px canvas, 185 px corner radius), so
one artwork serves macOS, Windows and Linux.

![FDTD Simulator icon at 16, 32, 128 and 512 pixels on dark and light backgrounds](icon-preview.png)

## Files

| File | Purpose |
| --- | --- |
| `icon-source.png` | 1024x1024 RGBA source artwork with a transparent background |
| `generate-icon-source.py` | Draws `icon-source.png` and the `icon-preview.png` contact sheet |
| `icon-preview.png` | The shipped icons at 16, 32, 128 and 512 pixels on dark and light backgrounds |
| `32x32.png`, `64x64.png`, `128x128.png`, `128x128@2x.png`, `icon.png` | Linux PNG icons, 32 to 512 pixels |
| `icon.icns` | macOS app icon |
| `icon.ico` | Windows app icon, 16 to 256 pixels |
| `Square*Logo.png`, `StoreLogo.png` | Microsoft Store logos |

## Regenerating

Edit the colours and geometry at the top of `generate-icon-source.py` and
redraw the source. Pillow is required but is not a project dependency, so run
the script from the repository root with an ephemeral environment:

```bash
uv run --no-project --with pillow python strata-app/src-tauri/icons/generate-icon-source.py
```

Then regenerate the platform icons from `strata-app/`:

```bash
pnpm tauri icon src-tauri/icons/icon-source.png
rm -rf src-tauri/icons/android src-tauri/icons/ios
```

The Tauri CLI also writes `android/` and `ios/` folders for mobile targets;
the app is desktop-only, so delete them. Everything else the command writes in
this directory is committed.

Finally, refresh the contact sheet from the regenerated icons:

```bash
uv run --no-project --with pillow python strata-app/src-tauri/icons/generate-icon-source.py --preview
```
