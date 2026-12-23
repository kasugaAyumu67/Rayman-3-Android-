# Remaster Havoc

**A native modern remaster engine for *Rayman 3: Hoodlum Havoc* — written in Rust.**

Remaster Havoc installs cleanly alongside your existing PC copy of *Rayman 3: Hoodlum Havoc* and runs the entire 9-world campaign natively on **Windows**, **Linux**, and **macOS** with modern widescreen rendering, real-time lighting, PBR materials, 3D positional audio, full controller support, and an instant **`F1`** toggle back to authentic Classic 2003 visuals at any time.

> **Pre-installed game required:** Remaster Havoc contains **no** original Rayman 3 assets. You must already own and have a PC installation of *Rayman 3: Hoodlum Havoc* (GOG, Ubisoft Connect, Steam, or Retail) on your system. Original game files are read-only and never modified.

---

## Highlights (v1.2.1)

- **Full 9-World Campaign Playable Start to Finish** — Persistent 3-slot saves, full-state **`F5` / `F9` Quicksave & Quickload**, world & stage replay, auto-saving across transitions, score/combo/cage tracking, full CPA script & boss AI, and language-matched Bink (`.bik`) video cutscenes.
- **Remastered Visuals + Instant Classic 2003 Toggle (`F1` / `D-Pad →`)** — Refractive water with dynamic ripples & splashes, snow deformation, rain with sky-heightmap occlusion & wet puddles, faceted crystal/gem refraction, wind-swept foliage & 3D grass shells, cloth simulation, real-time dynamic lights, checkerboard-free bilateral AO & 9-tap Gaussian PCF character shadows, volumetric flames/portals/lightning, bloom & tone mapping, **Low / Medium / High / Ultra** quality presets, **Render Scale (50%–100%)**, **Gameplay FOV**, **FPS Limit**, and optional **NVIDIA DLSS / DLAA** on Linux & Windows Vulkan (with native 4× MSAA fallback). Press **`F1`** or **`D-Pad →`** at any time to morph smoothly between Remastered and authentic 2003 graphics.
- **v1.1.0 Performance & VRAM Engine Overhaul** — Compact 56-byte packed GPU vertices, dynamic `Rg11b10Ufloat` HDR render targets, 16-bit shadow depth maps, lazy allocation & idle release of per-biome render passes, hardware Early-Z preservation on opaque geometry, GPU-driven rigid moving-object transforms, and bit-exact character pose caching — cutting VRAM usage by **35–38%** and CPU frame times by **28–69%** at identical visual quality.
- **Built-in Version Check & Automatic Self-Updater** — Checks GitHub Releases in the background on startup, displays an outdated-version warning in the Main Menu, and downloads, verifies, installs, and immediately restarts into the new version across Linux, Windows, and macOS.
- **Native Widescreen HUD & 5-Language Support** — Crisp scaling UI across 16:9, 16:10, and ultrawide displays with English, Français, Español, Italiano, and Deutsch menus, subtitles, and spoken dialogue.
- **Full Controller & Customizable Keyboard/Mouse Support** — Complete controller & keyboard-arrow navigation across the entire Main Menu and in-game Pause Settings (`L1/R1` or `LB/RB` tab switching, highlighted rows/buttons, live slider adjustments), automatic PlayStation, Xbox, and Nintendo button prompts, **dual-motor controller rumble**, **D-Pad camera distance (`↑↓`), Free Camera (`←`), and Classic/Remastered (`→`) shortcuts**, **rebindable keyboard controls** (with one-click **WASD / ZQSD AZERTY** presets), mouse sensitivity & Invert Y/X toggles, modern 360° orbit camera, analog tiptoe sneaking, first-person Look Mode with zoom, and hot-plug USB/Bluetooth controller support.
- **Photo Mode (`F2`) & Pause Cheats** — Freeze-frame free camera with adjustable FOV, Bokeh Depth of Field, custom sun angle, and PNG capture (`F12`), plus an in-game Cheats menu (God Mode, One-Hit Kill, Infinite Suit Time, Super Jump, Low Gravity, Infinite Helicopter, Super Speed, Instant Max Charge Fist, Suit Equip, and more).
- **Live Modding & Rework Studio** — Drop custom HD PNG textures, `.obj` mesh overrides, or TrueType/OpenType fonts into `rework/` with hot reloading and built-in **Extras → Texture Studio / Level Explorer / Custom Fonts**.

---

## System Requirements

- **Pre-installed PC copy of *Rayman 3: Hoodlum Havoc*** (GOG, Ubisoft Connect, Steam, or Retail) containing `Gamedatabin` (`fix.lvl`, `tex32_1.cnt`, `tex32_2.cnt`, `vignette.cnt`).
- **Graphics API:**
  - **Windows:** DirectX 12 or Vulkan 1.2
  - **Linux:** Vulkan 1.2
  - **macOS:** Apple Metal (macOS 12+ on Apple Silicon or Intel)
- **Optional:** `ffmpeg` and `ffprobe` for pre-rendered `.bik` FMV cutscenes (auto-detected from system/WinGet/Scoop/Homebrew paths, or installable in one click on Windows/macOS under **Options → Data & Updates**).
- **Optional (Linux & Windows NVIDIA RTX):** NVIDIA NGX / DLSS runtime (`libnvidia-ngx-dlss.so*` on Linux, `nvngx_dlss.dll` on Windows) for DLSS / DLAA upscaling; automatically falls back to native 4× MSAA + FXAA everywhere else.
- **Building from source:** Stable Rust toolchain (`rustup` / `cargo`). On Linux, also install ALSA/udev/xkb dev headers (`libasound2-dev libudev-dev pkg-config libxkbcommon-dev` on Debian/Ubuntu, or `alsa-lib-devel systemd-devel libxkbcommon-devel` on Fedora).

---

## Installation (All Platforms)

Remaster Havoc installs directly alongside your existing Rayman 3 files without modifying or deleting any original game data. Every platform installer works **both** from a downloaded prebuilt release archive **and** directly from a cloned git repository (automatically building the release binary with `cargo` if needed).

### Linux (Steam / Proton, Lutris, Heroic, Bottles, Wine)

**From a release archive:**
```sh
tar -xzf remaster-havoc-1.2.1-linux-x86_64.tar.gz
cd remaster-havoc-1.2.1-linux-x86_64
./install.sh
```

**Or straight from this repository:**
```sh
git clone https://github.com/JaChriCaeTob/remaster-havoc.git
cd remaster-havoc
./install.sh
```

Options:
- `./install.sh --game-dir "/path/to/Rayman 3"` — specify your Rayman 3 directory explicitly
- `./install.sh --build` — force a fresh release rebuild from source before installing/upgrading
- `./install.sh --yes` — non-interactive install using the auto-detected Rayman 3 directory
- `./install.sh --no-desktop` — skip creating `~/.local/share/applications/remaster-havoc.desktop` and `~/.local/bin/remaster-havoc`

To uninstall cleanly at any time:
```sh
"/path/to/Rayman 3/uninstall-remaster-havoc.sh"
```

### Windows (GOG, Ubisoft Connect, Steam, Retail)

**Option A — Windows Installer (`.exe`):**
1. Ensure *Rayman 3: Hoodlum Havoc* is already installed.
2. Run `RemasterHavoc-Setup-1.2.1.exe`.
3. Confirm or browse to your Rayman 3 folder (e.g., `C:\GOG Games\Rayman 3`). Setup verifies `Gamedatabin\fix.lvl` and core archives before installing.
4. Launch **Rayman 3: Remaster Havoc** from the Desktop or Start Menu shortcut.

**Option B — Portable Release (`.zip`) or Source Checkout (PowerShell):**
```powershell
# Inside an extracted release zip:
.\install.ps1

# Or directly from a cloned git repo (builds remaster-havoc.exe automatically):
.\packaging\windows\install.ps1
```

Useful switches:
- `-GameDir "C:\GOG Games\Rayman 3"` — specify your game folder explicitly
- `-Build` — force a fresh `cargo build --release` when installing from source
- `-ReplaceLauncher` — optionally back up `Rayman3.exe` → `Rayman3_Original.exe` so storefront Play buttons launch Remaster Havoc (automatically restored on uninstall)
- `-Unattended` — non-interactive install

To uninstall cleanly at any time, run `uninstall-remaster-havoc.ps1` inside your Rayman 3 folder.

### macOS (Apple Silicon & Intel — Metal)

Have your PC copy of Rayman 3's `Gamedatabin` (and optional `videos/`) available locally — e.g. installed via CrossOver, Whisky, Heroic, Wine, or unpacked from the GOG installer into `~/GOG Games/Rayman 3`.

**From a release archive:**
```sh
tar -xzf remaster-havoc-1.2.1-macos-arm64.tar.gz   # or macos-x86_64
cd remaster-havoc-1.2.1-macos-arm64
./install.sh
```

**Or straight from this repository:**
```sh
git clone https://github.com/JaChriCaeTob/remaster-havoc.git
cd remaster-havoc
./install.sh
```

The macOS installer auto-detects CrossOver bottles, Whisky bottles, Heroic, Wine, `/Applications/Rayman 3`, and `~/GOG Games/Rayman 3`, installs `remaster-havoc` alongside the game, and creates **`~/Applications/Remaster Havoc.app`** plus `~/.local/bin/remaster-havoc`.

> **Optional FMV Cutscenes on macOS:** Install `ffmpeg` via Homebrew (`brew install ffmpeg`) so `.bik` doctor/interlude videos play automatically (even when launched from `Remaster Havoc.app`).

To uninstall cleanly at any time:
```sh
"/path/to/Rayman 3/uninstall-remaster-havoc.sh"
```

> **Changing your game folder or checking for updates:** Configure your game path, FFmpeg codec, and automatic updates anytime inside the app via **Options → Data & Updates**, or pass `--game-dir <path>` / `R3_DATA=/path/to/Gamedatabin`.

---

## Controls

| Action | Keyboard & Mouse | PlayStation | Xbox |
| --- | --- | --- | --- |
| Move / Sneak | `W A S D` · `Alt` sneak | Left Stick (tilt lightly to sneak) | Left Stick (tilt lightly to sneak) |
| Camera & Distance | Mouse · Scroll wheel | Right Stick · `R3` recenter · `D-Pad ↑/↓` distance | Right Stick · `R3` recenter · `D-Pad ↑/↓` distance |
| Jump / Helicopter | `Space` | Cross | `A` |
| Shoot / Charge Fist | Left Click / `K` | Square | `X` |
| Strafe / Lock-on / Align | Right Click / `Shift` | `R1` / `R2` | `RB` / `RT` |
| Crouch / Roll / Dive | `C` / `Ctrl` | `L1` / `L2` | `LB` / `LT` |
| Grimace (Black Lums) | `G` / `V` | Circle | `B` |
| Shock Rocket / Boost | Mouse or `W A S D` · Hold Left Click | Left/Right Stick · Hold Square | Left/Right Stick · Hold `X` |
| First-Person Look & Zoom | Middle Click (or max scroll zoom) + Scroll | Triangle · `L1`/`R1` zoom | `Y` · `LB`/`RB` zoom |
| Skip Cutscene | `Enter` / `Tab` | Cross | `A` |
| Free Camera | `P` (`Scroll` speed) | `D-Pad ←` (`D-Pad ↑/↓` speed) | `D-Pad ←` (`D-Pad ↑/↓` speed) |
| Classic ↔ Remastered Graphics | `F1` | `D-Pad →` | `D-Pad →` |
| Photo Mode | `F2` (`H` hide UI, `F12` save PNG) | Create / Select | View / Select |
| Framerate Counter | `F3` | — | — |
| Quicksave / Quickload | `F5` / `F9` | — | — |
| Pause Menu | `Esc` | Options / Start | Menu / Start |
| Menu & Settings Navigation | `↑↓←→` · `Enter` · `Esc` | `D-Pad` / Stick · `L1`/`R1` tabs · Cross / Circle | `D-Pad` / Stick · `LB`/`RB` tabs · `A` / `B` |

---

## Command-Line Options

| Flag | Description |
| --- | --- |
| `--game-dir <PATH>` | Override the Rayman 3 installation or `Gamedatabin` folder |
| `--view <LEVEL>` | Jump straight into a level in 3D sandbox mode (e.g. `--view wood_10`) without touching campaign saves |
| `--classic` / `--modern` | Start in Classic 2003 or Modern Remastered graphics mode |
| `--dlss <off\|dlaa\|quality\|balanced\|perf\|ultra>` | Override NVIDIA DLSS / DLAA mode |
| `--bench [FRAMES]` | Headless GPU + CPU + VRAM performance benchmark (`--view <LEVEL> --bench 90 --size 1920x1080`) |
| `--screenshot <FILE>` | Capture a rendered frame and exit (`--wait <SECS>` to settle) |
| `--export-meshes <LEVEL\|all>` | Export level geometry as `.obj` meshes for Blender reworking |

---

## Modding & Rework Packs

Custom assets live in the **Mods & Rework Folder** (loaded automatically from a `rework/` directory next to the executable if present, otherwise in your per-user app data folder, configurable under **Options → Data & Updates**):

```text
rework/
  textures/<archive_path>.png     Replaces textures from tex32_1.cnt / tex32_2.cnt
  vignettes/<archive_path>.png    Replaces loading screens from vignette.cnt
  meshes/<category>/*.obj         Reworked 3D mesh overrides (Modern mode)
  fonts/<role>.ttf | .otf         Replaces UI / HUD / title fonts live
  text.toml                       Custom generated title-texture overrides
  materials.toml                  Custom PBR / water / foliage material rules
```

Open **Extras → Texture Studio** to export original textures as PNG templates, compare Reworked vs. Original live, or edit generated title text. Helper automation scripts for batch HD texture upscaling and headless Blender mesh remeshing are provided under [`tools/`](tools/).

---

## Building & Testing From Source

```sh
# Build optimized release binary
cargo build --release --bin remaster-havoc

# Run the workspace test suite (set R3_DATA to also run full level & asset integration tests)
R3_DATA="/path/to/Rayman 3/Gamedatabin" cargo test --release --workspace
```

### Workspace Structure

- [`crates/r3-data`](crates/r3-data) — Binary parsers for Rayman 3 CPA archives (`.lvl`, `.ptr`, `.cnt`, `.gf`, `.hxc`, `.hos`/`.hst` audio, collision, animation, AI script trees, and install auto-detection).
- [`crates/r3-sim`](crates/r3-sim) — Deterministic gameplay simulation, CPA script interpreter, physics/collision, combat, boss state machines, camera, vehicles, and sound routing.
- [`crates/remaster-havoc`](crates/remaster-havoc) — Native `wgpu` PBR/remaster renderer, Classic 2003 pipeline, `cpal` 3D audio mixer, Bink FMV decoder, `gilrs` gamepad layer, `egui` HUD/menus, Photo Mode, and Rework Studio.

For release packaging, Inno Setup Windows builds, and CI workflows, see [`packaging/README.md`](packaging/README.md).

---

## Legal & License

Source code is licensed under the [MIT License](LICENSE). *Rayman* and *Rayman 3: Hoodlum Havoc* are trademarks of Ubisoft Entertainment. Remaster Havoc is an independent, non-commercial community project not affiliated with, endorsed by, or sponsored by Ubisoft Entertainment. It distributes no copyrighted game assets and operates strictly with a pre-installed copy of the game you already own. See [`THIRD_PARTY_LICENSES.txt`](THIRD_PARTY_LICENSES.txt) for bundled font and dependency licenses.
