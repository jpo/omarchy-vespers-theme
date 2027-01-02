# Vespers for Omarchy

Candle ivory on warm stone, with a brass-to-olive gradient around the focused window. The [theme](theme.toml) (with a [colors.toml](colors.toml) fallback for older Omarchy releases) pairs incense blue and ember red with a muted olive selection.

![Vespers desktop preview with an editor and music player over the cloister](preview.png)

## Evening scenes

Each painting comes to life for seven seconds. The viewpoint stays fixed as people exchange glances, birds cross the nave, and incense rises. Each silent intro runs at 24 fps and settles into its original 2560×1440 wallpaper.

![Nine Vespers wallpapers in picker order](screenshots/scenes.webp)

| Wallpaper | Intro |
| --- | --- |
| [Vespers](backgrounds/1-vespers.webp) | [Marble saints bow and angels lift their braziers. Gold leaf spirals from the vault as the chandelier swings and the procession kneels.](backgrounds/intros/1-vespers.mp4) |
| [Rose Window](backgrounds/2-rose-window.webp) | [Sixteen panes open like petals. Three become butterflies as the doves bank away and coloured shadows sweep the aisle.](backgrounds/intros/2-rose-window.mp4) |
| [Vesper Cloister](backgrounds/3-vesper-cloister.webp) | [Rain blows through the courtyard. The cypresses bend, leaves scatter and sunlight breaks across the wet marble.](backgrounds/intros/3-vesper-cloister.mp4) |
| [Gilded Chapel](backgrounds/4-gilded-chapel.webp) | [Angels descend and bow as the monstrance rises. Its engraved rays catch in the incense and its reflection travels across the floor.](backgrounds/intros/4-gilded-chapel.mp4) |
| [Candlelit Nave](backgrounds/5-candlelit-nave.webp) | [A child throws a ball. An elder lifts his foot just in time and the hound skids to a stop, then looks back.](backgrounds/intros/5-candlelit-nave.mp4) |
| [Florence Duomo](backgrounds/6-florence-duomo.webp) | [Swifts wheel behind the Duomo at sunset. Windows light across Florence and the boatman’s wake scatters their reflections on the Arno.](backgrounds/intros/6-florence-duomo.mp4) |
| [Vesper Chandeliers](backgrounds/7-vesper-chandeliers.webp) | [The lamplighter touches a taper to the chandelier. The brass swings on its chain as a boy tosses a biscuit to a hound.](backgrounds/intros/7-vesper-chandeliers.mp4) |
| [Gothic Vigil](backgrounds/8-gothic-vigil.webp) | [A handwritten invitation slips out of reach, turns in the light and lands in the woman’s hand.](backgrounds/intros/8-gothic-vigil.mp4) |
| [Sagrada Família](backgrounds/9-sagrada-familia.webp) | [Blue and amber light climb the branching columns. Doves stir dust in the skylight as leaf shadows cross the marble.](backgrounds/intros/9-sagrada-familia.mp4) |

Press **Super + Ctrl + W** (also **Super + Ctrl + Space**, or **Appearance > Background** in the Omarchy menu) to pick a scene. On Omarchy versions with intro support, enable animations in **Appearance** and run these commands to play the next scene:

```bash
omarchy theme bg intro enable
omarchy theme bg next
```

Use `omarchy theme bg intro disable` (or `omarchy theme bg intro toggle`) to keep wallpapers still. This setting applies across themes.

<details>
<summary>Render the intros from the original paintings</summary>

The animation sources live in [tools](tools). Playback needs only the MP4 files. To render them again, install FFmpeg with libx264 and run the following from the repository root with Python 3.12 and uv.

```bash
uv run --no-project --python 3.12 --with numpy==2.6.0 --with opencv-python-headless==5.1.0.95 python tools/render.py
```

Append scene numbers such as `2 9` to rebuild only those clips. The renderer replaces each MP4 after encoding succeeds. Run the same command with `tools/verify.py` in place of `tools/render.py` to check the encoded clips, moving wick positions, lighting cues, frame transitions and final frames.

The renderer uses the [repair plates](tools/plates) to uncover the stonework behind painted smoke and swinging chandeliers. Black marks untouched pixels in the smoke plates. The two fixture plates use an alpha channel around the restored architecture. They were prepared locally using [LaMa](https://huggingface.co/Carve/LaMa-ONNX) and details from the paintings. Rendering needs no model download. The cloister and chapel use perspective and mirror samples from the original artwork instead.

</details>

## Theme options (`theme.toml`)

On Omarchy 4.6+, Vespers uses [`theme.toml`](theme.toml) to configure the full desktop look while keeping [`colors.toml`](colors.toml) for older releases:

- **Hyprland:** Brass-to-olive active border (`45deg`), sharp window corners (`rounding = 0`), warm dark-stone shadows, themed groupbars, and measured window/fade animations.
- **Omarchy shell:** Translucent dark-stone top bar, soft outer drop shadows on popups, menus, notifications, polkit, and the lock screen, warm brass-gold selection highlights, and brass-accented controls.
- **Cursors & hardware:** Selects the **Monolith** cursor set (rendered in Vespers's palette), warm stone Chromium tint, and brass keyboard backlight tint.

## Border colors

The default 45° gradient runs from brass (`#DFB46F`) to olive (`#A8BC82`). For [incense blue](screenshots/incense-blue.webp), update `active_border` in `theme.toml` (or `hyprland_active_border` in `colors.toml` on older Omarchy versions) and run `omarchy theme refresh`:

```toml
# theme.toml ([hyprland])
active_border = "accent blue 45deg"
```

```toml
# colors.toml (older Omarchy releases)
hyprland_active_border = "rgba(dfb46fff) rgba(8fb4c8ff) 45deg"
```

## Install

### From the Omarchy Theme Marketplace

Vespers is listed on the [Omarchy Theme Marketplace](https://themes.omarchy.org/themes/vespers) and on [omarchy.org/themes](https://omarchy.org/themes/). With the [Theme Marketplace plugin](https://plugins.omarchy.org/plugin.html?id=tahayvr.theme-marketplace), search for **Vespers** and press **Enter** to install and apply it directly inside Omarchy.

### From a Git repository

Install directly with the Omarchy CLI, or open the Omarchy menu (**Super + Space**), choose **Install > Style > Theme**, and paste `https://github.com/jpo/omarchy-vespers-theme`:

```bash
omarchy theme install https://github.com/jpo/omarchy-vespers-theme
```

Omarchy strips the `omarchy-` prefix and `-theme` suffix, installing the theme as **Vespers** (`~/.config/omarchy/themes/vespers`) and applying it immediately.

### Updating

- **Marketplace installs:** Use the **Update** button (**Ctrl + U**) in the Theme Marketplace plugin when a newer validated commit is available.
- **Git installs:** Run **Update > Extra Themes** in the Omarchy menu or:

```bash
omarchy theme update
```

If Vespers is currently active after a git update, run `omarchy theme refresh` (or re-select it in the theme picker) to regenerate app configs from any updated theme options.

### Local installation

Symlink (or copy) this directory into `~/.config/omarchy/themes/vespers`, then apply it:

```bash
mkdir -p "$HOME/.config/omarchy/themes"
ln -s "$PWD" "$HOME/.config/omarchy/themes/vespers"
omarchy theme set vespers
```

The theme also appears as **Vespers** in the Omarchy theme picker (**Super + Ctrl + T**, also **Super + Ctrl + Shift + Space**, or **Appearance > Theme**).
