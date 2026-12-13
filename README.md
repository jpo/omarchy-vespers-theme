# Vespers for Omarchy

Candle ivory on warm stone, with a brass-to-olive gradient around the focused window. The [palette](colors.toml) pairs incense blue and ember red with a muted olive selection.

![Vespers desktop preview with an editor and music player over the cloister](preview.png)

## Evening scenes

Each 2560×1440 wallpaper has a silent seven-second intro at 1280×720. The motion settles into the original still.

![Nine Vespers wallpapers in picker order](screenshots/scenes.webp)

| Wallpaper | Intro |
| --- | --- |
| [Vespers](backgrounds/1-vespers.webp) | [Candlelight travels toward the altar.](backgrounds/intros/1-vespers.mp4) |
| [Rose Window](backgrounds/2-rose-window.webp) | [Stained glass casts colored light onto marble.](backgrounds/intros/2-rose-window.mp4) |
| [Vesper Cloister](backgrounds/3-vesper-cloister.webp) | [Mist lifts as the corridor lamps glow.](backgrounds/intros/3-vesper-cloister.mp4) |
| [Gilded Chapel](backgrounds/4-gilded-chapel.webp) | [Gold light spreads from the monstrance across the floor.](backgrounds/intros/4-gilded-chapel.mp4) |
| [Candlelit Nave](backgrounds/5-candlelit-nave.webp) | [Two tapers catch light beneath the rising incense.](backgrounds/intros/5-candlelit-nave.mp4) |
| [Florence Duomo](backgrounds/6-florence-duomo.webp) | [Birds cross the sky as Florence lights up.](backgrounds/intros/6-florence-duomo.mp4) |
| [Vesper Chandeliers](backgrounds/7-vesper-chandeliers.webp) | [Chandeliers glow in sequence down the nave.](backgrounds/intros/7-vesper-chandeliers.mp4) |
| [Gothic Vigil](backgrounds/8-gothic-vigil.webp) | [Candlelight spreads through the incense.](backgrounds/intros/8-gothic-vigil.mp4) |
| [Sagrada Família](backgrounds/9-sagrada-familia.webp) | [Blue and amber light meet in the sanctuary.](backgrounds/intros/9-sagrada-familia.mp4) |

Press **Super + Ctrl + Space** to pick a scene. On Omarchy versions with intro support, enable animations in **Appearance** and run these commands to play the next scene.

```bash
omarchy theme bg intro enable
omarchy theme bg next
```

Use `omarchy theme bg intro disable` to keep wallpapers still. This setting applies across themes.

## Border colors

The default 45° gradient runs from brass (`#DFB46F`) to olive (`#A8BC82`). For [incense blue](screenshots/incense-blue.webp), replace the active border line in `colors.toml` and run `omarchy theme refresh`.

```toml
hyprland_active_border = "rgba(dfb46fff) rgba(8fb4c8ff) 45deg"
```

## Install

### From a Git repository (recommended)

Install directly with Omarchy (or paste `https://github.com/jpo/omarchy-vespers-theme` into **Install > Style > Theme** in the Omarchy menu):

```bash
omarchy theme install https://github.com/jpo/omarchy-vespers-theme.git
```

Omarchy automatically strips the `omarchy-` prefix and `-theme` suffix, installing the theme as **Vespers** (`~/.config/omarchy/themes/vespers`) and applying it immediately.

### Updating

To pull future updates for git-installed themes, run **Update > Extra Themes** in the menu or:

```bash
omarchy theme update
```

If Vespers is currently active, run `omarchy theme refresh` (or re-select it in the theme picker) to regenerate app configs from any updated colors.

### Local installation

Symlink (or copy) this directory into `~/.config/omarchy/themes/vespers`, then apply it:

```bash
mkdir -p "$HOME/.config/omarchy/themes"
ln -s "$PWD" "$HOME/.config/omarchy/themes/vespers"
omarchy theme set vespers
```

The theme also appears as **Vespers** in the Omarchy theme picker.
