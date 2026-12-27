# Vespers for Omarchy

Candle ivory on warm stone, with a brass-to-olive gradient around the focused window. The [theme](theme.toml) (with a [colors.toml](colors.toml) fallback for older Omarchy releases) pairs incense blue and ember red with a muted olive selection.

![Vespers desktop preview with an editor and music player over the cloister](preview.png)

## Evening scenes

Each 2560×1440 wallpaper has a silent seven-second intro at 1280×720. The motion settles into the original still.

![Nine Vespers wallpapers in picker order](screenshots/scenes.webp)

| Wallpaper | Intro |
| --- | --- |
| [Vespers](backgrounds/1-vespers.webp) | [From darkness as clerics walk toward the sanctuary, the camera pulls back through the columns while a living flame kindles angel torches, inward candle dominoes, and a figure-eight chandelier cascade before a golden sunburst lights the vaults and marble aisle.](backgrounds/intros/1-vespers.mp4) |
| [Rose Window](backgrounds/2-rose-window.webp) | [From Gothic twilight, the camera pulls back through the piers as a splitting flame ignites 14 candelabra like dominoes, light circles the rose petals, and muted evening beams stream through the stained glass onto the marble.](backgrounds/intros/2-rose-window.mp4) |
| [Vesper Cloister](backgrounds/3-vesper-cloister.webp) | [From deep twilight and a single thurible ember, the camera pulls back along the cloister arcade as cypresses stir, mist drifts, incense curls, corridor lanterns quietly kindle, and soft evening light reveals the Marian relief.](backgrounds/intros/3-vesper-cloister.mp4) |
| [Gilded Chapel](backgrounds/4-gilded-chapel.webp) | [From ruby-lit twilight, the camera pulls back through the fluted columns as 26 tapers kindle inward toward the tabernacle, incense rises from the brass bowl, and sculpted golden rays shine from the monstrance across the cherubs and marble floor.](backgrounds/intros/4-gilded-chapel.mp4) |
| [Candlelit Nave](backgrounds/5-candlelit-nave.webp) | [From twilight as torchbearers, worshippers, and an elder cross the checkered floor, the camera pulls back through the Gothic piers while side chapels and the central chandelier kindle, evening light streams from the clerestory, and the nave congregation stirs to life.](backgrounds/intros/5-candlelit-nave.mp4) |
| [Florence Duomo](backgrounds/6-florence-duomo.webp) | [From dusk over the Arno, the camera pulls back through swaying cypresses as Florence lights up, birds cross the twilight sky, and golden crepuscular shafts break from the clouds to crown the Duomo and Campanile.](backgrounds/intros/6-florence-duomo.mp4) |
| [Vesper Chandeliers](backgrounds/7-vesper-chandeliers.webp) | [From darkness, the camera pulls back through the soaring nave as the central lamplighter raises his taper pole to kindle the brass chandeliers, incense curls upward, and the surrounding congregation and hounds come alive before settling into the still.](backgrounds/intros/7-vesper-chandeliers.mp4) |
| [Gothic Vigil](backgrounds/8-gothic-vigil.webp) | [From twilight, the camera pulls back through the Gothic piers as upper-left shafts illuminate drifting incense and side-chapel candles while walkers, conversing groups, and altar celebrants move across the checkered nave.](backgrounds/intros/8-gothic-vigil.mp4) |
| [Sagrada Família](backgrounds/9-sagrada-familia.webp) | [From twilight, the camera pulls back through the branching columns as an inward candle wave kindles behind the altar, sapphire and ruby-amber stained-glass shafts converge through rising incense, and a golden sunburst radiates from Christ on the Cross.](backgrounds/intros/9-sagrada-familia.mp4) |

Press **Super + Ctrl + W** (also **Super + Ctrl + Space**, or **Appearance > Background** in the Omarchy menu) to pick a scene. On Omarchy versions with intro support, enable animations in **Appearance** and run these commands to play the next scene:

```bash
omarchy theme bg intro enable
omarchy theme bg next
```

Use `omarchy theme bg intro disable` (or `omarchy theme bg intro toggle`) to keep wallpapers still. This setting applies across themes.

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
