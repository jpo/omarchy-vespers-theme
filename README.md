# Vespers for Omarchy

![Vespers preview](preview.png)

Vespers takes its palette from a candlelit Baroque chapel. Near-black stone anchors the desktop, candle ivory keeps text clear, and aged brass marks focus. Incense blue and ember red carry through the terminal colors.

Includes nine 2560×1440 widescreen wallpapers in `backgrounds/` inspired by cathedrals and Catholic sacred art. Cycle through them anytime with `Super + Ctrl + Space` (or `omarchy theme bg next`).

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

## Structure

```text
.
├── backgrounds/
│   ├── 1-vespers.webp            # 2560×1440 Baroque basilica nave
│   ├── 2-rose-window.webp        # 2560×1440 Gothic cathedral rose window
│   ├── 3-vesper-cloister.webp    # 2560×1440 Monastic cloister & Marian relief
│   ├── 4-gilded-chapel.webp      # 2560×1440 Baroque side chapel & monstrance altarpiece
│   ├── 5-candlelit-nave.webp     # 2560×1440 Candlelit Gothic nave (after Pieter Neefs the Elder)
│   ├── 6-florence-duomo.webp     # 2560×1440 Twilight Florence skyline & Duomo over the Arno
│   ├── 7-vesper-chandeliers.webp # 2560×1440 Timber-vaulted nave & chandeliers (after Daniël de Blieck)
│   ├── 8-gothic-vigil.webp       # 2560×1440 Dusk portal & candlelit Gothic nave (after Pieter Neefs the Younger)
│   └── 9-sagrada-familia.webp    # 2560×1440 Basílica de la Sagrada Família nave at Vespers
├── colors.toml                   # Omarchy 4 semantic palette + legacy ANSI keys
├── LICENSE
├── preview.png                   # 1920×1080 (16:9) desktop preview
└── README.md
```

Omarchy generates all app configurations (terminals, shell, Hyprland, Neovim, VS Code, btop, Chromium, etc.) dynamically from `colors.toml`, which also retains legacy numbered ANSI and selection keys for older Omarchy releases.
