"""EVIE color theme — mirrors the zgrey.github.io palette.

Source of truth: the website token block (zgrey.github.io
``src/assets/css/style.css`` ``:root``); keep these hex values in sync with it.
"""

from rich.theme import Theme

# Website CSS custom properties → hex
ACCENT = "#537949"          # --color-accent-primary
ACCENT_BRIGHT = "#6ea262"   # --color-accent-hover
ACCENT_DIM = "#2d3d28"      # --color-accent-dim
TEXT = "#bdb191"             # --color-text-primary
TEXT_SEC = "#a9a076"         # --color-text-secondary
HEADING = "#d0c2a5"         # --color-text-heading
BORDER = "#333333"          # --color-border
BG = "#1a1a1a"              # --color-bg-primary
BG_SEC = "#222222"          # --color-bg-secondary
BG_ELEV = "#2a2a2a"         # --color-bg-elevated

def make_console(**kwargs):
    """Create a Rich Console pre-loaded with the EVIE theme."""
    from rich.console import Console
    return Console(theme=EVIE_THEME, **kwargs)


EVIE_THEME = Theme({
    # Semantic styles used across EVIE
    "accent": ACCENT,
    "accent.bold": f"bold {ACCENT_BRIGHT}",
    "heading": f"bold {HEADING}",
    "muted": TEXT_SEC,
    "info": TEXT,
    "success": ACCENT_BRIGHT,
    "warning": TEXT_SEC,
    "error": "bold red",
    "border": BORDER,
    "table.header": f"bold {HEADING}",
    "table.label": f"bold {TEXT}",
    # Override Rich's default cyan/magenta prompt colors
    "prompt": ACCENT,
    "prompt.choices": TEXT_SEC,
    "prompt.default": ACCENT_DIM,
    # Override Rich's default repr highlighting (blue/cyan numbers, etc.)
    "repr.number": ACCENT_BRIGHT,
    "repr.number_complex": ACCENT_BRIGHT,
    "repr.str": TEXT,
    "repr.bool_true": ACCENT_BRIGHT,
    "repr.bool_false": TEXT_SEC,
    "repr.none": TEXT_SEC,
    "repr.url": ACCENT,
    "repr.path": TEXT,
    "repr.filename": HEADING,
    "repr.attrib_name": TEXT,
    "repr.attrib_value": ACCENT,
    "repr.tag_name": f"bold {ACCENT}",
    "inspect.value.border": BORDER,
})
