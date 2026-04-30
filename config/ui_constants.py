"""Centralized UI constants — iOS 2026 inspired theme (dark default).

The active palette (BG_DARK, BG_PANEL, …) is mutated at runtime by
`apply_palette(mode)` so code that imports individual names still sees
the current theme colors after a switch.
"""

# === Theme: iOS 2026 Dark (default) ===
BG_DARK = "#000000"
BG_PANEL = "#1c1c1e"
BG_HEADER = "#0a0a0a"
BG_INPUT = "#2c2c2e"
BG_ELEVATED = "#2c2c2e"
BORDER = "#38383a"
TEXT_PRIMARY = "#ffffff"
TEXT_SECONDARY = "#ebebf5"
TEXT_DIM = "#8e8e93"
ACCENT = "#0a84ff"
ACCENT_HOVER = "#409cff"
ACCENT_MUTED = "#0a84ff"

COLOR_GOOD = "#30d158"
COLOR_REJECT = "#ff453a"
COLOR_MARGINAL = "#ff9f0a"
COLOR_VOID = "#bf5af2"

# Palette presets — switched at runtime from the View menu.
DARK_PALETTE = {
    "BG_DARK": "#000000",
    "BG_PANEL": "#1c1c1e",
    "BG_HEADER": "#0a0a0a",
    "BG_INPUT": "#2c2c2e",
    "BG_ELEVATED": "#2c2c2e",
    "BORDER": "#38383a",
    "TEXT_PRIMARY": "#ffffff",
    "TEXT_SECONDARY": "#ebebf5",
    "TEXT_DIM": "#8e8e93",
    "ACCENT": "#0a84ff",
    "ACCENT_HOVER": "#409cff",
    "COLOR_GOOD": "#30d158",
    "COLOR_REJECT": "#ff453a",
    "COLOR_MARGINAL": "#ff9f0a",
    "COLOR_VOID": "#bf5af2",
    "CANVAS_BG": "#000000",
    "CHART_BG": "#1c1c1e",
}
LIGHT_PALETTE = {
    "BG_DARK": "#f2f2f7",      # systemGroupedBackground
    "BG_PANEL": "#ffffff",     # secondarySystemBackground
    "BG_HEADER": "#e5e5ea",    # tertiarySystemFill
    "BG_INPUT": "#ffffff",
    "BG_ELEVATED": "#ffffff",
    "BORDER": "#c6c6c8",       # separator
    "TEXT_PRIMARY": "#000000",
    "TEXT_SECONDARY": "#3c3c43",
    "TEXT_DIM": "#8e8e93",
    "ACCENT": "#007aff",       # systemBlue (light)
    "ACCENT_HOVER": "#4099ff",
    "COLOR_GOOD": "#34c759",   # systemGreen (light)
    "COLOR_REJECT": "#ff3b30", # systemRed (light)
    "COLOR_MARGINAL": "#ff9500", # systemOrange
    "COLOR_VOID": "#af52de",   # systemPurple (light)
    "CANVAS_BG": "#f2f2f7",
    "CHART_BG": "#ffffff",
}


def apply_palette(mode: str):
    """Mutate the module-level constants in place so every import of this
    module sees the new palette. Returns the resolved palette dict.
    """
    import sys
    module = sys.modules[__name__]
    palette = LIGHT_PALETTE if mode == "light" else DARK_PALETTE
    for key, val in palette.items():
        setattr(module, key, val)
    # Keep derived color mappings in sync
    module.LABEL_COLORS_HEX = {
        "Good": palette["COLOR_GOOD"],
        "Reject_Epoxy": palette["COLOR_REJECT"],
        "Reject_Marginal": palette["COLOR_MARGINAL"],
        "Reject_SealVoid": palette["COLOR_VOID"],
    }
    module.LABEL_COLORS_TK = module.LABEL_COLORS_HEX
    module.CHART_BAR_COLORS = {
        "Good": palette["COLOR_GOOD"],
        "Marginal": palette["COLOR_MARGINAL"],
        "Epoxy": palette["COLOR_REJECT"],
        "Void": palette["COLOR_VOID"],
    }
    return palette

# Label colors (hex)
LABEL_COLORS_HEX = {
    "Good": COLOR_GOOD,
    "Reject_Epoxy": COLOR_REJECT,
    "Reject_Marginal": COLOR_MARGINAL,
    "Reject_SealVoid": COLOR_VOID,
}
LABEL_COLORS_TK = LABEL_COLORS_HEX

# === Fonts ===
FONT_TITLE = ("Segoe UI", 14, "bold")
FONT_HEADING = ("Segoe UI", 11, "bold")
FONT_BODY = ("Segoe UI", 10)
FONT_SMALL = ("Segoe UI", 9)
FONT_MONO = ("Consolas", 10)
FONT_MONO_SMALL = ("Consolas", 9)
FONT_MONO_LARGE = ("Consolas", 12, "bold")

# === Chart ===
CHART_BAR_COLORS = {
    "Good": COLOR_GOOD,
    "Marginal": COLOR_MARGINAL,
    "Epoxy": COLOR_REJECT,
    "Void": COLOR_VOID,
}
CHART_BG = BG_PANEL
CHART_FONT_LABEL = ("Segoe UI", 10)
CHART_FONT_VALUE = ("Segoe UI", 10, "bold")
CHART_FONT_PCT = ("Segoe UI", 9)

# Canvas
CANVAS_BG = BG_DARK

# === Default parameters ===
# Values baked from the Apr-2026 tuning session on the X-Ray IC set —
# Reset Defaults returns the sliders here, AND fresh installs with no
# saved `last_params.json` pick these up as initial thresholds. Must
# mirror the values in `TraditionalCVClassifier._default_thresholds()`
# and `VoidClassifier._default_thresholds()` so Reset and fresh-load
# stay consistent.
DEFAULT_PARAMS = {
    # Wall detection
    "clahe_clip": 2.0,
    "canny_low": 40,
    "canny_high": 120,
    "search_range": 20,
    "edge_thresh": 0.15,
    # Epoxy decision — score path is primary
    "ep_score_reject": 1.5,
    "ep_score_marginal": 0.95,
    "ep_gap_good": 3,
    "ep_gap_marginal": 2,
    "sv_ring_mean": 142,
    # Void dark-blob thresholds
    "void_area_reject": 45493,
    "void_verydark_reject": 6689,
    # BVD (Bright-Void Detection) thresholds
    "bvd_delta": 25,
    "bvd_max_reject": 271,
    "bvd_tot_reject": 1999,
    # Ring geometry
    "ring_min_corner_radius": 38,
}
