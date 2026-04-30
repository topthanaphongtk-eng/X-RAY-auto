"""Verdict Banner — compact full-width strip that shows the final
decision plus a per-classifier breakdown in a single place.

Replaces the old split between `_decision_label` (buried inside the
Statistics frame) and `ResultsPanel` (a squeezed bottom-right corner).
Sits between the canvas and the Stats + Auto Run row so the call-out
reads like a page header: big verdict name, confidence, override chip,
then per-approach rows underneath.
"""
from __future__ import annotations
import tkinter as tk
from tkinter import ttk

from approaches.base_classifier import ClassificationResult
from config.class_labels import LABEL_DISPLAY


class VerdictBanner(ttk.Frame):
    """Final-decision banner. Exposes `decision_label` and `override_btn`
    so the main window can keep its existing refresh logic with minimal
    re-wiring."""

    def __init__(self, parent, on_override=None, **kwargs):
        super().__init__(parent, **kwargs)
        self._on_override = on_override
        self._classifier_rows: dict[str, dict] = {}
        # Track the last verdict drawn so `retint()` can look up the
        # new palette's color for it (palette-switch moves the exact
        # hex value — e.g. dark COLOR_GOOD is #30d158, light is #34c759,
        # so comparing against the stored `fg` alone would miss them).
        self._last_verdict: str | None = None
        self._last_row_verdicts: dict[str, str] = {}
        self._build_ui()

    # ------------------------------------------------------------------
    def _build_ui(self):
        from config.ui_constants import (
            BG_PANEL, BG_DARK, BORDER,
            TEXT_PRIMARY, TEXT_DIM, FONT_BODY)

        self.configure(style="Banner.TFrame")
        style = ttk.Style()
        style.configure("Banner.TFrame", background=BG_PANEL)
        style.configure("BannerInner.TFrame", background=BG_PANEL)
        style.configure("BannerSep.TFrame", background=BORDER)

        # Top dot strip — re-tints to verdict color for visual punch.
        self._accent_strip = tk.Frame(self, height=3, bg=BORDER)
        self._accent_strip.pack(fill=tk.X, side=tk.TOP)

        inner = ttk.Frame(self, style="BannerInner.TFrame")
        inner.pack(fill=tk.BOTH, expand=True, padx=18, pady=(10, 12))

        # === Header row: verdict + confidence + override button ===
        head = ttk.Frame(inner, style="BannerInner.TFrame")
        head.pack(fill=tk.X)

        self.decision_label = tk.Label(
            head, text="—", bg=BG_PANEL, fg=TEXT_PRIMARY,
            font=("Segoe UI", 18, "bold"), anchor=tk.W)
        self.decision_label.pack(side=tk.LEFT)

        self._confidence_label = tk.Label(
            head, text="", bg=BG_PANEL, fg=TEXT_DIM,
            font=("Segoe UI", 10), anchor=tk.W)
        self._confidence_label.pack(side=tk.LEFT, padx=(14, 0), pady=(8, 0))

        self.override_btn = ttk.Button(
            head, text="Override → Good", style="Accent.TButton",
            command=self._invoke_override)
        # Kept unpacked until a deep-only reject surfaces.

        # === Rows section ===
        self._rows_frame = ttk.Frame(inner, style="BannerInner.TFrame")
        self._rows_frame.pack(fill=tk.X, pady=(8, 0))

        self._placeholder = tk.Label(
            self._rows_frame,
            text="Run Detect to see results here.",
            bg=BG_PANEL, fg=TEXT_DIM,
            font=FONT_BODY, anchor=tk.W)
        self._placeholder.pack(fill=tk.X, pady=(4, 0))

    # ------------------------------------------------------------------
    def _invoke_override(self):
        if self._on_override:
            self._on_override()

    # ------------------------------------------------------------------
    def _create_row(self, name: str) -> dict:
        """Build a classifier-row widget set ONCE and keep it alive for
        reuse. Widget creation in Tk — especially frozen PyInstaller
        builds — is expensive (native window-manager calls), so Auto
        Run's per-image update rebuilds were measurably throttling the
        loop to ~1 image/s. Pool-and-mutate keeps the exact same
        widgets in place and only rewrites their text + fg."""
        from config.ui_constants import (
            BG_PANEL, TEXT_PRIMARY, TEXT_DIM, FONT_BODY)

        row = ttk.Frame(self._rows_frame, style="BannerInner.TFrame")
        name_lbl = tk.Label(row, text=name, bg=BG_PANEL, fg=TEXT_PRIMARY,
                             font=FONT_BODY, anchor=tk.W, width=18)
        name_lbl.pack(side=tk.LEFT)
        verdict_lbl = tk.Label(row, text="—", bg=BG_PANEL, fg=TEXT_DIM,
                                font=("Segoe UI", 10, "bold"),
                                anchor=tk.W, width=14)
        verdict_lbl.pack(side=tk.LEFT)
        conf_lbl = tk.Label(row, text="", bg=BG_PANEL, fg=TEXT_DIM,
                             font=("Consolas", 10), anchor=tk.W)
        conf_lbl.pack(side=tk.LEFT)
        return {"frame": row, "name_lbl": name_lbl,
                "verdict_lbl": verdict_lbl, "conf_lbl": conf_lbl}

    def show(self, verdict: str, confidence: float | None,
              all_results: dict[str, ClassificationResult]):
        """Update banner to reflect the latest detection outcome.

        Pool-and-mutate: existing row widgets are reused by classifier
        name. Rows for removed classifiers get `pack_forget`'d but not
        destroyed — they'll be reused if the same name comes back."""
        from config.ui_constants import (
            LABEL_COLORS_HEX, TEXT_PRIMARY, TEXT_DIM)

        display = LABEL_DISPLAY.get(verdict, verdict)
        color = LABEL_COLORS_HEX.get(verdict, TEXT_PRIMARY)
        self.decision_label.config(text=display, fg=color)
        self._accent_strip.config(bg=color)
        self._last_verdict = verdict

        if confidence is not None:
            self._confidence_label.config(
                text=f"confidence {confidence * 100:.0f}%")
        else:
            self._confidence_label.config(text="")

        if self._placeholder.winfo_ismapped():
            self._placeholder.pack_forget()

        # Hide any pooled rows whose classifier isn't in this update.
        current_names = set(all_results.keys())
        for name, row_data in self._classifier_rows.items():
            if name not in current_names and row_data["frame"].winfo_ismapped():
                row_data["frame"].pack_forget()

        # Create missing rows, update all existing ones in-place.
        self._last_row_verdicts = {}
        for name, result in all_results.items():
            row_data = self._classifier_rows.get(name)
            if row_data is None:
                row_data = self._create_row(name)
                self._classifier_rows[name] = row_data

            r_display = LABEL_DISPLAY.get(result.label, result.label)
            r_color = LABEL_COLORS_HEX.get(result.label, TEXT_DIM)
            row_data["verdict_lbl"].config(text=r_display, fg=r_color)
            row_data["conf_lbl"].config(text=f"{result.confidence:.2f}")

            if not row_data["frame"].winfo_ismapped():
                row_data["frame"].pack(fill=tk.X, pady=1)

            self._last_row_verdicts[name] = result.label

    # ------------------------------------------------------------------
    def clear(self):
        """Reset banner to empty state — used on folder change / Reset.
        Row widgets are kept in the pool (just hidden) so the next
        detection reuses them instead of allocating fresh widgets."""
        from config.ui_constants import BG_PANEL, BORDER, TEXT_PRIMARY

        self.decision_label.config(text="—", fg=TEXT_PRIMARY)
        self._confidence_label.config(text="")
        self._accent_strip.config(bg=BORDER)
        for row_data in self._classifier_rows.values():
            if row_data["frame"].winfo_ismapped():
                row_data["frame"].pack_forget()
        self._last_verdict = None
        self._last_row_verdicts.clear()
        if not self._placeholder.winfo_ismapped():
            self._placeholder.pack(fill=tk.X, pady=(4, 0))

    # ------------------------------------------------------------------
    def set_decision_text(self, text: str, color: str | None = None):
        """Low-level text update — used by Auto Run apply_override /
        rollback helpers that need to append '(overridden)' or clear
        mid-run without rebuilding the rows."""
        if color is None:
            from config.ui_constants import TEXT_PRIMARY
            color = TEXT_PRIMARY
        self.decision_label.config(text=text, fg=color)
        self._accent_strip.config(bg=color)

    # ------------------------------------------------------------------
    def retint(self):
        """Re-apply palette colors after a Dark ↔ Light theme switch.

        Raw `tk.Label` / `tk.Frame` widgets captured their `bg` / `fg`
        at construction and don't auto-follow the ttk style. Main
        window calls this from its `_refresh_canvas_bgs` whenever the
        palette mutates. Uses the stored verdict keys (not hex values)
        so palette-swapped COLOR_GOOD / COLOR_REJECT hexes resolve to
        the active palette."""
        from config.ui_constants import (
            BG_PANEL, BORDER, TEXT_PRIMARY, TEXT_DIM, LABEL_COLORS_HEX)

        style = ttk.Style()
        style.configure("Banner.TFrame", background=BG_PANEL)
        style.configure("BannerInner.TFrame", background=BG_PANEL)

        # Resolve the strip + decision-label color from the CURRENT
        # palette using the stored verdict key.
        if self._last_verdict:
            color = LABEL_COLORS_HEX.get(self._last_verdict, TEXT_PRIMARY)
            self.decision_label.config(fg=color)
            self._accent_strip.config(bg=color)
        else:
            self.decision_label.config(fg=TEXT_PRIMARY)
            self._accent_strip.config(bg=BORDER)

        for w in (self.decision_label, self._confidence_label,
                   self._placeholder):
            try:
                w.config(bg=BG_PANEL)
            except tk.TclError:
                pass
        self._confidence_label.config(fg=TEXT_DIM)
        self._placeholder.config(fg=TEXT_DIM)

        # Classifier breakdown rows — each row has 3 child labels
        # (name, verdict chip, probability). Resolve chip color from
        # the stored label so a palette swap of COLOR_GOOD/etc tracks.
        for name, row_data in self._classifier_rows.items():
            frame = row_data["frame"]
            children = frame.winfo_children()
            row_verdict = self._last_row_verdicts.get(name)
            chip_color = LABEL_COLORS_HEX.get(row_verdict, TEXT_DIM)
            if len(children) >= 1:
                children[0].config(bg=BG_PANEL, fg=TEXT_PRIMARY)
            if len(children) >= 2:
                children[1].config(bg=BG_PANEL, fg=chip_color)
            if len(children) >= 3:
                children[2].config(bg=BG_PANEL, fg=TEXT_DIM)
