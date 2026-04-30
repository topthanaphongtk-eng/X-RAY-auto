import os
import sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gui.image_panel import ImagePanel
from gui.results_panel import ResultsPanel
from gui.batch_dialog import BatchDialog
from gui.auto_run_dialog import AutoRunDialog  # kept for reference; unused
from gui.parameter_popover import ParameterPopover
from gui import parameters_store
import threading
from gui.roi_draw_popup import ROIDrawPopup
from gui.brightness_flood_popup import BrightnessFloodPopup
from gui.learning_dialog import LearningDialog
from approaches.traditional_cv import TraditionalCVClassifier
from approaches.base_classifier import ClassificationResult
from core.roi_detector import ROIDetector
from config.settings import DATASET_ROOT, SAVED_MODELS_DIR, RESULTS_DIR
from config.class_labels import LABEL_DISPLAY


class _AutoRunSummaryProxy:
    """Shim that accepts the legacy ``config(text="Good: X  Reject: Y")``
    API used by older Auto Run code paths and writes parsed counts into
    the new per-chip labels. Lets the Auto Run redesign stay drop-in
    without touching the worker-thread update routines."""

    def __init__(self, good_label, reject_label):
        self._good = good_label
        self._reject = reject_label

    def config(self, text: str = "", **_kwargs):
        import re
        g = re.search(r"Good:\s*(\d+)", text or "")
        r = re.search(r"Reject:\s*(\d+)", text or "")
        self._good.config(text=g.group(1) if g else "0")
        self._reject.config(text=r.group(1) if r else "0")

    # Keep the `configure` alias that ttk widgets provide.
    configure = config


class MainWindow(tk.Tk):
    """Main application window for X-Ray IC Package Inspection."""

    def __init__(self):
        super().__init__()
        self.title("X-Ray IC Package Inspection System")
        self.geometry("1200x800")
        self.minsize(900, 600)
        # Cleanup local cache dirs when the app closes (covers all
        # paths — X button, Alt-F4, File → Exit).
        self.protocol("WM_DELETE_WINDOW", self._on_app_close)

        # Current theme mode — toggled via View menu
        self._theme_mode = "dark"

        # Apply theme
        self._apply_theme()

        # Use the native Windows title bar so min/max/close buttons work. The
        # previous custom title bar looked nice but broke maximize + taskbar
        # minimize on Windows.

        # Set window icon
        try:
            icon_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                      "xray_icon.ico")
            if os.path.exists(icon_path):
                self.iconbitmap(icon_path)
        except Exception:
            pass

        # Windows AppID so the taskbar shows our icon, not a generic Python
        # icon. No title-bar trick — overrideredirect removed to restore
        # working minimize/maximize.
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "microchip.xray.inspector.1")
        except Exception:
            pass

        # State
        self._current_img = None
        self._current_path = None
        self._image_list = []
        self._current_index = 0
        self._classifiers = {}
        # When Open Folder copies a share-drive lot locally, remember
        # both the on-share source and the local temp dir so Auto Run
        # can write sorted output back to share and cleanup can wipe
        # the temp dir on session end / folder switch.
        self._source_folder: str | None = None
        self._local_cache_dir: str | None = None
        self._current_approach = tk.StringVar(value="Traditional CV")
        self._die_roi_set = False
        self._wall_roi_set = False
        self._bright_ref_set = False
        # Flood-fill brightness calibration — seed + tolerance stored so
        # the region can be re-computed for every new image. Without this
        # the polygon + manual_brightness stays fixed to the values
        # captured at calibration time, which is wrong per-image.
        self._bright_flood_seed: tuple | None = None
        self._bright_flood_tol: int = 15
        self._void_outer_set = False
        self._void_inner_set = False
        self._void_bright_set = False
        self._bright_suppress = False
        self._angle_suppress = False
        self._shared_roi_detector = None  # for extracting package during ROI draw

        # Auto Run state (inline, was in AutoRunDialog)
        self._ar_running = False
        self._ar_stop_flag = False
        self._ar_resume_index = 0
        self._ar_results: list = []
        # Back-pressure event — BG thread waits on this between images
        # so Tk's after() queue doesn't pile up faster than the main
        # thread can drain it. Was the root cause of "Auto Run hangs"
        # on folders with many images.
        self._ar_ui_done = threading.Event()
        self._ar_ui_done.set()
        self._param_popover: ParameterPopover | None = None

        self._init_classifiers()
        # Recall last-used tuning parameters BEFORE UI builds so info bar
        # and sliders reflect the persisted state on startup.
        self._apply_persisted_params()
        self._build_ui()
        self._bind_keys()
        # Populate params label with live classifier thresholds.
        if hasattr(self, "_update_params_label"):
            self._update_params_label()

    def _apply_theme(self):
        """Apply the currently active theme (iOS 2026 dark or light)."""
        from config import ui_constants as uic
        uic.apply_palette(getattr(self, "_theme_mode", "dark"))
        BG_DARK = uic.BG_DARK
        BG_PANEL = uic.BG_PANEL
        BG_HEADER = uic.BG_HEADER
        BG_INPUT = uic.BG_INPUT
        BG_ELEVATED = uic.BG_ELEVATED
        BORDER = uic.BORDER
        TEXT_PRIMARY = uic.TEXT_PRIMARY
        TEXT_SECONDARY = uic.TEXT_SECONDARY
        TEXT_DIM = uic.TEXT_DIM
        ACCENT = uic.ACCENT
        ACCENT_HOVER = uic.ACCENT_HOVER
        COLOR_GOOD = uic.COLOR_GOOD
        self.configure(bg=BG_DARK)

        style = ttk.Style()
        style.theme_use("clam")

        # General — SF Pro-ish feel with Segoe UI at slightly larger size
        style.configure(".", background=BG_DARK, foreground=TEXT_PRIMARY,
                        fieldbackground=BG_INPUT, bordercolor=BORDER,
                        font=("Segoe UI", 10))
        style.configure("TFrame", background=BG_DARK)
        style.configure("TLabel", background=BG_DARK, foreground=TEXT_PRIMARY)
        style.configure("TLabelframe", background=BG_DARK, foreground=ACCENT,
                        borderwidth=0)
        style.configure("TLabelframe.Label", background=BG_DARK,
                        foreground=TEXT_SECONDARY,
                        font=("Segoe UI", 10, "bold"))

        # Buttons — iOS pill feel: elevated surface, subtle hover
        style.configure("TButton", background=BG_ELEVATED, foreground=TEXT_PRIMARY,
                        padding=(12, 6), font=("Segoe UI", 9),
                        borderwidth=0, relief="flat")
        style.map("TButton",
                  background=[("active", BG_INPUT), ("pressed", BG_HEADER)],
                  foreground=[("active", ACCENT)])

        # Success button — iOS green, used for "ROI is set" state
        style.configure("Success.TButton", background=COLOR_GOOD,
                        foreground="#001a00", padding=(12, 6),
                        font=("Segoe UI", 9, "bold"), borderwidth=0,
                        relief="flat")
        style.map("Success.TButton",
                  background=[("active", "#4ce371"), ("pressed", COLOR_GOOD)],
                  foreground=[("active", "#001a00")])

        # Accent button — iOS blue action button
        style.configure("Accent.TButton", background=ACCENT,
                        foreground="#ffffff", padding=(12, 6),
                        font=("Segoe UI", 9, "bold"), borderwidth=0,
                        relief="flat")
        style.map("Accent.TButton",
                  background=[("active", ACCENT_HOVER), ("pressed", ACCENT)])

        # Danger button — iOS purple, used for void-reject actions
        # (matches the Reject_SealVoid color coding across the app).
        from config.ui_constants import COLOR_VOID
        style.configure("Danger.TButton", background=COLOR_VOID,
                        foreground="#ffffff", padding=(12, 6),
                        font=("Segoe UI", 9, "bold"), borderwidth=0,
                        relief="flat")
        style.map("Danger.TButton",
                  background=[("active", "#d28bff"),
                               ("pressed", COLOR_VOID)])

        # Chip button — compact pill (for value chips like brightness/angle)
        style.configure("Chip.TButton", background=BG_INPUT,
                        foreground=TEXT_PRIMARY, padding=(10, 4),
                        font=("Segoe UI", 9), borderwidth=0, relief="flat")
        style.map("Chip.TButton",
                  background=[("active", BG_ELEVATED)],
                  foreground=[("active", ACCENT)])

        # Entry / Combobox
        style.configure("TEntry", fieldbackground=BG_INPUT,
                        foreground=TEXT_PRIMARY, borderwidth=0)
        style.configure("TCombobox", fieldbackground=BG_INPUT,
                        foreground=TEXT_PRIMARY, borderwidth=0)

        # Progressbar
        style.configure("TProgressbar", background=ACCENT, troughcolor=BG_PANEL,
                        borderwidth=0)

        # Scrollbar
        style.configure("TScrollbar", background=BG_PANEL, troughcolor=BG_DARK,
                        borderwidth=0, arrowcolor=TEXT_DIM)

        # Separator
        style.configure("TSeparator", background=BORDER)

        # Notebook / PanedWindow
        style.configure("TPanedwindow", background=BG_DARK)

        # Treeview
        style.configure("Treeview", background=BG_PANEL, foreground=TEXT_PRIMARY,
                        fieldbackground=BG_PANEL, font=("Segoe UI", 9),
                        borderwidth=0)
        style.configure("Treeview.Heading", background=BG_HEADER,
                        foreground=TEXT_SECONDARY, font=("Segoe UI", 9, "bold"))
        style.map("Treeview", background=[("selected", ACCENT)],
                  foreground=[("selected", "#ffffff")])

        # Checkbutton / Radiobutton
        style.configure("TCheckbutton", background=BG_DARK, foreground=TEXT_PRIMARY)
        style.configure("TRadiobutton", background=BG_DARK, foreground=TEXT_PRIMARY)

        # Scale
        style.configure("TScale", background=BG_DARK, troughcolor=BG_PANEL,
                        borderwidth=0)

        # Spinbox
        style.configure("TSpinbox", fieldbackground=BG_INPUT,
                        foreground=TEXT_PRIMARY, borderwidth=0)

    def _switch_theme(self, mode: str):
        """Flip between dark / light palettes at runtime. Re-applies styles,
        refreshes buttons that encode state, and recolors the raw `tk.Canvas`
        / `tk.Text` widgets that don't inherit from ttk themes."""
        if mode == getattr(self, "_theme_mode", None):
            return
        self._theme_mode = mode
        self._apply_theme()
        # Re-apply ROI button styles after style reconfigure so they pick
        # up the new Success.TButton / TButton colors.
        for attr, name, flag in (
            ("_roi_btn", "Die", "_die_roi_set"),
            ("_wall_btn", "Wall", "_wall_roi_set"),
            ("_void_outer_btn", "Void Outer", "_void_outer_set"),
            ("_void_inner_btn", "Void Inner", "_void_inner_set"),
        ):
            btn = getattr(self, attr, None)
            if btn is not None:
                self._update_roi_button(btn, name, getattr(self, flag, False))
        self._refresh_canvas_bgs()
        self.status_var.set(f"Theme: {mode.capitalize()}")

    def _refresh_canvas_bgs(self):
        """Tk's raw `tk.Canvas` / `tk.Text` widgets ignore ttk styles, so
        their background stays locked at whatever was passed to their
        constructor. On theme switch we reach into each such widget and
        reset its `bg` / `fg` to the active palette. Missing this step
        was why the Composite / Stats / Gap canvases kept their dark
        color after switching to Light mode."""
        from config import ui_constants as uic
        canvas_bg = getattr(uic, "CANVAS_BG", uic.BG_PANEL)
        panel_bg = uic.BG_PANEL
        text_fg = uic.TEXT_PRIMARY

        # Main composite / image panel canvas
        if hasattr(self, "image_panel") and hasattr(self.image_panel, "canvas"):
            try:
                self.image_panel.canvas.config(bg=canvas_bg)
            except tk.TclError:
                pass
        # Also any approach panels (all point to the same widget, but
        # iterate set() to be safe)
        for p in set(getattr(self, "_approach_panels", {}).values()):
            if hasattr(p, "canvas"):
                try:
                    p.canvas.config(bg=canvas_bg)
                except tk.TclError:
                    pass

        # Stats pie canvas
        if hasattr(self, "_stats_canvas"):
            try:
                self._stats_canvas.config(bg=panel_bg)
                # Redraw slices/legend in new palette
                self._update_stats_chart()
            except tk.TclError:
                pass

        # Legacy gap_text widget kept as a safety net in case of stale
        # references. The new Gap panel uses `_gap_value_widgets` (see
        # below).
        if hasattr(self, "_gap_text"):
            try:
                self._gap_text.config(bg=panel_bg, fg=text_fg)
            except tk.TclError:
                pass

        # Results panel may have a gap_text stub
        rp = getattr(self, "results_panel", None)
        if rp is not None and hasattr(rp, "gap_text"):
            try:
                rp.gap_text.config(bg=panel_bg, fg=text_fg)
            except tk.TclError:
                pass

        # New Gap panel — explicit registry-based retint (see
        # `_build_gap_panel._gap_retint`). Subtree walker stays as a
        # fallback for anything not in the registry.
        border = uic.BORDER
        text_dim = uic.TEXT_DIM
        text_secondary = uic.TEXT_SECONDARY
        self._retint_gap_panel(panel_bg, text_fg, text_dim,
                                text_secondary, border)
        if hasattr(self, "_gap_panel"):
            self._retint_subtree(self._gap_panel, panel_bg,
                                  text_fg, text_dim, text_secondary, border)

        # Verdict Banner — exposes a dedicated retint() hook.
        if hasattr(self, "_verdict_banner"):
            try:
                self._verdict_banner.retint()
            except tk.TclError:
                pass

        # Auto Run frame — subtree walk handles dim headers / dividers /
        # body labels. Chip VALUES keep their COLOR_GOOD / COLOR_REJECT
        # (passed through because those hex values live in LABEL_COLORS
        # color_set protected by `_retint_subtree`).
        if hasattr(self, "_ar_frame"):
            self._retint_subtree(self._ar_frame, panel_bg,
                                  text_fg, text_dim, text_secondary, border)
        # Canvas background for the breathing dot — Canvas widgets
        # aren't covered by the subtree walker.
        if hasattr(self, "_ar_anim_canvas"):
            try:
                self._ar_anim_canvas.config(bg=panel_bg)
            except tk.TclError:
                pass
        # Re-assert chip value colors in case palette's COLOR_GOOD /
        # COLOR_REJECT moved (Dark #30d158 vs Light #34c759).
        if hasattr(self, "_ar_good_chip"):
            try:
                self._ar_good_chip.config(fg=uic.COLOR_GOOD)
            except tk.TclError:
                pass
        if hasattr(self, "_ar_reject_chip"):
            try:
                self._ar_reject_chip.config(fg=uic.COLOR_REJECT)
            except tk.TclError:
                pass

    def _retint_gap_panel(self, panel_bg, text_fg,
                           text_dim, text_secondary, border):
        """Explicit retint using the registry populated during
        `_build_gap_panel`. Walks each list directly so there's no
        chance of a widget being missed by subtree recursion."""
        reg = getattr(self, "_gap_retint", None)
        if not reg:
            return
        style = ttk.Style()
        style.configure("Gap.TFrame", background=panel_bg)
        for lbl in reg["dim_labels"]:
            try:
                lbl.config(bg=panel_bg, fg=text_dim)
            except tk.TclError:
                pass
        for lbl in reg["secondary_labels"]:
            try:
                lbl.config(bg=panel_bg, fg=text_secondary)
            except tk.TclError:
                pass
        for lbl in reg["primary_labels"]:
            try:
                lbl.config(bg=panel_bg, fg=text_fg)
            except tk.TclError:
                pass
        for lbl in reg["value_labels"]:
            try:
                lbl.config(bg=panel_bg, fg=text_fg)
            except tk.TclError:
                pass
        for sep in reg["separators"]:
            try:
                sep.config(bg=border)
            except tk.TclError:
                pass

    def _retint_subtree(self, root, panel_bg, text_fg,
                         text_dim, text_secondary, border):
        """Walk a widget subtree and repaint any raw tk.Label / tk.Frame
        children to the active palette. Height-1 frames are treated as
        separators (repainted to BORDER). Labels keep their existing
        foreground unless it was the old TEXT_DIM / TEXT_SECONDARY /
        TEXT_PRIMARY — those fallbacks track the active palette."""
        try:
            kids = root.winfo_children()
        except tk.TclError:
            return
        from config.ui_constants import LABEL_COLORS_HEX
        color_set = set(LABEL_COLORS_HEX.values())
        for w in kids:
            try:
                cls = w.winfo_class()
            except tk.TclError:
                continue
            if cls == "Frame":
                try:
                    # Height-1 frames = separator lines.
                    h = int(w.cget("height") or 0)
                except tk.TclError:
                    h = 0
                try:
                    if h == 1:
                        w.config(bg=border)
                    else:
                        w.config(bg=panel_bg)
                except tk.TclError:
                    pass
            elif cls == "Label":
                try:
                    cur_fg = w.cget("fg")
                except tk.TclError:
                    cur_fg = ""
                try:
                    w.config(bg=panel_bg)
                except tk.TclError:
                    pass
                # Preserve labels intentionally colored (verdict chips
                # with one of the LABEL_COLORS_HEX values — Good / Reject
                # Epoxy / Marginal / Void).
                if cur_fg in color_set:
                    continue
                # Role attribute set at build-time (see `_label_small`
                # in `_build_inline_auto_run` / `_section_header` in
                # `_build_gap_panel`). Missing role → TEXT_PRIMARY.
                role = getattr(w, "_role", None)
                if role == "dim":
                    new_fg = text_dim
                elif role == "secondary":
                    new_fg = text_secondary
                else:
                    new_fg = text_fg
                try:
                    w.config(fg=new_fg)
                except tk.TclError:
                    pass
            self._retint_subtree(w, panel_bg, text_fg,
                                   text_dim, text_secondary, border)

    def _init_classifiers(self):
        """Initialize available classifiers."""
        # Traditional CV — die/epoxy/marginal analysis
        self._classifiers["Traditional CV"] = TraditionalCVClassifier()
        # Void Detection — seal-void analysis in the outer ring zone
        from approaches.void_classifier import VoidClassifier
        self._classifiers["Void Detection"] = VoidClassifier()

    # ------------------------------------------------------------------
    # UI helpers — iOS 2026 polish (state chips, popovers, icons)
    # ------------------------------------------------------------------

    _ROI_UNSET = "○"   # hollow circle = not configured
    _ROI_SET = "✓"     # checkmark = configured

    def _roi_button_text(self, name: str, is_set: bool) -> str:
        """Button label prefixed with state glyph so the user sees at a
        glance which ROIs have been taught."""
        glyph = self._ROI_SET if is_set else self._ROI_UNSET
        return f"{glyph}  {name}"

    def _update_roi_button(self, btn, name: str, is_set: bool):
        """Flip label + style between neutral and Success (green) states."""
        if btn is None:
            return
        btn.config(text=self._roi_button_text(name, is_set),
                   style=("Success.TButton" if is_set else "TButton"))

    def _format_bright_chip(self, val: float) -> str:
        if val is None or val < 1:
            return "☀  Auto"
        return f"☀  {int(round(val))}"

    def _format_angle_chip(self, val: float) -> str:
        if val is None or abs(val) < 0.05:
            return "↻  0°"
        return f"↻  {val:+.1f}°"

    def _open_brightness_popover(self):
        """Anchored mini-panel with the brightness slider + calibrate button.
        Replaces the fat toolbar slider — UI stays clean by default and the
        knob is one click away."""
        if getattr(self, "_bright_popover", None) is not None:
            try:
                self._bright_popover.destroy()
            except Exception:
                pass
            self._bright_popover = None
            return

        pop = tk.Toplevel(self)
        pop.wm_overrideredirect(True)
        from config.ui_constants import BG_PANEL, BORDER
        pop.configure(bg=BG_PANEL, bd=1, highlightthickness=1,
                      highlightbackground=BORDER)

        x = self._bright_btn.winfo_rootx()
        y = self._bright_btn.winfo_rooty() + self._bright_btn.winfo_height() + 4
        pop.geometry(f"+{x}+{y}")

        ttk.Label(pop, text="Lead Brightness", background=BG_PANEL,
                  font=("Segoe UI", 9, "bold")).pack(padx=12, pady=(8, 2))
        scale = ttk.Scale(pop, from_=120, to=250, variable=self._bright_var,
                          orient=tk.HORIZONTAL, length=220)
        scale.pack(padx=12, pady=4)

        btn_row = ttk.Frame(pop)
        btn_row.pack(fill=tk.X, padx=12, pady=(4, 10))
        ttk.Button(btn_row, text="Calibrate from ROI",
                   command=lambda: (pop.destroy(),
                                    setattr(self, "_bright_popover", None),
                                    self._toggle_brightness_roi())
                   ).pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Button(btn_row, text="Auto",
                   command=lambda: (self._bright_var.set(0.0))
                   ).pack(side=tk.LEFT, padx=(6, 0))

        def _close(*_):
            try:
                pop.destroy()
            finally:
                self._bright_popover = None

        pop.bind("<FocusOut>", _close)
        pop.bind("<Escape>", _close)
        pop.focus_force()
        self._bright_popover = pop

    # Angle popover intentionally removed — tilt is auto-detected per image
    # and the manual bias is no longer user-exposed (set programmatically).

    def _build_ui(self):
        # Menu
        menubar = tk.Menu(self)
        self.config(menu=menubar)

        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Open Image...", command=self._open_image, accelerator="Ctrl+O")
        file_menu.add_command(label="Open Folder...", command=self._open_folder, accelerator="Ctrl+D")
        file_menu.add_separator()
        file_menu.add_command(label="Export Report...", command=self._export_report, accelerator="Ctrl+E")
        file_menu.add_separator()
        file_menu.add_command(label="Clear Local Cache",
                               command=self._on_clear_all_cache)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.quit)
        menubar.add_cascade(label="File", menu=file_menu)

        run_menu = tk.Menu(menubar, tearoff=0)
        run_menu.add_command(label="Run Detection", command=self._run_detection, accelerator="F5")
        # F6 removed — F5 already runs all approaches
        menubar.add_cascade(label="Run", menu=run_menu)

        view_menu = tk.Menu(menubar, tearoff=0)
        view_menu.add_command(label="Previous Image", command=self._prev_image, accelerator="Left")
        view_menu.add_command(label="Next Image", command=self._next_image, accelerator="Right")
        view_menu.add_separator()
        self._theme_var = tk.StringVar(value=self._theme_mode)
        view_menu.add_radiobutton(label="Dark Theme", value="dark",
                                   variable=self._theme_var,
                                   command=lambda: self._switch_theme("dark"))
        view_menu.add_radiobutton(label="Light Theme", value="light",
                                   variable=self._theme_var,
                                   command=lambda: self._switch_theme("light"))
        menubar.add_cascade(label="View", menu=view_menu)

        ai_menu = tk.Menu(menubar, tearoff=0)
        ai_menu.add_command(label="AI Image Learning...", command=self._open_learning)
        ai_menu.add_separator()
        ai_menu.add_command(label="Point Picker...", command=self._open_point_picker)
        menubar.add_cascade(label="AI Learning", menu=ai_menu)

        # Toolbar
        toolbar = ttk.Frame(self)
        toolbar.pack(fill=tk.X, padx=5, pady=3)

        # Row 1 — file ops + primary action + navigation
        row1 = ttk.Frame(toolbar)
        row1.pack(fill=tk.X, pady=(0, 2))

        ttk.Button(row1, text="📄  Open Image",
                   command=self._open_image).pack(side=tk.LEFT, padx=2)
        ttk.Button(row1, text="📁  Open Folder",
                   command=self._open_folder).pack(side=tk.LEFT, padx=2)
        ttk.Separator(row1, orient=tk.VERTICAL).pack(side=tk.LEFT, padx=6, fill=tk.Y)
        ttk.Button(row1, text="▶  Detect", style="Accent.TButton",
                   command=self._run_detection).pack(side=tk.LEFT, padx=4)
        # Auto Run is now inline in the bottom pane — this toolbar button
        # just scrolls to / highlights the inline section.
        ttk.Button(row1, text="⚙  Parameters",
                   command=self._open_parameter_popover).pack(side=tk.LEFT, padx=2)
        ttk.Separator(row1, orient=tk.VERTICAL).pack(
            side=tk.LEFT, padx=6, fill=tk.Y)
        ttk.Button(row1, text="⤓  Export",
                   command=self._export_report).pack(side=tk.LEFT, padx=2)

        # Navigation — right side of row 1
        nav_frame = ttk.Frame(row1)
        nav_frame.pack(side=tk.RIGHT, padx=5)
        ttk.Button(nav_frame, text="‹", width=3,
                   command=self._prev_image).pack(side=tk.LEFT)
        self.nav_label = ttk.Label(nav_frame, text="—")
        self.nav_label.pack(side=tk.LEFT, padx=6)
        ttk.Button(nav_frame, text="›", width=3,
                   command=self._next_image).pack(side=tk.LEFT)

        # Row 2 — teaching workflow (ROIs + brightness)
        row2 = ttk.Frame(toolbar)
        row2.pack(fill=tk.X)

        self._roi_btn = ttk.Button(row2,
                                    text=self._roi_button_text("Die", False),
                                    command=self._toggle_die_roi)
        self._roi_btn.pack(side=tk.LEFT, padx=2)
        self._wall_btn = ttk.Button(row2,
                                     text=self._roi_button_text("Wall", False),
                                     command=self._toggle_wall_roi)
        self._wall_btn.pack(side=tk.LEFT, padx=2)
        self._void_outer_btn = ttk.Button(row2,
                                           text=self._roi_button_text("Void Outer", False),
                                           command=self._toggle_void_outer_roi)
        self._void_outer_btn.pack(side=tk.LEFT, padx=2)
        self._void_inner_btn = ttk.Button(row2,
                                           text=self._roi_button_text("Void Inner", False),
                                           command=self._toggle_void_inner_roi)
        self._void_inner_btn.pack(side=tk.LEFT, padx=2)

        ttk.Separator(row2, orient=tk.VERTICAL).pack(side=tk.LEFT, padx=6, fill=tk.Y)

        # Brightness chip — click to open brightness popover (teach + slider)
        self._bright_var = tk.DoubleVar(value=0.0)   # 0 = auto
        self._bright_btn = ttk.Button(row2, text="☀  Auto", style="Chip.TButton",
                                       command=self._open_brightness_popover)
        self._bright_btn.pack(side=tk.LEFT, padx=2)
        self._bright_var.trace_add("write", self._on_bright_slider)
        self._bright_live_job = None

        # Void Brightness — separate teach for the ring zone. The ring
        # (lead tips + seal epoxy) has different baseline brightness than
        # the die center (DAP + die metal), so void detection benefits
        # from a reference sampled directly in the ring. When set, the
        # VoidClassifier uses this value instead of die-center p75.
        self._void_bright_set = False
        self._void_bright_btn = ttk.Button(
            row2, text="◐  Void Bright: Auto", style="Chip.TButton",
            command=self._toggle_void_brightness_roi)
        self._void_bright_btn.pack(side=tk.LEFT, padx=2)

        # Angle offset is still applied internally (0 default); removed from UI
        # per user request — kept as an internal Tk var so downstream code that
        # reads/writes `_angle_var` continues to work without branches.
        self._angle_var = tk.DoubleVar(value=0.0)
        self._angle_var.trace_add("write", self._on_angle_slider)
        self._angle_live_job = None

        # Info bar
        info_bar = ttk.Frame(self)
        info_bar.pack(fill=tk.X, padx=5, pady=1)
        self._params_label = ttk.Label(info_bar, text="Params: default (set via Auto Run F8)",
                                        font=("Consolas", 9))
        self._params_label.pack(side=tk.LEFT, padx=5)
        ttk.Button(info_bar, text="Reset Stats", command=self._reset_stats).pack(side=tk.RIGHT, padx=5)

        # Main layout: 3 columns (files | center | results) — center has
        # vertical split (composite canvas + stats/results). File list lets
        # the user click to jump instead of relying on prev/next nav.
        body_pane = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        body_pane.pack(fill=tk.BOTH, expand=True, padx=5, pady=3)

        # Left column: File list (click to jump)
        files_frame = ttk.LabelFrame(body_pane, text="Files")
        body_pane.add(files_frame, weight=2)
        fl_container = ttk.Frame(files_frame)
        fl_container.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)
        fl_scroll = ttk.Scrollbar(fl_container, orient=tk.VERTICAL)
        fl_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        # 2-column Treeview — filename + verdict status. Moves per-file
        # result display into the file list so the Auto Run dialog can
        # ditch its results table (redundant with this view).
        self._file_tree = ttk.Treeview(
            fl_container, columns=("status",), show="tree headings",
            yscrollcommand=fl_scroll.set, selectmode="browse")
        self._file_tree.heading("#0", text="File")
        self._file_tree.heading("status", text="Result")
        self._file_tree.column("#0", width=90, stretch=True, anchor="w")
        self._file_tree.column("status", width=68, stretch=False, anchor="w")
        self._file_tree.pack(fill=tk.BOTH, expand=True)
        fl_scroll.config(command=self._file_tree.yview)
        self._file_tree.bind("<<TreeviewSelect>>", self._on_file_tree_select)
        # Tag config for verdict coloring — updated as each image is analyzed
        self._file_tree.tag_configure("good", foreground="#7ec850")
        self._file_tree.tag_configure("reject_epoxy", foreground="#ff6666")
        self._file_tree.tag_configure("reject_marginal", foreground="#ffb347")
        self._file_tree.tag_configure("reject_void", foreground="#c878e0")
        self._file_tree.tag_configure("current", background="#3a3a42")

        main_pane = ttk.PanedWindow(body_pane, orient=tk.VERTICAL)
        body_pane.add(main_pane, weight=8)

        # Top: Canvas + Gap as a PanedWindow so the user can drag the
        # split. Gives Gap meaningful space by default (~28 %) instead
        # of its old fixed 22-char squeeze.
        top_paned = ttk.PanedWindow(main_pane, orient=tk.HORIZONTAL)
        main_pane.add(top_paned, weight=5)

        composite_wrap = ttk.LabelFrame(top_paned, text="Composite View")
        top_paned.add(composite_wrap, weight=5)
        composite_panel = ImagePanel(composite_wrap)
        composite_panel.pack(fill=tk.BOTH, expand=True)
        composite_panel.canvas.create_text(
            200, 80, text="Open Folder to begin",
            font=("Segoe UI", 12), fill="#727072", tags="guidance")

        # Gap Measurement panel — 2-col grid of labels (see
        # `_build_gap_panel`). Was a single tk.Text widget with mono
        # truncation; now each row is a named ttk.Label so the value
        # column stays aligned and each section has a visual header.
        self._gap_panel = ttk.LabelFrame(top_paned, text="Gap Measurement")
        top_paned.add(self._gap_panel, weight=2)
        self._build_gap_panel(self._gap_panel)

        # Keep `_approach_panels` as a dict alias so existing ROI-overlay
        # handlers (~17 refs) keep working without change — every key
        # points to the SAME composite panel. Iterating `.values()` is
        # idempotent for clear/add ROI ops; _run_detection and
        # _on_auto_run_show composite before display so overwrites don't
        # happen at display time.
        self._approach_panels = {name: composite_panel
                                  for name in self._classifiers.keys()}

        # Verdict banner — full-width strip between canvas and bottom
        # pane. Merges the old decision label + ResultsPanel into one
        # prominent call-out so the user's eye lands on the verdict
        # immediately after each detection.
        from .verdict_banner import VerdictBanner
        self._verdict_banner = VerdictBanner(
            main_pane, on_override=self._on_override_to_good)
        main_pane.add(self._verdict_banner, weight=1)
        # Compatibility aliases so existing `_decision_label.config(...)`
        # call sites + override button refresh logic keep working.
        self._decision_label = self._verdict_banner.decision_label
        self._override_btn = self._verdict_banner.override_btn

        # Bottom: Stats chart (left) + Auto Run (right). Results panel
        # moved into the Verdict Banner above; what used to be a
        # crammed 2:2:1 is now a generous 2:3 split.
        bottom_pane = ttk.PanedWindow(main_pane, orient=tk.HORIZONTAL)
        main_pane.add(bottom_pane, weight=4)

        stats_frame = ttk.LabelFrame(bottom_pane, text="Statistics")
        bottom_pane.add(stats_frame, weight=2)

        from config.ui_constants import BG_PANEL
        self._stats_canvas = tk.Canvas(stats_frame, bg=BG_PANEL, highlightthickness=0)
        self._stats_canvas.pack(fill=tk.BOTH, expand=True)
        self._stats_canvas.bind("<Configure>", lambda e: self._update_stats_chart())
        self._stats_counts = {"Good": 0, "Reject_Epoxy": 0, "Reject_Marginal": 0, "Reject_SealVoid": 0}
        # Per-file verdict map for stats dedup. Re-detecting the same
        # file must not double-count — instead, decrement the previous
        # verdict and increment the new one (no-op if unchanged). Cleared
        # on folder change and Reset Stats.
        self._file_verdicts: dict[str, str] = {}

        self.img_info_label = ttk.Label(stats_frame, text="No image loaded")
        self.img_info_label.pack(fill=tk.X, padx=5, pady=(4, 6))

        # Keep image_panel as first approach panel for compatibility
        self.image_panel = list(self._approach_panels.values())[0] if self._approach_panels else ImagePanel(stats_frame)

        # Auto Run — inline (formerly a modal dialog). Now occupies the
        # right half of the bottom pane with room for iOS-style section
        # blocks inside `_build_inline_auto_run`.
        self._build_inline_auto_run(bottom_pane)

        # Hidden ResultsPanel stub — `show_gap_details`, `clear`, etc.
        # still get called by older code paths. Parent it to a detached
        # frame so it never appears on screen.
        _hidden = ttk.Frame(self)
        self.results_panel = ResultsPanel(_hidden)


        # Status bar
        self.status_var = tk.StringVar(value="Ready | Available approaches: " +
                                       ", ".join(self._classifiers.keys()))
        status_bar = ttk.Label(self, textvariable=self.status_var, relief=tk.SUNKEN,
                                anchor=tk.W)
        status_bar.pack(fill=tk.X, side=tk.BOTTOM, padx=5, pady=2)

    def _bind_keys(self):
        self.bind("<Control-o>", lambda e: self._open_image())
        self.bind("<Control-d>", lambda e: self._open_folder())
        self.bind("<Control-e>", lambda e: self._export_report())
        self.bind("<F5>", lambda e: self._run_detection())
        # F8 now starts the inline Auto Run directly (no popup dialog).
        self.bind("<F8>", lambda e: self._ar_start())
        self.bind("<Left>", lambda e: self._prev_image())
        self.bind("<Right>", lambda e: self._next_image())

    def _open_image(self):
        fpath = filedialog.askopenfilename(
            title="Open X-Ray Image",
            filetypes=[("BMP files", "*.bmp"), ("All images", "*.bmp;*.png;*.jpg"),
                       ("All files", "*.*")],
            initialdir=DATASET_ROOT,
        )
        if fpath:
            self._image_list = [fpath]
            self._current_index = 0
            self._load_current_image()

    def _open_folder(self):
        folder = filedialog.askdirectory(title="Open Folder", initialdir=DATASET_ROOT)
        if not folder:
            return
        files = []
        for root, dirs, fnames in os.walk(folder):
            for fname in sorted(fnames):
                if fname.lower().endswith((".bmp", ".png", ".jpg")):
                    files.append(os.path.join(root, fname))
        if not files:
            messagebox.showinfo(
                "No images",
                "No image files found in the selected folder.")
            return

        # Reset previous lot state + auto-cleanup any previous local
        # cache so %TEMP% doesn't bloat when the user hops between lots.
        self._reset_lot_state()
        self._cleanup_current_cache()

        # Network-drive detection → offer to copy to local cache.
        # Reading 1-MB BMPs over SMB is 50-300 ms/file, which makes
        # both single-click navigation and Auto Run crawl. A one-time
        # local copy cuts per-file I/O to <5 ms.
        final_files = files
        if self._is_network_path(folder):
            ans = self._ask_copy_to_local(folder, len(files))
            if ans == "copy":
                copied = self._copy_to_local_cache(folder, files)
                if copied is not None:
                    final_files = copied

        self._source_folder = folder
        self._image_list = final_files
        self._current_index = 0
        self._refresh_file_tree()
        self._load_current_image()
        mode = "local cache" if final_files is not files else "direct"
        self.status_var.set(
            f"Loaded {len(final_files)} images from {folder}  ({mode})")

    # ------------------------------------------------------------------
    # Share-drive → local-cache helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _is_network_path(path: str) -> bool:
        """Detect UNC paths (\\\\server\\share\\...) and mapped network
        drive letters. Windows-only heuristic — silently returns False
        on other platforms so the rest of the flow is a no-op."""
        if not path:
            return False
        norm = os.path.normpath(path)
        if norm.startswith("\\\\") or norm.startswith("//"):
            return True
        if sys.platform != "win32":
            return False
        drive = os.path.splitdrive(os.path.abspath(norm))[0]
        if not drive:
            return False
        try:
            import ctypes
            DRIVE_REMOTE = 4
            return ctypes.windll.kernel32.GetDriveTypeW(
                drive + "\\") == DRIVE_REMOTE
        except Exception:
            return False

    @staticmethod
    def _strip_window_chrome(window) -> None:
        """Remove the Windows title bar from a Tk Toplevel while
        keeping the window fully managed by the OS (timers, grabs,
        and wait_window all keep working).

        This is the reliable borderless path on Windows — unlike
        `overrideredirect(True)` which makes the window a raw popup
        that can silently drop WM_TIMER / WM_SHOWWINDOW messages,
        breaking animations AND leaving grab_set() stuck with an
        invisible dialog, freezing the whole app.

        Call AFTER the dialog's widgets are packed and you've called
        `update_idletasks()` so the HWND exists. Safe no-op on
        non-Windows platforms."""
        if sys.platform != "win32":
            return
        try:
            import ctypes
            from ctypes import wintypes
            window.update_idletasks()
            user32 = ctypes.windll.user32
            # Tk's `winfo_id()` is the client-area HWND. GetParent
            # walks up to the top-level window frame where styles live.
            child = window.winfo_id()
            hwnd = user32.GetParent(child) or child
            GWL_STYLE = -16
            WS_CAPTION = 0x00C00000
            WS_SYSMENU = 0x00080000
            WS_THICKFRAME = 0x00040000
            WS_MINIMIZEBOX = 0x00020000
            WS_MAXIMIZEBOX = 0x00010000
            SWP_NOMOVE = 0x0002
            SWP_NOSIZE = 0x0001
            SWP_NOZORDER = 0x0004
            SWP_FRAMECHANGED = 0x0020
            user32.GetWindowLongPtrW.restype = ctypes.c_long
            user32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
            user32.SetWindowLongPtrW.restype = ctypes.c_long
            user32.SetWindowLongPtrW.argtypes = [
                wintypes.HWND, ctypes.c_int, ctypes.c_long]
            style = user32.GetWindowLongPtrW(hwnd, GWL_STYLE)
            style &= ~(WS_CAPTION | WS_SYSMENU | WS_THICKFRAME
                        | WS_MINIMIZEBOX | WS_MAXIMIZEBOX)
            user32.SetWindowLongPtrW(hwnd, GWL_STYLE, style)
            user32.SetWindowPos(
                hwnd, 0, 0, 0, 0, 0,
                SWP_FRAMECHANGED | SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER)
        except Exception:
            # Best-effort — if the API fails, dialog keeps its title
            # bar. Not a correctness issue, just a cosmetic fallback.
            pass

    def _ask_copy_to_local(self, folder: str, file_count: int) -> str:
        """Themed picker — two visual cards (network / local) with an
        animated data-flow between them. Returns 'copy' or 'direct'.

        Visual-first design: the body is two big icons + speed hints
        with dots flowing from network → local. Keeps reading
        minimal for users who aren't fluent in English technical copy.
        """
        from config.ui_constants import (
            BG_DARK, BG_PANEL, BG_HEADER, BORDER, ACCENT,
            COLOR_REJECT,
            TEXT_PRIMARY, TEXT_SECONDARY, TEXT_DIM)

        choice = {"v": "direct"}
        dlg = tk.Toplevel(self)
        dlg.title("Network folder detected")
        dlg.resizable(False, False)
        dlg.configure(bg=BG_DARK)
        dlg.transient(self)
        try:
            dlg.grab_set()
        except tk.TclError:
            pass

        self.update_idletasks()
        w, h = 580, 380
        px = self.winfo_rootx() + (self.winfo_width() - w) // 2
        py = self.winfo_rooty() + (self.winfo_height() - h) // 2
        dlg.geometry(f"{w}x{h}+{px}+{py}")

        # Animation state — kept on the dlg so the tick closure has a
        # single anchor, and so _finish can clean up gracefully.
        dlg._anim_offset = 0
        dlg._anim_running = True

        def pick(v):
            dlg._anim_running = False
            choice["v"] = v
            try:
                dlg.grab_release()
            except tk.TclError:
                pass
            dlg.destroy()

        dlg.protocol("WM_DELETE_WINDOW", lambda: pick("direct"))

        tk.Frame(dlg, bg=ACCENT, height=4).pack(fill=tk.X, side=tk.TOP)
        header = tk.Frame(dlg, bg=BG_HEADER)
        header.pack(fill=tk.X, side=tk.TOP)
        tk.Label(header, text="Network folder detected",
                  bg=BG_HEADER, fg=TEXT_PRIMARY,
                  font=("Segoe UI", 14, "bold"),
                  anchor=tk.W).pack(fill=tk.X, padx=22, pady=(16, 2))
        tk.Label(header, text=folder,
                  bg=BG_HEADER, fg=TEXT_DIM,
                  font=("Consolas", 9),
                  anchor=tk.W, wraplength=w - 44,
                  justify=tk.LEFT).pack(fill=tk.X, padx=22, pady=(0, 14))

        # Footer with the two action buttons — labels renamed per
        # user request. "Work on local" is the recommended path so
        # it gets the accent styling.
        footer = tk.Frame(dlg, bg=BG_PANEL)
        footer.pack(fill=tk.X, side=tk.BOTTOM)
        tk.Frame(dlg, bg=BORDER, height=1).pack(
            fill=tk.X, side=tk.BOTTOM)
        btn_row = tk.Frame(footer, bg=BG_PANEL)
        btn_row.pack(pady=14, padx=22, anchor=tk.E)
        ttk.Button(btn_row, text="Work on network",
                    command=lambda: pick("direct")).pack(
            side=tk.LEFT, padx=(0, 10), ipadx=8, ipady=4)
        ttk.Button(btn_row, text="Work on local",
                    style="Accent.TButton",
                    command=lambda: pick("copy")).pack(
            side=tk.LEFT, ipadx=10, ipady=4)

        # Rough time model — calibrated from observed SMB latency on
        # typical lab shares vs NVMe local disk. Meant as a
        # conservative "at a glance" guide, not a wall-clock promise:
        #   Network read per file:  ~200 ms   (SMB round-trip)
        #   Local read per file:    ~3 ms
        #   Per-file CPU work:      ~30 ms    (Traditional CV + Void)
        # Auto Run time = file_count × (read + CPU).
        net_sec = file_count * (0.20 + 0.03)
        loc_sec = file_count * (0.003 + 0.03)
        copy_sec = file_count * 0.15

        def _fmt_time(sec: float) -> str:
            if sec < 60:
                return f"~{int(round(sec))}s"
            m = sec / 60.0
            if m < 10:
                return f"~{m:.1f} min"
            return f"~{int(round(m))} min"

        # Body — two icon cards with animated dots flowing between.
        # Minimal text, visual-first. Left card = network (slower,
        # dimmed), right card = local (faster, accented).
        body = tk.Frame(dlg, bg=BG_DARK)
        body.pack(fill=tk.BOTH, expand=True, padx=22, pady=(18, 14))

        cards = tk.Frame(body, bg=BG_DARK)
        cards.pack(expand=True)

        # Network card — width + height both pinned so pack_propagate
        # has concrete dimensions to honor (a width-only frame with
        # propagate=False collapses to 170×0 and hides its children).
        net = tk.Frame(cards, bg=BG_DARK, width=170, height=200)
        net.pack(side=tk.LEFT, padx=(0, 6))
        net.pack_propagate(False)
        tk.Label(net, text="🌐", bg=BG_DARK, fg=TEXT_SECONDARY,
                  font=("Segoe UI Emoji", 42)).pack(pady=(2, 2))
        tk.Label(net, text="Network",
                  bg=BG_DARK, fg=TEXT_SECONDARY,
                  font=("Segoe UI", 11, "bold")).pack()
        tk.Label(net, text="slower  ·  per-click lag",
                  bg=BG_DARK, fg=COLOR_REJECT,
                  font=("Segoe UI", 9)).pack(pady=(2, 4))
        tk.Label(net,
                  text=f"⏱  {_fmt_time(net_sec)}  per Auto Run",
                  bg=BG_DARK, fg=TEXT_SECONDARY,
                  font=("Segoe UI", 9, "bold")).pack()

        # Flow animation canvas — dots moving left → right to signal
        # the one-time copy step.
        flow = tk.Canvas(cards, width=150, height=140,
                          bg=BG_DARK, highlightthickness=0, bd=0)
        flow.pack(side=tk.LEFT)

        # Local card — see comment on `net` above for why height is
        # explicit.
        loc = tk.Frame(cards, bg=BG_DARK, width=170, height=200)
        loc.pack(side=tk.LEFT, padx=(6, 0))
        loc.pack_propagate(False)
        tk.Label(loc, text="💻", bg=BG_DARK, fg=TEXT_PRIMARY,
                  font=("Segoe UI Emoji", 42)).pack(pady=(2, 2))
        tk.Label(loc, text="Local",
                  bg=BG_DARK, fg=TEXT_PRIMARY,
                  font=("Segoe UI", 11, "bold")).pack()
        tk.Label(loc, text="fast  ·  recommended",
                  bg=BG_DARK, fg=ACCENT,
                  font=("Segoe UI", 9)).pack(pady=(2, 4))
        tk.Label(loc,
                  text=f"⏱  {_fmt_time(loc_sec)}  per Auto Run",
                  bg=BG_DARK, fg=ACCENT,
                  font=("Segoe UI", 9, "bold")).pack()
        tk.Label(loc,
                  text=f"copy once: {_fmt_time(copy_sec)}",
                  bg=BG_DARK, fg=TEXT_DIM,
                  font=("Segoe UI", 8)).pack(pady=(1, 0))

        # Animated data flow — 5 dots cycle left-to-right at constant
        # speed over the 160-wide track. Suggests "files flowing into
        # the local side" so the user reads the flow as a one-time
        # transfer, not ongoing network I/O.
        def _draw_file_icon(cx: int, cy: int):
            """Tiny document icon centered at (cx, cy): white page,
            folded top-right corner, three text lines. ~18×22 px."""
            x, y = cx - 9, cy - 11
            w, h = 18, 22
            fold = 6  # size of the folded corner (diagonal)
            # Page body — polygon with the top-right corner cut so
            # the fold triangle that goes on top reads as a real fold.
            flow.create_polygon(
                x, y,
                x + w - fold, y,
                x + w, y + fold,
                x + w, y + h,
                x, y + h,
                fill="#f5f5f7", outline=ACCENT, width=1)
            # Folded corner.
            flow.create_polygon(
                x + w - fold, y,
                x + w, y + fold,
                x + w - fold, y + fold,
                fill=ACCENT, outline=ACCENT)
            # Three faint "text" lines inside.
            for row_y in (y + 10, y + 14, y + 18):
                flow.create_line(
                    x + 3, row_y, x + w - 4, row_y,
                    fill=BORDER, width=1)

        def _animate():
            if not dlg._anim_running:
                return
            try:
                if not dlg.winfo_exists():
                    return
            except tk.TclError:
                return
            flow.delete("all")
            # Track + arrowhead — y=36 lines up with the 42pt emojis
            # on each side so the files appear to "enter" the 💻 icon.
            y = 36
            flow.create_line(4, y, 146, y, fill=BORDER, width=1)
            flow.create_polygon(
                138, y - 5, 146, y, 138, y + 5,
                fill=BORDER, outline="")
            # Flowing file icons — 3 visible at once at 50 px spacing,
            # moving 2 px/frame × 40 ms/frame ≈ 50 px/s so one file
            # crosses the 150-wide track in ~3 s (feels like a steady
            # transfer, not a frantic blur).
            spacing = 50
            for i in range(3):
                x = (dlg._anim_offset + i * spacing) % (150 + spacing) - 20
                if -15 < x < 155:
                    _draw_file_icon(x, y)
            dlg._anim_offset = (dlg._anim_offset + 2) % spacing
            try:
                dlg.after(40, _animate)
            except tk.TclError:
                pass

        _animate()

        dlg.bind("<Escape>", lambda _e: pick("direct"))
        self._strip_window_chrome(dlg)
        self.wait_window(dlg)
        return choice["v"]

    def _copy_to_local_cache(self, src_folder: str,
                              file_paths: list) -> list | None:
        """Run the NetworkCopyDialog. Returns the list of local paths
        on success, or None if cancelled/failed (caller falls back to
        direct share access)."""
        from gui.network_copy_dialog import NetworkCopyDialog
        import tempfile
        import hashlib

        base = os.path.join(tempfile.gettempdir(), "xray_inspector")
        # Include a short hash of the source path so two lots with the
        # same basename don't collide.
        folder_tag = (
            os.path.basename(os.path.normpath(src_folder)) or "lot")
        h = hashlib.md5(src_folder.encode("utf-8",
                                           errors="ignore")).hexdigest()[:8]
        cache_dir = os.path.join(base, f"{folder_tag}_{h}")

        dlg = NetworkCopyDialog(self, src_folder, cache_dir, file_paths)
        dlg.run_modal()
        if not dlg.success:
            return None
        self._local_cache_dir = cache_dir
        return dlg.local_paths

    def _cleanup_current_cache(self):
        """Delete THIS lot's local cache if present. Called on folder
        switch, app close, and from the Analysis Complete checkbox."""
        cache = getattr(self, "_local_cache_dir", None)
        if not cache:
            return
        try:
            import shutil
            shutil.rmtree(cache, ignore_errors=True)
        finally:
            self._local_cache_dir = None

    def _cleanup_all_caches(self):
        """Wipe the entire xray_inspector temp root — the 'Clear Local
        Cache' menu action."""
        import tempfile
        import shutil
        root = os.path.join(tempfile.gettempdir(), "xray_inspector")
        shutil.rmtree(root, ignore_errors=True)
        self._local_cache_dir = None

    def _on_clear_all_cache(self):
        try:
            self._cleanup_all_caches()
            self.status_var.set("Local cache cleared.")
        except Exception as e:
            messagebox.showerror("Clear cache failed", str(e))

    def _on_app_close(self):
        """Cleanup temp caches before shutdown."""
        try:
            self._cleanup_current_cache()
        except Exception:
            pass
        self.destroy()

    def _clear_workspace_for_next_lot(self):
        """Wipe the file list / image display / stats / verdict banner
        so the user knows the current lot is DONE and the app is ready
        for the next one. Called from the Analysis Complete dialog's
        Close button. Does NOT touch ROI/brightness calibration — the
        tuning stays valid across lots, only per-lot content is reset."""
        self._image_list = []
        self._current_index = 0
        self._current_img = None
        self._current_path = None
        self._source_folder = None
        if hasattr(self, "_file_tree"):
            try:
                self._file_tree.delete(*self._file_tree.get_children())
            except tk.TclError:
                pass
        if hasattr(self, "_verdict_banner"):
            try:
                self._verdict_banner.clear()
            except tk.TclError:
                pass
        if hasattr(self, "nav_label"):
            try:
                self.nav_label.config(text="0/0")
            except tk.TclError:
                pass
        if hasattr(self, "img_info_label"):
            try:
                self.img_info_label.config(text="No image loaded")
            except tk.TclError:
                pass
        # Flush dashboard stats + per-file verdict tags.
        if hasattr(self, "_reset_stats"):
            try:
                self._reset_stats()
            except Exception:
                pass
        if hasattr(self, "status_var"):
            try:
                self.status_var.set(
                    "Ready — open a folder to start the next lot")
            except tk.TclError:
                pass

    def _reset_lot_state(self):
        """Clear all ROI / classifier caches when starting a new lot."""
        if hasattr(self, "_file_verdicts"):
            self._file_verdicts.clear()
        for clf in self._classifiers.values():
            if hasattr(clf, "roi_detector"):
                clf.roi_detector.clear_manual_die_roi()
                clf.roi_detector.clear_manual_wall()
                clf.roi_detector.clear_manual_brightness()
                clf.roi_detector.clear_manual_void_outer()
                if hasattr(clf.roi_detector,
                           "clear_manual_void_outer_polygon"):
                    clf.roi_detector.clear_manual_void_outer_polygon()
                clf.roi_detector.clear_manual_void_inner()
            for attr in ("_last_features", "_last_pkg", "_last_regions", "_last_auto_results"):
                if hasattr(clf, attr):
                    setattr(clf, attr, None)
        self._die_roi_set = False
        self._wall_roi_set = False
        self._bright_ref_set = False
        self._bright_flood_seed = None
        self._void_outer_set = False
        self._void_inner_set = False
        self._void_bright_set = False
        self._update_roi_button(getattr(self, "_roi_btn", None), "Die", False)
        self._update_roi_button(getattr(self, "_wall_btn", None), "Wall", False)
        self._update_roi_button(getattr(self, "_void_outer_btn", None),
                                 "Void Outer", False)
        self._update_roi_button(getattr(self, "_void_inner_btn", None),
                                 "Void Inner", False)
        if hasattr(self, "_bright_btn"):
            self._bright_btn.config(text=self._format_bright_chip(0))
        if hasattr(self, "_bright_var"):
            self._bright_suppress = True
            self._bright_var.set(0.0)
            self._bright_suppress = False
        if hasattr(self, "_angle_var"):
            self._angle_suppress = True
            self._angle_var.set(0.0)
            self._angle_suppress = False
        for clf in self._classifiers.values():
            if hasattr(clf, "roi_detector"):
                clf.roi_detector.clear_angle_offset()
        for panel in self._approach_panels.values():
            panel.remove_roi_overlay("Die")
            panel.remove_roi_overlay("Wall")
            panel.remove_roi_overlay("Bright")
            panel.remove_roi_overlay("VoidBright")
            panel.remove_roi_overlay("VoidOuter")
            panel.remove_roi_overlay("VoidInner")
        # Clear void brightness teach on each classifier too
        for clf in self._classifiers.values():
            if hasattr(clf, "roi_detector") and hasattr(
                    clf.roi_detector, "clear_manual_void_brightness"):
                clf.roi_detector.clear_manual_void_brightness()
        if hasattr(self, "_void_bright_btn"):
            self._void_bright_btn.config(text="◐  Void Bright: Auto")
        self._update_title()

    def _load_current_image(self):
        if not self._image_list:
            return
        fpath = self._image_list[self._current_index]
        img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
        if img is None:
            messagebox.showerror("Error", f"Cannot load: {fpath}")
            return
        self._current_img = img
        self._current_path = fpath
        # Display image on all approach panels
        for p in set(self._approach_panels.values()):
            p._roi_overlays.clear()
            p.display_image(img)
        fname = os.path.basename(fpath)
        self.img_info_label.config(text=f"{fname} | {img.shape[1]}x{img.shape[0]} | "
                                        f"Mean: {img.mean():.1f}")
        self.nav_label.config(text=f"{self._current_index + 1}/{len(self._image_list)}")
        self.results_panel.clear()
        self._sync_file_tree_selection()

    def _refresh_file_tree(self):
        """Repopulate the file list from `_image_list`. Call after folder open."""
        if not hasattr(self, "_file_tree"):
            return
        self._file_tree.delete(*self._file_tree.get_children())
        for idx, fpath in enumerate(self._image_list):
            fname = os.path.basename(fpath)
            # iid = str(idx) for easy index lookup on select.
            # Status column starts empty; filled in by _tag_file_verdict
            # when Detect / Auto Run produces a verdict for this row.
            self._file_tree.insert("", "end", iid=str(idx),
                                    text=fname, values=("",))

    def _sync_file_tree_selection(self):
        """Highlight the current index in the file tree and scroll into view."""
        if not hasattr(self, "_file_tree") or not self._image_list:
            return
        iid = str(self._current_index)
        try:
            self._file_tree.selection_set(iid)
            self._file_tree.see(iid)
        except tk.TclError:
            pass

    def _on_file_tree_select(self, event=None):
        sel = self._file_tree.selection()
        if not sel:
            return
        try:
            idx = int(sel[0])
        except ValueError:
            return
        if idx == self._current_index:
            return
        if 0 <= idx < len(self._image_list):
            self._current_index = idx
            self._load_current_image()

    def _tag_file_verdict(self, idx: int, verdict: str):
        """Color the file row by decision label and fill the Result column
        with a short verdict label. Keeps Auto Run's per-file status
        visible without needing a separate dialog table."""
        if not hasattr(self, "_file_tree"):
            return
        tag_map = {
            "Good": ("good", "Good"),
            "Reject_Epoxy": ("reject_epoxy", "Epoxy"),
            "Reject_Marginal": ("reject_marginal", "Marginal"),
            "Reject_SealVoid": ("reject_void", "Void"),
        }
        pair = tag_map.get(verdict)
        if pair is None:
            return
        tag, label = pair
        try:
            self._file_tree.item(str(idx), values=(label,), tags=(tag,))
        except tk.TclError:
            pass

    def _untag_file_verdict(self, idx: int):
        """Strip the per-row verdict tag and label so the file reverts
        to 'not yet decided'. Used when the user aborts the Auto Run
        confirmation dialog without picking Good or Reject."""
        if not hasattr(self, "_file_tree"):
            return
        try:
            self._file_tree.item(str(idx), values=("",), tags=())
        except tk.TclError:
            pass

    def _prev_image(self):
        if self._image_list and self._current_index > 0:
            self._current_index -= 1
            self._load_current_image()

    def _next_image(self):
        if self._image_list and self._current_index < len(self._image_list) - 1:
            self._current_index += 1
            self._load_current_image()

    def _update_title(self):
        """Update title bar — just the app name. ROI / Brightness
        status is already visible via the sidebar indicators, so
        duplicating it in the title added clutter without signal."""
        title = "  X-Ray IC Package Inspection System"
        self.title(title)
        if hasattr(self, '_title_label'):
            self._title_label.config(text=title)

    def _reset_stats(self):
        self._stats_counts = {"Good": 0, "Reject_Epoxy": 0, "Reject_Marginal": 0, "Reject_SealVoid": 0}
        self._file_verdicts.clear()
        if hasattr(self, "_verdict_banner"):
            self._verdict_banner.clear()
        self._refresh_override_button(None)
        self._update_stats_chart()
        # Clear per-file verdict tags/labels in the file list — Reset
        # Stats should wipe the dashboard completely, including per-file
        # markers, so the next Auto Run starts from a clean slate.
        if hasattr(self, "_file_tree"):
            for iid in self._file_tree.get_children():
                try:
                    self._file_tree.item(iid, values=("",), tags=())
                except tk.TclError:
                    pass

    def _is_deep_only_void_reject(self, verdict: str) -> bool:
        """True only if the final verdict is Reject_SealVoid AND the deep
        dark path was the sole trigger (no primary-dark, no BVD). Uses
        flags exposed by VoidClassifier in `_last_features`."""
        if verdict != "Reject_SealVoid":
            return False
        void_clf = self._classifiers.get("Void Detection")
        if void_clf is None:
            return False
        feats = getattr(void_clf, "_last_features", None)
        if not feats:
            return False
        return bool(feats.get("void_deep_only_reject", False))

    def _refresh_override_button(self, verdict: str | None):
        """Show the override button only when the current verdict is a
        deep-only void reject — the one class operators most often veto
        because it's driven by lot exposure."""
        btn = getattr(self, "_override_btn", None)
        if btn is None:
            return
        if verdict and self._is_deep_only_void_reject(verdict):
            if not btn.winfo_manager():
                btn.pack(side=tk.RIGHT, padx=(6, 0))
        else:
            if btn.winfo_manager():
                btn.pack_forget()

    def _on_override_to_good(self):
        """User vetoed a deep-only void reject — relabel this image as
        Good. Updates stats (dedup-aware), file-tree tag, and decision
        label so the dashboard stays coherent."""
        fpath = self._current_fpath()
        if fpath is None:
            return
        from config.ui_constants import LABEL_COLORS_HEX
        from config.class_labels import LABEL_DISPLAY
        new_verdict = "Good"
        self._record_verdict(fpath, new_verdict)
        self._update_stats_chart()
        if self._current_index is not None:
            self._tag_file_verdict(self._current_index, new_verdict)
        display = LABEL_DISPLAY.get(new_verdict, new_verdict)
        self._verdict_banner.set_decision_text(
            f"{display}  (overridden)",
            LABEL_COLORS_HEX.get(new_verdict))
        self._refresh_override_button(new_verdict)
        self.status_var.set("Override → Good (deep-only void veto)")

    def _record_verdict(self, fpath: str, verdict: str):
        """Dedup-aware stats update. Re-detecting the same file must not
        double-count — decrement the previous verdict before incrementing
        the new one. No-op when the verdict is unchanged."""
        if not fpath:
            return
        prev = self._file_verdicts.get(fpath)
        if prev == verdict:
            return
        if prev and prev in self._stats_counts:
            self._stats_counts[prev] = max(0, self._stats_counts[prev] - 1)
        if verdict in self._stats_counts:
            self._stats_counts[verdict] += 1
        self._file_verdicts[fpath] = verdict

    def _current_fpath(self) -> str | None:
        idx = getattr(self, "_current_index", None)
        if idx is None or not self._image_list:
            return None
        if 0 <= idx < len(self._image_list):
            return self._image_list[idx]
        return None

    def _merge_classifier_features(self) -> dict:
        """Combine `_last_features` from every registered classifier so
        the gap panel (and anything else that consumes features) can
        see metrics owned by non-primary classifiers.

        TraditionalCV owns epoxy-gap scan numbers. VoidClassifier owns
        ring-zone stats (void_ring_mean_all, BVD). Reading only the first
        classifier masked the ring mean as '—' on the gap panel.

        Traditional CV wins on key collisions — it's listed first and
        its epoxy metrics are the canonical source.
        """
        merged = {}
        for clf in self._classifiers.values():
            feats = getattr(clf, "_last_features", None)
            if feats:
                for k, v in feats.items():
                    merged.setdefault(k, v)
        return merged

    def _build_gap_panel(self, parent):
        """Build the Gap Measurement panel as a 2-col label grid.

        Sections: Epoxy Gap, Ring (void), ROI. Each section starts with
        a small TEXT_DIM header, a subtle separator, then row labels
        ('Top', 'Bottom', …) paired with value widgets that get updated
        in `_update_gap_panel`. Avoids the monospace-text truncation of
        the old implementation.

        Also builds an explicit retint registry (`_gap_retint`) so a
        theme switch can reconfigure every widget directly — more
        reliable than walking the subtree and inferring roles from
        widget class alone."""
        from config.ui_constants import (
            BG_PANEL, BORDER, TEXT_PRIMARY, TEXT_DIM, TEXT_SECONDARY,
            FONT_BODY, FONT_SMALL, FONT_MONO_SMALL)

        style = ttk.Style()
        style.configure("Gap.TFrame", background=BG_PANEL)

        outer = ttk.Frame(parent, style="Gap.TFrame")
        outer.pack(fill=tk.BOTH, expand=True, padx=10, pady=(6, 10))

        # Retint registry — filled during build, drained by
        # `_retint_gap_panel` on every theme switch.
        self._gap_retint = {
            "outer": outer,
            "dim_labels": [],      # section headers (TEXT_DIM)
            "secondary_labels": [],# row name labels when strong=False
            "primary_labels": [],  # row name labels when strong=True
            "value_labels": [],    # right-side values (TEXT_PRIMARY)
            "separators": [],      # tk.Frame height=1 (BORDER)
        }

        def _section_header(text):
            lbl = tk.Label(outer, text=text.upper(),
                            bg=BG_PANEL, fg=TEXT_DIM,
                            font=("Segoe UI", 8, "bold"),
                            anchor=tk.W)
            lbl._role = "dim"
            self._gap_retint["dim_labels"].append(lbl)
            lbl.pack(fill=tk.X, pady=(8, 2))
            sep = tk.Frame(outer, bg=BORDER, height=1)
            self._gap_retint["separators"].append(sep)
            sep.pack(fill=tk.X, pady=(0, 4))

        def _kv_row(name, font=FONT_BODY, value_font=FONT_BODY,
                     strong=False):
            row = ttk.Frame(outer, style="Gap.TFrame")
            row.pack(fill=tk.X, pady=1)
            name_lbl = tk.Label(row, text=name,
                                 bg=BG_PANEL,
                                 fg=TEXT_PRIMARY if strong else TEXT_SECONDARY,
                                 font=font, anchor=tk.W,
                                 width=10)
            name_lbl._role = None if strong else "secondary"
            if strong:
                self._gap_retint["primary_labels"].append(name_lbl)
            else:
                self._gap_retint["secondary_labels"].append(name_lbl)
            name_lbl.pack(side=tk.LEFT)
            val = tk.Label(row, text="—",
                            bg=BG_PANEL,
                            fg=TEXT_PRIMARY,
                            font=value_font if not strong
                            else ("Segoe UI", 10, "bold"),
                            anchor=tk.E)
            self._gap_retint["value_labels"].append(val)
            val.pack(side=tk.RIGHT, padx=(0, 4))
            return val

        self._gap_value_widgets: dict[str, tk.Label] = {}

        # Epoxy gap (px)
        _section_header("Epoxy Gap (px)")
        for key, name in [("top", "Top"), ("bottom", "Bottom"),
                           ("left", "Left"), ("right", "Right")]:
            self._gap_value_widgets[f"epoxy_{key}"] = _kv_row(name)
        self._gap_value_widgets["epoxy_min"] = _kv_row(
            "Minimum", strong=True)

        # Ring
        _section_header("Ring (void)")
        self._gap_value_widgets["ring_mean"] = _kv_row("Mean")

        # ROI — coordinates use mono font for alignment
        _section_header("ROI")
        self._gap_value_widgets["die_tb"] = _kv_row(
            "Die T/B", value_font=FONT_MONO_SMALL)
        self._gap_value_widgets["die_lr"] = _kv_row(
            "Die L/R", value_font=FONT_MONO_SMALL)
        self._gap_value_widgets["wall_tb"] = _kv_row(
            "Wall T/B", value_font=FONT_MONO_SMALL)
        self._gap_value_widgets["wall_lr"] = _kv_row(
            "Wall L/R", value_font=FONT_MONO_SMALL)

    def _update_gap_panel(self, features: dict, die=None, wall=None):
        """Write measurement values into the pre-built label widgets.

        Kept the old signature so existing callers don't need changes.
        `features` is expected to carry `epoxy_gap_px_{side}` from
        Traditional CV and `void_ring_mean_all` from Void Detection (the
        `_merge_classifier_features` helper merges both upstream)."""
        widgets = getattr(self, "_gap_value_widgets", None)
        if not widgets:
            return

        def _fmt(v, fallback="—", unit=""):
            if v is None:
                return fallback
            if isinstance(v, float):
                return f"{v:.0f}{unit}"
            return f"{v}{unit}" if v != fallback else v

        for side in ("top", "bottom", "left", "right"):
            widgets[f"epoxy_{side}"].config(
                text=_fmt(features.get(f"epoxy_gap_px_{side}")))
        widgets["epoxy_min"].config(
            text=_fmt(features.get("epoxy_gap_px_min")))
        widgets["ring_mean"].config(
            text=_fmt(features.get("void_ring_mean_all")))

        if die:
            widgets["die_tb"].config(text=f"T{die[0]} B{die[1]}")
            widgets["die_lr"].config(text=f"L{die[2]} R{die[3]}")
        else:
            widgets["die_tb"].config(text="—")
            widgets["die_lr"].config(text="—")
        if wall:
            widgets["wall_tb"].config(
                text=f"T{wall.get('wall_top','?')} "
                      f"B{wall.get('wall_bottom','?')}")
            widgets["wall_lr"].config(
                text=f"L{wall.get('wall_left','?')} "
                      f"R{wall.get('wall_right','?')}")
        else:
            widgets["wall_tb"].config(text="—")
            widgets["wall_lr"].config(text="—")

    def _clear_gap_panel(self):
        widgets = getattr(self, "_gap_value_widgets", None)
        if not widgets:
            return
        for w in widgets.values():
            w.config(text="—")

    def _update_stats_chart(self):
        """Glass-OS style donut chart with subtle outer glow, soft slice
        separators, centered total, and a clean right-side legend.

        Design notes:
          - Donut (not full pie): modern look + space for total in center.
          - Triple-ring glow: outer faint halo → slice arc → darker inner
            ring → hole. Fakes frosted-glass depth on a flat Tk canvas
            (no native blur/alpha available).
          - Single-class guard: Tk `create_arc` with extent=±360 renders
            empty — replaced with `create_oval` for that edge case.
        """
        from config.ui_constants import (CHART_BAR_COLORS, CHART_FONT_LABEL,
                                           CHART_FONT_VALUE)
        c = self._stats_canvas
        c.delete("all")
        cw = c.winfo_width()
        ch = c.winfo_height()
        if cw < 100 or ch < 100:
            return

        counts = self._stats_counts
        total = sum(counts.values())
        slices = [
            ("Good", counts.get("Good", 0), CHART_BAR_COLORS["Good"]),
            ("Marginal", counts.get("Reject_Marginal", 0), CHART_BAR_COLORS["Marginal"]),
            ("Epoxy", counts.get("Reject_Epoxy", 0), CHART_BAR_COLORS["Epoxy"]),
            ("Void", counts.get("Reject_SealVoid", 0), CHART_BAR_COLORS["Void"]),
        ]

        # Glass palette — resolved from the active theme so light mode
        # gets a bright card instead of dark glass.
        from config import ui_constants as uic
        is_light = getattr(self, "_theme_mode", "dark") == "light"
        if is_light:
            BG_GLASS = "#ffffff"
            RING_SHADOW = "#d0d0d5"
            RING_GLOW = "#e8e8ed"
            INK = "#1c1c1e"
            INK_MUTED = "#6e6e72"
        else:
            BG_GLASS = uic.BG_PANEL
            RING_SHADOW = "#15151a"
            RING_GLOW = "#2f2f38"
            INK = "#e9e9ee"
            INK_MUTED = "#9aa0a8"

        # Layout — pie left (55%), legend right (45%)
        pad = 12
        pie_area_w = int(cw * 0.55)
        pie_area_h = ch - pad * 2
        pie_d = max(80, min(pie_area_w, pie_area_h) - pad)
        cx = pad + pie_area_w // 2
        cy = pad + pie_area_h // 2
        r_out = pie_d // 2
        r_in = int(r_out * 0.60)      # donut hole radius
        r_glow = r_out + 6             # outer halo

        # — Outer soft halo (2 concentric faint rings fake a glow)
        c.create_oval(cx - r_glow - 2, cy - r_glow - 2,
                       cx + r_glow + 2, cy + r_glow + 2,
                       outline=RING_GLOW, width=1, fill="")
        c.create_oval(cx - r_glow, cy - r_glow,
                       cx + r_glow, cy + r_glow,
                       outline=RING_SHADOW, width=1, fill="")

        # Outer bounding box for slice arcs
        x1, y1 = cx - r_out, cy - r_out
        x2, y2 = cx + r_out, cy + r_out
        hx1, hy1 = cx - r_in, cy - r_in
        hx2, hy2 = cx + r_in, cy + r_in

        if total == 0:
            c.create_oval(x1, y1, x2, y2, outline=RING_SHADOW, width=1,
                           fill=BG_GLASS)
            c.create_oval(hx1, hy1, hx2, hy2, outline=RING_SHADOW,
                           width=1, fill=BG_GLASS)
            c.create_text(cx, cy - 2, text="No data",
                          font=CHART_FONT_LABEL, fill=INK_MUTED)
            c.create_text(cx, cy + 14, text="Run Detect / Auto Run",
                          font=("Segoe UI", 8), fill=INK_MUTED)
        else:
            import math
            nonzero = [s for s in slices if s[1] > 0]

            if len(nonzero) == 1:
                # Single-class edge: solid donut ring in that color
                _, val, color = nonzero[0]
                c.create_oval(x1, y1, x2, y2, fill=color,
                               outline=RING_SHADOW, width=1)
                c.create_oval(hx1, hy1, hx2, hy2, fill=BG_GLASS,
                               outline=RING_SHADOW, width=1)
            else:
                angle = 90.0
                for _, val, color in slices:
                    if val <= 0:
                        continue
                    extent = (val / total) * 360.0
                    # Main slice (outer ring)
                    c.create_arc(x1, y1, x2, y2,
                                 start=angle, extent=-extent,
                                 fill=color, outline=BG_GLASS, width=2,
                                 style=tk.PIESLICE)
                    angle -= extent
                # Inner hole
                c.create_oval(hx1, hy1, hx2, hy2, fill=BG_GLASS,
                               outline=RING_SHADOW, width=1)

            # Percentage labels on the rim (midway through ring thickness)
            if len(nonzero) > 1:
                angle = 90.0
                r_mid = (r_out + r_in) // 2
                for _, val, color in slices:
                    if val <= 0:
                        continue
                    extent = (val / total) * 360.0
                    pct = val / total * 100
                    if pct >= 6.0:
                        mid_deg = angle - extent / 2.0
                        mid_rad = math.radians(mid_deg)
                        tx = cx + int(r_mid * math.cos(mid_rad))
                        ty = cy - int(r_mid * math.sin(mid_rad))
                        c.create_text(tx, ty, text=f"{pct:.0f}%",
                                      font=("Segoe UI Semibold", 9),
                                      fill="#1a1a1f")
                    angle -= extent

            # Center total — large number + label beneath
            c.create_text(cx, cy - 6, text=f"{total}",
                          font=("Segoe UI Semibold", 16), fill=INK)
            c.create_text(cx, cy + 14, text="total",
                          font=("Segoe UI", 8), fill=INK_MUTED)

        # Legend — right half, card-style rows
        lx = pad + pie_area_w + 4
        ly = pad + 8
        dot_r = 5
        row_h = 22
        for label, val, color in slices:
            pct = (val / total * 100) if total else 0
            # Color dot (filled circle instead of square for softer look)
            c.create_oval(lx, ly + 4, lx + dot_r * 2, ly + 4 + dot_r * 2,
                           fill=color, outline=color)
            c.create_text(lx + dot_r * 2 + 8, ly + 4 + dot_r,
                          text=label, font=("Segoe UI", 10),
                          fill=INK, anchor="w")
            # Right-aligned count + %
            right_txt = f"{val}  ·  {pct:.0f}%"
            c.create_text(cw - pad, ly + 4 + dot_r,
                          text=right_txt, font=("Consolas", 9),
                          fill=INK_MUTED, anchor="e")
            ly += row_h

    def _update_params_label(self):
        """Show current thresholds on info bar so user sees what AutoRun
        sliders actually set. Previous label showed `sv_ring_mean` which
        is a dead key — replaced with the real decision drivers.
        """
        ep_clf = self._classifiers.get("Traditional CV")
        void_clf = self._classifiers.get("Void Detection")
        ep_t = getattr(ep_clf, "thresholds", {}) if ep_clf else {}
        void_t = getattr(void_clf, "thresholds", {}) if void_clf else {}
        self._params_label.config(
            text=(f"Epoxy: score>={ep_t.get('ep_score_reject',1.2):.2f} "
                  f"marginal>={ep_t.get('ep_score_marginal',0.95):.2f} "
                  f"gap_good>={ep_t.get('ep_gap_good',7)}px  |  "
                  f"Void: primary>={void_t.get('void_area_reject',40000)} "
                  f"deep>={void_t.get('void_verydark_reject',8500)}"))

    def _composite_overlays(self, base_img, results: dict):
        """Composite classifier overlays onto one BGR image by diff-mask.

        During Auto Run the background thread is actively mutating the
        classifier's ROI detector state, so reaching into
        `roi_detector.extract_package(base_img)` from the main thread
        can race / block. Prefer `clf._last_pkg` (set during the most
        recent classify call) which is just a numpy array read — safe
        under the GIL. Fall back to live extraction only if we can't
        find any cached pkg.
        """
        import cv2
        import numpy as np

        pkg_gray = None
        for clf in self._classifiers.values():
            cached = getattr(clf, "_last_pkg", None)
            if cached is not None:
                pkg_gray = cached
                break
        if pkg_gray is None:
            for clf in self._classifiers.values():
                if hasattr(clf, "roi_detector"):
                    try:
                        pkg_gray = clf.roi_detector.extract_package(base_img)
                        break
                    except Exception:
                        continue
        if pkg_gray is None:
            return None
        pkg_bgr = cv2.cvtColor(pkg_gray, cv2.COLOR_GRAY2BGR)

        composite = pkg_bgr.copy()
        order = ["Traditional CV", "Void Detection"]
        for name in order:
            ov = results.get(name)
            if ov is None or getattr(ov, "overlay", None) is None:
                continue
            if ov.overlay.shape != pkg_bgr.shape:
                continue
            diff = np.any(ov.overlay != pkg_bgr, axis=2)
            composite[diff] = ov.overlay[diff]
        return composite

    def _run_detection(self):
        if self._current_img is None:
            messagebox.showinfo("No image", "Please open an image first.")
            return

        self.status_var.set("Running all approaches...")
        self.update()

        # Per-image brightness re-calibration — re-flood at the taught
        # seed/tolerance so every image gets its own region/median.
        # No-op when the user hasn't calibrated. Runs on main thread,
        # so it's allowed to refresh the polygon overlay on panels.
        if self._bright_flood_seed is not None:
            self._reapply_brightness_to_image(
                self._current_img, update_ui=True)

        vote = None
        all_results = {}
        try:
            # Clear ROI overlays from the composite panel — classifier
            # overlay is about to take its place. `set()` dedupes since
            # every dict value points to the same panel now.
            for panel in set(self._approach_panels.values()):
                panel._roi_overlays.clear()

            # Run classifiers in a fixed order: epoxy first, then void.
            # Composite strategy relies on this order (void painted on top
            # of epoxy — they occupy non-overlapping zones of the package).
            first_features = None
            ordered_names = sorted(
                self._classifiers.keys(),
                key=lambda n: (0 if n == "Traditional CV" else 1))
            for name in ordered_names:
                clf = self._classifiers[name]
                try:
                    result = clf.classify(self._current_img)
                    all_results[name] = result
                    if first_features is None and hasattr(clf, "_last_features"):
                        first_features = clf._last_features
                except Exception as e:
                    print(f"Error in {name}: {e}")
                    import traceback
                    traceback.print_exc()

            # Composite all overlays → single display call on the shared panel.
            composite = self._composite_overlays(self._current_img, all_results)
            if composite is not None:
                target_panel = next(iter(set(self._approach_panels.values())))
                target_panel.display_image(self._current_img, composite)

            # Final decision — strict majority (tie = Reject)
            if all_results:
                labels = [r.label for r in all_results.values()]
                good_votes = sum(1 for l in labels if l == "Good")
                if good_votes > len(labels) / 2:
                    vote = "Good"
                else:
                    reject_labels = [l for l in labels if l != "Good"]
                    # Pick most severe reject: Epoxy > SealVoid > Marginal
                    severity = {"Reject_Epoxy": 3, "Reject_SealVoid": 2, "Reject_Marginal": 1}
                    vote = max(reject_labels, key=lambda l: severity.get(l, 0)) if reject_labels else "Good"

                # Update verdict banner (replaces decision label + old
                # ResultsPanel display — single source of truth for the
                # per-image verdict call-out).
                vote_confidence = None
                if all_results:
                    try:
                        vote_confidence = max(
                            r.confidence for r in all_results.values()
                            if r.label == vote)
                    except ValueError:
                        vote_confidence = None
                self._verdict_banner.show(vote, vote_confidence, all_results)
                self._refresh_override_button(vote)

                # Update stats count (dedup-aware — re-detecting same
                # file replaces its previous verdict instead of adding)
                self._record_verdict(self._current_fpath(), vote)
                self._update_stats_chart()
                self._tag_file_verdict(self._current_index, vote)

                # Show gap details — now rendered in the side panel next
                # to the Composite View (not inside results panel).
                # Merge features from every classifier so void-specific
                # metrics (ring mean, BVD) populate the gap panel too —
                # TraditionalCV alone never emits `void_ring_mean_all`.
                first_clf = list(self._classifiers.values())[0]
                merged = self._merge_classifier_features()
                if merged:
                    die = first_clf.roi_detector.detected_die_coords
                    wall = first_clf.roi_detector.detected_wall_coords
                    self._update_gap_panel(merged, die, wall)
        except Exception as e:
            import traceback
            traceback.print_exc()
            messagebox.showerror("Detection failed",
                                 f"Error during detection:\n{type(e).__name__}: {e}")
            self.status_var.set(f"Detection error: {type(e).__name__}")
            return
        finally:
            self.update_idletasks()

        self.status_var.set(f"All approaches complete | Decision: {vote if all_results else 'N/A'}")


    def _build_inline_auto_run(self, parent: ttk.PanedWindow) -> None:
        """Inline Auto Run panel — replaces the old AutoRunDialog popup.
        Holds: LOT/Output/Mode inputs, Start/Resume/Stop buttons, progress
        bar + counts, Export CSV. Tuning sliders are NOT here — they live
        in the Parameters popover (toolbar button)."""
        # iOS-style section layout — labels above inputs, consistent
        # padding, horizontal separators between logical groups, a
        # visually-primary Start button, and a generous progress block.
        from config.ui_constants import (
            BG_PANEL, BORDER, TEXT_PRIMARY, TEXT_DIM, TEXT_SECONDARY,
            COLOR_GOOD, COLOR_REJECT, FONT_BODY, FONT_SMALL)

        ar_frame = ttk.LabelFrame(parent, text="Auto Run")
        parent.add(ar_frame, weight=3)
        self._ar_frame = ar_frame

        outer = ttk.Frame(ar_frame)
        outer.pack(fill=tk.BOTH, expand=True, padx=12, pady=(8, 10))

        def _label_small(parent_, text):
            lbl = tk.Label(parent_, text=text,
                            bg=BG_PANEL, fg=TEXT_DIM,
                            font=("Segoe UI", 8, "bold"),
                            anchor=tk.W)
            lbl._role = "dim"
            return lbl

        def _divider():
            tk.Frame(outer, bg=BORDER, height=1).pack(
                fill=tk.X, pady=(8, 8))

        # === Setup section — LOT / Output / Mode ===
        _label_small(outer, "LOT ID").pack(fill=tk.X)
        self._ar_lot_var = tk.StringVar(value="LOT001")
        ttk.Entry(outer, textvariable=self._ar_lot_var).pack(
            fill=tk.X, pady=(2, 8))

        _label_small(outer, "Output Folder").pack(fill=tk.X)
        out_row = ttk.Frame(outer)
        out_row.pack(fill=tk.X, pady=(2, 8))
        self._ar_output_var = tk.StringVar(
            value=os.path.join(os.getcwd(), "Data"))
        ttk.Entry(out_row, textvariable=self._ar_output_var).pack(
            side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(out_row, text="Browse…", width=9,
                    command=self._ar_browse_output).pack(
            side=tk.LEFT, padx=(6, 0))

        _label_small(outer, "Mode").pack(fill=tk.X)
        self._ar_mode_var = tk.StringVar(value="Majority Vote")
        mode_col = ttk.Frame(outer)
        mode_col.pack(fill=tk.X, pady=(2, 0))
        ttk.Radiobutton(
            mode_col, text="Majority Vote",
            variable=self._ar_mode_var, value="Majority Vote",
            command=self._ar_on_mode_changed).pack(anchor=tk.W)
        single_row = ttk.Frame(mode_col)
        single_row.pack(fill=tk.X, pady=(2, 0))
        ttk.Radiobutton(
            single_row, text="Single Approach",
            variable=self._ar_mode_var, value="Single Approach",
            command=self._ar_on_mode_changed).pack(side=tk.LEFT)
        self._ar_approach_var = tk.StringVar(
            value=list(self._classifiers.keys())[0]
            if self._classifiers else "")
        self._ar_approach_combo = ttk.Combobox(
            single_row, textvariable=self._ar_approach_var,
            values=list(self._classifiers.keys()),
            state="disabled", width=20)
        self._ar_approach_combo.pack(side=tk.LEFT, padx=(8, 0))

        _divider()

        # === Action row — Start (primary) / Resume / Stop ===
        action = ttk.Frame(outer)
        action.pack(fill=tk.X)
        self._ar_start_btn = ttk.Button(
            action, text="▶  Start",
            style="Accent.TButton",
            command=self._ar_start)
        self._ar_start_btn.pack(side=tk.LEFT, ipadx=12, ipady=2)
        self._ar_resume_btn = ttk.Button(
            action, text="↻ Resume",
            command=self._ar_resume, state="disabled")
        self._ar_resume_btn.pack(side=tk.LEFT, padx=(8, 0))
        self._ar_stop_btn = ttk.Button(
            action, text="■ Stop",
            command=self._ar_stop, state="disabled")
        self._ar_stop_btn.pack(side=tk.LEFT, padx=(6, 0))

        _divider()

        # === Progress section ===
        _label_small(outer, "Progress").pack(fill=tk.X)
        prog_row = ttk.Frame(outer)
        prog_row.pack(fill=tk.X, pady=(2, 4))
        # Rotating spinner — packed only while Auto Run is running.
        # Lives to the LEFT of the progressbar so it reads as the
        # activity indicator that matches the percentage on the right.
        self._ar_anim_canvas = tk.Canvas(
            prog_row, width=22, height=22,
            bg=BG_PANEL, highlightthickness=0, bd=0)
        self._ar_progress = ttk.Progressbar(prog_row, mode="determinate")
        self._ar_progress.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._ar_pct_label = tk.Label(
            prog_row, text="0%", width=5,
            bg=BG_PANEL, fg=TEXT_PRIMARY,
            font=("Segoe UI", 10, "bold"), anchor=tk.E)
        self._ar_pct_label.pack(side=tk.LEFT, padx=(8, 0))

        self._ar_prog_label = tk.Label(
            outer, text="Ready",
            bg=BG_PANEL, fg=TEXT_SECONDARY,
            font=FONT_BODY, anchor=tk.W)
        self._ar_prog_label._role = "secondary"
        self._ar_prog_label.pack(fill=tk.X, pady=(2, 8))

        # Summary chips — Good / Reject
        chips = ttk.Frame(outer)
        chips.pack(fill=tk.X, pady=(0, 8))

        def _chip(parent_, label_text, color):
            wrap = ttk.Frame(parent_)
            wrap.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 6))
            header_lbl = tk.Label(wrap, text=label_text,
                                   bg=BG_PANEL, fg=TEXT_DIM,
                                   font=("Segoe UI", 8, "bold"),
                                   anchor=tk.W)
            header_lbl._role = "dim"
            header_lbl.pack(fill=tk.X)
            val = tk.Label(wrap, text="0",
                            bg=BG_PANEL, fg=color,
                            font=("Segoe UI", 18, "bold"),
                            anchor=tk.W)
            val.pack(fill=tk.X)
            return val

        self._ar_good_chip = _chip(chips, "GOOD", COLOR_GOOD)
        self._ar_reject_chip = _chip(chips, "REJECT", COLOR_REJECT)
        # Preserve the legacy attribute so existing code that writes to
        # `_ar_summary_label.config(text=…)` keeps working — it's now a
        # hidden proxy that parses "Good: X  Reject: Y" and updates the
        # chips instead.
        self._ar_summary_label = _AutoRunSummaryProxy(
            self._ar_good_chip, self._ar_reject_chip)

        # Export button — secondary, bottom-aligned.
        export_row = ttk.Frame(outer)
        export_row.pack(fill=tk.X)
        ttk.Button(export_row, text="⬇  Export CSV",
                    command=self._ar_export_csv).pack(
            side=tk.RIGHT)

    def _ar_on_mode_changed(self):
        """Enable/disable the approach combobox so it mirrors the
        selected Mode. Readonly when Majority Vote, readable when
        Single Approach — matches the old combobox-based behavior."""
        combo = getattr(self, "_ar_approach_combo", None)
        if combo is None:
            return
        combo.config(
            state="readonly"
            if self._ar_mode_var.get() == "Single Approach"
            else "disabled")

    def _open_parameter_popover(self):
        """Open (or focus) the Parameters popover."""
        if self._param_popover is not None:
            try:
                self._param_popover.lift()
                self._param_popover.focus_force()
                return
            except tk.TclError:
                self._param_popover = None
        pop = ParameterPopover(
            self, self._classifiers,
            on_change=self._apply_live_params,
            on_preview=self._on_popover_preview)
        self._param_popover = pop

    def _apply_live_params(self, params: dict) -> None:
        """Called from popover on every slider change (debounced) — push
        to classifiers and refresh current image. Also persists to disk."""
        parameters_store.save_params(params)
        self._push_params_to_classifiers(params)
        # Live re-detect so user sees the impact immediately
        if self._current_img is not None:
            try:
                self._run_detection()
            except Exception:
                import traceback; traceback.print_exc()

    def _on_popover_preview(self, params: dict) -> None:
        self._push_params_to_classifiers(params)
        if self._current_img is not None:
            self._run_detection()

    def _push_params_to_classifiers(self, params: dict) -> None:
        """Propagate a slider dict to every classifier. Same contract as
        the old AutoRunDialog._apply_params_to_classifiers."""
        wall_keys = ("clahe_clip", "canny_low", "canny_high",
                      "search_range", "edge_thresh")
        int_keys = {"ep_gap_good", "ep_gap_marginal", "sv_ring_mean",
                    "void_area_reject", "void_verydark_reject",
                    "bvd_delta", "bvd_max_reject", "bvd_tot_reject",
                    "ring_min_corner_radius"}
        float_keys = {"ep_score_reject", "ep_score_marginal"}

        wall_params = {k: v for k, v in params.items() if k in wall_keys}
        threshold_params: dict = {}
        for k, v in params.items():
            if k in int_keys:
                threshold_params[k] = int(round(v))
            elif k in float_keys:
                threshold_params[k] = round(float(v), 2)

        clfs = list(self._classifiers.values())
        ref_detector = clfs[0].roi_detector if clfs else None

        for clf in clfs:
            det = clf.roi_detector
            det.set_detection_params(wall_params)
            if ref_detector and ref_detector != det:
                if ref_detector.has_manual_die_roi():
                    det._die_template = ref_detector._die_template
                    det._manual_roi_size = ref_detector._manual_roi_size
                    det._manual_roi_origin = ref_detector._manual_roi_origin
                if ref_detector.has_manual_wall():
                    det._manual_wall = ref_detector._manual_wall
                if ref_detector.has_manual_brightness():
                    det._manual_brightness = ref_detector._manual_brightness
                if (hasattr(ref_detector, "has_manual_void_brightness")
                        and ref_detector.has_manual_void_brightness()):
                    det._manual_void_brightness = (
                        ref_detector._manual_void_brightness)
                det._angle_offset = ref_detector._angle_offset
            if hasattr(clf, "thresholds"):
                clf.thresholds.update(threshold_params)

        # Info bar may not exist yet during startup param-recall — guard.
        if hasattr(self, "_params_label"):
            self._update_params_label()

    def _apply_persisted_params(self) -> None:
        """Load last-used params from disk (if any) and apply to classifiers."""
        params = parameters_store.load_params()
        if params:
            self._push_params_to_classifiers(params)

    # ── Auto Run runner ─────────────────────────────────────────────
    def _ar_browse_output(self):
        d = filedialog.askdirectory(title="Select Output Folder")
        if d:
            self._ar_output_var.set(d)

    def _ar_start(self):
        if not self._image_list:
            messagebox.showinfo("No images", "Please open a folder first.")
            return
        if self._ar_running:
            return
        lot_id = self._ar_lot_var.get().strip()
        if not lot_id:
            messagebox.showwarning(
                "LOT ID Required", "Please enter a LOT ID before starting.")
            return
        import re
        if not re.match(r'^[A-Za-z0-9_\-\.]+$', lot_id):
            messagebox.showwarning(
                "Invalid LOT ID",
                "LOT ID can only contain letters, numbers, _ - .")
            return
        lot_path = os.path.join(self._ar_output_var.get(), lot_id)
        if os.path.exists(lot_path):
            messagebox.showerror(
                "LOT ID Duplicate",
                f"Folder already exists:\n{lot_path}\n\n"
                "Please use a different LOT ID.")
            return

        self._reset_stats()
        self._ar_resume_index = 0
        self._ar_results.clear()
        self._ar_progress["maximum"] = len(self._image_list)
        self._ar_progress["value"] = 0
        self._ar_launch_thread()

    def _ar_resume(self):
        if self._ar_running:
            return
        self._ar_prog_label.config(
            text=f"Resuming from image {self._ar_resume_index + 1}…")
        self._ar_launch_thread()

    def _ar_stop(self):
        self._ar_stop_flag = True

    def _ar_launch_thread(self):
        self._ar_running = True
        self._ar_stop_flag = False
        self._ar_start_btn.config(state="disabled")
        self._ar_resume_btn.config(state="disabled")
        self._ar_stop_btn.config(state="normal")
        self._start_ar_animation()
        threading.Thread(target=self._ar_run_analysis, daemon=True).start()

    def _ar_run_analysis(self):
        mode = self._ar_mode_var.get()
        single = (self._ar_approach_var.get()
                  if mode == "Single Approach" else None)
        active_clfs = ({single: self._classifiers[single]}
                        if single else self._classifiers)

        total = len(self._image_list)
        good_count = sum(1 for r in self._ar_results if r["decision"] == "Good")
        reject_count = sum(1 for r in self._ar_results if r["decision"] != "Good")

        for idx in range(self._ar_resume_index, total):
            if self._ar_stop_flag:
                self._ar_resume_index = idx
                break
            fpath = self._image_list[idx]
            fname = os.path.basename(fpath)
            img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            # Per-image brightness re-calibration (BG thread — no UI).
            # `_reapply_brightness_to_image` only mutates classifier
            # thresholds under `update_ui=False`, which is thread-safe.
            if self._bright_flood_seed is not None:
                self._reapply_brightness_to_image(img, update_ui=False)

            row_results = {}
            for name, clf in active_clfs.items():
                try:
                    row_results[name] = clf.classify(img)
                except Exception as e:
                    print(f"Error classifying {fname} with {name}: {e}")
            if not row_results:
                continue

            decision = self._ar_decide(row_results, mode)

            # Deep-only void reject — the most exposure-sensitive path,
            # where operators sometimes need to veto. Pause the run,
            # show the image, then prompt for confirmation. User's
            # choice (Good / keep Reject) becomes the final decision.
            void_clf_in = active_clfs.get("Void Detection")
            deep_only = False
            if decision == "Reject_SealVoid" and void_clf_in is not None:
                feats = getattr(void_clf_in, "_last_features", None) or {}
                deep_only = bool(feats.get("void_deep_only_reject", False))

            if deep_only:
                # Snapshot the previous verdict for this file BEFORE the
                # preliminary UI update records a tentative Reject — if
                # the user aborts via the dialog's X button, rollback
                # restores this instead of leaving a phantom "Void" tag.
                prev_verdict = self._file_verdicts.get(fpath)

                # 1. Show the image with the CLASSIFIER verdict first
                #    (preliminary counts assume the reject stands) so
                #    the user can see exactly what the algorithm saw.
                prelim_good = good_count
                prelim_reject = reject_count + 1
                self._ar_ui_done.wait(timeout=5.0)
                self._ar_ui_done.clear()
                self.after(0, self._ar_update_ui_safe, idx, total, fname,
                            row_results, decision, img, prelim_good,
                            prelim_reject, fpath)
                # 2. Wait for that UI update to complete so the canvas
                #    actually shows the purple blob before the dialog
                #    opens on top.
                self._ar_ui_done.wait(timeout=5.0)
                # 3. Modal dialog on main thread, worker blocks here.
                pause_holder = {"verdict": None,
                                 "aborted": False,
                                 "event": threading.Event()}
                self.after(0, self._ar_prompt_deep_reject,
                           fpath, fname, pause_holder)
                pause_holder["event"].wait()

                # 4a. Abort path — user hit X. Roll back the tentative
                #     reject (stats, file tag, decision label) and stop
                #     the run at this index so Resume picks up here.
                if pause_holder["aborted"]:
                    self.after(0, self._ar_rollback_verdict, fpath,
                               prev_verdict, good_count, reject_count)
                    self._ar_stop_flag = True
                    self._ar_resume_index = idx
                    self._ar_ui_done.set()
                    break

                # 4b. Normal path — user decided.
                final_decision = pause_holder["verdict"] or decision
                if final_decision == "Good":
                    good_count += 1
                else:
                    reject_count += 1
                self._ar_results.append({
                    "filename": fname, "path": fpath,
                    "results": row_results, "decision": final_decision,
                })
                # 5. If the user overrode, fix the decision label,
                #    summary counter, file tag, and stats. Otherwise
                #    the preliminary display is already correct.
                if final_decision != decision:
                    self.after(0, self._ar_apply_override, fpath,
                               final_decision, good_count, reject_count)
                # 6. Ensure back-pressure event is set so the next
                #    iteration's wait() passes immediately (we already
                #    drained step 2's wait).
                self._ar_ui_done.set()
                continue

            if decision == "Good":
                good_count += 1
            else:
                reject_count += 1
            self._ar_results.append({
                "filename": fname, "path": fpath,
                "results": row_results, "decision": decision,
            })

            # Wait for main thread to finish processing the PREVIOUS UI
            # update before scheduling this one — keeps Tk's after()
            # queue drained and prevents the event loop from falling
            # hopelessly behind (which was manifesting as "Auto Run
            # hangs / freezes" on large folders).
            self._ar_ui_done.wait(timeout=5.0)
            self._ar_ui_done.clear()
            self.after(0, self._ar_update_ui_safe, idx, total, fname,
                        row_results, decision, img, good_count,
                        reject_count, fpath)

        self.after(0, self._ar_on_complete, good_count, reject_count)

    def _ar_update_ui_safe(self, *args, **kwargs):
        """Wrapper that always releases the back-pressure event, even if
        the actual UI update raises. Otherwise a single broken frame
        would deadlock the run."""
        try:
            self._ar_update_ui(*args, **kwargs)
        finally:
            self._ar_ui_done.set()

    def _ar_prompt_deep_reject(self, fpath: str, fname: str,
                                holder: dict):
        """Modal dialog shown mid-Auto-Run when a deep-only void reject
        fires. Worker thread is blocked on `holder['event']` until the
        user picks a verdict.

        Styled to match the app's iOS-dark theme. No close button —
        operator MUST pick Good or Reject for the run to continue.
        Stop remains available from the Auto Run panel.
        """
        from config.ui_constants import (
            BG_DARK, BG_PANEL, BG_HEADER, BORDER, COLOR_VOID,
            TEXT_PRIMARY, TEXT_SECONDARY, TEXT_DIM)

        dlg = tk.Toplevel(self)
        dlg.title("Confirm Deep-Dark Reject")
        dlg.geometry("500x280")
        dlg.resizable(False, False)
        dlg.configure(bg=BG_DARK)
        dlg.transient(self)
        try:
            dlg.grab_set()
        except tk.TclError:
            pass

        # Center over parent window.
        self.update_idletasks()
        px = self.winfo_rootx()
        py = self.winfo_rooty()
        pw = self.winfo_width()
        ph = self.winfo_height()
        dlg_w, dlg_h = 500, 280
        dlg.geometry(
            f"{dlg_w}x{dlg_h}+{px + (pw - dlg_w) // 2}"
            f"+{py + (ph - dlg_h) // 2}")

        def resolve(verdict: str):
            holder["verdict"] = verdict
            holder["aborted"] = False
            holder["event"].set()
            try:
                dlg.grab_release()
            except tk.TclError:
                pass
            dlg.destroy()

        def abort():
            """User hit X — stop Auto Run without deciding this image.
            The image reverts to 'not yet decided' state; if Auto Run is
            resumed or the image re-detected, it'll be re-evaluated."""
            holder["verdict"] = None
            holder["aborted"] = True
            holder["event"].set()
            try:
                dlg.grab_release()
            except tk.TclError:
                pass
            dlg.destroy()

        dlg.protocol("WM_DELETE_WINDOW", abort)

        # === Top bar — colored accent strip + heading ===
        top_bar = tk.Frame(dlg, bg=COLOR_VOID, height=4)
        top_bar.pack(fill=tk.X)

        header = tk.Frame(dlg, bg=BG_HEADER)
        header.pack(fill=tk.X)
        tk.Label(header,
                  text="● Deep-Dark Void Detected",
                  bg=BG_HEADER, fg=COLOR_VOID,
                  font=("Segoe UI", 12, "bold"),
                  anchor=tk.W).pack(fill=tk.X, padx=16, pady=(10, 2))
        tk.Label(header,
                  text="Auto Run paused — please review",
                  bg=BG_HEADER, fg=TEXT_DIM,
                  font=("Segoe UI", 9),
                  anchor=tk.W).pack(fill=tk.X, padx=16, pady=(0, 10))

        # === Body ===
        body = tk.Frame(dlg, bg=BG_DARK)
        body.pack(fill=tk.BOTH, expand=True, padx=16, pady=(14, 6))

        tk.Label(body, text="File",
                  bg=BG_DARK, fg=TEXT_DIM,
                  font=("Segoe UI", 8),
                  anchor=tk.W).pack(fill=tk.X)
        tk.Label(body, text=fname,
                  bg=BG_DARK, fg=TEXT_PRIMARY,
                  font=("Consolas", 11),
                  anchor=tk.W).pack(fill=tk.X, pady=(0, 10))

        tk.Label(body,
                  text=("จุดดำเข้มจัดในภาพนี้เป็น void จริง\n"
                        "หรือเป็นเพียง shadow / ข้อจำกัดของแสง?"),
                  bg=BG_DARK, fg=TEXT_SECONDARY,
                  font=("Segoe UI", 10),
                  justify=tk.LEFT,
                  anchor=tk.W).pack(fill=tk.X)

        tk.Label(body,
                  text=("ปุ่มลัด:  G = Good    R = Reject\n"
                        "กด ✕ เพื่อหยุด Auto Run "
                        "(รูปนี้จะยังไม่ตัดสิน จนกว่าจะถูก detect ใหม่)"),
                  bg=BG_DARK, fg=TEXT_DIM,
                  font=("Segoe UI", 8),
                  justify=tk.LEFT,
                  anchor=tk.W).pack(fill=tk.X, pady=(10, 0))

        # === Footer separator + buttons ===
        sep = tk.Frame(dlg, bg=BORDER, height=1)
        sep.pack(fill=tk.X)

        footer = tk.Frame(dlg, bg=BG_PANEL)
        footer.pack(fill=tk.X, side=tk.BOTTOM)
        btn_row = tk.Frame(footer, bg=BG_PANEL)
        btn_row.pack(pady=12)

        good_btn = ttk.Button(
            btn_row, text="✓  Good",
            style="Success.TButton",
            command=lambda: resolve("Good"))
        good_btn.pack(side=tk.LEFT, padx=6, ipadx=10)
        rej_btn = ttk.Button(
            btn_row, text="✕  Reject Void",
            style="Danger.TButton",
            command=lambda: resolve("Reject_SealVoid"))
        rej_btn.pack(side=tk.LEFT, padx=6, ipadx=10)

        for key in ("<g>", "<G>"):
            dlg.bind(key, lambda _e: resolve("Good"))
        for key in ("<r>", "<R>"):
            dlg.bind(key, lambda _e: resolve("Reject_SealVoid"))
        dlg.bind("<Escape>", lambda _e: None)  # swallow Escape
        good_btn.focus_set()

    def _ar_rollback_verdict(self, fpath: str,
                              prev_verdict: str | None,
                              good_count: int, reject_count: int):
        """Undo the preliminary verdict shown before the user aborted
        the Deep-Dark confirmation dialog. Restores the previous verdict
        (if any) or clears the file row entirely, then refreshes the
        stats chart, summary counter, and decision label so the
        dashboard honestly reflects 'not yet decided' for this image."""
        # Drop the tentative Reject_SealVoid record and put back
        # whatever verdict the file had BEFORE Auto Run touched it.
        cur = self._file_verdicts.get(fpath)
        if cur in self._stats_counts:
            self._stats_counts[cur] = max(
                0, self._stats_counts[cur] - 1)
        if prev_verdict:
            if prev_verdict in self._stats_counts:
                self._stats_counts[prev_verdict] += 1
            self._file_verdicts[fpath] = prev_verdict
            if fpath in self._image_list:
                self._tag_file_verdict(
                    self._image_list.index(fpath), prev_verdict)
        else:
            self._file_verdicts.pop(fpath, None)
            if fpath in self._image_list:
                self._untag_file_verdict(
                    self._image_list.index(fpath))

        self._update_stats_chart()
        if hasattr(self, "_verdict_banner"):
            self._verdict_banner.clear()
        self._refresh_override_button(None)
        if hasattr(self, "_ar_summary_label"):
            self._ar_summary_label.config(
                text=f"Good: {good_count}  Reject: {reject_count}")
        if hasattr(self, "_ar_prog_label"):
            self._ar_prog_label.config(
                text="Auto Run stopped — image not decided")
        self.status_var.set(
            "Auto Run stopped on deep-dark prompt — image left undecided")

    def _ar_apply_override(self, fpath: str, new_decision: str,
                            good_count: int, reject_count: int):
        """Main-thread: reconcile UI state when the user overrode a
        deep-only reject during Auto Run. Fixes stats (dedup-aware),
        decision label, summary counter, and file-tree tag."""
        from config.ui_constants import LABEL_COLORS_HEX
        from config.class_labels import LABEL_DISPLAY
        self._record_verdict(fpath, new_decision)
        self._update_stats_chart()
        if fpath and fpath in self._image_list:
            self._tag_file_verdict(
                self._image_list.index(fpath), new_decision)
        display = LABEL_DISPLAY.get(new_decision, new_decision)
        suffix = "  (overridden)" if new_decision == "Good" else ""
        self._verdict_banner.set_decision_text(
            f"{display}{suffix}",
            LABEL_COLORS_HEX.get(new_decision))
        self._refresh_override_button(new_decision)
        if hasattr(self, "_ar_summary_label"):
            self._ar_summary_label.config(
                text=f"Good: {good_count}  Reject: {reject_count}")

    def _ar_decide(self, results: dict, mode: str) -> str:
        labels = [r.label for r in results.values()]
        if mode == "Single Approach":
            return labels[0]
        good_votes = sum(1 for l in labels if l == "Good")
        if good_votes > len(labels) / 2:
            return "Good"
        reject_labels = [l for l in labels if l != "Good"]
        if reject_labels:
            severity = {"Reject_Epoxy": 3, "Reject_SealVoid": 2,
                         "Reject_Marginal": 1}
            return max(reject_labels, key=lambda l: severity.get(l, 0))
        return "Good"

    def _ar_update_ui(self, idx, total, fname, row_results, decision, img,
                       good_count, reject_count, fpath):
        try:
            self._ar_progress["value"] = idx + 1
            pct = int((idx + 1) / total * 100)
            self._ar_pct_label.config(text=f"{pct}%")
            self._ar_prog_label.config(text=f"{idx + 1}/{total}: {fname}")
            self._ar_summary_label.config(
                text=f"Good: {good_count}  Reject: {reject_count}")
            # Every image displayed. Wrapped in try/except because a
            # single bad frame should not tear down the run — log and
            # continue. Earlier builds hung here when an exception
            # inside `_on_auto_run_show` silently killed the callback
            # mid-update and left the UI inconsistent.
            self._on_auto_run_show(img, row_results, decision,
                                    fpath=fpath, show_visual=True)
        except Exception as e:
            import traceback
            print(f"[_ar_update_ui] {fname}: {type(e).__name__}: {e}")
            traceback.print_exc()

    def _ar_on_complete(self, good_count, reject_count):
        self._ar_running = False
        self._ar_start_btn.config(state="normal")
        self._ar_stop_btn.config(state="disabled")
        self._stop_ar_animation()
        total = good_count + reject_count
        total_images = len(self._image_list)

        if self._ar_stop_flag and self._ar_resume_index < total_images:
            self._ar_resume_btn.config(state="normal")
            self._ar_prog_label.config(
                text=f"Stopped at {self._ar_resume_index}/{total_images} | "
                     f"Good:{good_count}  Reject:{reject_count}")
            return

        # Completed all
        self._ar_resume_btn.config(state="disabled")
        self._ar_resume_index = total_images
        self._ar_prog_label.config(
            text=f"Complete: {total} | Good:{good_count}  Reject:{reject_count}")
        self._ar_sort_into_folders()
        self._stop_ar_animation()
        self._show_analysis_complete_dialog(
            good_count, reject_count, total)

    def _show_analysis_complete_dialog(self, good_count: int,
                                          reject_count: int,
                                          total: int):
        """Themed 'Analysis Complete' modal. Replaces the native
        `messagebox.showinfo` which clashes with the dark/light palette.

        Layout mirrors the deep-reject confirmation dialog:
          - thin accent strip on top (green — successful completion)
          - header block (BG_HEADER)
          - body with LOT, counts, and output path
          - footer with 'Open Folder' and 'Close' buttons
        """
        from config.ui_constants import (
            BG_DARK, BG_PANEL, BG_HEADER, BORDER, ACCENT,
            COLOR_GOOD, COLOR_REJECT,
            TEXT_PRIMARY, TEXT_SECONDARY, TEXT_DIM)

        lot = self._ar_lot_var.get()
        out_root = os.path.join(self._ar_output_var.get(), lot)
        good_pct = (good_count / total * 100) if total else 0
        reject_pct = (reject_count / total * 100) if total else 0

        dlg = tk.Toplevel(self)
        # Native title bar — overrideredirect(True) + grab_set() on
        # Windows can leave the dialog invisible but the grab active,
        # freezing the whole app. Keep the OS chrome to guarantee the
        # dialog actually surfaces.
        dlg.title("Analysis Complete")
        dlg.resizable(False, False)
        dlg.configure(bg=BG_DARK)
        dlg.transient(self)
        try:
            dlg.grab_set()
        except tk.TclError:
            pass

        self.update_idletasks()
        has_cache = bool(getattr(self, "_local_cache_dir", None))
        # Grow the dialog a bit if we need to show the cleanup checkbox.
        dlg_w, dlg_h = 540, 490 if has_cache else 460
        px = self.winfo_rootx() + (self.winfo_width() - dlg_w) // 2
        py = self.winfo_rooty() + (self.winfo_height() - dlg_h) // 2
        dlg.geometry(f"{dlg_w}x{dlg_h}+{px}+{py}")

        # Checkbox state — default ON if a local cache exists for this
        # lot. The user confirmed in plan that auto-delete is preferred.
        delete_cache_var = tk.BooleanVar(value=has_cache)

        def close_dlg():
            try:
                if delete_cache_var.get() and has_cache:
                    self._cleanup_current_cache()
            except Exception:
                pass
            # Wipe workspace so the user sees an empty file list →
            # clear signal that the lot is DONE and the app is ready
            # for the next one.
            try:
                self._clear_workspace_for_next_lot()
            except Exception:
                pass
            try:
                dlg.grab_release()
            except tk.TclError:
                pass
            dlg.destroy()

        def open_folder():
            import subprocess
            try:
                subprocess.Popen(["explorer", os.path.normpath(out_root)])
            except Exception:
                pass
            close_dlg()

        dlg.protocol("WM_DELETE_WINDOW", close_dlg)

        # Top accent strip — green to signal successful completion.
        tk.Frame(dlg, bg=COLOR_GOOD, height=4).pack(fill=tk.X, side=tk.TOP)

        # Footer packs FIRST (side=BOTTOM) so the body can't push it off
        # screen when the window is sized tight. Tk pack gives side=BOTTOM
        # priority over later side=TOP fills.
        footer = tk.Frame(dlg, bg=BG_PANEL)
        footer.pack(fill=tk.X, side=tk.BOTTOM)
        tk.Frame(dlg, bg=BORDER, height=1).pack(
            fill=tk.X, side=tk.BOTTOM)

        btn_row = tk.Frame(footer, bg=BG_PANEL)
        btn_row.pack(pady=14, padx=22, anchor=tk.E)
        open_btn = ttk.Button(btn_row, text="Open Folder",
                               command=open_folder)
        open_btn.pack(side=tk.LEFT, padx=(0, 10), ipadx=8, ipady=4)
        close_btn = ttk.Button(btn_row, text="Close",
                                style="Accent.TButton",
                                command=close_dlg)
        close_btn.pack(side=tk.LEFT, ipadx=14, ipady=4)

        # Header — icon + title stack horizontally, LOT line below.
        header = tk.Frame(dlg, bg=BG_HEADER)
        header.pack(fill=tk.X, side=tk.TOP)

        header_top = tk.Frame(header, bg=BG_HEADER)
        header_top.pack(fill=tk.X, padx=22, pady=(18, 4))

        # Checkmark-in-circle icon — drawn on Canvas for crisp rendering
        # at any DPI. Green filled circle with white check stroke.
        icon_size = 44
        icon = tk.Canvas(header_top, width=icon_size, height=icon_size,
                          bg=BG_HEADER, highlightthickness=0, bd=0)
        icon.pack(side=tk.LEFT, padx=(0, 14))
        pad = 3
        # Soft outer halo for depth.
        halo_color = self._blend_color(COLOR_GOOD, BG_HEADER, 0.78)
        icon.create_oval(0, 0, icon_size, icon_size,
                          fill=halo_color, outline="")
        # Solid inner disc.
        icon.create_oval(pad, pad, icon_size - pad, icon_size - pad,
                          fill=COLOR_GOOD, outline="")
        # Checkmark — two strokes, rounded caps, white.
        cx, cy = icon_size / 2, icon_size / 2
        icon.create_line(
            cx - 9, cy + 1,
            cx - 2, cy + 8,
            fill="#ffffff", width=3, capstyle=tk.ROUND,
            joinstyle=tk.ROUND)
        icon.create_line(
            cx - 2, cy + 8,
            cx + 10, cy - 6,
            fill="#ffffff", width=3, capstyle=tk.ROUND,
            joinstyle=tk.ROUND)

        title_col = tk.Frame(header_top, bg=BG_HEADER)
        title_col.pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Label(title_col, text="Analysis Complete",
                  bg=BG_HEADER, fg=COLOR_GOOD,
                  font=("Segoe UI", 15, "bold"),
                  anchor=tk.W).pack(fill=tk.X, pady=(2, 2))
        tk.Label(title_col, text=f"LOT  ·  {lot}",
                  bg=BG_HEADER, fg=TEXT_DIM,
                  font=("Consolas", 10),
                  anchor=tk.W).pack(fill=tk.X)

        # bottom padding for header
        tk.Frame(header, bg=BG_HEADER, height=12).pack(fill=tk.X)

        # Body — now fills whatever's left between header and footer.
        body = tk.Frame(dlg, bg=BG_DARK)
        body.pack(fill=tk.BOTH, expand=True, padx=22, pady=(18, 14))

        def _big_row(parent, label, value, color, value_font=None):
            row = tk.Frame(parent, bg=BG_DARK)
            row.pack(fill=tk.X, pady=4)
            tk.Label(row, text=label,
                      bg=BG_DARK, fg=TEXT_DIM,
                      font=("Segoe UI", 9, "bold"),
                      anchor=tk.W, width=10).pack(side=tk.LEFT)
            tk.Label(row, text=value,
                      bg=BG_DARK, fg=color,
                      font=value_font or ("Segoe UI", 22, "bold"),
                      anchor=tk.W).pack(side=tk.LEFT)
            return row

        # Total
        _big_row(body, "TOTAL", f"{total}", TEXT_PRIMARY,
                  value_font=("Segoe UI", 18, "bold"))

        # Separator
        tk.Frame(body, bg=BORDER, height=1).pack(
            fill=tk.X, pady=(6, 10))

        # Good / Reject side-by-side with percentages
        counts_row = tk.Frame(body, bg=BG_DARK)
        counts_row.pack(fill=tk.X, pady=(0, 10))

        def _stat_card(parent, label, value, pct, color):
            card = tk.Frame(parent, bg=BG_DARK)
            card.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 8))
            tk.Label(card, text=label,
                      bg=BG_DARK, fg=TEXT_DIM,
                      font=("Segoe UI", 9, "bold"),
                      anchor=tk.W).pack(fill=tk.X)
            tk.Label(card, text=str(value),
                      bg=BG_DARK, fg=color,
                      font=("Segoe UI", 28, "bold"),
                      anchor=tk.W).pack(fill=tk.X)
            tk.Label(card, text=f"{pct:.1f}%",
                      bg=BG_DARK, fg=TEXT_SECONDARY,
                      font=("Segoe UI", 10),
                      anchor=tk.W).pack(fill=tk.X)

        _stat_card(counts_row, "GOOD", good_count, good_pct, COLOR_GOOD)
        _stat_card(counts_row, "REJECT", reject_count, reject_pct,
                    COLOR_REJECT)

        # Output path
        tk.Label(body, text="Files sorted into",
                  bg=BG_DARK, fg=TEXT_DIM,
                  font=("Segoe UI", 9, "bold"),
                  anchor=tk.W).pack(fill=tk.X, pady=(8, 2))
        tk.Label(body, text=out_root,
                  bg=BG_DARK, fg=TEXT_SECONDARY,
                  font=("Consolas", 9),
                  anchor=tk.W, wraplength=dlg_w - 60,
                  justify=tk.LEFT).pack(fill=tk.X)

        # Local-cache cleanup checkbox — only appears when this lot was
        # copied to local. Custom Canvas-drawn indicator instead of
        # ttk.Checkbutton (the native indicator glyph was rendering as
        # a broken "[X]" on this Win11 theme). Re-uses the
        # `delete_cache_var` closure so `close_dlg` knows what to do.
        if has_cache:
            check_row = tk.Frame(body, bg=BG_DARK, cursor="hand2")
            check_row.pack(anchor=tk.W, pady=(12, 0))

            check_canvas = tk.Canvas(
                check_row, width=16, height=16,
                bg=BG_DARK, highlightthickness=0, bd=0, cursor="hand2")
            check_canvas.pack(side=tk.LEFT, padx=(0, 8))

            def _draw_check():
                check_canvas.delete("all")
                if delete_cache_var.get():
                    check_canvas.create_rectangle(
                        1, 1, 15, 15, fill=ACCENT, outline=ACCENT)
                    check_canvas.create_line(
                        4, 8, 7, 11, fill="#ffffff", width=2,
                        capstyle=tk.ROUND)
                    check_canvas.create_line(
                        7, 11, 12, 5, fill="#ffffff", width=2,
                        capstyle=tk.ROUND)
                else:
                    check_canvas.create_rectangle(
                        1, 1, 15, 15, fill=BG_DARK, outline=BORDER,
                        width=1)

            def _toggle(_e=None):
                delete_cache_var.set(not delete_cache_var.get())
                _draw_check()

            _draw_check()
            check_canvas.bind("<Button-1>", _toggle)
            text_lbl = tk.Label(
                check_row, text="Delete local cache on close",
                bg=BG_DARK, fg=TEXT_SECONDARY,
                font=("Segoe UI", 9), cursor="hand2")
            text_lbl.pack(side=tk.LEFT)
            text_lbl.bind("<Button-1>", _toggle)

        dlg.bind("<Return>", lambda _e: close_dlg())
        dlg.bind("<Escape>", lambda _e: close_dlg())
        close_btn.focus_set()

        # Strip the Win32 title bar AFTER the dialog is fully built —
        # accent strip + themed header take over as the visual top.
        self._strip_window_chrome(dlg)

    # ------------------------------------------------------------------
    # Auto Run spinner animation — an iOS-style rotating segmented ring.
    # 12 evenly-spaced arc segments drawn around a 22×22 canvas; each
    # tick shifts which segment is "bright" and the trailing 5 segments
    # fade from full ACCENT toward the panel background. Classic
    # chasing-dot spinner — reads immediately as "working" at a glance.
    # ------------------------------------------------------------------
    _AR_SPIN_SEGMENTS = 12
    _AR_SPIN_EXTENT = 22         # arc degrees per segment
    _AR_SPIN_TAIL = 6            # segments that fade from head backwards
    _AR_SPIN_WIDTH = 3           # arc stroke width
    # 120 ms per advance (was 70 ms). Slower tick cuts main-thread
    # redraw load by ~40% so Auto Run's per-image UI updates don't
    # compete with 12 arc draws per spinner tick. 120 ms still reads
    # as smooth motion (one rev ~1.4 s).
    _AR_SPIN_TICK_MS = 120

    def _start_ar_animation(self):
        if getattr(self, "_ar_anim_running", False):
            return
        self._ar_anim_running = True
        self._ar_anim_tick = 0
        canvas = getattr(self, "_ar_anim_canvas", None)
        if canvas is None:
            return
        if not canvas.winfo_manager():
            # Packed LEFT of the progressbar so it leads visually.
            canvas.pack(side=tk.LEFT, padx=(0, 8),
                         before=self._ar_progress)
        self._ar_animate_tick()

    def _stop_ar_animation(self):
        self._ar_anim_running = False
        after_id = getattr(self, "_ar_anim_after", None)
        if after_id is not None:
            try:
                self.after_cancel(after_id)
            except Exception:
                pass
            self._ar_anim_after = None
        canvas = getattr(self, "_ar_anim_canvas", None)
        if canvas is not None:
            try:
                canvas.delete("all")
                if canvas.winfo_manager():
                    canvas.pack_forget()
            except tk.TclError:
                pass

    def _ar_animate_tick(self):
        if not getattr(self, "_ar_anim_running", False):
            return
        from config import ui_constants as uic

        canvas = self._ar_anim_canvas
        try:
            canvas.delete("all")
        except tk.TclError:
            return

        # Bounding box for the arc — leave 2 px margin so the stroke
        # doesn't clip against the canvas edge.
        x1, y1, x2, y2 = 2, 2, 20, 20
        n = self._AR_SPIN_SEGMENTS
        step = 360 / n
        tail = self._AR_SPIN_TAIL
        head = self._ar_anim_tick % n

        for i in range(n):
            # How many steps BEHIND the head this segment is.
            dist = (head - i) % n
            if dist == 0:
                alpha = 1.0
            elif dist <= tail:
                # Smooth fade along the tail.
                alpha = 1.0 - (dist / (tail + 1))
            else:
                alpha = 0.08  # "off" segments — nearly invisible

            color = self._blend_color(
                uic.ACCENT, uic.BG_PANEL, 1.0 - alpha)
            # Start at 12-o'clock (90°), go clockwise. Canvas arc angles
            # are counter-clockwise from 3-o'clock (0°), so we convert:
            #   screen-clockwise from top = 90 - i*step - extent/2
            start_deg = 90 - i * step - self._AR_SPIN_EXTENT / 2
            canvas.create_arc(
                x1, y1, x2, y2,
                start=start_deg,
                extent=self._AR_SPIN_EXTENT,
                style=tk.ARC,
                outline=color,
                width=self._AR_SPIN_WIDTH)

        self._ar_anim_tick += 1
        self._ar_anim_after = self.after(
            self._AR_SPIN_TICK_MS, self._ar_animate_tick)

    @staticmethod
    def _blend_color(c_fg: str, c_bg: str, alpha: float) -> str:
        """Manually alpha-blend `c_fg` over `c_bg` (both '#rrggbb') so
        Tk widgets — which don't support real alpha — can fake soft
        pulsing. `alpha` is the BG weight (1.0 = full bg, 0.0 = full fg)."""
        def _to_rgb(h):
            h = h.lstrip("#")
            return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        fr, fg, fb = _to_rgb(c_fg)
        br, bg, bb = _to_rgb(c_bg)
        a = max(0.0, min(1.0, alpha))
        r = int(fr * (1 - a) + br * a)
        g = int(fg * (1 - a) + bg * a)
        b = int(fb * (1 - a) + bb * a)
        return f"#{r:02x}{g:02x}{b:02x}"

    def _ar_sort_into_folders(self):
        import shutil
        base = os.path.join(self._ar_output_var.get(),
                             self._ar_lot_var.get())
        folder_map = {
            "Good": "Good",
            "Reject_Epoxy": "Reject_Epoxy",
            "Reject_Marginal": "Reject_Marginal",
            "Reject_SealVoid": "Reject_SealVoid",
        }
        for r in self._ar_results:
            decision = r["decision"]
            folder = folder_map.get(decision, "Unknown")
            dest_dir = os.path.join(base, folder)
            os.makedirs(dest_dir, exist_ok=True)
            try:
                shutil.copy2(r["path"], dest_dir)
            except Exception as e:
                print(f"Failed to copy {r['path']}: {e}")

        # Also write summary.csv
        csv_path = os.path.join(base, "summary.csv")
        try:
            import csv
            clf_names = list(self._classifiers.keys())
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                header = ["Filename"]
                for n in clf_names:
                    header.extend([f"{n}_Label", f"{n}_Confidence"])
                header.extend(["Decision", "Max_Confidence"])
                w.writerow(header)
                for r in self._ar_results:
                    row = [r["filename"]]
                    max_conf = 0.0
                    for n in clf_names:
                        if n in r["results"]:
                            res = r["results"][n]
                            row.extend([res.label, f"{res.confidence:.4f}"])
                            max_conf = max(max_conf, res.confidence)
                        else:
                            row.extend(["-", "-"])
                    row.extend([r["decision"], f"{max_conf:.4f}"])
                    w.writerow(row)
        except Exception:
            pass

    def _ar_export_csv(self):
        if not self._ar_results:
            messagebox.showinfo("No results",
                                 "Run Auto Run first to generate results.")
            return
        fpath = filedialog.asksaveasfilename(
            title="Export Results",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")])
        if not fpath:
            return
        import csv
        with open(fpath, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            clf_names = list(self._classifiers.keys())
            header = ["Filename"] + clf_names + ["Decision"]
            w.writerow(header)
            for r in self._ar_results:
                row = [r["filename"]]
                for n in clf_names:
                    if n in r["results"]:
                        res = r["results"][n]
                        row.append(f"{res.label} ({res.confidence:.2%})")
                    else:
                        row.append("-")
                row.append(r["decision"])
                w.writerow(row)
        self._ar_prog_label.config(
            text=f"Exported to {os.path.basename(fpath)}")

    def _on_auto_run_show(self, img, row_results, decision,
                           fpath=None, show_visual=True):
        """Callback from AutoRunDialog — updates file list, stats, pie,
        and (optionally) the composite canvas for each processed image.
        `show_visual=False` skips the canvas refresh so Auto Run stays
        fast when the user only cares about progress tracking in the
        file list."""
        self._current_img = img

        # Update navigation to match current image + scroll file list so
        # the currently-processed row stays visible during Auto Run.
        if fpath and fpath in self._image_list:
            idx = self._image_list.index(fpath)
            self._current_index = idx
            self.nav_label.config(text=f"{idx + 1}/{len(self._image_list)}")
            self.img_info_label.config(
                text=f"{os.path.basename(fpath)} | {img.shape[1]}x{img.shape[0]} | Mean: {img.mean():.1f}")
            self._sync_file_tree_selection()

        # Composite canvas refresh — only when user wants to see each
        # image. The file list row is tagged regardless (cheap operation).
        if show_visual:
            composite = self._composite_overlays(img, row_results)
            if composite is not None:
                target_panel = next(iter(set(self._approach_panels.values())))
                target_panel.display_image(img, composite)
            # Gap side panel also refreshes from all classifiers' cached
            # features (merged), keeping scan numbers in sync with
            # overlay and letting VoidClassifier's ring stats appear.
            first_clf = next(iter(self._classifiers.values()), None)
            merged = self._merge_classifier_features()
            if first_clf is not None and merged:
                self._update_gap_panel(
                    merged,
                    first_clf.roi_detector.detected_die_coords,
                    first_clf.roi_detector.detected_wall_coords)

        # Update verdict banner (replaces old decision label + results
        # panel). Banner picks the confidence of whichever classifier
        # produced the final vote.
        confidence = None
        if row_results:
            try:
                confidence = max(
                    r.confidence for r in row_results.values()
                    if r.label == decision)
            except ValueError:
                confidence = None
        self._verdict_banner.show(decision, confidence, row_results or {})
        self._refresh_override_button(decision)

        # Update stats (dedup-aware)
        self._record_verdict(fpath, decision)
        self._update_stats_chart()
        if fpath and fpath in self._image_list:
            self._tag_file_verdict(self._image_list.index(fpath), decision)


    def _export_report(self):
        """Export last Auto Run results as CSV."""
        results = getattr(self, "_ar_results", None)
        if not results:
            messagebox.showinfo("No results",
                                "Run Auto Run (F8) first to generate results.")
            return

        os.makedirs(RESULTS_DIR, exist_ok=True)
        fpath = filedialog.asksaveasfilename(
            title="Export Report",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialdir=RESULTS_DIR,
        )
        if not fpath:
            return

        import csv
        with open(fpath, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            clf_names = list(self._classifiers.keys())
            header = ["Filename"]
            for name in clf_names:
                header.extend([f"{name}_Label", f"{name}_Confidence"])
            header.extend(["Decision"])
            writer.writerow(header)

            for r in results:
                row = [r["filename"]]
                for name in clf_names:
                    if name in r["results"]:
                        res = r["results"][name]
                        row.extend([res.label, f"{res.confidence:.4f}"])
                    else:
                        row.extend(["-", "-"])
                row.append(r["decision"])
                writer.writerow(row)

        messagebox.showinfo("Export", f"Report saved to:\n{fpath}")
        self.status_var.set(f"Exported: {fpath}")

    def _open_point_picker(self):
        from gui.point_picker import PointPicker
        picker = PointPicker()
        picker.mainloop()

    def _open_learning(self):
        LearningDialog(self, self._classifiers)

    def _toggle_die_roi(self):
        if self._die_roi_set:
            for clf in self._classifiers.values():
                if hasattr(clf, "roi_detector"):
                    clf.roi_detector.clear_manual_die_roi()
            self._die_roi_set = False
            self._update_roi_button(self._roi_btn, "Die", False)
            for panel in self._approach_panels.values():
                panel.remove_roi_overlay("Die")
            self._update_title()
            self.status_var.set("Die ROI cleared.")
        else:
            if self._current_img is None:
                messagebox.showinfo("No image", "Please open an image first.")
                return
            ROIDrawPopup(self, self._current_img,
                         title="Set Die ROI", color="#00ff00", label="Die",
                         on_accept=self._on_die_roi_drawn)

    def _on_die_roi_drawn(self, x1, y1, x2, y2):
        """Callback when user accepts die ROI from popup."""

        # Use the classifier's detector so angle_offset (from slider) and any
        # other state match exactly what the classify pipeline will see.
        detector = self._get_primary_detector()
        pkg = detector.extract_package(self._current_img)

        r1, r2, c1, c2 = self._raw_to_normalized_coords(x1, y1, x2, y2)

        if r2 - r1 < 10 or c2 - c1 < 10:
            self.status_var.set("ROI too small. Try again.")
            return

        # Pass the drawn box as-is. set_manual_die_roi auto-detects the die
        # inside and stores just the die as the template, so a generous teach
        # box still produces a die-sized template.
        roi_coords = (r1, r2, c1, c2)
        for clf in self._classifiers.values():
            if hasattr(clf, "roi_detector"):
                clf.roi_detector.set_manual_die_roi(pkg, roi_coords)

        self._die_roi_set = True
        self._update_roi_button(self._roi_btn, "Die", True)
        self.status_var.set(f"Die ROI set: ({r1},{r2},{c1},{c2})")

        # Show Die ROI rectangle on approach panels
        for panel in self._approach_panels.values():
            panel.add_roi_overlay(x1, y1, x2, y2, color="#00ff00", label="Die")

        self._update_title()

    def _get_primary_detector(self):
        """Return the classifier's ROIDetector (has the user's angle_offset
        and other teach state). Falls back to a fresh detector if no
        classifiers are registered yet.
        """
        for clf in self._classifiers.values():
            if hasattr(clf, "roi_detector"):
                return clf.roi_detector
        return ROIDetector()

    def _raw_to_normalized_coords(self, x1, y1, x2, y2):
        """Convert raw image coordinates to normalized 500x500 package coords.

        The teach popup shows the raw (unrotated) image, but the classify
        pipeline rotates by detect_package_orientation() + angle_offset
        before cropping/resizing. Without applying the same rotation here the
        user's drawn box lands at the wrong normalized position whenever the
        package is tilted.
        """
        detector = self._get_primary_detector()
        raw = self._current_img

        # Rotation applied by extract_package
        detected = detector.detect_package_orientation(raw)
        total = detected + detector._angle_offset

        if abs(total) < 0.3:
            rotated = raw
            pts_rot = np.array([[x1, y1], [x2, y1], [x1, y2], [x2, y2]],
                                dtype=np.float32)
        else:
            h, w = raw.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2, h / 2), total, 1.0)
            rotated = cv2.warpAffine(raw, M, (w, h),
                                      flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REPLICATE)
            pts = np.array([[x1, y1], [x2, y1], [x1, y2], [x2, y2]],
                            dtype=np.float32).reshape(-1, 1, 2)
            pts_rot = cv2.transform(pts, M).reshape(-1, 2)

        # Bounding rect of the drawn box after rotation (axis-aligned)
        xs = pts_rot[:, 0]
        ys = pts_rot[:, 1]
        rx1, rx2 = float(xs.min()), float(xs.max())
        ry1, ry2 = float(ys.min()), float(ys.max())

        # Package bbox in the rotated image — same as extract_package
        bx, by, bw, bh = detector.detect_package_bbox(rotated)
        img_h, img_w = rotated.shape[:2]

        pad = 5
        crop_y1 = max(0, by - pad)
        crop_x1 = max(0, bx - pad)
        crop_y2 = min(img_h, by + bh + pad)
        crop_x2 = min(img_w, bx + bw + pad)
        crop_h = crop_y2 - crop_y1
        crop_w = crop_x2 - crop_x1

        scale_r = 500.0 / crop_h
        scale_c = 500.0 / crop_w

        r1 = int((ry1 - crop_y1) * scale_r)
        r2 = int((ry2 - crop_y1) * scale_r)
        c1 = int((rx1 - crop_x1) * scale_c)
        c2 = int((rx2 - crop_x1) * scale_c)

        r1 = max(0, min(r1, 499))
        r2 = max(0, min(r2, 500))
        c1 = max(0, min(c1, 499))
        c2 = max(0, min(c2, 500))

        return r1, r2, c1, c2

    def _toggle_wall_roi(self):
        if self._wall_roi_set:
            for clf in self._classifiers.values():
                if hasattr(clf, "roi_detector"):
                    clf.roi_detector.clear_manual_wall()
            self._wall_roi_set = False
            self._update_roi_button(self._wall_btn, "Wall", False)
            for panel in self._approach_panels.values():
                panel.remove_roi_overlay("Wall")
            self._update_title()
            self.status_var.set("Wall reference cleared.")
        else:
            if self._current_img is None:
                messagebox.showinfo("No image", "Please open an image first.")
                return
            messagebox.showinfo(
                "Set Wall (recommended: DAP edge)",
                "Draw the scan boundary around the die.\n\n"
                "Recommended: trace the DAP edge (the bright pad around\n"
                "the die) — stays consistent even when leads retract deep\n"
                "into some units. Tracing lead tips works too but varies\n"
                "more per chip.")
            ROIDrawPopup(self, self._current_img,
                         title="Set Wall / DAP Edge", color="#ffff00", label="Wall",
                         on_accept=self._on_wall_roi_drawn)

    def _on_wall_roi_drawn(self, x1, y1, x2, y2):
        """Callback: user accepted wall ROI from popup. Auto-snap to lead edges."""

        r1, r2, c1, c2 = self._raw_to_normalized_coords(x1, y1, x2, y2)

        if r2 - r1 < 10 or c2 - c1 < 10:
            self.status_var.set("Wall region too small. Try again.")
            return

        wall_coords = {
            "wall_top": r1,
            "wall_bottom": r2,
            "wall_left": c1,
            "wall_right": c2,
        }

        # Use user's drawn coords directly (no auto-snap) — snap behaviour
        # was unpredictable across chips with asymmetric die geometry.
        snapped = wall_coords

        self.status_var.set(
            f"Wall set: T {r1}  B {r2}  L {c1}  R {c2}")

        for clf in self._classifiers.values():
            if hasattr(clf, "roi_detector"):
                clf.roi_detector.set_manual_wall(snapped)

        self._wall_roi_set = True
        self._update_roi_button(self._wall_btn, "Wall", True)

        # Show Wall ROI rectangle on approach panels
        for panel in self._approach_panels.values():
            panel.add_roi_overlay(x1, y1, x2, y2, color="#ffff00", label="Wall")

        self._update_title()

    def _toggle_void_outer_roi(self):
        if self._void_outer_set:
            for clf in self._classifiers.values():
                if hasattr(clf, "roi_detector"):
                    clf.roi_detector.clear_manual_void_outer()
                    # Also drop the auto-snapped polygon so the next
                    # draw starts from a clean slate.
                    if hasattr(clf.roi_detector,
                               "clear_manual_void_outer_polygon"):
                        clf.roi_detector.clear_manual_void_outer_polygon()
            self._void_outer_set = False
            self._update_roi_button(self._void_outer_btn, "Void Outer", False)
            for panel in self._approach_panels.values():
                panel.remove_roi_overlay("VoidOuter")
            self._update_title()
            self.status_var.set("Void outer ring cleared.")
        else:
            if self._current_img is None:
                messagebox.showinfo("No image", "Please open an image first.")
                return
            messagebox.showinfo(
                "Set Void Outer Ring",
                "Draw the OUTER boundary of the void search area — usually "
                "around the outer edge of the package, including lead pins.")
            ROIDrawPopup(self, self._current_img,
                         title="Set Void Outer Ring", color="#ffff00",
                         label="VoidOuter",
                         on_accept=self._on_void_outer_roi_drawn)

    def _on_void_outer_roi_drawn(self, x1, y1, x2, y2):
        r1, r2, c1, c2 = self._raw_to_normalized_coords(x1, y1, x2, y2)
        if r2 - r1 < 30 or c2 - c1 < 30:
            self.status_var.set("Void outer box too small. Try again.")
            return
        for clf in self._classifiers.values():
            if hasattr(clf, "roi_detector"):
                clf.roi_detector.set_manual_void_outer((r1, r2, c1, c2))

        # Auto-snap: measure the rounding radius at each corner of the
        # user's rect against the package silhouette, then build a
        # rounded-rectangle mask with those per-corner radii. This
        # keeps the mask shape PREDICTABLE (rectangle + 4 arcs) instead
        # of following every little silhouette wiggle. The radius is
        # measured per-image so it matches the actual package geometry.
        contour = None
        radii = None
        poly_mask = None
        try:
            pkg = ROIDetector().extract_package(self._current_img)
            void_clf = next(
                (c for c in self._classifiers.values()
                 if hasattr(c, "measure_corner_radii")),
                None)
            if void_clf is not None:
                radii = void_clf.measure_corner_radii(
                    pkg, (r1, r2, c1, c2))
                poly_mask = void_clf.build_rounded_rect_mask(
                    pkg.shape, (r1, r2, c1, c2), radii)

                poly_px = int((poly_mask > 0).sum())
                rect_px = (r2 - r1) * (c2 - c1)
                # Safety: if the rounding carved >70% of the rect, a
                # radius probably overran — fall back to plain rect.
                if poly_px >= 0.30 * rect_px:
                    for clf in self._classifiers.values():
                        if hasattr(clf.roi_detector,
                                   "set_manual_void_outer_polygon"):
                            clf.roi_detector.set_manual_void_outer_polygon(
                                poly_mask)
                    cnts, _ = cv2.findContours(
                        poly_mask, cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_SIMPLE)
                    contour = (max(cnts, key=cv2.contourArea)
                               if cnts else None)
        except Exception:
            import traceback
            traceback.print_exc()
            contour = None

        self._void_outer_set = True
        self._update_roi_button(self._void_outer_btn, "Void Outer", True)

        # Pre-detect overlay = raw rectangle (same as old behavior).
        # The polygon lives in pkg-space (500×500); ImagePanel overlays
        # use RAW image coords, so drawing the polygon on the pre-detect
        # canvas would land in the wrong place. After the user clicks
        # Detect, the classifier overlay (which runs in pkg-space) will
        # draw the polygon outline correctly via its own findContours.
        # Draw ROI with rounded corners — ~8 % of the smaller dimension
        # keeps the rounding visually proportional to the rect the user
        # actually drew (tight draws = small radius, loose draws = big).
        rad_img = max(8, int(min(abs(x2 - x1), abs(y2 - y1)) * 0.08))
        for panel in self._approach_panels.values():
            panel.add_roi_overlay(x1, y1, x2, y2, color="#ffff00",
                                   label="VoidOuter", radius_img=rad_img)
        if contour is not None and len(contour) >= 3:
            rr = radii or {}
            rtxt = (f"TL={rr.get('TL',0)} TR={rr.get('TR',0)} "
                    f"BL={rr.get('BL',0)} BR={rr.get('BR',0)}")
            self.status_var.set(
                f"Void outer rounded (radii px: {rtxt}) — "
                f"area={int((poly_mask>0).sum())}px — run Detect to "
                f"see the rounded outline")
        else:
            self.status_var.set(
                f"Void outer set (rect): T {r1}  B {r2}  L {c1}  R {c2}")
        self._update_title()

    def _toggle_void_inner_roi(self):
        if self._void_inner_set:
            for clf in self._classifiers.values():
                if hasattr(clf, "roi_detector"):
                    clf.roi_detector.clear_manual_void_inner()
            self._void_inner_set = False
            self._update_roi_button(self._void_inner_btn, "Void Inner", False)
            for panel in self._approach_panels.values():
                panel.remove_roi_overlay("VoidInner")
            self._update_title()
            self.status_var.set("Void inner ring cleared.")
        else:
            if self._current_img is None:
                messagebox.showinfo("No image", "Please open an image first.")
                return
            messagebox.showinfo(
                "Set Void Inner Ring",
                "Draw the INNER boundary of the void search area — usually "
                "around the DAP/die region. The void scan runs between "
                "outer and inner.")
            ROIDrawPopup(self, self._current_img,
                         title="Set Void Inner Ring", color="#ff8800",
                         label="VoidInner",
                         on_accept=self._on_void_inner_roi_drawn)

    def _on_void_inner_roi_drawn(self, x1, y1, x2, y2):
        r1, r2, c1, c2 = self._raw_to_normalized_coords(x1, y1, x2, y2)
        if r2 - r1 < 30 or c2 - c1 < 30:
            self.status_var.set("Void inner box too small. Try again.")
            return
        for clf in self._classifiers.values():
            if hasattr(clf, "roi_detector"):
                clf.roi_detector.set_manual_void_inner((r1, r2, c1, c2))
        self._void_inner_set = True
        self._update_roi_button(self._void_inner_btn, "Void Inner", True)
        rad_img = max(8, int(min(abs(x2 - x1), abs(y2 - y1)) * 0.08))
        for panel in self._approach_panels.values():
            panel.add_roi_overlay(x1, y1, x2, y2, color="#ff8800",
                                   label="VoidInner", radius_img=rad_img)
        self.status_var.set(
            f"Void inner set: T {r1}  B {r2}  L {c1}  R {c2}")
        self._update_title()

    def _toggle_brightness_roi(self):
        if self._bright_ref_set:
            for clf in self._classifiers.values():
                if hasattr(clf, "roi_detector"):
                    clf.roi_detector.clear_manual_brightness()
            self._bright_ref_set = False
            # Also drop the flood-fill recipe so it doesn't re-apply
            # to the next image after the user has explicitly cleared.
            self._bright_flood_seed = None
            for panel in self._approach_panels.values():
                panel.remove_roi_overlay("Bright")
            self._bright_suppress = True
            self._bright_var.set(0.0)
            self._bright_suppress = False
            self._bright_btn.config(text=self._format_bright_chip(0))
            self._update_title()
            self.status_var.set("Brightness calibration cleared.")
        else:
            if self._current_img is None:
                messagebox.showinfo("No image", "Please open an image first.")
                return
            messagebox.showinfo(
                "Calibrate Brightness",
                "Click on a clean DAP area (bright, no epoxy).\n"
                "The system will flood-fill a region of similar brightness.\n"
                "Use the Tolerance slider to widen or tighten the region.")
            # Pre-extract the package so flood-fill operates on the same
            # 500×500 space the classifier uses (so the resulting mask
            # maps directly into ROIDetector without re-rotation drift).
            pkg = ROIDetector().extract_package(self._current_img)
            BrightnessFloodPopup(
                self, pkg,
                title="Calibrate Brightness (click on DAP)",
                color="#006400", label="Bright",
                on_accept=self._on_brightness_flood_accepted,
            )

    def _on_brightness_flood_accepted(self, mask: np.ndarray,
                                      contour: np.ndarray,
                                      median: float,
                                      seed: tuple,
                                      tolerance: int):
        """Callback: flood-fill region accepted from BrightnessFloodPopup.

        Stores `seed` + `tolerance` so every subsequent image re-runs
        the flood-fill at the same seed, keeping the calibration
        adaptive instead of fixed to the popup's captured mask.
        """
        if mask is None or int((mask > 0).sum()) < 10:
            self.status_var.set("Brightness region too small. Try again.")
            return

        # Persist calibration recipe
        self._bright_flood_seed = tuple(seed)
        self._bright_flood_tol = int(tolerance)
        self._bright_ref_set = True

        # Apply mask to classifiers RIGHT NOW (from the popup frame)
        detector = ROIDetector()
        pkg = detector.extract_package(self._current_img)
        for clf in self._classifiers.values():
            if hasattr(clf, "roi_detector"):
                clf.roi_detector.set_manual_brightness_from_mask(pkg, mask)

        ref_val = None
        for clf in self._classifiers.values():
            if (hasattr(clf, "roi_detector")
                    and clf.roi_detector.has_manual_brightness()):
                ref_val = clf.roi_detector._manual_brightness
                break

        if ref_val is not None:
            self._bright_suppress = True
            self._bright_var.set(float(ref_val))
            self._bright_suppress = False
            self._bright_btn.config(text=self._format_bright_chip(ref_val))
            self.status_var.set(
                f"Brightness calibrated (flood-fill, seed={seed}, "
                f"tol=\xb1{tolerance}): lead_ref={ref_val:.0f}  "
                f"area={(mask>0).sum()}px — will re-flood each image")
        else:
            self._bright_btn.config(text=self._format_bright_chip(0))
        self._update_title()

    def _run_brightness_flood_on(self, img):
        """Recompute the brightness flood-fill for a given image using
        the stored seed + tolerance. Returns (mask, contour, median) in
        pkg-space (500x500), or (None, None, 0.0) if no calibration is
        active or the flood produced no region.

        Does NOT update classifiers — caller decides what to do with
        the result. Safe to call from any thread (no Tk calls).
        """
        if self._bright_flood_seed is None or img is None:
            return None, None, 0.0
        try:
            pkg = ROIDetector().extract_package(img)
        except Exception:
            return None, None, 0.0
        h, w = pkg.shape
        sx, sy = self._bright_flood_seed
        if not (0 <= sx < w and 0 <= sy < h):
            return None, None, 0.0

        ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        tol = int(self._bright_flood_tol)
        flags = (cv2.FLOODFILL_MASK_ONLY |
                 cv2.FLOODFILL_FIXED_RANGE | (1 << 8))
        cv2.floodFill(pkg.copy(), ff_mask, (int(sx), int(sy)), 0,
                      loDiff=(tol,), upDiff=(tol,), flags=flags)
        mask = (ff_mask[1:-1, 1:-1] * 255).astype(np.uint8)
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        n_lbl, labels, _stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        seed_lbl = int(labels[int(sy), int(sx)])
        if seed_lbl > 0:
            mask = (labels == seed_lbl).astype(np.uint8) * 255
        area = int((mask > 0).sum())
        if area < 10:
            return None, None, 0.0
        median = float(np.percentile(pkg[mask > 0], 50))
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea) if contours else None
        return mask, contour, median

    def _reapply_brightness_to_image(self, img, update_ui: bool = False):
        """Re-run flood-fill for `img` and push the mask to every
        classifier as its manual brightness. The polygon overlay is
        intentionally NOT drawn on the main canvas — brightness
        calibration stays behind the scenes so the overlay keeps its
        focus on defect annotations.

        `update_ui` is kept as a parameter for call-site parity; it's
        currently unused but reserved for future visualization.
        Returns the contour (Nx1x2) or None.
        """
        mask, contour, _median = self._run_brightness_flood_on(img)
        if mask is None:
            return None
        pkg = ROIDetector().extract_package(img)
        for clf in self._classifiers.values():
            if hasattr(clf, "roi_detector"):
                clf.roi_detector.set_manual_brightness_from_mask(pkg, mask)
        return contour

    def _toggle_void_brightness_roi(self):
        """Teach or clear the void-specific brightness reference."""
        if self._void_bright_set:
            for clf in self._classifiers.values():
                if hasattr(clf, "roi_detector") and hasattr(
                        clf.roi_detector, "clear_manual_void_brightness"):
                    clf.roi_detector.clear_manual_void_brightness()
            self._void_bright_set = False
            for panel in set(self._approach_panels.values()):
                panel.remove_roi_overlay("VoidBright")
            self._void_bright_btn.config(text="◐  Void Bright: Auto")
            self._update_title()
            self.status_var.set("Void brightness cleared (using die-center auto).")
        else:
            if self._current_img is None:
                messagebox.showinfo("No image", "Please open an image first.")
                return
            messagebox.showinfo(
                "Calibrate Void Brightness",
                "Draw a box on a CLEAN LEAD PIN inside the ring zone — "
                "between the wall and the outer package edge.\n\n"
                "Void threshold anchors to this value. Use a pin that is "
                "clearly bright (no epoxy creeping).")
            ROIDrawPopup(self, self._current_img,
                         title="Calibrate Void Brightness (draw on ring lead)",
                         color="#ff00ff", label="VoidBright",
                         on_accept=self._on_void_bright_roi_drawn)

    def _on_void_bright_roi_drawn(self, x1, y1, x2, y2):
        r1, r2, c1, c2 = self._raw_to_normalized_coords(x1, y1, x2, y2)
        if r2 - r1 < 5 or c2 - c1 < 5:
            self.status_var.set("Void brightness box too small. Try again.")
            return

        detector = ROIDetector()
        pkg = detector.extract_package(self._current_img)
        for clf in self._classifiers.values():
            if hasattr(clf, "roi_detector") and hasattr(
                    clf.roi_detector, "set_manual_void_brightness"):
                clf.roi_detector.set_manual_void_brightness(pkg, (r1, r2, c1, c2))

        ref_val = None
        for clf in self._classifiers.values():
            if hasattr(clf, "roi_detector") and hasattr(
                    clf.roi_detector, "has_manual_void_brightness") and \
                    clf.roi_detector.has_manual_void_brightness():
                ref_val = clf.roi_detector._manual_void_brightness
                break

        self._void_bright_set = True
        for panel in set(self._approach_panels.values()):
            panel.add_roi_overlay(x1, y1, x2, y2, color="#ff00ff",
                                   label="VoidBright")
        if ref_val is not None:
            self._void_bright_btn.config(text=f"◐  Void Bright: {ref_val:.0f}")
            self.status_var.set(
                f"Void brightness calibrated: ring_ref={ref_val:.0f}")
        self._update_title()

    def _on_bright_slider(self, *_):
        """Fired whenever the brightness value changes (popover slider)."""
        if getattr(self, "_bright_suppress", False):
            return
        val = self._bright_var.get()
        if hasattr(self, "_bright_btn"):
            self._bright_btn.config(text=self._format_bright_chip(val))
        # Debounce so dragging the slider coalesces into one re-run
        if self._bright_live_job is not None:
            try:
                self.after_cancel(self._bright_live_job)
            except Exception:
                pass
        self._bright_live_job = self.after(120, self._bright_apply_live)

    def _on_angle_slider(self, *_):
        """Fired whenever the tilt value changes. Tilt is no longer exposed
        in the toolbar, but kept for programmatic control + auto_run sync."""
        if getattr(self, "_angle_suppress", False):
            return
        if self._angle_live_job is not None:
            try:
                self.after_cancel(self._angle_live_job)
            except Exception:
                pass
        self._angle_live_job = self.after(150, self._angle_apply_live)

    def _angle_apply_live(self):
        self._angle_live_job = None
        val = self._angle_var.get()
        for clf in self._classifiers.values():
            if hasattr(clf, "roi_detector"):
                clf.roi_detector.set_angle_offset(val)
        if abs(val) < 0.05:
            self.status_var.set("Die angle: auto (per-image)")
        else:
            self.status_var.set(f"Die angle bias: {val:+.1f}°  (auto + bias per image)")
        if self._current_img is not None:
            try:
                self._run_detection()
            except Exception:
                pass

    def _bright_apply_live(self):
        """Push current slider value to all classifiers and re-run detection."""
        self._bright_live_job = None
        val = self._bright_var.get()
        for clf in self._classifiers.values():
            if not hasattr(clf, "roi_detector"):
                continue
            det = clf.roi_detector
            if val <= 0:
                det.clear_manual_brightness()
            else:
                det._manual_brightness = float(val)
        # Reflect state
        if val > 0:
            if not self._bright_ref_set:
                self._bright_ref_set = True
                self._update_title()
            self._bright_btn.config(text=self._format_bright_chip(val))
            self.status_var.set(
                f"Brightness (manual): lead_ref={val:.0f}  "
                f"scan_thresh≈{val * 0.88:.0f}")
        else:
            if self._bright_ref_set:
                self._bright_ref_set = False
                for panel in self._approach_panels.values():
                    panel.remove_roi_overlay("Bright")
                self._update_title()
            self._bright_btn.config(text=self._format_bright_chip(0))
        if self._current_img is not None:
            try:
                self._run_detection()
            except Exception:
                pass

