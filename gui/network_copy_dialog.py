"""Network → Local copy progress dialog.

Shown when the user opens a folder on a share drive and accepts the
"copy to local" offer. Runs a ThreadPoolExecutor worker, reports
per-file progress on the main thread via `after()`, supports Cancel
(aborts + cleans partial files), and blocks until done.

Native-chrome + themed: unlike the Analysis Complete dialog this one
keeps the OS title bar. We tried `overrideredirect(True)` for the
borderless look, but on Windows the combination of overrideredirect +
`wait_window()` + grab_set silently starves the dialog's `after()`
event queue — both the ttk indeterminate progressbar AND manual
spinner animations refuse to tick, so the user stares at a frozen
UI for the whole 30-second copy. Keeping the native chrome restores
a working message pump. The dialog body (big percent number,
progress bar, caption) still matches the app palette.
"""
from __future__ import annotations
import os
import shutil
import threading
import time
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor, as_completed


class NetworkCopyDialog(tk.Toplevel):
    """Modal dialog that stages a list of files from source → local
    cache with a progress bar. Use via ``run_modal`` / ``result``:

        dlg = NetworkCopyDialog(parent, src_root, dst_root, file_paths)
        dlg.run_modal()
        if dlg.success:
            use dlg.local_paths
        else:
            # cancelled or failed — src stays the source of truth
            shutil.rmtree(dst_root, ignore_errors=True)
    """

    MAX_WORKERS = 4   # SMB servers usually throttle; 4 is a safe sweet-spot

    def __init__(self, parent, src_root: str, dst_root: str,
                  file_paths: list[str]):
        super().__init__(parent)
        self._parent = parent
        self._src_root = src_root
        self._dst_root = dst_root
        self._src_paths = file_paths

        # Outputs
        self.success: bool = False
        self.local_paths: list[str] = []

        # State
        self._cancelled = threading.Event()
        self._done = threading.Event()
        self._copied_count = 0
        self._copied_bytes = 0
        self._current_filename = ""
        self._start_time = 0.0
        self._executor: ThreadPoolExecutor | None = None

        # Ring mode. Indeterminate = rotating 60° arc with "…" at the
        # center (shown until the first file completes). Determinate
        # = filled arc clockwise from 12 o'clock with "42%" center.
        self._ring_indeterminate = True

        # Animation tick state for the indeterminate arc rotation.
        self._anim_i = 0
        self._anim_running = False
        self._anim_after_id: str | None = None

        # Title only used as the Win32 taskbar label — gets hidden by
        # `_strip_window_chrome` below. Body uses the app palette.
        from config.ui_constants import BG_DARK
        self.title("Preparing Images")
        self.configure(bg=BG_DARK)
        self.resizable(False, False)
        self.transient(parent)
        self.protocol("WM_DELETE_WINDOW", self._on_cancel)

        self._build_ui()
        self._center_over(parent)

        # Strip the OS title bar via Win32 API — unlike
        # `overrideredirect(True)`, this keeps the window fully
        # managed by Windows so `after()` timers + `wait_window()` +
        # `grab_set()` all keep working. See `MainWindow.
        # _strip_window_chrome` for the gory details.
        try:
            parent._strip_window_chrome(self)
        except Exception:
            pass

    # ------------------------------------------------------------------
    def _build_ui(self):
        from config.ui_constants import (
            BG_DARK, BG_PANEL, BG_HEADER, BORDER, ACCENT,
            TEXT_PRIMARY, TEXT_SECONDARY, TEXT_DIM)

        # Accent strip under the native title bar for visual continuity
        # with the rest of the app.
        self._accent_strip = tk.Frame(self, bg=ACCENT, height=4)
        self._accent_strip.pack(fill=tk.X, side=tk.TOP)

        # Header — emoji + title + src path.
        header = tk.Frame(self, bg=BG_HEADER)
        header.pack(fill=tk.X, side=tk.TOP)

        self._header_title = tk.Label(
            header, text="Preparing Images",
            bg=BG_HEADER, fg=TEXT_PRIMARY,
            font=("Segoe UI", 14, "bold"),
            anchor=tk.W)
        self._header_title.pack(fill=tk.X, padx=22, pady=(16, 2))
        self._header_path = tk.Label(
            header, text=self._src_root,
            bg=BG_HEADER, fg=TEXT_DIM,
            font=("Consolas", 9),
            anchor=tk.W, wraplength=460,
            justify=tk.LEFT)
        self._header_path.pack(fill=tk.X, padx=22, pady=(0, 14))

        # No footer — Cancel was removed per request. Alt+F4 still
        # triggers the WM_DELETE_WINDOW → _on_cancel path as an
        # emergency escape (handled in __init__).
        tk.Frame(self, bg=BORDER, height=1).pack(
            fill=tk.X, side=tk.BOTTOM)
        tk.Frame(self, bg=BG_PANEL, height=18).pack(
            fill=tk.X, side=tk.BOTTOM)

        # Body — centered circular progress ring dominates the layout.
        # Indeterminate phase shows a rotating 60° arc; determinate
        # phase fills the ring clockwise from 12 o'clock. Center text
        # shows "…" then the real percentage.
        body = tk.Frame(self, bg=BG_DARK)
        body.pack(fill=tk.BOTH, expand=True, padx=22, pady=(18, 14))

        self._ring_canvas = tk.Canvas(
            body, width=160, height=160,
            bg=BG_DARK, highlightthickness=0, bd=0)
        self._ring_canvas.pack(pady=(4, 16))
        # Initial draw so the ring is visible immediately, even
        # before the first animation tick.
        self._draw_ring(0.0, indeterminate=True)

        self._caption_lbl = tk.Label(
            body, text="Getting images ready…",
            bg=BG_DARK, fg=TEXT_SECONDARY,
            font=("Segoe UI", 10), anchor=tk.CENTER)
        self._caption_lbl.pack(fill=tk.X, pady=(0, 2))

        self._file_lbl = tk.Label(
            body, text="",
            bg=BG_DARK, fg=TEXT_DIM,
            font=("Consolas", 9), anchor=tk.CENTER,
            wraplength=460, justify=tk.CENTER)
        self._file_lbl.pack(fill=tk.X)

    # ------------------------------------------------------------------
    # Circular progress ring — Canvas-drawn, 160×160. Two phases:
    #   - indeterminate: a 60° arc rotates around, center text "…"
    #   - determinate:   arc fills clockwise from top by % done,
    #                    center text shows "42%"
    _RING_PAD = 16        # margin inside the 160×160 canvas
    _RING_WIDTH = 10      # stroke width
    _RING_IND_EXTENT = 60 # degrees of the rotating indeterminate arc
    _RING_TICK_MS = 35    # animation frame time (~28 fps = smooth)
    _RING_ROTATE_DEG = 10 # degrees advanced per tick

    def _draw_ring(self, pct: float, indeterminate: bool):
        """Render the progress ring. `pct` is 0..100. Indeterminate
        phase ignores pct and draws the rotating accent arc."""
        from config.ui_constants import (
            BG_DARK, BG_PANEL, BORDER, ACCENT, TEXT_PRIMARY, TEXT_DIM)
        c = self._ring_canvas
        try:
            c.delete("all")
        except tk.TclError:
            return
        p = self._RING_PAD
        box = (p, p, 160 - p, 160 - p)
        # Background ring — full circle in a muted tone so the
        # accent arc pops against it.
        c.create_arc(*box, start=0, extent=359.9,
                      style="arc", outline=BG_PANEL,
                      width=self._RING_WIDTH)
        if indeterminate:
            # Rotating accent arc — head moves clockwise (Tk arc
            # angles are CCW from 3 o'clock, so we negate extent).
            head_deg = 90 - (self._anim_i * self._RING_ROTATE_DEG) % 360
            c.create_arc(*box, start=head_deg,
                          extent=-self._RING_IND_EXTENT,
                          style="arc", outline=ACCENT,
                          width=self._RING_WIDTH)
            center = "…"
            center_color = TEXT_DIM
            center_font = ("Segoe UI", 30, "bold")
        else:
            # Filled arc from 12 o'clock, clockwise, by percent.
            if pct > 0:
                c.create_arc(*box, start=90,
                              extent=-(pct * 3.6),
                              style="arc", outline=ACCENT,
                              width=self._RING_WIDTH)
            center = f"{pct:.0f}%"
            center_color = TEXT_PRIMARY
            center_font = ("Segoe UI", 30, "bold")
        c.create_text(80, 80, text=center, fill=center_color,
                       font=center_font)

    def _anim_start(self):
        if self._anim_running:
            return
        self._anim_running = True
        self._anim_i = 0
        self._anim_tick()

    def _anim_stop(self):
        self._anim_running = False
        if self._anim_after_id is not None:
            try:
                self.after_cancel(self._anim_after_id)
            except Exception:
                pass
            self._anim_after_id = None

    def _anim_tick(self):
        if not self._anim_running:
            return
        try:
            if not self.winfo_exists():
                return
        except tk.TclError:
            return
        self._draw_ring(0.0, indeterminate=True)
        self._anim_i += 1
        try:
            self._anim_after_id = self.after(
                self._RING_TICK_MS, self._anim_tick)
        except tk.TclError:
            self._anim_running = False

    # ------------------------------------------------------------------
    def _center_over(self, parent):
        parent.update_idletasks()
        w, h = 520, 390
        px = parent.winfo_rootx() + (parent.winfo_width() - w) // 2
        py = parent.winfo_rooty() + (parent.winfo_height() - h) // 2
        self.geometry(f"{w}x{h}+{px}+{py}")

    # ------------------------------------------------------------------
    def run_modal(self):
        """Show the dialog, run the worker, block until complete/
        cancelled. Returns after the dialog is destroyed."""
        try:
            self.grab_set()
        except tk.TclError:
            pass

        # Start the ring's rotating-arc animation. Runs until the
        # first file completes, then `_refresh_ui` swaps to the
        # filled-arc determinate mode.
        self._anim_start()

        # Kick off the worker on a background thread; progress ticks
        # re-enter main thread via `after()`.
        self._start_time = time.perf_counter()
        threading.Thread(target=self._copy_worker, daemon=True).start()
        self.wait_window(self)

    # ------------------------------------------------------------------
    def _on_cancel(self):
        """Emergency cancel (Alt+F4 / WM_DELETE_WINDOW). Signals the
        worker to stop; dialog closes after the worker acknowledges.
        No visible affordance to disable — the Cancel button was
        removed per user request."""
        self._cancelled.set()

    # ------------------------------------------------------------------
    def _copy_worker(self):
        """Background thread — stages each file into `_dst_root` using
        a thread pool. Stops early if `_cancelled` fires."""
        os.makedirs(self._dst_root, exist_ok=True)
        total = len(self._src_paths)

        # NO upfront stat sweep — on a slow share, running
        # `os.path.getsize()` over 600 files serially can block this
        # thread for 10-30 s before any copy starts, which is exactly
        # the "UI stuck on 0%" symptom the user reported. Instead,
        # total_bytes accumulates from per-file sizes we compute on
        # every successful copy. We trade the "X / Y MB" total for
        # immediate responsiveness — a good swap.

        # Prime UI
        self.after(0, self._refresh_ui)

        local_paths: list[str] = [""] * total

        self._executor = ThreadPoolExecutor(max_workers=self.MAX_WORKERS)
        futures = {}
        for i, src in enumerate(self._src_paths):
            if self._cancelled.is_set():
                break
            rel = os.path.basename(src)
            dst = os.path.join(self._dst_root, rel)
            fut = self._executor.submit(self._copy_one, src, dst, i)
            futures[fut] = (i, dst)

        for fut in as_completed(futures):
            if self._cancelled.is_set():
                break
            idx, dst = futures[fut]
            try:
                ok, size = fut.result()
            except Exception:
                ok, size = False, 0
            if ok:
                local_paths[idx] = dst
                self._copied_count += 1
                self._copied_bytes += size
                self._current_filename = os.path.basename(dst)
            self.after(0, self._refresh_ui)

        # Cleanup executor
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._executor = None

        if self._cancelled.is_set():
            # Remove any partial files
            shutil.rmtree(self._dst_root, ignore_errors=True)
            self.success = False
            self.local_paths = []
        else:
            # Filter out failed entries (empty string)
            self.local_paths = [p for p in local_paths if p]
            self.success = len(self.local_paths) == total

        self._done.set()
        self.after(0, self._finish)

    # ------------------------------------------------------------------
    def _copy_one(self, src: str, dst: str, idx: int) -> tuple[bool, int]:
        if self._cancelled.is_set():
            return False, 0
        try:
            shutil.copyfile(src, dst)
            return True, os.path.getsize(dst)
        except OSError:
            return False, 0

    # ------------------------------------------------------------------
    def _refresh_ui(self):
        if not self.winfo_exists():
            return
        try:
            total = len(self._src_paths)
            copied = self._copied_count
            pct = (copied / total * 100) if total else 0

            # Flip to determinate mode on the first completed file —
            # the rotating arc gives way to a filled arc showing real
            # progress. The animation tick is stopped here so it
            # doesn't race with `_draw_ring(pct, False)` below.
            if self._ring_indeterminate and copied > 0:
                self._ring_indeterminate = False
                self._anim_stop()

            if not self._ring_indeterminate:
                self._draw_ring(pct, indeterminate=False)

            mb_copied = self._copied_bytes / (1024 * 1024)

            # ETA from file count — we no longer know total bytes up
            # front, and per-image sizes are similar enough (all BMPs)
            # that file-count throughput is accurate within ~10%.
            elapsed = time.perf_counter() - self._start_time
            eta_str = ""
            if copied >= 2 and elapsed > 1:
                rate = copied / elapsed  # files/s
                remaining = max(0, total - copied)
                if rate > 0:
                    eta_s = remaining / rate
                    if eta_s < 60:
                        eta_str = f"about {eta_s:.0f}s remaining"
                    else:
                        eta_str = f"about {eta_s / 60:.1f}m remaining"

            if self._ring_indeterminate:
                caption = "Getting images ready…"
            else:
                caption = f"{copied} of {total} images"
                if mb_copied >= 1:
                    caption += f"   ·   {mb_copied:.0f} MB"
                if eta_str:
                    caption += f"   ·   {eta_str}"
            self._caption_lbl.config(text=caption)

            # Truncate long filenames so they don't wrap and push the
            # footer around.
            fname = self._current_filename or ""
            if len(fname) > 60:
                fname = "…" + fname[-58:]
            self._file_lbl.config(text=fname)
        except tk.TclError:
            pass

    # ------------------------------------------------------------------
    def _finish(self):
        self._anim_stop()
        try:
            self.grab_release()
        except tk.TclError:
            pass
        try:
            self.destroy()
        except tk.TclError:
            pass
