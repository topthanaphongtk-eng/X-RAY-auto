"""Popup — click a seed point on the DAP, system flood-fills a region
of similar brightness, user previews the outline and accepts.

Replaces `ROIDrawPopup` for Brightness calibration. A rectangle often
includes edges/gradient, pulling the median away from the true DAP
intensity. Flood-fill snaps to a connected region of similar gray
level, giving a cleaner sample.

Callback signature:
    on_accept(mask, contour, median, seed, tolerance)
  - mask      : uint8 HxW, 255 inside the flooded region
  - contour   : Nx1x2 int array from cv2.findContours
  - median    : median gray value of flooded pixels
  - seed      : (x, y) image-coord seed point the user clicked
  - tolerance : int — gray-level tolerance at acceptance time

The main window stores `seed` + `tolerance` so it can re-run the flood
on every new image, keeping the calibration region adaptive per image
instead of fixed to the calibration-time frame.
"""
from __future__ import annotations
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk


class BrightnessFloodPopup(tk.Toplevel):
    def __init__(self, parent, img: np.ndarray,
                 title: str = "Calibrate Brightness (click on DAP)",
                 color: str = "#006400",
                 label: str = "Bright",
                 on_accept=None,
                 default_tolerance: int = 15):
        super().__init__(parent)
        self.title(title)
        self.geometry("820x720")
        self.minsize(620, 520)
        self.transient(parent)
        self.grab_set()

        self._img = img
        self._color = color
        self._label = label
        self._on_accept = on_accept

        self._photo = None
        self._scale = 1.0
        self._img_x0 = 0
        self._img_y0 = 0
        self._img_canvas_w = 0
        self._img_canvas_h = 0

        # Flood state
        self._seed = None         # (x, y) in image coords
        self._mask = None         # uint8 HxW
        self._contour = None      # Nx1x2
        self._median = 0.0
        self._area = 0
        self._tolerance = tk.IntVar(value=default_tolerance)

        self._build_ui()
        self.after(100, self._render)

    # ------------------------------------------------------------------
    def _build_ui(self):
        ttk.Label(self,
                  text="Click on the DAP (bright area). The system will "
                       "flood-fill a region of similar brightness.",
                  font=("Segoe UI", 10)).pack(pady=(6, 2))

        ctrl = ttk.Frame(self)
        ctrl.pack(fill=tk.X, padx=10, pady=4)
        ttk.Label(ctrl, text="Tolerance ±:").pack(side=tk.LEFT)
        scale = ttk.Scale(ctrl, from_=3, to=40,
                          variable=self._tolerance,
                          orient=tk.HORIZONTAL, length=160,
                          command=lambda _=None: self._on_tol_change())
        scale.pack(side=tk.LEFT, padx=4)
        self._tol_label = ttk.Label(ctrl, text="15",
                                    font=("Consolas", 10), width=3)
        self._tol_label.pack(side=tk.LEFT)

        self.canvas = tk.Canvas(self, bg="#1a1a2e",
                                cursor="crosshair",
                                highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        self.canvas.bind("<Button-1>", self._on_click)
        self.canvas.bind("<Configure>", lambda e: self._render())

        self._info_label = ttk.Label(self,
                                      text="Click on the image to pick a seed…",
                                      font=("Consolas", 10))
        self._info_label.pack(fill=tk.X, padx=10)

        btn = ttk.Frame(self)
        btn.pack(fill=tk.X, padx=10, pady=8)
        ttk.Button(btn, text="Accept",
                   command=self._accept).pack(side=tk.LEFT, padx=10)
        ttk.Button(btn, text="Redraw",
                   command=self._redraw).pack(side=tk.LEFT, padx=10)
        ttk.Button(btn, text="Cancel",
                   command=self.destroy).pack(side=tk.RIGHT, padx=10)

    # ------------------------------------------------------------------
    def _on_tol_change(self):
        self._tol_label.config(text=str(int(self._tolerance.get())))
        # Re-run flood from the last seed on tolerance change
        if self._seed is not None:
            self._run_flood()
            self._render()

    def _on_click(self, event):
        if self._img is None:
            return
        cx, cy = event.x, event.y
        # Ignore clicks outside the image
        if not (self._img_x0 <= cx <= self._img_x0 + self._img_canvas_w and
                self._img_y0 <= cy <= self._img_y0 + self._img_canvas_h):
            return
        ix = int((cx - self._img_x0) / self._scale)
        iy = int((cy - self._img_y0) / self._scale)
        h, w = self._img.shape[:2]
        ix = max(0, min(ix, w - 1))
        iy = max(0, min(iy, h - 1))
        self._seed = (ix, iy)
        self._run_flood()
        self._render()

    def _run_flood(self):
        if self._seed is None or self._img is None:
            return
        # Work on grayscale
        gray = self._img
        if gray.ndim != 2:
            gray = cv2.cvtColor(self._img, cv2.COLOR_BGR2GRAY)

        h, w = gray.shape
        ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        tol = int(self._tolerance.get())
        # FIXED_RANGE — compare with seed value (not neighbors) so a
        # gradual gradient doesn't keep expanding forever. MASK_ONLY —
        # don't modify the image. (1 << 8) stored as the mask value.
        flags = (cv2.FLOODFILL_MASK_ONLY |
                 cv2.FLOODFILL_FIXED_RANGE | (1 << 8))
        cv2.floodFill(gray.copy(), ff_mask,
                      seedPoint=tuple(self._seed),
                      newVal=0,
                      loDiff=(tol,), upDiff=(tol,),
                      flags=flags)
        mask = (ff_mask[1:-1, 1:-1] * 255).astype(np.uint8)

        # Small open to drop one-pixel specks, close to fill small gaps
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(
                                    cv2.MORPH_ELLIPSE, (3, 3)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(
                                    cv2.MORPH_ELLIPSE, (5, 5)))

        # Keep only the component touching the seed point
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        sx, sy = self._seed
        seed_label = int(labels[sy, sx])
        if seed_label > 0:
            mask = (labels == seed_label).astype(np.uint8) * 255

        self._mask = mask
        self._area = int((mask > 0).sum())
        if self._area > 0:
            self._median = float(np.percentile(gray[mask > 0], 50))
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            self._contour = max(contours, key=cv2.contourArea) if contours else None
        else:
            self._median = 0.0
            self._contour = None

        self._info_label.config(
            text=f"Seed=({sx},{sy})  flooded {self._area} px  "
                 f"median={self._median:.0f}  tol=±{tol}")

    # ------------------------------------------------------------------
    def _render(self):
        if self._img is None:
            return
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 10 or ch < 10:
            return

        if self._img.ndim == 2:
            display = cv2.cvtColor(self._img, cv2.COLOR_GRAY2RGB)
        else:
            display = cv2.cvtColor(self._img, cv2.COLOR_BGR2RGB)

        # Paint the flooded region semi-transparent green
        if self._mask is not None:
            tint = np.zeros_like(display)
            tint[self._mask > 0] = (0, 180, 0)   # RGB green
            display = np.where(self._mask[:, :, None] > 0,
                               cv2.addWeighted(tint, 0.30, display, 0.70, 0),
                               display)
            if self._contour is not None:
                cv2.drawContours(display, [self._contour], -1,
                                 (0, 100, 0), 2)  # darkgreen outline

        h, w = display.shape[:2]
        scale = min(cw / w, ch / h, 1.5)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        resized = cv2.resize(display, (new_w, new_h),
                             interpolation=cv2.INTER_LINEAR)

        self._scale = scale
        self._img_x0 = cw // 2 - new_w // 2
        self._img_y0 = ch // 2 - new_h // 2
        self._img_canvas_w = new_w
        self._img_canvas_h = new_h

        pil_img = Image.fromarray(resized)
        self._photo = ImageTk.PhotoImage(pil_img)

        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2,
                                 image=self._photo, anchor=tk.CENTER)

        # Seed marker on top
        if self._seed is not None:
            sx = self._img_x0 + self._seed[0] * self._scale
            sy = self._img_y0 + self._seed[1] * self._scale
            self.canvas.create_oval(sx - 4, sy - 4, sx + 4, sy + 4,
                                    outline="#ffcc00", width=2)

    def _redraw(self):
        self._seed = None
        self._mask = None
        self._contour = None
        self._median = 0.0
        self._area = 0
        self._info_label.config(text="Click on the image to pick a seed…")
        self._render()

    def _accept(self):
        if self._mask is None or self._area < 10:
            self._info_label.config(
                text="No region selected — click a seed first.")
            return
        if self._on_accept:
            self._on_accept(self._mask, self._contour, self._median,
                            self._seed, int(self._tolerance.get()))
        self.destroy()
