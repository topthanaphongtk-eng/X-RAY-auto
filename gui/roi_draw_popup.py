"""Popup window for drawing ROI (Die/Wall) on a large image."""
import tkinter as tk
from tkinter import ttk
import cv2
import numpy as np
from PIL import Image, ImageTk


class ROIDrawPopup(tk.Toplevel):
    """Large popup for drawing a single ROI rectangle with Accept/Cancel."""

    def __init__(self, parent, img, title="Draw ROI", color="#00ff00", label="ROI",
                 on_accept=None):
        super().__init__(parent)
        self.title(title)
        self.geometry("800x700")
        self.minsize(600, 500)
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
        self._drag_start = None
        self._rect_id = None
        self._roi = None  # (x1, y1, x2, y2) in image coords

        self._build_ui()
        self.after(100, self._render)

    def _build_ui(self):
        # Instructions
        ttk.Label(self, text=f"Draw {self._label} rectangle on the image, then click Accept",
                  font=("Segoe UI", 11)).pack(pady=5)

        # Canvas
        self.canvas = tk.Canvas(self, bg="#1a1a2e", cursor="crosshair", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        self.canvas.bind("<Button-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Configure>", lambda e: self._render())

        # Coordinate display
        self._coord_label = ttk.Label(self, text="Draw a rectangle...", font=("Consolas", 10))
        self._coord_label.pack(fill=tk.X, padx=10)

        # Buttons
        btn_frame = ttk.Frame(self)
        btn_frame.pack(fill=tk.X, padx=10, pady=8)
        ttk.Button(btn_frame, text="Accept", command=self._accept).pack(side=tk.LEFT, padx=10)
        ttk.Button(btn_frame, text="Redraw", command=self._redraw).pack(side=tk.LEFT, padx=10)
        ttk.Button(btn_frame, text="Cancel", command=self.destroy).pack(side=tk.RIGHT, padx=10)

    def _render(self):
        if self._img is None:
            return
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 10 or ch < 10:
            return

        # Convert to display
        if self._img.ndim == 2:
            display = cv2.cvtColor(self._img, cv2.COLOR_GRAY2RGB)
        else:
            display = cv2.cvtColor(self._img, cv2.COLOR_BGR2RGB)

        h, w = display.shape[:2]
        scale = min(cw / w, ch / h, 1.5)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        resized = cv2.resize(display, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        self._scale = scale
        self._img_x0 = cw // 2 - new_w // 2
        self._img_y0 = ch // 2 - new_h // 2

        pil_img = Image.fromarray(resized)
        self._photo = ImageTk.PhotoImage(pil_img)

        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self._photo, anchor=tk.CENTER)

        # Redraw ROI if exists
        if self._roi is not None:
            ix1, iy1, ix2, iy2 = self._roi
            cx1 = self._img_x0 + ix1 * self._scale
            cy1 = self._img_y0 + iy1 * self._scale
            cx2 = self._img_x0 + ix2 * self._scale
            cy2 = self._img_y0 + iy2 * self._scale
            self.canvas.create_rectangle(cx1, cy1, cx2, cy2,
                                         outline=self._color, width=2, dash=(6, 3))
            self.canvas.create_text(cx1 + 5, cy1 + 15, text=self._label,
                                    fill=self._color, anchor=tk.W,
                                    font=("Consolas", 11, "bold"))

    def _canvas_to_image(self, cx, cy):
        ix = (cx - self._img_x0) / self._scale
        iy = (cy - self._img_y0) / self._scale
        return ix, iy

    def _clamp(self, cx, cy):
        if self._img is not None:
            h, w = self._img.shape[:2]
            new_w = int(w * self._scale)
            new_h = int(h * self._scale)
            cx = max(self._img_x0, min(cx, self._img_x0 + new_w))
            cy = max(self._img_y0, min(cy, self._img_y0 + new_h))
        return cx, cy

    def _on_press(self, event):
        cx, cy = self._clamp(event.x, event.y)
        self._drag_start = (cx, cy)
        self._roi = None
        if self._rect_id:
            self.canvas.delete(self._rect_id)

    def _on_drag(self, event):
        if self._drag_start is None:
            return
        if self._rect_id:
            self.canvas.delete(self._rect_id)
        sx, sy = self._drag_start
        ex, ey = self._clamp(event.x, event.y)
        self._rect_id = self.canvas.create_rectangle(
            sx, sy, ex, ey, outline=self._color, width=2, dash=(6, 3))

    def _on_release(self, event):
        if self._drag_start is None:
            return
        sx, sy = self._drag_start
        ex, ey = self._clamp(event.x, event.y)
        self._drag_start = None

        if self._rect_id:
            self.canvas.delete(self._rect_id)
            self._rect_id = None

        ix1, iy1 = self._canvas_to_image(min(sx, ex), min(sy, ey))
        ix2, iy2 = self._canvas_to_image(max(sx, ex), max(sy, ey))

        if self._img is not None:
            h, w = self._img.shape[:2]
            ix1 = max(0, min(ix1, w - 1))
            iy1 = max(0, min(iy1, h - 1))
            ix2 = max(0, min(ix2, w))
            iy2 = max(0, min(iy2, h))

        if abs(ix2 - ix1) < 5 or abs(iy2 - iy1) < 5:
            return

        self._roi = (ix1, iy1, ix2, iy2)
        self._render()
        self._coord_label.config(
            text=f"{self._label}: ({ix1:.0f}, {iy1:.0f}) - ({ix2:.0f}, {iy2:.0f})  "
                 f"Size: {ix2-ix1:.0f} x {iy2-iy1:.0f}")

    def _redraw(self):
        self._roi = None
        self._render()
        self._coord_label.config(text="Draw a rectangle...")

    def _accept(self):
        if self._roi is None:
            return
        if self._on_accept:
            self._on_accept(*self._roi)
        self.destroy()
