import tkinter as tk
from tkinter import ttk
import cv2
import numpy as np
from PIL import Image, ImageTk


class ImagePanel(ttk.Frame):
    """Panel for displaying X-ray images with overlay support."""

    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self.canvas = tk.Canvas(self, bg="#1a1a2e", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self._photo = None
        self._overlay_photo = None
        self._current_img = None
        self._current_overlay = None
        self._show_overlay = True

        # Coordinate mapping (set in _render)
        self._scale = 1.0
        self._img_x0 = 0
        self._img_y0 = 0
        self._img_canvas_w = 0  # displayed image width on canvas
        self._img_canvas_h = 0  # displayed image height on canvas

        # ROI drawing state
        self._draw_mode = False
        self._draw_color = "#00ff00"
        self._draw_label = ""
        self._roi_callback = None
        self._drag_start = None
        self._roi_rect_id = None

        # Persistent ROI overlays: list of (x1, y1, x2, y2, color, label)
        self._roi_overlays = []
        # Persistent polygon overlays: list of (points_Nx2_img_coords,
        # color, label). Used for flood-fill regions (Brightness
        # calibration) where a rectangle wouldn't match the actual
        # bright area.
        self._poly_overlays = []

        self.canvas.bind("<Configure>", self._on_resize)

    def display_image(self, img: np.ndarray, overlay: np.ndarray = None):
        """Display grayscale or BGR image, optionally with overlay."""
        self._current_img = img
        self._current_overlay = overlay
        self._render()

    def _render(self):
        if self._current_img is None:
            return
        img = self._current_img
        overlay = self._current_overlay

        if self._show_overlay and overlay is not None:
            display = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        else:
            if img.ndim == 2:
                display = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            else:
                display = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 10 or ch < 10:
            return

        h, w = display.shape[:2]
        scale = min(cw / w, ch / h, 1.0)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        resized = cv2.resize(display, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        self._scale = scale
        self._img_x0 = cw // 2 - new_w // 2
        self._img_y0 = ch // 2 - new_h // 2
        self._img_canvas_w = new_w
        self._img_canvas_h = new_h

        pil_img = Image.fromarray(resized)
        self._photo = ImageTk.PhotoImage(pil_img)

        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self._photo, anchor=tk.CENTER)

        # Redraw all persistent ROI overlays. Old stored tuples are
        # 6-wide; new ones carry a trailing `radius_img` for rounded
        # corners. Handle both transparently.
        for ov in self._roi_overlays:
            if len(ov) >= 7:
                ix1, iy1, ix2, iy2, color, label, radius_img = ov[:7]
            else:
                ix1, iy1, ix2, iy2, color, label = ov[:6]
                radius_img = 0
            self._draw_roi_on_canvas(ix1, iy1, ix2, iy2, color, label,
                                     radius_img=radius_img)
        # Redraw all persistent polygon overlays
        for (pts, color, label) in self._poly_overlays:
            self._draw_polygon_on_canvas(pts, color, label)

    def _img_to_canvas(self, ix, iy):
        """Convert image pixel coords to canvas coords."""
        return self._img_x0 + ix * self._scale, self._img_y0 + iy * self._scale

    def _canvas_to_image(self, cx, cy):
        """Convert canvas coordinates to image pixel coordinates."""
        return (cx - self._img_x0) / self._scale, (cy - self._img_y0) / self._scale

    def _clamp_to_image(self, cx, cy):
        """Clamp canvas coordinates to stay within the displayed image area."""
        cx = max(self._img_x0, min(cx, self._img_x0 + self._img_canvas_w))
        cy = max(self._img_y0, min(cy, self._img_y0 + self._img_canvas_h))
        return cx, cy

    def _draw_roi_on_canvas(self, ix1, iy1, ix2, iy2, color, label="",
                            radius_img=0):
        """Draw a labeled ROI from image coordinates. If `radius_img`
        > 0, the rectangle is drawn with rounded corners (radius is in
        image-pixel units, scaled to canvas like everything else)."""
        import math
        cx1, cy1 = self._img_to_canvas(ix1, iy1)
        cx2, cy2 = self._img_to_canvas(ix2, iy2)

        if radius_img > 0:
            r = radius_img * self._scale
            r = max(1.0, min(r, (cx2 - cx1) / 2 - 1, (cy2 - cy1) / 2 - 1))
            # Generate polygon points approximating a rounded rectangle.
            # 10 points per corner arc gives a visually smooth curve at
            # the sizes the GUI renders at.
            n_arc = 10
            pts = []

            def arc(cx, cy, a_start_deg, a_end_deg):
                for i in range(n_arc + 1):
                    t = i / n_arc
                    a = math.radians(a_start_deg + t * (a_end_deg - a_start_deg))
                    pts.append((cx + r * math.cos(a),
                                cy + r * math.sin(a)))

            # TL corner (180°→270°), TR (270°→360°), BR (0°→90°), BL (90°→180°)
            arc(cx1 + r, cy1 + r, 180, 270)
            arc(cx2 - r, cy1 + r, 270, 360)
            arc(cx2 - r, cy2 - r, 0, 90)
            arc(cx1 + r, cy2 - r, 90, 180)
            flat = [coord for p in pts for coord in p]
            self.canvas.create_polygon(flat, outline=color, width=2,
                                       fill="", dash=(6, 3))
        else:
            self.canvas.create_rectangle(cx1, cy1, cx2, cy2,
                                         outline=color, width=2,
                                         dash=(6, 3))

        if label:
            lx = cx1 + 4
            ly = cy1 + 14
            self.canvas.create_text(lx, ly, text=label,
                                    fill=color, anchor=tk.W,
                                    font=("Consolas", 11, "bold"))

    def add_roi_overlay(self, ix1, iy1, ix2, iy2, color="#00ff00",
                        label="", radius_img=0):
        """Add a persistent ROI overlay that survives re-renders.
        `radius_img` > 0 draws the box with rounded corners of that
        pixel radius (measured in image coordinates)."""
        self._roi_overlays = [ov for ov in self._roi_overlays
                              if self._overlay_label(ov) != label]
        self._roi_overlays.append(
            (ix1, iy1, ix2, iy2, color, label, radius_img))
        self._render()

    @staticmethod
    def _overlay_label(ov):
        """Safe label extractor — overlays stored pre-radius upgrade
        are 6-tuples, new ones are 7-tuples with trailing radius."""
        return ov[5] if len(ov) >= 6 else ""

    def remove_roi_overlay(self, label):
        """Remove a persistent ROI overlay by label."""
        self._roi_overlays = [ov for ov in self._roi_overlays
                              if self._overlay_label(ov) != label]
        # Also clear any polygon overlay under the same label — labels
        # are conceptually namespaced (e.g. "Bright" can be either a
        # rect or a flood polygon depending on calibration mode).
        self._poly_overlays = [(p, c, l) for (p, c, l)
                               in self._poly_overlays if l != label]
        self._render()

    def _draw_polygon_on_canvas(self, pts_img, color, label=""):
        """Draw an outlined polygon from image-coord points (Nx2)."""
        if pts_img is None or len(pts_img) < 3:
            return
        flat = []
        for (ix, iy) in pts_img:
            cx, cy = self._img_to_canvas(ix, iy)
            flat.extend([cx, cy])
        self.canvas.create_polygon(flat, outline=color, width=2,
                                   fill="", dash=(6, 3))
        if label:
            ix0, iy0 = pts_img[0]
            cx, cy = self._img_to_canvas(ix0, iy0)
            self.canvas.create_text(cx + 4, cy - 8, text=label,
                                    fill=color, anchor=tk.W,
                                    font=("Consolas", 11, "bold"))

    def add_polygon_overlay(self, points_img, color="#006400", label=""):
        """Add a persistent polygon overlay from image-coord points.

        `points_img` is an Nx2 iterable of (x, y) in image coords.
        Existing overlay with the same label is replaced.
        """
        pts = [(float(x), float(y)) for (x, y) in points_img]
        self._poly_overlays = [(p, c, l) for (p, c, l)
                               in self._poly_overlays if l != label]
        self._poly_overlays.append((pts, color, label))
        self._render()

    def enable_roi_draw(self, callback, color="#00ff00", label=""):
        """Enable ROI drawing mode with specified color and label."""
        self._draw_mode = True
        self._draw_color = color
        self._draw_label = label
        self._roi_callback = callback
        if self._roi_rect_id:
            self.canvas.delete(self._roi_rect_id)
            self._roi_rect_id = None
        self.canvas.bind("<Button-1>", self._on_draw_start)
        self.canvas.bind("<B1-Motion>", self._on_draw_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_draw_end)
        self.canvas.config(cursor="crosshair")

    def disable_roi_draw(self):
        """Disable ROI drawing mode."""
        self._draw_mode = False
        self._roi_callback = None
        self.canvas.unbind("<Button-1>")
        self.canvas.unbind("<B1-Motion>")
        self.canvas.unbind("<ButtonRelease-1>")
        self.canvas.config(cursor="")

    def _on_draw_start(self, event):
        # Only start if click is within image area
        cx, cy = self._clamp_to_image(event.x, event.y)
        if event.x != cx or event.y != cy:
            # Click was outside image — clamp to edge
            pass
        self._drag_start = (cx, cy)
        if self._roi_rect_id:
            self.canvas.delete(self._roi_rect_id)

    def _on_draw_drag(self, event):
        if self._drag_start is None:
            return
        if self._roi_rect_id:
            self.canvas.delete(self._roi_rect_id)
        sx, sy = self._drag_start
        # Clamp current position to image bounds
        ex, ey = self._clamp_to_image(event.x, event.y)
        self._roi_rect_id = self.canvas.create_rectangle(
            sx, sy, ex, ey,
            outline=self._draw_color, width=2, dash=(6, 3))

    def _on_draw_end(self, event):
        if self._drag_start is None:
            return
        sx, sy = self._drag_start
        # Clamp end position to image bounds
        ex, ey = self._clamp_to_image(event.x, event.y)
        self._drag_start = None

        if self._roi_rect_id:
            self.canvas.delete(self._roi_rect_id)
            self._roi_rect_id = None

        # Convert to image coordinates (already clamped on canvas)
        ix1, iy1 = self._canvas_to_image(min(sx, ex), min(sy, ey))
        ix2, iy2 = self._canvas_to_image(max(sx, ex), max(sy, ey))

        # Extra safety clamp to image pixel bounds
        if self._current_img is not None:
            h, w = self._current_img.shape[:2]
            ix1 = max(0, min(ix1, w - 1))
            iy1 = max(0, min(iy1, h - 1))
            ix2 = max(0, min(ix2, w))
            iy2 = max(0, min(iy2, h))

        if abs(ix2 - ix1) < 5 or abs(iy2 - iy1) < 5:
            return

        # Add as persistent overlay
        self.add_roi_overlay(ix1, iy1, ix2, iy2,
                             color=self._draw_color, label=self._draw_label)

        if self._roi_callback:
            self._roi_callback(ix1, iy1, ix2, iy2)

    def toggle_overlay(self):
        self._show_overlay = not self._show_overlay
        self._render()

    def clear(self):
        self._current_img = None
        self._current_overlay = None
        self._photo = None
        self.canvas.delete("all")

    def _on_resize(self, event):
        self._render()
