"""Tool for clicking points + drawing rectangles on X-ray image."""
import tkinter as tk
from tkinter import ttk, filedialog
import cv2
import numpy as np
from PIL import Image, ImageTk
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.roi_detector import ROIDetector
from core.image_loader import ImageLoader


class PointPicker(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Point Picker — Click points or Draw rectangles")
        self.geometry("1200x750")

        self.loader = ImageLoader()
        self.detector = ROIDetector()
        self._pkg = None
        self._photo = None
        self._scale = 1.0
        self._img_x0 = 0
        self._img_y0 = 0
        self._points = []
        self._rects = []  # list of (r1, c1, r2, c2, label, color)
        self._drag_start = None
        self._drag_rect_id = None

        self._build_ui()

    def _build_ui(self):
        # Toolbar row 1
        tb1 = ttk.Frame(self)
        tb1.pack(fill=tk.X, padx=5, pady=2)
        ttk.Button(tb1, text="Open Image", command=self._open_image).pack(side=tk.LEFT, padx=3)
        ttk.Button(tb1, text="Clear All", command=self._clear_all).pack(side=tk.LEFT, padx=3)
        ttk.Button(tb1, text="Save CSV", command=self._save_csv).pack(side=tk.LEFT, padx=3)

        self._info_label = ttk.Label(tb1, text="Open an image", font=("Consolas", 10))
        self._info_label.pack(side=tk.RIGHT, padx=10)

        # Toolbar row 2: modes
        tb2 = ttk.Frame(self)
        tb2.pack(fill=tk.X, padx=5, pady=2)

        self._mode_var = tk.StringVar(value="Point")
        ttk.Label(tb2, text="Click Mode:").pack(side=tk.LEFT, padx=3)
        for mode in ["Point", "Die", "Wall", "Epoxy", "Void", "Lead"]:
            ttk.Radiobutton(tb2, text=mode, variable=self._mode_var, value=mode).pack(side=tk.LEFT)

        ttk.Separator(tb2, orient=tk.VERTICAL).pack(side=tk.LEFT, padx=8, fill=tk.Y)
        ttk.Label(tb2, text="Draw Rect:").pack(side=tk.LEFT, padx=3)
        for mode in ["InnerRing", "OuterRing", "DieRect", "VoidZone"]:
            ttk.Radiobutton(tb2, text=mode, variable=self._mode_var, value=mode).pack(side=tk.LEFT)

        # Main area
        pane = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        pane.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Left: Canvas
        self.canvas = tk.Canvas(pane, bg="#1a1a2e", cursor="crosshair")
        pane.add(self.canvas, weight=3)
        self.canvas.bind("<Button-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<Configure>", self._on_resize)

        # Right panel
        right = ttk.Frame(pane)
        pane.add(right, weight=1)

        self._coord_label = ttk.Label(right, text="Hover over image...",
                                       font=("Consolas", 11), wraplength=300)
        self._coord_label.pack(fill=tk.X, padx=5, pady=5)

        # Rectangles list
        ttk.Label(right, text="Drawn Rectangles:", font=("", 10, "bold")).pack(anchor=tk.W, padx=5)
        self._rect_list = tk.Listbox(right, height=6, font=("Consolas", 9))
        self._rect_list.pack(fill=tk.X, padx=5, pady=3)

        # Points table
        ttk.Label(right, text="Clicked Points:", font=("", 10, "bold")).pack(anchor=tk.W, padx=5)
        cols = ("label", "row", "col", "intensity")
        self._tree = ttk.Treeview(right, columns=cols, show="headings", height=12)
        self._tree.heading("label", text="Label")
        self._tree.heading("row", text="Row")
        self._tree.heading("col", text="Col")
        self._tree.heading("intensity", text="Intensity")
        for c in cols:
            self._tree.column(c, width=60)
        self._tree.pack(fill=tk.BOTH, expand=True, padx=5, pady=3)

        self._status = ttk.Label(self, text="Ready")
        self._status.pack(fill=tk.X, padx=5, pady=2)

    def _is_draw_mode(self):
        return self._mode_var.get() in ("InnerRing", "OuterRing", "DieRect", "VoidZone")

    def _get_rect_color(self, label):
        return {"InnerRing": (0, 255, 255), "OuterRing": (255, 255, 0),
                "DieRect": (0, 140, 255), "VoidZone": (255, 0, 255)}.get(label, (255, 255, 255))

    def _get_point_color(self, label):
        return {"Point": (255, 255, 255), "Die": (0, 140, 255),
                "Wall": (0, 255, 255), "Epoxy": (0, 0, 255),
                "Void": (255, 0, 255), "Lead": (128, 128, 255)}.get(label, (255, 255, 255))

    def _open_image(self):
        fpath = filedialog.askopenfilename(
            title="Open X-Ray Image",
            filetypes=[("BMP files", "*.bmp"), ("All images", "*.bmp;*.png;*.jpg")],
            initialdir="X-Ray image inspection",
        )
        if not fpath:
            return
        img = self.loader.load_image(fpath)
        if img is None:
            return
        self._pkg = self.detector.extract_package(img)
        self._clear_all()
        self._render()
        self._status.config(text=f"Loaded: {os.path.basename(fpath)} | 500x500")

    def _render(self):
        if self._pkg is None:
            return
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 10 or ch < 10:
            return

        viz = cv2.cvtColor(self._pkg, cv2.COLOR_GRAY2BGR)

        # Grid
        for r in range(0, 500, 10):
            if r % 50 == 0:
                cv2.line(viz, (0, r), (500, r), (0, 80, 0), 1)
                cv2.putText(viz, str(r), (2, r + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.25, (0, 180, 0), 1)
            else:
                cv2.line(viz, (0, r), (500, r), (0, 40, 0), 1)
        for c in range(0, 500, 10):
            if c % 50 == 0:
                cv2.line(viz, (c, 0), (c, 500), (0, 80, 0), 1)
                if c > 0:
                    cv2.putText(viz, str(c), (c + 2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.25, (0, 180, 0), 1)
            else:
                cv2.line(viz, (c, 0), (c, 500), (0, 40, 0), 1)

        # Draw rectangles
        for r1, c1, r2, c2, label, color in self._rects:
            cv2.rectangle(viz, (c1, r1), (c2, r2), color, 2)
            cv2.putText(viz, label, (c1 + 5, r1 + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            # Show ring zone with semi-transparent fill
            if label in ("InnerRing", "OuterRing", "VoidZone"):
                alpha = 0.15
                strip = viz[r1:r2, c1:c2].copy()
                fill = np.full_like(strip, color)
                viz[r1:r2, c1:c2] = cv2.addWeighted(fill, alpha, strip, 1 - alpha, 0)

        # Draw points
        for row, col, intensity, label in self._points:
            c = self._get_point_color(label)
            cv2.circle(viz, (col, row), 4, c, -1)
            cv2.putText(viz, f"{label[0]}({row},{col})", (col + 7, row + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, c, 1)

        # Fit to canvas
        scale = min(cw / 500, ch / 500, 1.5)
        new_w = int(500 * scale)
        new_h = int(500 * scale)
        resized = cv2.resize(viz, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        self._scale = scale
        self._img_x0 = cw // 2 - new_w // 2
        self._img_y0 = ch // 2 - new_h // 2

        display = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(display)
        self._photo = ImageTk.PhotoImage(pil_img)

        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self._photo, anchor=tk.CENTER)

    def _canvas_to_pkg(self, cx, cy):
        col = int((cx - self._img_x0) / self._scale)
        row = int((cy - self._img_y0) / self._scale)
        return max(0, min(row, 499)), max(0, min(col, 499))

    def _pkg_to_canvas(self, row, col):
        cx = self._img_x0 + col * self._scale
        cy = self._img_y0 + row * self._scale
        return cx, cy

    def _on_motion(self, event):
        if self._pkg is None:
            return
        row, col = self._canvas_to_pkg(event.x, event.y)
        if 0 <= row < 500 and 0 <= col < 500:
            intensity = int(self._pkg[row, col])
            r1, r2 = max(0, row - 2), min(500, row + 3)
            c1, c2 = max(0, col - 2), min(500, col + 3)
            local_mean = self._pkg[r1:r2, c1:c2].mean()
            self._coord_label.config(
                text=f"Row={row}  Col={col}\nIntensity={intensity}  Local={local_mean:.0f}")

    def _on_press(self, event):
        if self._pkg is None:
            return
        if self._is_draw_mode():
            self._drag_start = (event.x, event.y)
        else:
            # Point mode: add point
            row, col = self._canvas_to_pkg(event.x, event.y)
            intensity = int(self._pkg[row, col])
            label = self._mode_var.get()
            self._points.append((row, col, intensity, label))
            self._tree.insert("", "end", values=(label, row, col, intensity))
            self._render()
            self._info_label.config(text=f"Clicked: {label} ({row},{col})={intensity}")

    def _on_drag(self, event):
        if self._drag_start is None:
            return
        if self._drag_rect_id:
            self.canvas.delete(self._drag_rect_id)
        sx, sy = self._drag_start
        mode = self._mode_var.get()
        color_map = {"InnerRing": "#00ffff", "OuterRing": "#ffff00",
                     "DieRect": "#ff8c00", "VoidZone": "#ff00ff"}
        c = color_map.get(mode, "#ffffff")
        self._drag_rect_id = self.canvas.create_rectangle(
            sx, sy, event.x, event.y, outline=c, width=2, dash=(4, 4))

    def _on_release(self, event):
        if self._drag_start is None:
            return
        sx, sy = self._drag_start
        self._drag_start = None
        if self._drag_rect_id:
            self.canvas.delete(self._drag_rect_id)
            self._drag_rect_id = None

        r1, c1 = self._canvas_to_pkg(min(sx, event.x), min(sy, event.y))
        r2, c2 = self._canvas_to_pkg(max(sx, event.x), max(sy, event.y))

        if abs(r2 - r1) < 5 or abs(c2 - c1) < 5:
            return

        label = self._mode_var.get()
        color = self._get_rect_color(label)
        self._rects.append((r1, c1, r2, c2, label, color))
        self._rect_list.insert(tk.END, f"{label}: ({r1},{c1})-({r2},{c2})")
        self._render()
        self._info_label.config(text=f"Drew {label}: ({r1},{c1})-({r2},{c2})")

    def _clear_all(self):
        self._points.clear()
        self._rects.clear()
        for item in self._tree.get_children():
            self._tree.delete(item)
        self._rect_list.delete(0, tk.END)
        self._render()

    def _save_csv(self):
        if not self._points and not self._rects:
            return
        fpath = filedialog.asksaveasfilename(
            defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not fpath:
            return
        import csv
        with open(fpath, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Type", "Label", "Row1", "Col1", "Row2", "Col2", "Intensity"])
            for row, col, intensity, label in self._points:
                w.writerow(["point", label, row, col, "", "", intensity])
            for r1, c1, r2, c2, label, _ in self._rects:
                w.writerow(["rect", label, r1, c1, r2, c2, ""])
        self._status.config(text=f"Saved to {os.path.basename(fpath)}")

    def _on_resize(self, event):
        self._render()


if __name__ == "__main__":
    app = PointPicker()
    app.mainloop()
