"""Show AI Vision Map — heatmap of what Hybrid RF focuses on."""
import tkinter as tk
from tkinter import ttk
import cv2
import numpy as np
from PIL import Image, ImageTk


# Map feature names to image regions (r1, r2, c1, c2) in 500x500 package space
FEATURE_REGION_MAP = {
    # Die features
    "die_mean": (161, 342, 201, 300),
    "die_std": (161, 342, 201, 300),
    # Gap features (between die and wall)
    "gap_top_mean": (130, 161, 201, 300),
    "gap_bottom_mean": (342, 370, 201, 300),
    "gap_left_mean": (161, 342, 130, 201),
    "gap_right_mean": (161, 342, 300, 370),
    "epoxy_gap_px_top": (130, 161, 201, 300),
    "epoxy_gap_px_bottom": (342, 370, 201, 300),
    "epoxy_gap_px_left": (161, 342, 130, 201),
    "epoxy_gap_px_right": (161, 342, 300, 370),
    "epoxy_gap_px_min": (130, 370, 130, 370),
    "epoxy_gap_px_avg": (130, 370, 130, 370),
    # Near wall
    "near_wall_top_mean": (120, 140, 201, 300),
    "near_wall_top_ratio": (120, 140, 201, 300),
    "near_wall_bottom_mean": (360, 380, 201, 300),
    "near_wall_bottom_ratio": (360, 380, 201, 300),
    "near_wall_left_mean": (161, 342, 120, 140),
    "near_wall_left_ratio": (161, 342, 120, 140),
    "near_wall_right_mean": (161, 342, 360, 380),
    "near_wall_right_ratio": (161, 342, 360, 380),
    # Void ring
    "void_ring_mean_top": (30, 79, 86, 416),
    "void_ring_mean_bottom": (413, 467, 86, 416),
    "void_ring_mean_left": (79, 413, 30, 86),
    "void_ring_mean_right": (79, 413, 416, 467),
    "void_ring_dark_top": (30, 79, 86, 416),
    "void_ring_dark_bottom": (413, 467, 86, 416),
    "void_ring_dark_left": (79, 413, 30, 86),
    "void_ring_dark_right": (79, 413, 416, 467),
    "void_ring_mean_all": (30, 467, 30, 467),
    "void_ring_dark_all": (30, 467, 30, 467),
    # Seal features
    "seal_mean": (100, 400, 100, 400),
    "seal_std": (100, 400, 100, 400),
    "seal_edge_density": (100, 400, 100, 400),
    "seal_grad_mean": (100, 400, 100, 400),
    "seal_grad_std": (100, 400, 100, 400),
    # Global
    "global_mean": (0, 500, 0, 500),
    "global_std": (0, 500, 0, 500),
}


class AIVisionMapDialog(tk.Toplevel):
    def __init__(self, parent, pkg, features, importance,
                 die_coords=None, wall_coords=None):
        super().__init__(parent)
        self.title("AI Vision Map — What the model sees")
        self.geometry("900x650")
        self.minsize(700, 500)

        self._pkg = pkg
        self._features = features
        self._importance = importance
        self._die = die_coords or (161, 342, 201, 300)
        self._wall = wall_coords or {"wall_top": 130, "wall_bottom": 370,
                                      "wall_left": 130, "wall_right": 370}
        self._photo = None

        self._build_ui()
        self.after(100, self._render)

    def _build_ui(self):
        ttk.Label(self, text="Heatmap: brighter = model focuses more on this area",
                  font=("Segoe UI", 11)).pack(pady=5)

        pane = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        pane.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # Left: heatmap canvas
        self._canvas = tk.Canvas(pane, bg="#1a1a2e", highlightthickness=0)
        pane.add(self._canvas, weight=2)
        self._canvas.bind("<Configure>", lambda e: self._render())

        # Right: feature list
        right = ttk.Frame(pane)
        pane.add(right, weight=1)

        ttk.Label(right, text="Top Features (importance):",
                  font=("Segoe UI", 10, "bold")).pack(anchor=tk.W, padx=5, pady=3)

        self._feat_list = tk.Text(right, font=("Consolas", 9), width=35,
                                   state=tk.DISABLED, bg="#f5f5f5")
        self._feat_list.pack(fill=tk.BOTH, expand=True, padx=5, pady=3)

        self._fill_feature_list()

    def _fill_feature_list(self):
        self._feat_list.config(state=tk.NORMAL)
        self._feat_list.delete("1.0", tk.END)
        for i, (name, imp) in enumerate(list(self._importance.items())[:20]):
            val = self._features.get(name, 0)
            bar = "#" * min(int(imp * 100), 20)
            if isinstance(val, float):
                self._feat_list.insert(tk.END,
                    f"{i+1:2d}. {name}\n    val={val:.2f}  imp={imp:.3f} {bar}\n\n")
            else:
                self._feat_list.insert(tk.END,
                    f"{i+1:2d}. {name}\n    val={val}  imp={imp:.3f} {bar}\n\n")
        self._feat_list.config(state=tk.DISABLED)

    def _render(self):
        if self._pkg is None:
            return
        cw = self._canvas.winfo_width()
        ch = self._canvas.winfo_height()
        if cw < 10 or ch < 10:
            return

        # Create heatmap overlay
        pkg_rgb = cv2.cvtColor(self._pkg, cv2.COLOR_GRAY2BGR)
        heatmap = np.zeros((500, 500), dtype=np.float32)

        # Build region map from ACTUAL die/wall coords
        dr1, dr2, dc1, dc2 = self._die
        wt = self._wall["wall_top"]
        wb = self._wall["wall_bottom"]
        wl = self._wall["wall_left"]
        wr = self._wall["wall_right"]

        actual_regions = {
            "die_mean": (dr1, dr2, dc1, dc2),
            "die_std": (dr1, dr2, dc1, dc2),
            "epoxy_gap_px_top": (wt, dr1, dc1, dc2),
            "epoxy_gap_px_bottom": (dr2, wb, dc1, dc2),
            "epoxy_gap_px_left": (dr1, dr2, wl, dc1),
            "epoxy_gap_px_right": (dr1, dr2, dc2, wr),
            "epoxy_gap_px_min": (wt, wb, wl, wr),
            "epoxy_gap_px_avg": (wt, wb, wl, wr),
            "near_wall_top_mean": (max(0, wt-15), wt, dc1, dc2),
            "near_wall_top_ratio": (max(0, wt-15), wt, dc1, dc2),
            "near_wall_bottom_mean": (wb, min(500, wb+15), dc1, dc2),
            "near_wall_bottom_ratio": (wb, min(500, wb+15), dc1, dc2),
            "near_wall_left_mean": (dr1, dr2, max(0, wl-15), wl),
            "near_wall_right_mean": (dr1, dr2, wr, min(500, wr+15)),
            "void_ring_mean_top": (30, 79, 86, 416),
            "void_ring_mean_bottom": (413, 467, 86, 416),
            "void_ring_dark_top": (30, 79, 86, 416),
            "void_ring_dark_bottom": (413, 467, 86, 416),
            "void_ring_mean_all": (30, 467, 30, 467),
            "void_ring_dark_all": (30, 467, 30, 467),
            "seal_mean": (100, 400, 100, 400),
            "seal_std": (100, 400, 100, 400),
            "seal_edge_density": (100, 400, 100, 400),
            "seal_grad_std": (100, 400, 100, 400),
            "global_mean": (0, 500, 0, 500),
        }

        # Accumulate importance to actual regions
        for name, imp in self._importance.items():
            region = actual_regions.get(name) or FEATURE_REGION_MAP.get(name)
            if region:
                r1, r2, c1, c2 = region
                r1, r2 = max(0, r1), min(500, r2)
                c1, c2 = max(0, c1), min(500, c2)
                if r2 > r1 and c2 > c1:
                    heatmap[r1:r2, c1:c2] += imp

        # Normalize
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        # Convert to color heatmap
        heatmap_u8 = (heatmap * 255).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)

        # Blend with original
        viz = cv2.addWeighted(heatmap_color, 0.5, pkg_rgb, 0.5, 0)

        # Draw actual die/wall boundaries on heatmap
        cv2.rectangle(viz, (dc1, dr1), (dc2, dr2), (255, 255, 255), 1)
        cv2.putText(viz, "Die", (dc1+2, dr1-3), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255,255,255), 1)
        cv2.rectangle(viz, (wl, wt), (wr, wb), (200, 200, 200), 1)
        cv2.putText(viz, "Wall", (wl+2, wt-3), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200,200,200), 1)

        # Add text for top 5 features at actual positions
        for i, (name, imp) in enumerate(list(self._importance.items())[:5]):
            region = actual_regions.get(name) or FEATURE_REGION_MAP.get(name)
            if region:
                r1, r2, c1, c2 = region
                cx, cy = (c1 + c2) // 2, (r1 + r2) // 2
                cv2.putText(viz, f"{i+1}", (max(5, cx-5), max(15, cy+5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Color legend
        for i in range(100):
            x = 380 + i
            c_val = int(i * 2.55)
            c_bgr = cv2.applyColorMap(np.array([[c_val]], dtype=np.uint8), cv2.COLORMAP_JET)[0][0]
            cv2.line(viz, (x, 485), (x, 495), tuple(int(v) for v in c_bgr), 1)
        cv2.putText(viz, "Low", (375, 483), cv2.FONT_HERSHEY_SIMPLEX, 0.25, (200, 200, 200), 1)
        cv2.putText(viz, "High", (470, 483), cv2.FONT_HERSHEY_SIMPLEX, 0.25, (200, 200, 200), 1)
        cv2.putText(viz, "Focus", (415, 483), cv2.FONT_HERSHEY_SIMPLEX, 0.25, (255, 255, 255), 1)

        # Fit to canvas
        scale = min(cw / 500, ch / 500, 1.5)
        new_w, new_h = int(500 * scale), int(500 * scale)
        resized = cv2.resize(viz, (new_w, new_h))
        display = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        pil_img = Image.fromarray(display)
        self._photo = ImageTk.PhotoImage(pil_img)

        self._canvas.delete("all")
        self._canvas.create_image(cw // 2, ch // 2, image=self._photo, anchor=tk.CENTER)
