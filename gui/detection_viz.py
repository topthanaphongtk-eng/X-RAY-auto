import tkinter as tk
from tkinter import ttk
import cv2
import numpy as np
from PIL import Image, ImageTk


class DetectionVizPanel(ttk.LabelFrame):
    """Panel showing how epoxy detection works — visualizes gap regions,
    die/wall boundaries, and epoxy fill areas."""

    def __init__(self, parent, **kwargs):
        super().__init__(parent, text="Epoxy Detection Visualization", **kwargs)
        self.canvas = tk.Canvas(self, bg="#1a1a2e", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self._photo = None
        self.canvas.bind("<Configure>", self._on_resize)
        self._viz_img = None  # store the generated viz image (BGR)

    def show_detection(self, pkg, die_coords, wall_coords, features,
                       feat_importance=None):
        """Generate and display the detection visualization.
        pkg: 500x500 normalized package image (grayscale)
        die_coords: (r1, r2, c1, c2) die rectangle
        wall_coords: dict with wall_top/bottom/left/right
        features: dict with gap/wall features
        feat_importance: optional dict {feature_name: importance} for ML models
        """
        viz = cv2.cvtColor(pkg, cv2.COLOR_GRAY2BGR)

        dr1, dr2, dc1, dc2 = die_coords
        wt = wall_coords["wall_top"]
        wb = wall_coords["wall_bottom"]
        wl = wall_coords["wall_left"]
        wr = wall_coords["wall_right"]

        die_mean = features.get("die_mean", 180)

        # Color the gap strips between wall and die
        # Green = bright (good), Red = dark (epoxy present)
        self._color_gap_strip(viz, pkg, wt, dr1, dc1, dc2, "horizontal", die_mean)  # top
        self._color_gap_strip(viz, pkg, dr2, wb, dc1, dc2, "horizontal", die_mean)  # bottom
        self._color_gap_strip(viz, pkg, dr1, dr2, wl, dc1, "vertical", die_mean)    # left
        self._color_gap_strip(viz, pkg, dr1, dr2, dc2, wr, "vertical", die_mean)    # right

        # Draw wall rectangle (cyan)
        cv2.rectangle(viz, (wl, wt), (wr, wb), (255, 255, 0), 2)
        cv2.putText(viz, "Wall", (wl + 3, wt + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)

        # Draw die rectangle (orange)
        cv2.rectangle(viz, (dc1, dr1), (dc2, dr2), (0, 140, 255), 2)
        cv2.putText(viz, "Die", (dc1 + 3, dr1 + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 140, 255), 1)

        # Annotations — epoxy score based
        epoxy_min = features.get("epoxy_score_min", 0)
        epoxy_avg = features.get("epoxy_score_avg", 0)

        info_lines = [
            f"epoxy_score_min: {epoxy_min:.3f}",
            f"epoxy_score_avg: {epoxy_avg:.3f}",
        ]
        # Per-side epoxy scores near each gap
        for side, pos in [("top", (mid_c - 30, wt + 12)),
                          ("bottom", (mid_c - 30, wb - 5)),
                          ("left", (wl + 3, mid_r + 20)),
                          ("right", (wr - 60, mid_r + 20))]:
            s = features.get(f"epoxy_score_{side}", 0)
            dp = features.get(f"epoxy_dark_pct_{side}", 0)
            color_s = (0, 255, 0) if s >= 0.82 else (0, 255, 255) if s >= 0.78 else (0, 0, 255)
            cv2.putText(viz, f"{s:.2f}", pos,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color_s, 1)
        # Draw gap distances on each side
        gap_t = max(0, dr1 - wt)
        gap_b = max(0, wb - dr2)
        gap_l = max(0, dc1 - wl)
        gap_r = max(0, wr - dc2)

        mid_c = (dc1 + dc2) // 2
        mid_r = (dr1 + dr2) // 2

        # Top gap distance
        if gap_t > 5:
            cy = wt + gap_t // 2
            cv2.arrowedLine(viz, (mid_c, wt), (mid_c, dr1), (0, 255, 255), 1, tipLength=0.1)
            cv2.putText(viz, f"{gap_t}px", (mid_c + 5, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
        # Bottom
        if gap_b > 5:
            cy = dr2 + gap_b // 2
            cv2.arrowedLine(viz, (mid_c, dr2), (mid_c, wb), (0, 255, 255), 1, tipLength=0.1)
            cv2.putText(viz, f"{gap_b}px", (mid_c + 5, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
        # Left
        if gap_l > 5:
            cx = wl + gap_l // 2
            cv2.arrowedLine(viz, (wl, mid_r), (dc1, mid_r), (0, 255, 255), 1, tipLength=0.1)
            cv2.putText(viz, f"{gap_l}px", (cx - 10, mid_r - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
        # Right
        if gap_r > 5:
            cx = dc2 + gap_r // 2
            cv2.arrowedLine(viz, (dc2, mid_r), (wr, mid_r), (0, 255, 255), 1, tipLength=0.1)
            cv2.putText(viz, f"{gap_r}px", (cx - 10, mid_r - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)

        # Info box at bottom
        for i, line in enumerate(info_lines):
            cv2.putText(viz, line, (10, 480 - (len(info_lines) - 1 - i) * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        # Legend
        cv2.rectangle(viz, (10, 10), (25, 20), (0, 100, 0), -1)
        cv2.putText(viz, "= Gap OK", (30, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
        cv2.rectangle(viz, (110, 10), (125, 20), (0, 0, 150), -1)
        cv2.putText(viz, "= Epoxy fill", (130, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)

        # Feature importance (for ML classifiers like Hybrid RF)
        if feat_importance:
            top5 = list(feat_importance.items())[:5]
            cv2.putText(viz, "Feature Importance:", (250, 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 255), 1)
            for i, (name, imp) in enumerate(top5):
                val = features.get(name, 0)
                # Draw importance bar
                bar_x = 250
                bar_y = 25 + i * 16
                bar_len = int(imp * 200)
                cv2.rectangle(viz, (bar_x, bar_y), (bar_x + bar_len, bar_y + 10),
                              (100, 150, 255), -1)
                cv2.putText(viz, f"{name}: {val:.2f}", (bar_x + bar_len + 5, bar_y + 9),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200, 200, 200), 1)

        self._viz_img = viz
        self._render()

    def _color_gap_strip(self, viz, pkg, r1, r2, c1, c2, direction, die_mean):
        """Color a gap strip between wall and die based on epoxy presence.
        Green overlay = bright (gap OK), Red overlay = dark (epoxy present).
        """
        r1, r2 = max(0, int(r1)), min(pkg.shape[0], int(r2))
        c1, c2 = max(0, int(c1)), min(pkg.shape[1], int(c2))
        if r2 <= r1 or c2 <= c1:
            return

        strip = pkg[r1:r2, c1:c2]
        if strip.size == 0:
            return

        # Create color mask: green for bright pixels, red for dark
        epoxy_thresh = die_mean * 0.90
        mask_ok = (strip >= epoxy_thresh)
        mask_epoxy = (strip < epoxy_thresh)

        # Apply semi-transparent overlays
        alpha = 0.35
        region = viz[r1:r2, c1:c2]

        # Green for OK
        green_overlay = region.copy()
        green_overlay[mask_ok] = [0, 180, 0]
        # Red for epoxy
        red_overlay = region.copy()
        red_overlay[mask_epoxy] = [0, 0, 200]

        viz[r1:r2, c1:c2] = cv2.addWeighted(
            np.where(mask_ok[:, :, None], green_overlay, red_overlay),
            alpha, region, 1 - alpha, 0)

    def _render(self):
        if self._viz_img is None:
            return
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 10 or ch < 10:
            return

        display = cv2.cvtColor(self._viz_img, cv2.COLOR_BGR2RGB)
        h, w = display.shape[:2]
        scale = min(cw / w, ch / h, 1.0)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        resized = cv2.resize(display, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        pil_img = Image.fromarray(resized)
        self._photo = ImageTk.PhotoImage(pil_img)

        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self._photo, anchor=tk.CENTER)

    def clear(self):
        self._viz_img = None
        self._photo = None
        self.canvas.delete("all")

    def _on_resize(self, event):
        self._render()
