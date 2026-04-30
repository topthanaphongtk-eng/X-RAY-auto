"""Void-detection diagnostic window.

Loads a single x-ray image and shows, side-by-side, what the current
`VoidClassifier` sees at every stage — original package, ring search
zone, primary/deep dark masks, connected-component blobs, and the final
overlay with the verdict.

Purpose: let a human look at a case and say "this void has property X
that the algorithm doesn't handle" so we can decide what to change
WITHOUT blindly twiddling thresholds.

Usage:
    python scripts/void_inspector.py
    python scripts/void_inspector.py "path/to/image.bmp"

Default image: Reject_Seal void/183.bmp (the case under review).
"""
from __future__ import annotations
import os
import sys
import tkinter as tk
from tkinter import ttk, filedialog

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from PIL import Image, ImageTk

from approaches.void_classifier import VoidClassifier


DEFAULT_IMG = (r"D:\python\X-ray\X-Ray image inspection"
               r"\Reject_Seal void\183.bmp")


class VoidInspector(tk.Tk):
    def __init__(self, img_path: str):
        super().__init__()
        self.title(f"Void Detection Inspector — {os.path.basename(img_path)}")
        self.geometry("1500x900")
        self.configure(bg="#1c1c1e")

        self.img_path = img_path
        self._photo_refs: list[ImageTk.PhotoImage] = []

        self._build_ui()
        self._run(img_path)

    # ------------------------------------------------------------------
    # UI scaffolding
    # ------------------------------------------------------------------
    def _build_ui(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Dark.TFrame", background="#1c1c1e")
        style.configure("Dark.TLabel", background="#1c1c1e",
                        foreground="#e9e9ee")
        style.configure("Title.TLabel", background="#1c1c1e",
                        foreground="#e9e9ee", font=("Segoe UI", 11, "bold"))
        style.configure("Sub.TLabel", background="#1c1c1e",
                        foreground="#9aa0a8", font=("Segoe UI", 9))

        top = ttk.Frame(self, style="Dark.TFrame")
        top.pack(fill=tk.X, padx=10, pady=(8, 4))
        ttk.Label(top, text="Void Detection Inspector",
                  style="Title.TLabel").pack(side=tk.LEFT)
        ttk.Button(top, text="Open image…",
                   command=self._on_open).pack(side=tk.RIGHT)

        # Main panes — left = big images, right = numbers/description
        body = ttk.Frame(self, style="Dark.TFrame")
        body.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)

        self.image_frame = ttk.Frame(body, style="Dark.TFrame")
        self.image_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        right = ttk.Frame(body, style="Dark.TFrame", width=420)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        right.pack_propagate(False)

        ttk.Label(right, text="Numbers the algorithm sees",
                  style="Title.TLabel").pack(anchor="w", pady=(0, 4))
        self.numbers_text = tk.Text(right, height=18, width=48,
                                    bg="#2a2a2f", fg="#e9e9ee",
                                    font=("Consolas", 9), relief=tk.FLAT,
                                    wrap=tk.WORD)
        self.numbers_text.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(right, text="Current method (summary)",
                  style="Title.TLabel").pack(anchor="w", pady=(4, 4))
        self.method_text = tk.Text(right, height=14, width=48,
                                   bg="#2a2a2f", fg="#cfd0d4",
                                   font=("Segoe UI", 9), relief=tk.FLAT,
                                   wrap=tk.WORD)
        self.method_text.pack(fill=tk.BOTH, expand=True)
        self.method_text.insert(tk.END, self._method_summary())
        self.method_text.config(state=tk.DISABLED)

    def _method_summary(self) -> str:
        return (
            "Ring zone (outer − inner rectangles) defines where voids "
            "are searched.\n\n"
            "For each pixel inside the ring:\n"
            "  dark_t      = 0.80 × bright_ref  (primary)\n"
            "  verydark_t  = 0.69 × bright_ref  (deep)\n"
            "  bright_ref  = manual_void | manual | die_p75 | 175\n\n"
            "Steps:\n"
            "  1. Threshold pkg < dark_t → binary mask\n"
            "  2. MORPH_CLOSE (k=15 primary, k=25 deep) fills gaps\n"
            "  3. MORPH_OPEN (k=3) removes specks\n"
            "  4. connectedComponentsWithStats → per-blob pixel count\n"
            "  5. Drop blobs < 300 px² (noise floor)\n\n"
            "Reject if ANY:\n"
            "  • primary blob ≥ 40000 px²\n"
            "  • deep   blob ≥ 8500  px²\n\n"
            "Known weaknesses:\n"
            "  • Absolute-intensity only — a bright-but-textured void "
            "(e.g. partial epoxy fill) never crosses the dark threshold.\n"
            "  • Close kernel merges nearby pins into one 'void' on dim "
            "lots unless bright_ref calibration nails it.\n"
            "  • Min-area gate 300 px² drops thin/elongated voids."
        )

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------
    def _run(self, img_path: str):
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            self._set_numbers(f"ERROR: could not load {img_path}")
            return

        clf = VoidClassifier()
        result = clf.classify(img)
        pkg = clf._last_pkg
        outer, inner = clf.roi_detector.get_void_ring_coords()

        # Build all intermediate views ---------------------------------
        or1, or2, oc1, oc2 = outer
        ir1, ir2, ic1, ic2 = inner

        ring_vis = cv2.cvtColor(pkg, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(ring_vis, (oc1, or1), (oc2, or2), (0, 255, 255), 1)
        cv2.rectangle(ring_vis, (ic1, ir1), (ic2, ir2), (0, 255, 255), 1)
        cv2.putText(ring_vis, "ring zone", (oc1 + 3, or1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

        ring_mask = clf._build_ring_mask(
            pkg.shape, outer, inner)

        dark_t = clf._dark_thresh_used
        vdark_t = clf._verydark_thresh_used

        primary_bin = ((pkg < dark_t) & (ring_mask > 0)).astype(np.uint8) * 255
        primary_closed = cv2.morphologyEx(
            primary_bin, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (clf.thresholds["void_close_kernel"],
                                       clf.thresholds["void_close_kernel"])))
        primary_final = cv2.morphologyEx(
            primary_closed, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

        deep_bin = ((pkg < vdark_t) & (ring_mask > 0)).astype(np.uint8) * 255
        deep_closed = cv2.morphologyEx(
            deep_bin, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (clf.thresholds["void_verydark_close"],
                                       clf.thresholds["void_verydark_close"])))
        deep_final = cv2.morphologyEx(
            deep_closed, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

        overlay = result.overlay  # already BGR

        # Lay out: 2 rows × 3 cols of equal-size thumbnails
        # Row 1: pkg | ring zone | final overlay
        # Row 2: primary binary | deep binary | (mask visualized)
        for w in self.image_frame.winfo_children():
            w.destroy()
        self._photo_refs.clear()

        grid = ttk.Frame(self.image_frame, style="Dark.TFrame")
        grid.pack(fill=tk.BOTH, expand=True)

        cells = [
            ("1. Package (grayscale)", cv2.cvtColor(pkg, cv2.COLOR_GRAY2BGR)),
            ("2. Ring search zone", ring_vis),
            (f"3. Final overlay — {result.label}", overlay),
            (f"4. Primary binary (< {dark_t}) after close/open",
             cv2.cvtColor(primary_final, cv2.COLOR_GRAY2BGR)),
            (f"5. Deep binary (< {vdark_t}) after close/open",
             cv2.cvtColor(deep_final, cv2.COLOR_GRAY2BGR)),
            ("6. Ring mask (search region, white=searched)",
             cv2.cvtColor(ring_mask, cv2.COLOR_GRAY2BGR)),
        ]

        for idx, (caption, bgr) in enumerate(cells):
            r, c = divmod(idx, 3)
            cell = ttk.Frame(grid, style="Dark.TFrame")
            cell.grid(row=r, column=c, padx=4, pady=4, sticky="nsew")
            grid.grid_columnconfigure(c, weight=1)
            grid.grid_rowconfigure(r, weight=1)

            ttk.Label(cell, text=caption,
                      style="Sub.TLabel").pack(anchor="w")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            pil.thumbnail((520, 360), Image.LANCZOS)
            photo = ImageTk.PhotoImage(pil)
            self._photo_refs.append(photo)
            lbl = ttk.Label(cell, image=photo, background="#1c1c1e")
            lbl.pack(anchor="nw")

        # Numbers panel -------------------------------------------------
        feat = clf._last_features
        lines = [
            f"FILE       : {os.path.basename(self.img_path)}",
            f"VERDICT    : {result.label}  ({result.confidence:.0%})",
            "",
            f"bright_ref : {clf._bright_ref:.1f}",
            f"dark_t     : {dark_t}    (0.80 × ref)",
            f"verydark_t : {vdark_t}    (0.69 × ref)",
            "",
            f"ring outer : r[{or1}..{or2}]  c[{oc1}..{oc2}]",
            f"ring inner : r[{ir1}..{ir2}]  c[{ic1}..{ic2}]",
            f"ring px    : {int((ring_mask>0).sum())}",
            "",
            f"max primary blob : {feat['void_max_primary']:.0f} px²"
            f"   (reject ≥ {clf.thresholds['void_area_reject']})",
            f"max deep    blob : {feat['void_max_deep']:.0f} px²"
            f"   (reject ≥ {clf.thresholds['void_verydark_reject']})",
            f"blob count       : {int(feat['void_blob_count'])}",
            "",
            "Explanation:",
            f"  {result.explanation}",
        ]
        self._set_numbers("\n".join(lines))

    def _set_numbers(self, txt: str):
        self.numbers_text.config(state=tk.NORMAL)
        self.numbers_text.delete("1.0", tk.END)
        self.numbers_text.insert(tk.END, txt)
        self.numbers_text.config(state=tk.DISABLED)

    def _on_open(self):
        p = filedialog.askopenfilename(
            title="Choose image",
            filetypes=[("Images", "*.bmp *.png *.jpg *.jpeg *.tif *.tiff")])
        if p:
            self.img_path = p
            self.title(f"Void Detection Inspector — {os.path.basename(p)}")
            self._run(p)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IMG
    if not os.path.exists(path):
        print(f"Image not found: {path}")
        return
    app = VoidInspector(path)
    app.mainloop()


if __name__ == "__main__":
    main()
