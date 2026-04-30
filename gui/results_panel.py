import tkinter as tk
from tkinter import ttk
from approaches.base_classifier import ClassificationResult
from config.class_labels import LABEL_DISPLAY


class ResultsPanel(ttk.Frame):
    """Panel for displaying classification results."""

    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self._build_ui()

    def _build_ui(self):
        # Title
        ttk.Label(self, text="Classification Result",
                  font=("Segoe UI", 12, "bold")).pack(pady=(10, 5), anchor="w", padx=10)

        # Result frame
        self.result_frame = ttk.LabelFrame(self, text="Detection")
        self.result_frame.pack(fill=tk.X, padx=10, pady=5)

        self.lbl_class = ttk.Label(self.result_frame, text="—",
                                    font=("Segoe UI", 14, "bold"))
        self.lbl_class.pack(anchor="w", padx=10, pady=(5, 0))

        self.lbl_confidence = ttk.Label(self.result_frame, text="Confidence: —")
        self.lbl_confidence.pack(anchor="w", padx=10)

        self.lbl_explanation = ttk.Label(self.result_frame, text="",
                                         wraplength=350)
        self.lbl_explanation.pack(anchor="w", padx=10, pady=(0, 5))

        # Confidence bar
        self.confidence_bar = ttk.Progressbar(self.result_frame, length=300,
                                               mode="determinate")
        self.confidence_bar.pack(padx=10, pady=(0, 10))

        # Probabilities frame
        self.prob_frame = ttk.LabelFrame(self, text="Class Probabilities")
        self.prob_frame.pack(fill=tk.X, padx=10, pady=5)
        self.prob_labels = {}

        # Comparison frame
        self.compare_frame = ttk.LabelFrame(self, text="Approach Comparison")
        self.compare_frame.pack(fill=tk.X, padx=10, pady=5)
        self.compare_labels = {}

        # Gap details moved to a dedicated panel next to the Composite
        # View (gui/main_window.py — `_gap_text`). This widget stays
        # as a hidden stub so `show_gap_details` / `clear` still work for
        # callers, but it isn't packed anywhere visible.
        self.gap_text = tk.Text(self, height=1, state=tk.DISABLED)

    def show_result(self, result: ClassificationResult, approach_name: str = ""):
        display = LABEL_DISPLAY.get(result.label, result.label)
        color_map = {
            "Good": "green", "Reject_Epoxy": "red",
            "Reject_Marginal": "orange", "Reject_SealVoid": "red",
        }
        color = color_map.get(result.label, "black")

        self.lbl_class.config(text=display, foreground=color)
        self.lbl_confidence.config(text=f"Confidence: {result.confidence:.1%}")
        self.lbl_explanation.config(text=result.explanation)
        self.confidence_bar["value"] = result.confidence * 100

        # Probabilities
        for w in self.prob_frame.winfo_children():
            w.destroy()
        for label, prob in sorted(result.probabilities.items(), key=lambda x: -x[1]):
            frame = ttk.Frame(self.prob_frame)
            frame.pack(fill=tk.X, padx=10, pady=1)
            disp = LABEL_DISPLAY.get(label, label)
            ttk.Label(frame, text=f"{disp}:", width=25).pack(side=tk.LEFT)
            bar = ttk.Progressbar(frame, length=120, mode="determinate")
            bar["value"] = prob * 100
            bar.pack(side=tk.LEFT, padx=5)
            ttk.Label(frame, text=f"{prob:.1%}").pack(side=tk.LEFT)

    def show_comparison(self, results: dict):
        """Show results from multiple approaches.
        results: {approach_name: ClassificationResult}
        """
        for w in self.compare_frame.winfo_children():
            w.destroy()

        for name, result in results.items():
            frame = ttk.Frame(self.compare_frame)
            frame.pack(fill=tk.X, padx=10, pady=2)
            display = LABEL_DISPLAY.get(result.label, result.label)
            color = "green" if result.label == "Good" else "red"
            ttk.Label(frame, text=f"{name}:", width=20).pack(side=tk.LEFT)
            lbl = ttk.Label(frame, text=f"{display} ({result.confidence:.0%})",
                            foreground=color)
            lbl.pack(side=tk.LEFT)

    def show_gap_details(self, features: dict, die_coords=None, wall_coords=None):
        """Show epoxy gap measurements per side."""
        self.gap_text.config(state=tk.NORMAL)
        self.gap_text.delete("1.0", tk.END)

        lines = []
        # Gap distances
        for side in ["top", "bottom", "left", "right"]:
            gap = features.get(f"epoxy_gap_px_{side}", "—")
            if isinstance(gap, float):
                gap = f"{gap:.0f}px"
            lines.append(f"  {side.capitalize():8s} gap: {gap}")

        gap_min = features.get("epoxy_gap_px_min", "—")
        if isinstance(gap_min, float):
            gap_min = f"{gap_min:.0f}px"
        lines.append(f"  {'Min':8s} gap: {gap_min}")
        lines.append("")

        # Ring void
        ring = features.get("void_ring_mean_all", "—")
        if isinstance(ring, float):
            ring = f"{ring:.0f}"
        lines.append(f"  Ring mean: {ring}")

        # Die / Wall coords
        if die_coords:
            lines.append(f"  Die: ({die_coords[0]},{die_coords[1]},{die_coords[2]},{die_coords[3]})")
        if wall_coords:
            lines.append(f"  Wall: T={wall_coords.get('wall_top','?')} B={wall_coords.get('wall_bottom','?')} "
                         f"L={wall_coords.get('wall_left','?')} R={wall_coords.get('wall_right','?')}")

        self.gap_text.insert(tk.END, "\n".join(lines))
        self.gap_text.config(state=tk.DISABLED)

    def clear(self):
        self.lbl_class.config(text="—", foreground="black")
        self.lbl_confidence.config(text="Confidence: —")
        self.lbl_explanation.config(text="")
        self.confidence_bar["value"] = 0
        for w in self.prob_frame.winfo_children():
            w.destroy()
        for w in self.compare_frame.winfo_children():
            w.destroy()
        self.gap_text.config(state=tk.NORMAL)
        self.gap_text.delete("1.0", tk.END)
        self.gap_text.config(state=tk.DISABLED)
