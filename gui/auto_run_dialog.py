import os
import tkinter as tk
from tkinter import ttk, filedialog
import cv2
import threading


class AutoRunDialog(tk.Toplevel):
    """Auto-run analysis on all loaded images with decision mode and parameter tuning."""

    def __init__(self, parent, image_paths, classifiers, on_show_image=None):
        super().__init__(parent)
        self.title("Auto Run Analysis")
        # Shrunk after the per-file results table was moved into the
        # main window's file list — dialog now only holds settings,
        # parameter sliders, and run controls.
        self.geometry("820x520")
        self.minsize(720, 460)
        self.transient(parent)

        self.parent = parent
        self.image_paths = image_paths
        self.classifiers = classifiers
        self.on_show_image = on_show_image
        self._stop_flag = False
        self._running = False
        self.results = []
        self._resume_index = 0

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        # === Settings row ===
        settings = ttk.LabelFrame(self, text="Settings")
        settings.pack(fill=tk.X, padx=10, pady=3)

        row1 = ttk.Frame(settings)
        row1.pack(fill=tk.X, padx=5, pady=3)

        ttk.Label(row1, text="Decision Mode:").pack(side=tk.LEFT, padx=5)
        self._mode_var = tk.StringVar(value="Majority Vote")
        mode_combo = ttk.Combobox(row1, textvariable=self._mode_var,
                                  values=["Single Approach", "Majority Vote"],
                                  state="readonly", width=18)
        mode_combo.pack(side=tk.LEFT, padx=5)
        mode_combo.bind("<<ComboboxSelected>>", self._on_mode_change)

        ttk.Label(row1, text="Approach:").pack(side=tk.LEFT, padx=5)
        self._approach_var = tk.StringVar(value=list(self.classifiers.keys())[0])
        self._approach_combo = ttk.Combobox(row1, textvariable=self._approach_var,
                                            values=list(self.classifiers.keys()),
                                            state="readonly", width=18)
        self._approach_combo.pack(side=tk.LEFT, padx=5)

        ttk.Label(row1, text=f"Images: {len(self.image_paths)}").pack(side=tk.RIGHT, padx=10)

        row2 = ttk.Frame(settings)
        row2.pack(fill=tk.X, padx=5, pady=3)
        ttk.Label(row2, text="LOT ID:").pack(side=tk.LEFT, padx=5)
        self._lot_var = tk.StringVar(value="LOT001")
        ttk.Entry(row2, textvariable=self._lot_var, width=20).pack(side=tk.LEFT, padx=5)
        ttk.Label(row2, text="Output:").pack(side=tk.LEFT, padx=5)
        self._output_var = tk.StringVar(value=os.path.join(os.getcwd(), "Data"))
        ttk.Entry(row2, textvariable=self._output_var, width=30).pack(side=tk.LEFT, padx=5)
        ttk.Button(row2, text="Browse", command=self._browse_output).pack(side=tk.LEFT, padx=3)

        self._on_mode_change(None)

        # === Tuning section (simple frame, 2 columns) ===
        tuning_outer = ttk.LabelFrame(self, text="Parameter Tuning (adjust then Preview)")
        tuning_outer.pack(fill=tk.X, padx=10, pady=3)
        tuning = ttk.Frame(tuning_outer)

        # Get current params from first classifier
        first_clf = list(self.classifiers.values())[0]
        cur_params = first_clf.roi_detector.get_detection_params()

        self._sliders = {}

        # Pull current values from classifier so slider reflects live state
        # (not hardcoded defaults that diverge from _default_thresholds).
        first_clf = list(self.classifiers.values())[0]
        clf_thr = getattr(first_clf, "thresholds", {}) or {}
        # Void classifier lives in a separate approach — pull its tunables too
        void_clf = self.classifiers.get("Void Detection")
        void_thr = getattr(void_clf, "thresholds", {}) if void_clf else {}

        # All sliders in grid: label | slider | value — compact
        all_sliders = [
            # Wall-detection knobs
            ("clahe_clip", "CLAHE Clip", 0, 10, cur_params["clahe_clip"]),
            ("canny_low", "Canny Low", 10, 150, cur_params["canny_low"]),
            ("canny_high", "Canny High", 50, 300, cur_params["canny_high"]),
            ("search_range", "Search ±px", 5, 80, cur_params["search_range"]),
            # Epoxy score-based decision thresholds (PRIMARY rule)
            ("ep_score_reject", "Epoxy Reject (score>=)", 0.5, 3.0,
             clf_thr.get("ep_score_reject", 1.2)),
            ("ep_score_marginal", "Epoxy Marginal (score>=)", 0.3, 2.0,
             clf_thr.get("ep_score_marginal", 0.95)),
            # Epoxy gap-based fallback thresholds
            ("ep_gap_good", "Good (gap>=px)", 1, 20,
             clf_thr.get("ep_gap_good", 7)),
            ("ep_gap_marginal", "Marginal (gap>=px)", 1, 15,
             clf_thr.get("ep_gap_marginal", 5)),
            # Void area-based decision thresholds
            ("void_area_reject", "Void Primary Area", 10000, 100000,
             void_thr.get("void_area_reject", 40000)),
            ("void_verydark_reject", "Void Deep Area", 3000, 20000,
             void_thr.get("void_verydark_reject", 8500)),
        ]

        # 2 columns of 5 sliders each — fits 10 tunables at readable size.
        per_col = (len(all_sliders) + 1) // 2
        # Keys that are integer-valued (otherwise .2f). Score thresholds
        # are floats; area/pixel counts are ints.
        int_keys = {
            "canny_low", "canny_high", "search_range",
            "ep_gap_good", "ep_gap_marginal",
            "void_area_reject", "void_verydark_reject",
            "sv_ring_mean",
        }
        for i, (key, label, lo, hi, default) in enumerate(all_sliders):
            col = i // per_col
            row = i % per_col
            var = tk.DoubleVar(value=default)
            ttk.Label(tuning, text=f"{label}:", width=22, anchor=tk.W).grid(
                row=row, column=col*3, padx=(10,2), pady=1, sticky=tk.W)
            ttk.Scale(tuning, from_=lo, to=hi, variable=var,
                      orient=tk.HORIZONTAL, length=120).grid(
                row=row, column=col*3+1, padx=2, pady=1, sticky=tk.EW)
            initial_txt = (str(int(round(default))) if key in int_keys
                           else f"{default:.2f}")
            val_lbl = ttk.Label(tuning, text=initial_txt, width=7,
                                font=("Consolas", 9), anchor=tk.E)
            val_lbl.grid(row=row, column=col*3+2, padx=(2,10), pady=1)
            def _on_slider_change(*_, v=var, l=val_lbl, k=key):
                is_int = k in int_keys
                l.config(text=str(int(round(v.get()))) if is_int else f"{v.get():.2f}")
                # Any param that affects classifier decisions triggers
                # the debounced live-apply.
                if (k.startswith("ep_") or k.startswith("sv_")
                        or k.startswith("void_")):
                    self._schedule_live_apply()
            var.trace_add("write", _on_slider_change)
            self._sliders[key] = var

        tuning.columnconfigure(1, weight=1)
        tuning.columnconfigure(4, weight=1)
        tuning.pack(fill=tk.X, padx=5, pady=2)

        # Separator line
        ttk.Separator(tuning_outer, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=5)
        # (epoxy sliders are already in the grid above)

        # Preview buttons (outside scroll area)
        btn_row = ttk.Frame(tuning_outer)
        btn_row.pack(fill=tk.X, padx=5, pady=3)
        ttk.Button(btn_row, text="Preview on Current Image",
                   command=self._preview).pack(side=tk.LEFT, padx=10)
        ttk.Button(btn_row, text="Reset Defaults",
                   command=self._reset_params).pack(side=tk.LEFT, padx=10)
        ttk.Button(btn_row, text="Save Params",
                   command=self._save_params).pack(side=tk.LEFT, padx=10)
        ttk.Button(btn_row, text="Load Params",
                   command=self._load_params).pack(side=tk.LEFT, padx=10)

        # === Progress ===
        prog_frame = ttk.Frame(self)
        prog_frame.pack(fill=tk.X, padx=10, pady=3)

        self._show_each_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(prog_frame, text="Show each image (slower)",
                        variable=self._show_each_var).pack(side=tk.LEFT, padx=5)

        self._prog_label = ttk.Label(prog_frame, text="Ready")
        self._prog_label.pack(side=tk.LEFT, padx=5)
        self._progress = ttk.Progressbar(prog_frame, mode="determinate", length=300)
        self._progress.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        self._pct_label = ttk.Label(prog_frame, text="0%")
        self._pct_label.pack(side=tk.LEFT, padx=5)

        # === Buttons ===
        btn_frame = ttk.Frame(self)
        btn_frame.pack(fill=tk.X, padx=10, pady=3)

        self._start_btn = ttk.Button(btn_frame, text="Start", command=self._start)
        self._start_btn.pack(side=tk.LEFT, padx=5)
        self._resume_btn = ttk.Button(btn_frame, text="Resume", command=self._resume, state="disabled")
        self._resume_btn.pack(side=tk.LEFT, padx=5)
        self._stop_btn = ttk.Button(btn_frame, text="Stop", command=self._stop, state="disabled")
        self._stop_btn.pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Export CSV", command=self._export_csv).pack(side=tk.RIGHT, padx=5)

        self._summary_label = ttk.Label(btn_frame, text="")
        self._summary_label.pack(side=tk.LEFT, padx=20)

        # Results table was here — removed in favor of the main window's
        # file list which shows per-file verdict inline. Keeps the Auto
        # Run dialog compact; `self.results` still stores the full run
        # data for CSV export.

    def _add_slider(self, parent, key, label, lo, hi, default):
        """Add a labeled slider with value display."""
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, padx=5, pady=1)

        ttk.Label(frame, text=f"{label}:", width=28, anchor=tk.W).pack(side=tk.LEFT)
        var = tk.DoubleVar(value=default)
        scale = ttk.Scale(frame, from_=lo, to=hi, variable=var,
                          orient=tk.HORIZONTAL, length=200)
        scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=3)
        val_label = ttk.Label(frame, text=f"{default:.3f}", width=8,
                              font=("Consolas", 10), anchor=tk.E)
        val_label.pack(side=tk.LEFT, padx=3)
        var.trace_add("write", lambda *_, v=var, l=val_label, f=fmt: l.config(text=f(v)))
        self._sliders[key] = var

    def _save_params(self):
        import json
        fpath = filedialog.asksaveasfilename(
            title="Save Parameters",
            defaultextension=".json",
            filetypes=[("JSON", "*.json")],
            initialdir=".",
        )
        if not fpath:
            return
        params = self._get_params()
        with open(fpath, "w") as f:
            json.dump(params, f, indent=2)
        self._prog_label.config(text=f"Params saved to {os.path.basename(fpath)}")

    def _load_params(self):
        import json
        fpath = filedialog.askopenfilename(
            title="Load Parameters",
            filetypes=[("JSON", "*.json")],
            initialdir=".",
        )
        if not fpath:
            return
        with open(fpath, "r") as f:
            params = json.load(f)
        matched = 0
        for key, val in params.items():
            if key in self._sliders:
                self._sliders[key].set(float(val))
                matched += 1
        # Apply loaded params to classifiers immediately
        self._apply_params_to_classifiers()
        self._prog_label.config(
            text=f"Loaded {matched}/{len(params)} params from {os.path.basename(fpath)}")

    def _on_close(self):
        # Cancel pending debounced jobs so they don't fire on a destroyed
        # dialog (raises tkinter TclError and can kill the app).
        job = getattr(self, "_live_apply_job", None)
        if job is not None:
            try:
                self.after_cancel(job)
            except Exception:
                pass
            self._live_apply_job = None
        if self._running:
            from tkinter import messagebox
            if messagebox.askyesno("Stop Analysis?",
                                   "Analysis is running. Stop and close?"):
                self._stop_flag = True
                self.after(500, self.destroy)
        else:
            self.destroy()

    def _browse_output(self):
        d = filedialog.askdirectory(title="Select Output Folder")
        if d:
            self._output_var.set(d)

    def _on_mode_change(self, event):
        mode = self._mode_var.get()
        if mode == "Single Approach":
            self._approach_combo.config(state="readonly")
        else:
            self._approach_combo.config(state="disabled")

    def _get_params(self):
        return {k: v.get() for k, v in self._sliders.items()}

    def _apply_params_to_classifiers(self):
        params = self._get_params()
        wall_params = {k: v for k, v in params.items()
                       if k in ("clahe_clip", "canny_low", "canny_high", "search_range", "edge_thresh")}
        # Threshold propagation — includes all slider keys that drive
        # classifier decisions. Integer-valued keys get rounded; float
        # keys (ep_score_*) pass through as-is so the score threshold
        # can be adjusted with 0.05 resolution.
        int_keys = {"ep_gap_good", "ep_gap_marginal", "sv_ring_mean",
                    "void_area_reject", "void_verydark_reject"}
        float_keys = {"ep_score_reject", "ep_score_marginal"}
        threshold_params = {}
        for k, v in params.items():
            if k in int_keys:
                threshold_params[k] = int(round(v))
            elif k in float_keys:
                threshold_params[k] = round(float(v), 2)

        # Sync manual die/wall ROI from first classifier to all others
        clfs = list(self.classifiers.values())
        ref_detector = clfs[0].roi_detector if clfs else None

        for clf in clfs:
            det = clf.roi_detector
            # Apply wall detection params
            det.set_detection_params(wall_params)

            # Sync manual die ROI from reference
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

            # Apply thresholds (Traditional CV)
            if hasattr(clf, "thresholds"):
                clf.thresholds.update(threshold_params)

        # Update main window params label
        if hasattr(self.parent, '_update_params_label'):
            self.parent._update_params_label()

    def _schedule_live_apply(self):
        """Debounce live slider apply — coalesces rapid drags into one refresh."""
        if getattr(self, "_live_apply_job", None) is not None:
            try:
                self.after_cancel(self._live_apply_job)
            except Exception:
                pass
        self._live_apply_job = self.after(120, self._live_apply)

    def _live_apply(self):
        """Apply current slider values to classifiers and re-classify the
        image currently shown in the main window, so Traditional CV and
        Hybrid panels reflect threshold changes without a Preview click."""
        self._live_apply_job = None
        # If the dialog was already destroyed, the after() job can still fire
        # one last time — skip it rather than updating widgets on a dead window.
        try:
            if not self.winfo_exists():
                return
        except Exception:
            return
        self._apply_params_to_classifiers()
        img = getattr(self.parent, "_current_img", None)
        if img is None:
            return
        try:
            if hasattr(self.parent, "_run_detection"):
                self.parent._run_detection()
        except Exception:
            import traceback
            traceback.print_exc()

    def _reset_params(self):
        from config.ui_constants import DEFAULT_PARAMS
        for key, val in DEFAULT_PARAMS.items():
            if key in self._sliders:
                self._sliders[key].set(val)
        self._apply_params_to_classifiers()
        self._prog_label.config(text="Parameters reset to defaults")

    def _preview(self):
        """Apply current params and run detection on current main window image."""
        self._apply_params_to_classifiers()

        img = self.parent._current_img
        if img is None:
            self._prog_label.config(text="No image loaded in main window.")
            return

        # Run all classifiers
        row_results = {}
        for name, clf in self.classifiers.items():
            try:
                row_results[name] = clf.classify(img)
            except Exception as e:
                self._prog_label.config(text=f"Error in {name}: {e}")
                return

        decision = self._decide(row_results, self._mode_var.get())

        if self.on_show_image:
            self.on_show_image(img, row_results, decision)

        self._prog_label.config(text=f"Preview: {decision}")

    def _start(self):
        """Start from beginning — reset everything."""
        if self._running:
            return
        lot_id = self._lot_var.get().strip()
        if not lot_id:
            from tkinter import messagebox
            messagebox.showwarning("LOT ID Required", "Please enter a LOT ID before starting.")
            return
        # Validate LOT ID — no special characters
        import re
        if not re.match(r'^[A-Za-z0-9_\-\.]+$', lot_id):
            from tkinter import messagebox
            messagebox.showwarning("Invalid LOT ID",
                                   "LOT ID can only contain letters, numbers, _ - .")
            return
        # Check duplicate LOT folder
        lot_path = os.path.join(self._output_var.get(), self._lot_var.get())
        if os.path.exists(lot_path):
            from tkinter import messagebox
            messagebox.showerror("LOT ID Duplicate",
                                 f"Folder already exists:\n{lot_path}\n\nPlease use a different LOT ID.")
            return
        self._apply_params_to_classifiers()
        if hasattr(self.parent, '_reset_stats'):
            self.parent._reset_stats()
        self._resume_index = 0
        self.results.clear()
        self._progress["maximum"] = len(self.image_paths)
        self._progress["value"] = 0
        self._launch_run()

    def _resume(self):
        """Resume from where we stopped."""
        if self._running:
            return
        self._apply_params_to_classifiers()
        self._prog_label.config(text=f"Resuming from image {self._resume_index + 1}...")
        self._launch_run()

    def _launch_run(self):
        self._running = True
        self._stop_flag = False
        self._start_btn.config(state="disabled")
        self._resume_btn.config(state="disabled")
        self._stop_btn.config(state="normal")
        thread = threading.Thread(target=self._run_analysis, daemon=True)
        thread.start()

    def _stop(self):
        self._stop_flag = True

    def _run_analysis(self):
        mode = self._mode_var.get()
        single_approach = self._approach_var.get() if mode == "Single Approach" else None

        if single_approach:
            active_clfs = {single_approach: self.classifiers[single_approach]}
        else:
            active_clfs = self.classifiers

        total = len(self.image_paths)
        # Count existing results for resume
        good_count = sum(1 for r in self.results if r["decision"] == "Good")
        reject_count = sum(1 for r in self.results if r["decision"] != "Good")

        for idx in range(self._resume_index, total):
            if self._stop_flag:
                self._resume_index = idx  # save position for resume
                break
            fpath = self.image_paths[idx]

            fname = os.path.basename(fpath)
            img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            row_results = {}
            last_result = None
            last_clf = None
            for name, clf in active_clfs.items():
                try:
                    result = clf.classify(img)
                    row_results[name] = result
                    last_result = result
                    last_clf = clf
                except Exception as e:
                    print(f"Error classifying {fname} with {name}: {e}")

            if not row_results:
                continue  # skip image if all classifiers failed

            decision = self._decide(row_results, mode)
            is_good = decision == "Good"
            if is_good:
                good_count += 1
            else:
                reject_count += 1

            self.results.append({
                "filename": fname,
                "path": fpath,
                "results": row_results,
                "decision": decision,
            })

            show_visual = self._show_each_var.get()
            self.after(0, self._update_ui, idx, total, fname, row_results,
                       decision, is_good, img, last_result, last_clf,
                       good_count, reject_count, show_visual, fpath)

        self.after(0, self._on_complete, good_count, reject_count)

    def _decide(self, results, mode):
        labels = [r.label for r in results.values()]
        if mode == "Single Approach":
            return labels[0]
        else:
            good_votes = sum(1 for l in labels if l == "Good")
            if good_votes > len(labels) / 2:
                return "Good"
            # Return most common reject label
            reject_labels = [l for l in labels if l != "Good"]
            if reject_labels:
                # Pick most severe: Epoxy > SealVoid > Marginal
                severity = {"Reject_Epoxy": 3, "Reject_SealVoid": 2, "Reject_Marginal": 1}
                return max(reject_labels, key=lambda l: severity.get(l, 0))
            return "Good"

    def _update_ui(self, idx, total, fname, row_results, decision, is_good,
                   img, last_result, last_clf, good_count, reject_count,
                   show_visual=False, fpath=None):
        self._progress["value"] = idx + 1
        pct = int((idx + 1) / total * 100)
        self._pct_label.config(text=f"{pct}%")
        self._prog_label.config(text=f"{idx + 1}/{total}: {fname}")
        self._summary_label.config(
            text=f"Good: {good_count}  Reject: {reject_count}")

        # Per-file verdict now lives in the main window's file list
        # (Treeview with Status column). Always fire the callback so the
        # list row gets colored + pie chart + stats update in sync with
        # progress. The `show_visual` checkbox still controls whether the
        # composite canvas refreshes for every image (costly redraw) or
        # only shows the last one.
        if self.on_show_image:
            # Pass a flag so the main window can skip the expensive
            # composite-image refresh when the user opted out.
            try:
                self.on_show_image(img, row_results, decision,
                                    fpath=fpath,
                                    show_visual=show_visual)
            except TypeError:
                # Backwards-compatible call if callback doesn't accept
                # the new kwarg yet.
                self.on_show_image(img, row_results, decision, fpath=fpath)

    def _on_complete(self, good_count, reject_count):
        self._running = False
        self._start_btn.config(state="normal")
        self._stop_btn.config(state="disabled")
        total = good_count + reject_count
        total_images = len(self.image_paths)

        if self._stop_flag and self._resume_index < total_images:
            # Stopped midway — enable Resume
            self._resume_btn.config(state="normal")
            self._prog_label.config(
                text=f"Stopped at {self._resume_index}/{total_images} | "
                     f"Good: {good_count} | Reject: {reject_count}")
        else:
            # Completed all
            self._resume_btn.config(state="disabled")
            self._resume_index = total_images
            self._prog_label.config(
                text=f"Complete: {total} images | Good: {good_count} | Reject: {reject_count}")

            # Sort files into folders
            self._sort_into_folders()

            # Popup summary
            from tkinter import messagebox
            msg = (f"Analysis Complete!\n\n"
                   f"LOT: {self._lot_var.get()}\n"
                   f"Total: {total} images\n"
                   f"Good: {good_count}\n"
                   f"Reject: {reject_count}\n\n"
                   f"Files sorted into:\n{self._output_var.get()}/{self._lot_var.get()}/")
            messagebox.showinfo("Analysis Complete", msg)

    def _sort_into_folders(self):
        """Copy analyzed images into sorted folders by decision."""
        import shutil
        base = os.path.join(self._output_var.get(), self._lot_var.get())

        folder_map = {
            "Good": "Good",
            "Reject_Epoxy": "Reject_Epoxy",
            "Reject_Marginal": "Reject_Marginal",
            "Reject_SealVoid": "Reject_SealVoid",
        }

        for r in self.results:
            decision = r["decision"]
            src = r["path"]
            folder_name = folder_map.get(decision, "Unknown")
            dest_dir = os.path.join(base, folder_name)
            os.makedirs(dest_dir, exist_ok=True)
            try:
                shutil.copy2(src, dest_dir)
            except Exception as e:
                print(f"Failed to copy {src}: {e}")

        # Also save CSV summary with confidence per approach
        csv_path = os.path.join(base, "summary.csv")
        try:
            import csv
            clf_names = list(self.classifiers.keys())
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                # Header: Filename, per approach (label + confidence), Decision, Final Confidence
                header = ["Filename"]
                for name in clf_names:
                    header.extend([f"{name}_Label", f"{name}_Confidence"])
                header.extend(["Decision", "Max_Confidence"])
                writer.writerow(header)

                for r in self.results:
                    row = [r["filename"]]
                    max_conf = 0
                    for name in clf_names:
                        if name in r["results"]:
                            res = r["results"][name]
                            row.extend([res.label, f"{res.confidence:.4f}"])
                            max_conf = max(max_conf, res.confidence)
                        else:
                            row.extend(["-", "-"])
                    row.extend([r["decision"], f"{max_conf:.4f}"])
                    writer.writerow(row)
        except Exception:
            pass

    def _export_csv(self):
        if not self.results:
            return
        fpath = filedialog.asksaveasfilename(
            title="Export Results",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if not fpath:
            return

        import csv
        with open(fpath, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            header = ["Filename"] + list(self.classifiers.keys()) + ["Decision"]
            writer.writerow(header)
            for r in self.results:
                row = [r["filename"]]
                for name in self.classifiers:
                    if name in r["results"]:
                        res = r["results"][name]
                        row.append(f"{res.label} ({res.confidence:.2%})")
                    else:
                        row.append("-")
                row.append(r["decision"])
                writer.writerow(row)

        self._prog_label.config(text=f"Exported to {os.path.basename(fpath)}")
