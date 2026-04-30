"""AI Image Learning — retrain Hybrid RF with corrected labels."""
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import threading


class LearningDialog(tk.Toplevel):
    def __init__(self, parent, classifiers):
        super().__init__(parent)
        self.title("AI Image Learning")
        self.geometry("1100x650")
        self.minsize(900, 500)
        self.parent = parent
        self.classifiers = classifiers
        self._images = []  # list of {"path", "filename", "current_label", "correct_label"}

        self._build_ui()

    def _build_ui(self):
        # Source
        src_frame = ttk.LabelFrame(self, text="Training Data Source")
        src_frame.pack(fill=tk.X, padx=10, pady=5)

        ttk.Label(src_frame, text="Folder:").pack(side=tk.LEFT, padx=5)
        self._src_var = tk.StringVar(value="X-Ray image inspection")
        ttk.Entry(src_frame, textvariable=self._src_var, width=40).pack(side=tk.LEFT, padx=5)
        ttk.Button(src_frame, text="Browse", command=self._browse_src).pack(side=tk.LEFT, padx=3)
        ttk.Button(src_frame, text="Add Folder",
                   command=self._load_from_folder).pack(side=tk.LEFT, padx=5)
        ttk.Button(src_frame, text="Clear All Data",
                   command=self._clear_data).pack(side=tk.LEFT, padx=5)

        self._info_label = ttk.Label(src_frame, text="No data loaded")
        self._info_label.pack(side=tk.RIGHT, padx=10)

        # Middle: Table + Image Preview
        mid_pane = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        mid_pane.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # Left: Table
        table_frame = ttk.Frame(mid_pane)
        mid_pane.add(table_frame, weight=2)

        cols = ("filename", "folder", "current_label", "correct_label")
        self._tree = ttk.Treeview(table_frame, columns=cols, show="headings",
                                  selectmode="browse")
        self._tree.heading("filename", text="Filename")
        self._tree.heading("folder", text="Source Folder")
        self._tree.heading("current_label", text="Current Label")
        self._tree.heading("correct_label", text="Correct Label")
        self._tree.column("filename", width=120)
        self._tree.column("folder", width=150)
        self._tree.column("current_label", width=110)
        self._tree.column("correct_label", width=110)

        scrollbar = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self._tree.yview)
        self._tree.configure(yscrollcommand=scrollbar.set)
        self._tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self._tree.tag_configure("changed", foreground="orange")
        self._tree.bind("<Double-1>", self._on_double_click)
        self._tree.bind("<<TreeviewSelect>>", self._on_select)

        # Right: Image Preview
        preview_frame = ttk.LabelFrame(mid_pane, text="Image Preview")
        mid_pane.add(preview_frame, weight=1)

        self._preview_canvas = tk.Canvas(preview_frame, bg="#1a1a2e", highlightthickness=0)
        self._preview_canvas.pack(fill=tk.BOTH, expand=True)
        self._preview_photo = None
        self._preview_label = ttk.Label(preview_frame, text="Select an image",
                                         font=("Consolas", 9))
        self._preview_label.pack(fill=tk.X, padx=5, pady=2)

        # Instructions
        ttk.Label(self, text="Double-click 'Correct Label' to change.",
                  font=("", 9)).pack(fill=tk.X, padx=10)

        # === Feature Selection Section ===
        feat_frame = ttk.LabelFrame(self, text="Feature Selection - เลือก features ที่ AI จะใช้")
        feat_frame.pack(fill=tk.X, padx=10, pady=3)

        # Feature descriptions in Thai
        self._feature_groups = {
            "Epoxy Gap (ระยะห่าง die-lead)": [
                ("epoxy_gap_px_top", "Gap ด้านบน"),
                ("epoxy_gap_px_bottom", "Gap ด้านล่าง"),
                ("epoxy_gap_px_left", "Gap ด้านซ้าย"),
                ("epoxy_gap_px_right", "Gap ด้านขวา"),
                ("epoxy_gap_px_min", "Gap น้อยสุด"),
                ("epoxy_gap_px_avg", "Gap เฉลี่ย"),
            ],
            "Near Wall (ความสว่างใกล้ lead)": [
                ("near_wall_top_mean", "ใกล้ lead บน"),
                ("near_wall_bottom_mean", "ใกล้ lead ล่าง"),
                ("near_wall_left_mean", "ใกล้ lead ซ้าย"),
                ("near_wall_right_mean", "ใกล้ lead ขวา"),
                ("near_wall_top_ratio", "อัตราส่วน lead บน"),
                ("near_wall_bottom_ratio", "อัตราส่วน lead ล่าง"),
                ("near_wall_ratio_min", "อัตราส่วนต่ำสุด"),
            ],
            "Void Ring (ตรวจ seal void)": [
                ("void_ring_mean_all", "Ring mean รวม"),
                ("void_ring_dark_all", "Ring dark รวม"),
                ("void_ring_mean_top", "Ring mean บน"),
                ("void_ring_dark_top", "Ring dark บน"),
                ("void_ring_dark_bottom", "Ring dark ล่าง"),
            ],
            "Die (ลักษณะ die)": [
                ("die_mean", "ความสว่าง die"),
                ("die_std", "ความแปรปรวน die"),
            ],
            "Gap Ratio (อัตราส่วน gap)": [
                ("gap_die_ratio", "Gap/Die ratio"),
                ("gap_die_ratio_min", "Gap/Die ratio ต่ำสุด"),
                ("gap_mean_avg", "Gap mean เฉลี่ย"),
            ],
            "Seal (ลักษณะ seal area)": [
                ("seal_mean", "ความสว่าง seal"),
                ("seal_std", "ความแปรปรวน seal"),
                ("seal_edge_density", "ความหนาแน่นขอบ"),
                ("seal_grad_std", "Gradient std"),
            ],
        }

        self._feat_vars = {}  # feature_name -> BooleanVar
        feat_canvas = tk.Canvas(feat_frame, height=250)
        feat_scroll = ttk.Scrollbar(feat_frame, orient=tk.VERTICAL, command=feat_canvas.yview)
        feat_inner = ttk.Frame(feat_canvas)
        feat_inner.bind("<Configure>", lambda e: feat_canvas.configure(scrollregion=feat_canvas.bbox("all")))
        feat_canvas.create_window((0, 0), window=feat_inner, anchor="nw")
        feat_canvas.configure(yscrollcommand=feat_scroll.set)
        feat_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        feat_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        # Get current importance if model loaded
        importance = {}
        hyb = self.classifiers.get("Hybrid (RF)")
        if hyb and hyb.is_trained:
            importance = hyb.get_feature_importance()

        for group_name, features in self._feature_groups.items():
            grp = ttk.LabelFrame(feat_inner, text=group_name)
            grp.pack(fill=tk.X, padx=5, pady=2)
            for feat_key, feat_label in features:
                var = tk.BooleanVar(value=True)
                imp = importance.get(feat_key, 0)
                imp_text = f" (imp: {imp:.1%})" if imp > 0 else ""
                cb = ttk.Checkbutton(grp, text=f"{feat_label}{imp_text}",
                                      variable=var)
                cb.pack(anchor=tk.W, padx=15)
                self._feat_vars[feat_key] = var

        # Select/Clear buttons
        feat_btn = ttk.Frame(feat_frame)
        feat_btn.pack(fill=tk.X, padx=5, pady=2)
        ttk.Button(feat_btn, text="Select All",
                   command=lambda: [v.set(True) for v in self._feat_vars.values()]).pack(side=tk.LEFT, padx=5)
        ttk.Button(feat_btn, text="Clear All",
                   command=lambda: [v.set(False) for v in self._feat_vars.values()]).pack(side=tk.LEFT, padx=5)
        self._sel_label = ttk.Label(feat_btn, text="")
        self._sel_label.pack(side=tk.LEFT, padx=10)

        # Stats + buttons
        btn_frame = ttk.Frame(self)
        btn_frame.pack(fill=tk.X, padx=10, pady=8)

        self._stats_label = ttk.Label(btn_frame, text="Corrections: 0",
                                       font=("Segoe UI", 10, "bold"))
        self._stats_label.pack(side=tk.LEFT, padx=10)

        self._retrain_btn = ttk.Button(btn_frame, text="Retrain Hybrid RF",
                                        command=self._retrain)
        self._retrain_btn.pack(side=tk.LEFT, padx=10)

        self._progress = ttk.Progressbar(btn_frame, mode="indeterminate", length=150)
        self._progress.pack(side=tk.LEFT, padx=10)

        self._status = ttk.Label(self, text="Ready")
        self._status.pack(fill=tk.X, padx=10, pady=3)

    def _browse_src(self):
        d = filedialog.askdirectory(title="Select Training Data Folder")
        if d:
            self._src_var.set(d)

    def _clear_data(self):
        """Clear all loaded training data."""
        self._images.clear()
        for item in self._tree.get_children():
            self._tree.delete(item)
        self._info_label.config(text="No data loaded")
        self._update_stats()

    def _load_from_folder(self):
        """ADD images from folder structure — accumulates, doesn't replace."""
        src = self._src_var.get()
        if not os.path.isdir(src):
            messagebox.showerror("Error", f"Folder not found: {src}")
            return

        from config.class_labels import FOLDER_TO_LABEL

        # Track existing paths to avoid duplicates
        existing_paths = {img["path"] for img in self._images}

        count = 0
        for root, dirs, files in os.walk(src):
            folder_name = os.path.basename(root)
            label = FOLDER_TO_LABEL.get(folder_name)
            if label is None:
                continue
            for fname in sorted(files):
                if fname.lower().endswith((".bmp", ".png", ".jpg")):
                    fpath = os.path.join(root, fname)
                    if fpath in existing_paths:
                        continue  # skip duplicate
                    self._images.append({
                        "path": fpath,
                        "filename": fname,
                        "folder": folder_name,
                        "current_label": label,
                        "correct_label": label,
                    })
                    self._tree.insert("", "end",
                                      values=(fname, folder_name, label, label))
                    count += 1

        if count == 0:
            self._info_label.config(text=f"No images found! Check folder has Good/Reject_Epoxy/... subfolders")
        else:
            self._info_label.config(text=f"Added {count} images | Total: {len(self._images)}")
        self._update_stats()

    def _on_select(self, event):
        """Show image preview when selecting a row."""
        item = self._tree.focus()
        if not item:
            return
        idx = self._tree.index(item)
        if idx >= len(self._images):
            return
        img_data = self._images[idx]
        fpath = img_data["path"]

        try:
            img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
            if img is None:
                return
            display = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

            cw = self._preview_canvas.winfo_width()
            ch = self._preview_canvas.winfo_height()
            if cw < 10 or ch < 10:
                return

            h, w = display.shape[:2]
            scale = min(cw / w, ch / h, 1.0)
            new_w = max(1, int(w * scale))
            new_h = max(1, int(h * scale))
            resized = cv2.resize(display, (new_w, new_h))

            from PIL import Image, ImageTk
            pil_img = Image.fromarray(resized)
            self._preview_photo = ImageTk.PhotoImage(pil_img)

            self._preview_canvas.delete("all")
            self._preview_canvas.create_image(cw // 2, ch // 2,
                                               image=self._preview_photo, anchor=tk.CENTER)

            self._preview_label.config(
                text=f"{img_data['filename']} | {w}x{h} | Label: {img_data['correct_label']}")
        except Exception:
            pass

    def _on_double_click(self, event):
        """Double-click to change correct label."""
        item = self._tree.focus()
        if not item:
            return
        col = self._tree.identify_column(event.x)
        if col != "#4":  # only correct_label column
            return

        # Get current values
        values = self._tree.item(item, "values")
        idx = self._tree.index(item)

        # Popup to select new label
        labels = ["Good", "Reject_Epoxy", "Reject_Marginal", "Reject_SealVoid"]
        popup = tk.Toplevel(self)
        popup.title("Select Correct Label")
        popup.geometry("250x180")
        popup.transient(self)
        popup.grab_set()

        ttk.Label(popup, text=f"Image: {values[0]}", font=("", 10, "bold")).pack(pady=5)
        ttk.Label(popup, text=f"Current: {values[2]}").pack()

        for label in labels:
            color = "green" if label == "Good" else "orange" if "Marginal" in label else "red"
            btn = tk.Button(popup, text=label, fg=color, width=20,
                           command=lambda l=label, p=popup, i=item, ix=idx:
                           self._set_label(i, ix, l, p))
            btn.pack(pady=2)

    def _set_label(self, item, idx, new_label, popup):
        popup.destroy()
        values = list(self._tree.item(item, "values"))
        values[3] = new_label
        self._images[idx]["correct_label"] = new_label

        # Update tree
        tag = "changed" if values[2] != new_label else ""
        self._tree.item(item, values=values, tags=(tag,))
        self._update_stats()

    def _update_stats(self):
        changed = sum(1 for img in self._images if img["current_label"] != img["correct_label"])
        self._stats_label.config(text=f"Corrections: {changed} / {len(self._images)} images")

    def _retrain(self):
        if not self._images:
            messagebox.showwarning("No Data", "Load training data first.")
            return

        self._retrain_btn.config(state="disabled")
        self._progress.config(mode="determinate", maximum=4, value=0)
        self._status.config(text="Step 1/4: Loading images...")
        self.update()

        thread = threading.Thread(target=self._do_retrain, daemon=True)
        thread.start()

    def _update_step(self, step, total, text):
        self._progress["value"] = step
        self._status.config(text=f"Step {step}/{total}: {text}")

    def _do_retrain(self):
        import time
        t0 = time.time()
        try:
            from core.image_loader import ImageLoader
            from approaches.hybrid_cv_ml import HybridClassifier

            # Step 1: Load images
            self.after(0, self._update_step, 1, 4, "Loading images...")
            loader = ImageLoader()
            images = []
            labels = []
            for img_data in self._images:
                img = loader.load_image(img_data["path"])
                if img is not None:
                    images.append(img)
                    labels.append(img_data["correct_label"])

            # Step 2: Extract features
            self.after(0, self._update_step, 2, 4,
                       f"Extracting features from {len(images)} images...")

            # Get selected features
            selected = [k for k, v in self._feat_vars.items() if v.get()]
            self.after(0, lambda: self._status.config(
                text=f"Step 2/4: Using {len(selected)} features..."))

            clf = HybridClassifier(classifier_type="random_forest",
                                    selected_features=selected if selected else None)

            # Step 3: Training
            self.after(0, self._update_step, 3, 4, "Training Random Forest...")
            clf.train(images, labels, tune_hyperparams=False)

            # Step 4: Save
            self.after(0, self._update_step, 4, 4, "Saving model...")
            clf.save(os.path.join("saved_models", "hybrid_rf.pkl"))

            elapsed = time.time() - t0
            self.after(0, self._on_retrain_complete, len(images), elapsed)

        except Exception as e:
            self.after(0, lambda: self._status.config(text=f"Error: {e}"))
            self.after(0, lambda: self._retrain_btn.config(state="normal"))

    def _on_retrain_complete(self, n_images, elapsed=0):
        self._retrain_btn.config(state="normal")
        self._progress["value"] = 4
        self._status.config(text=f"Retrain complete! {n_images} images in {elapsed:.1f}s")

        # Reload model in classifiers
        try:
            from approaches.hybrid_cv_ml import HybridClassifier
            hyb = HybridClassifier(classifier_type="random_forest")
            hyb.load(os.path.join("saved_models", "hybrid_rf.pkl"))
            self.classifiers["Hybrid (RF)"] = hyb
            messagebox.showinfo("Retrain Complete",
                                f"Hybrid RF retrained with {n_images} images.\n"
                                f"Model saved and loaded!")
        except Exception as e:
            messagebox.showerror("Error", f"Model saved but reload failed: {e}")
