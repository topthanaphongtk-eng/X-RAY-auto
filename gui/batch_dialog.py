import tkinter as tk
from tkinter import ttk
import threading


class BatchDialog(tk.Toplevel):
    """Dialog for batch processing images with progress."""

    def __init__(self, parent, image_paths: list, classifiers: dict,
                 on_complete=None):
        super().__init__(parent)
        self.title("Batch Processing")
        self.geometry("700x500")
        self.resizable(True, True)
        self.transient(parent)

        self.image_paths = image_paths
        self.classifiers = classifiers
        self.on_complete = on_complete
        self.results = []
        self._running = False

        self._build_ui()

    def _build_ui(self):
        # Info
        info_frame = ttk.Frame(self)
        info_frame.pack(fill=tk.X, padx=10, pady=5)
        ttk.Label(info_frame, text=f"Images: {len(self.image_paths)}").pack(side=tk.LEFT)
        ttk.Label(info_frame, text=f"  |  Approaches: {', '.join(self.classifiers.keys())}").pack(side=tk.LEFT)

        # Progress
        self.progress_var = tk.DoubleVar(value=0)
        self.progress_bar = ttk.Progressbar(self, variable=self.progress_var,
                                             maximum=100, length=650)
        self.progress_bar.pack(padx=10, pady=5)

        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(self, textvariable=self.status_var).pack(padx=10)

        # Results table
        table_frame = ttk.Frame(self)
        table_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        columns = ["#", "Filename"] + list(self.classifiers.keys()) + ["Consensus"]
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings",
                                  height=15)
        for col in columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=100, minwidth=50)
        self.tree.column("#", width=40)
        self.tree.column("Filename", width=120)

        scrollbar = ttk.Scrollbar(table_frame, orient=tk.VERTICAL,
                                   command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Buttons
        btn_frame = ttk.Frame(self)
        btn_frame.pack(fill=tk.X, padx=10, pady=10)
        self.btn_start = ttk.Button(btn_frame, text="Start", command=self._start)
        self.btn_start.pack(side=tk.LEFT, padx=5)
        self.btn_close = ttk.Button(btn_frame, text="Close", command=self.destroy)
        self.btn_close.pack(side=tk.RIGHT, padx=5)

    def _start(self):
        if self._running:
            return
        self._running = True
        self.btn_start.config(state=tk.DISABLED)
        self.results = []
        thread = threading.Thread(target=self._run_batch, daemon=True)
        thread.start()

    def _run_batch(self):
        import cv2
        import os
        total = len(self.image_paths)

        for idx, fpath in enumerate(self.image_paths):
            fname = os.path.basename(fpath)
            self.status_var.set(f"Processing {idx+1}/{total}: {fname}")
            self.progress_var.set((idx / total) * 100)

            try:
                img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue

                row_data = {"index": idx + 1, "filename": fname, "filepath": fpath}
                preds = {}
                for name, clf in self.classifiers.items():
                    result = clf.classify(img)
                    row_data[name] = f"{result.label} ({result.confidence:.0%})"
                    preds[name] = result.label

                # Consensus (majority vote)
                from collections import Counter
                vote_counts = Counter(preds.values())
                consensus = vote_counts.most_common(1)[0][0]
                row_data["consensus"] = consensus

                self.results.append(row_data)

                # Update table
                values = [idx + 1, fname] + [row_data.get(n, "") for n in self.classifiers.keys()] + [consensus]
                self.tree.insert("", tk.END, values=values)

            except Exception as e:
                print(f"Error processing {fpath}: {e}")

        self.progress_var.set(100)
        self.status_var.set(f"Complete: {len(self.results)}/{total} images processed")
        self._running = False
        self.btn_start.config(state=tk.NORMAL)

        if self.on_complete:
            self.on_complete(self.results)
