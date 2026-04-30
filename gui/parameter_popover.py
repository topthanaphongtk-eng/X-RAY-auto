"""Adjust-parameter popover — a Toplevel holding all tuning sliders.

Opened by the Parameters button in the main toolbar. Every slider change
is debounced 120 ms and then:
  1) pushed to classifier thresholds (so the next Detect / Auto Run uses
     the new values),
  2) persisted via `parameters_store.save_params` (so reopening the app
     recalls the last state),
  3) triggers a live re-detection on the current main-window image.

Replaces the sliders block that used to live inside the old AutoRunDialog.
"""
from __future__ import annotations
import os
import json
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from . import parameters_store


SLIDER_SPECS = [
    # key, label, low, high, is_int, category
    # Wall detection (ROI)
    ("clahe_clip", "CLAHE Clip", 0.0, 10.0, False, "wall"),
    ("canny_low", "Canny Low", 10, 150, True, "wall"),
    ("canny_high", "Canny High", 50, 300, True, "wall"),
    ("search_range", "Search ±px", 5, 80, True, "wall"),
    # Epoxy score-based (primary rule)
    ("ep_score_reject", "Epoxy Reject (score>=)", 0.5, 3.0, False, "epoxy"),
    ("ep_score_marginal", "Epoxy Marginal (score>=)", 0.3, 2.0, False, "epoxy"),
    # Epoxy gap-based (fallback rule)
    ("ep_gap_good", "Good (gap>=px)", 1, 20, True, "epoxy"),
    ("ep_gap_marginal", "Marginal (gap>=px)", 1, 15, True, "epoxy"),
    # Void — Dark-blob path (lead shadows merging into large dark mass)
    ("void_area_reject", "Dark Primary Area", 10000, 100000, True, "void"),
    ("void_verydark_reject", "Dark Deep Area", 3000, 20000, True, "void"),
    # Void — Bright-Void Detection (BVD: voids show as BRIGHTER than
    # the mold baseline; catches cases the dark path misses).
    ("bvd_delta", "BVD Bright Delta", 10, 60, True, "void"),
    ("bvd_max_reject", "BVD Blob Area", 200, 3000, True, "void"),
    ("bvd_tot_reject", "BVD Sum Area", 500, 10000, True, "void"),
    # Ring corner rounding — auto-applied every classify(). Larger
    # values produce more visibly curved corners at the cost of
    # carving more area from the search zone.
    ("ring_min_corner_radius", "Ring Corner Round (px)", 0, 80, True, "void"),
]


# คำอธิบายภาษาไทยแต่ละพารามิเตอร์ — เขียนแบบให้คนไม่มีพื้น image processing
# เข้าใจได้ แสดงเป็น tooltip เมื่อ hover ที่ชื่อพารามิเตอร์
THAI_DESCRIPTIONS = {
    # === Wall Detection ===
    "clahe_clip":
        "ปรับความคมชัดของภาพก่อนวิเคราะห์\n\n"
        "• สูงขึ้น = เห็นรายละเอียดขอบชัดขึ้น แต่ noise จะเยอะ\n"
        "• ต่ำลง = ภาพเรียบ แต่ขอบบางๆ อาจหายไป\n\n"
        "แนะนำเริ่มที่ 2.0",
    "canny_low":
        "ความไวในการจับ 'เส้นขอบบาง'\n\n"
        "• ต่ำลง = จับขอบได้เยอะขึ้น (รวมขอบไม่ชัด)\n"
        "• สูงขึ้น = ต้องชัดกว่าถึงนับเป็นขอบ\n\n"
        "ปรับเมื่อ: โปรแกรมหาผนัง (wall) ไม่เจอ → ลองลดลง\n"
        "แนะนำเริ่มที่ 40",
    "canny_high":
        "ความชัดของ 'เส้นขอบหลัก'\n\n"
        "• ต่ำลง = ยอมรับเส้นชัดปานกลาง\n"
        "• สูงขึ้น = เฉพาะเส้นที่ชัดจริงๆ เท่านั้น\n\n"
        "ปรับคู่กับ Canny Low — ค่านี้ควรสูงกว่า Canny Low เสมอ\n"
        "แนะนำเริ่มที่ 120",
    "search_range":
        "ระยะค้นหาผนัง package (หน่วย pixel)\n\n"
        "โปรแกรมจะสแกน ±ค่านี้ pixel จากตำแหน่งคาดการณ์\n"
        "เพื่อหาผนังจริง\n\n"
        "• เพิ่ม = หาในระยะกว้างขึ้น (ถ้าผนังหลุดขอบ)\n"
        "• ลด = หาในระยะแคบ เร็วกว่า แม่นกับ package มาตรฐาน\n\n"
        "แนะนำเริ่มที่ 20",

    # === Epoxy Decision ===
    "ep_score_reject":
        "คะแนน Epoxy ที่จะตัดสินว่า Reject (ล้น)\n\n"
        "คะแนนรวมจากหลายปัจจัย: ขนาด gap, ความคมชัด, พื้นที่\n"
        "คะแนน ≥ ค่านี้ → Reject\n\n"
        "• ลด = เข้มงวดขึ้น reject บ่อยขึ้น\n"
        "• เพิ่ม = ผ่อนปรน ต้องล้นมากๆ ถึงจะ reject\n\n"
        "แนะนำเริ่มที่ 1.5",
    "ep_score_marginal":
        "คะแนน Epoxy ที่เป็น Marginal (เฉียดๆ)\n\n"
        "คะแนน ≥ ค่านี้ แต่ < Reject → Marginal\n"
        "คะแนน < ค่านี้ → Good\n\n"
        "• ลด = จัดเป็น Marginal มากขึ้น\n"
        "• เพิ่ม = ยอมรับเป็น Good ได้ง่ายขึ้น\n\n"
        "ค่านี้ควรต่ำกว่า Epoxy Reject\n"
        "แนะนำเริ่มที่ 1.0",
    "ep_gap_good":
        "ช่องว่างขั้นต่ำที่ถือว่า 'ปกติ' (pixel)\n\n"
        "คือระยะห่างระหว่าง lead กับ mold\n"
        "ถ้า gap กว้างพอ = ไม่มี epoxy ล้น\n\n"
        "• ลด = ยอมรับ gap แคบเป็น Good\n"
        "• เพิ่ม = ต้องมี gap กว้างถึงผ่าน\n\n"
        "แนะนำเริ่มที่ 7",
    "ep_gap_marginal":
        "ช่องว่างขั้นต่ำของ Marginal (pixel)\n\n"
        "gap ≥ ค่านี้ แต่ < Good → Marginal\n"
        "gap < ค่านี้ → Reject\n\n"
        "ค่านี้ควรต่ำกว่า Good (gap>=px)\n"
        "แนะนำเริ่มที่ 5",

    # === Void — Dark path ===
    "void_area_reject":
        "ขนาดจุดดำที่ถือว่าเป็น Void (หน่วย pixel²)\n\n"
        "ใช้กับ void ที่ 'มืด' — เกิดจาก lead shadow รวมกัน\n"
        "เป็นก้อนดำใหญ่\n\n"
        "• ลด = ไวต่อ void เล็กๆ\n"
        "• เพิ่ม = ต้องใหญ่มากถึงจะถือเป็น void\n\n"
        "แนะนำเริ่มที่ 40000",
    "void_verydark_reject":
        "ขนาดพื้นที่ 'ดำเข้มจัด' ที่เป็น Void (pixel²)\n\n"
        "ใช้กับจุดที่มืดกว่าปกติมาก (deep shadow)\n"
        "มืดน้อยกว่า void_area_reject แต่เข้มกว่า\n\n"
        "• ลด = ไวต่อจุดดำเข้ม\n"
        "• เพิ่ม = ต้องเข้มและใหญ่ถึงจะถือเป็น void\n\n"
        "แนะนำเริ่มที่ 8500",

    # === Void — Bright path (BVD) ===
    "bvd_delta":
        "ความสว่างเกินปกติที่ถือว่าเป็น Void\n\n"
        "Void มักจะ 'สว่างกว่า' บริเวณรอบๆ เพราะเป็นช่องอากาศ\n"
        "ถ้า pixel สว่างกว่า mold baseline ≥ ค่านี้ → สงสัยว่า void\n\n"
        "• ลด = ไวต่อ void ที่สว่างเพียงเล็กน้อย\n"
        "• เพิ่ม = ต้องสว่างชัดเจนถึงจะ detect\n\n"
        "แนะนำเริ่มที่ 30",
    "bvd_max_reject":
        "ขนาด void เดี่ยวที่ใหญ่ที่สุด (pixel²)\n\n"
        "ถ้าเจอ void สว่าง 1 จุดที่ใหญ่ ≥ ค่านี้ → Reject ทันที\n\n"
        "• ลด = ไวต่อ void เล็กๆ\n"
        "• เพิ่ม = ยอมรับ void เล็ก ต้องใหญ่จริงถึงจะ reject\n\n"
        "แนะนำเริ่มที่ 500",
    "bvd_tot_reject":
        "พื้นที่รวมของ void ทั้งหมด (pixel²)\n\n"
        "รวม void ทุกจุดเข้าด้วยกัน ถ้าเกินค่านี้ → Reject\n\n"
        "ใช้จับเคส void กระจายเป็นจุดเล็กๆ หลายจุด\n"
        "(จุดละไม่ใหญ่พอจะ reject ด้วย BVD Blob Area)\n\n"
        "• ลด = ไวต่อ void กระจายเล็กๆ\n"
        "• เพิ่ม = ยอมรับ void กระจายบ้างได้\n\n"
        "แนะนำเริ่มที่ 1500",

    # === Ring shape ===
    "ring_min_corner_radius":
        "ความโค้งของมุม Search Zone (pixel)\n\n"
        "Package ส่วนใหญ่มีมุมโค้ง ถ้า search zone เป็นสี่เหลี่ยมตรง\n"
        "มุมจะยื่นออกนอก package → เกิด false void ที่มุม\n\n"
        "ค่านี้คือรัศมีขั้นต่ำที่ลบมุมให้โค้งตาม package\n\n"
        "• เพิ่ม = มุมโค้งมากขึ้น ตัดพื้นที่มุมออกเยอะ (ลด false)\n"
        "• ลด = มุมตรงขึ้น (เสี่ยง false detect ที่มุม)\n\n"
        "แนะนำเริ่มที่ 35",
}


# คำอธิบายแต่ละหมวด (แสดงบน LabelFrame)
THAI_CATEGORY_DESCRIPTIONS = {
    "wall":
        "การตรวจจับผนัง Package\n\n"
        "ปรับวิธีที่โปรแกรมหาขอบ lead และ mold\n"
        "ถ้าโปรแกรมหา lead/wall ไม่เจอ ให้ปรับในหมวดนี้",
    "epoxy":
        "การตัดสิน Epoxy ล้น (Epoxy Bleed)\n\n"
        "Epoxy bleed = กาวหกออกมานอก lead\n"
        "ใช้คะแนน และ/หรือ ความกว้าง gap ในการตัดสิน",
    "void":
        "การตัดสิน Void (ช่องว่างใน Seal)\n\n"
        "Void = ช่องอากาศที่ไม่ควรมีใน package\n"
        "โปรแกรมตรวจ 2 แบบ:\n"
        "• Dark path — void ที่มืด (lead shadow รวมกัน)\n"
        "• BVD — void ที่สว่างกว่า mold (ช่องอากาศจริง)",
}


class _Tooltip:
    """Lightweight tooltip shown on hover. Supports multi-line text.

    Only one tooltip can be visible at a time across the whole app —
    showing a new one automatically hides any previous one. Prevents
    stacking when a child widget's tooltip fires while an ancestor
    still has its own tooltip on screen.
    """

    _SHOW_DELAY_MS = 350
    _active = None  # class-level; the currently-visible _Tooltip, if any

    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self._tip = None
        self._pending = None
        widget.bind("<Enter>", self._on_enter, add="+")
        widget.bind("<Leave>", self._on_leave, add="+")
        widget.bind("<ButtonPress>", self._on_leave, add="+")

    def _on_enter(self, _event=None):
        self._cancel_pending()
        if not self.text:
            return
        self._pending = self.widget.after(self._SHOW_DELAY_MS, self._show)

    def _on_leave(self, _event=None):
        self._cancel_pending()
        self._hide()

    def _cancel_pending(self):
        if self._pending is not None:
            try:
                self.widget.after_cancel(self._pending)
            except Exception:
                pass
            self._pending = None

    def _show(self):
        self._pending = None
        if self._tip is not None:
            return
        try:
            if not self.widget.winfo_exists():
                return
        except Exception:
            return
        # Enforce single active tooltip — hide whichever was on screen
        other = _Tooltip._active
        if other is not None and other is not self:
            other._hide()
        x = self.widget.winfo_rootx() + 20
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        self._tip = tk.Toplevel(self.widget)
        self._tip.wm_overrideredirect(True)
        self._tip.wm_geometry(f"+{x}+{y}")
        self._tip.attributes("-topmost", True)
        lbl = tk.Label(self._tip, text=self.text, justify=tk.LEFT,
                        background="#fffbe6", foreground="#1a1a1a",
                        relief=tk.SOLID, borderwidth=1,
                        font=("Segoe UI", 9), padx=10, pady=8,
                        wraplength=360)
        lbl.pack()
        _Tooltip._active = self

    def _hide(self):
        if self._tip is not None:
            try:
                self._tip.destroy()
            except Exception:
                pass
            self._tip = None
        if _Tooltip._active is self:
            _Tooltip._active = None


class ParameterPopover(tk.Toplevel):
    def __init__(self, parent, classifiers: dict,
                 on_change=None, on_preview=None):
        super().__init__(parent)
        self.title("Adjust Parameters")
        self.geometry("640x440")
        self.minsize(580, 400)
        self.transient(parent)
        self.parent = parent
        self.classifiers = classifiers
        self.on_change = on_change      # called (debounced) after each change
        self.on_preview = on_preview    # called when Preview button pressed
        self._sliders: dict[str, tk.DoubleVar] = {}
        self._live_apply_job = None
        self._suppress = False
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        # Get current values from classifiers
        first_clf = list(self.classifiers.values())[0]
        cur_params = first_clf.roi_detector.get_detection_params()
        clf_thr = getattr(first_clf, "thresholds", {}) or {}
        void_clf = self.classifiers.get("Void Detection")
        void_thr = getattr(void_clf, "thresholds", {}) if void_clf else {}

        def current_val(key, fallback):
            if key in cur_params:
                return cur_params[key]
            if key in clf_thr:
                return clf_thr[key]
            if key in void_thr:
                return void_thr[key]
            return fallback

        # Group sliders by category for visual separation
        cat_titles = {"wall": "Wall Detection",
                      "epoxy": "Epoxy Decision",
                      "void": "Void Decision"}
        categories: dict[str, list] = {"wall": [], "epoxy": [], "void": []}
        for spec in SLIDER_SPECS:
            categories[spec[5]].append(spec)

        outer = ttk.Frame(self)
        outer.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)

        for cat, specs in categories.items():
            grp = ttk.LabelFrame(outer, text=cat_titles[cat])
            grp.pack(fill=tk.X, pady=3)
            # Category description on a small ⓘ row inside the frame —
            # scoped to a dedicated Label so it never fires for children
            # below it (which was causing category + param tooltips to
            # stack on hover).
            cat_desc = THAI_CATEGORY_DESCRIPTIONS.get(cat)
            if cat_desc:
                head = ttk.Frame(grp)
                head.pack(fill=tk.X, padx=6, pady=(2, 0))
                info_lbl = ttk.Label(
                    head, text="ⓘ คำอธิบายหมวด",
                    cursor="question_arrow",
                    font=("Segoe UI", 8),
                    foreground="#8e8e93")
                info_lbl.pack(side=tk.LEFT)
                _Tooltip(info_lbl, cat_desc)
            for i, (key, label, lo, hi, is_int, _) in enumerate(specs):
                default = current_val(key, lo)
                var = tk.DoubleVar(value=float(default))
                self._sliders[key] = var

                row = ttk.Frame(grp)
                row.pack(fill=tk.X, padx=6, pady=1)
                name_lbl = ttk.Label(row, text=f"{label}  ⓘ", width=24,
                                       anchor=tk.W, cursor="question_arrow")
                name_lbl.pack(side=tk.LEFT)
                desc = THAI_DESCRIPTIONS.get(key)
                if desc:
                    _Tooltip(name_lbl, desc)
                scale = ttk.Scale(row, from_=lo, to=hi, variable=var,
                                   orient=tk.HORIZONTAL)
                scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
                txt = (str(int(round(default))) if is_int
                       else f"{default:.2f}")
                val_lbl = ttk.Label(row, text=txt, width=7,
                                     font=("Consolas", 9), anchor=tk.E)
                val_lbl.pack(side=tk.LEFT, padx=4)

                def _on_change(*_, v=var, l=val_lbl, k=key, ii=is_int):
                    if self._suppress:
                        return
                    l.config(text=str(int(round(v.get()))) if ii
                             else f"{v.get():.2f}")
                    self._schedule_live_apply()
                var.trace_add("write", _on_change)

        # Control buttons
        ctrl = ttk.Frame(self)
        ctrl.pack(fill=tk.X, padx=8, pady=6)
        ttk.Button(ctrl, text="Preview",
                    command=self._preview).pack(side=tk.LEFT, padx=3)
        ttk.Button(ctrl, text="Reset Defaults",
                    command=self._reset).pack(side=tk.LEFT, padx=3)
        ttk.Button(ctrl, text="Save to file...",
                    command=self._save_to_file).pack(side=tk.LEFT, padx=3)
        ttk.Button(ctrl, text="Load from file...",
                    command=self._load_from_file).pack(side=tk.LEFT, padx=3)
        ttk.Button(ctrl, text="Close",
                    command=self._on_close).pack(side=tk.RIGHT, padx=3)

        self._status = ttk.Label(
            self,
            text="💡 วางเมาส์บน ⓘ เพื่อดูคำอธิบาย   •   ทุกการเปลี่ยนแปลงบันทึกอัตโนมัติ",
            font=("Segoe UI", 8))
        self._status.pack(fill=tk.X, padx=8, pady=(0, 4))

    def get_params(self) -> dict:
        return {k: v.get() for k, v in self._sliders.items()}

    def set_params(self, params: dict) -> int:
        """Update sliders from a dict. Returns count of applied keys."""
        self._suppress = True
        count = 0
        try:
            for k, v in params.items():
                if k in self._sliders:
                    try:
                        self._sliders[k].set(float(v))
                        count += 1
                    except (ValueError, TypeError):
                        pass
        finally:
            self._suppress = False
        return count

    def _schedule_live_apply(self):
        if self._live_apply_job is not None:
            try:
                self.after_cancel(self._live_apply_job)
            except Exception:
                pass
        self._live_apply_job = self.after(120, self._live_apply)

    def _live_apply(self):
        self._live_apply_job = None
        try:
            if not self.winfo_exists():
                return
        except Exception:
            return
        params = self.get_params()
        parameters_store.save_params(params)
        if self.on_change:
            try:
                self.on_change(params)
            except Exception:
                import traceback; traceback.print_exc()

    def _preview(self):
        if self.on_preview:
            self.on_preview(self.get_params())
            self._status.config(text="Preview re-ran detection")

    def _reset(self):
        from config.ui_constants import DEFAULT_PARAMS
        self._suppress = True
        try:
            for k, v in DEFAULT_PARAMS.items():
                if k in self._sliders:
                    self._sliders[k].set(float(v))
        finally:
            self._suppress = False
        # Single live-apply after bulk change
        self._schedule_live_apply()
        self._status.config(text="Reset to defaults")

    def _save_to_file(self):
        fpath = filedialog.asksaveasfilename(
            title="Save Parameters",
            defaultextension=".json",
            filetypes=[("JSON", "*.json")],
            initialdir=".")
        if not fpath:
            return
        try:
            with open(fpath, "w", encoding="utf-8") as f:
                json.dump(self.get_params(), f, indent=2, sort_keys=True)
            self._status.config(
                text=f"Saved to {os.path.basename(fpath)}")
        except OSError as e:
            messagebox.showerror("Save failed", str(e))

    def _load_from_file(self):
        fpath = filedialog.askopenfilename(
            title="Load Parameters",
            filetypes=[("JSON", "*.json")],
            initialdir=".")
        if not fpath:
            return
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            matched = self.set_params(data)
            self._schedule_live_apply()
            self._status.config(
                text=f"Loaded {matched}/{len(data)} params "
                     f"from {os.path.basename(fpath)}")
        except (OSError, json.JSONDecodeError) as e:
            messagebox.showerror("Load failed", str(e))

    def _on_close(self):
        job = self._live_apply_job
        if job is not None:
            try:
                self.after_cancel(job)
            except Exception:
                pass
            self._live_apply_job = None
        self.destroy()
