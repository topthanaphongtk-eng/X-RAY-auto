"""Sweep DARKNESS_DELTA + thresholds, measure catch vs false-alarm."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
from pathlib import Path
import scripts.prototype_lmavd as P
from core.roi_detector import ROIDetector


def run(folder, expect, delta):
    P.DARKNESS_DELTA = delta
    roi = ROIDetector()
    n_reject = n_marg = n_good = 0
    miss = []
    for p in sorted(Path(folder).glob("*.bmp")):
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        pkg = roi.extract_package(img)
        outer, inner = roi.get_void_ring_coords()
        r = P.lmavd(pkg, outer, inner)
        if r["verdict"] == "Reject_SealVoid":
            n_reject += 1
        elif r["verdict"] == "Reject_Marginal":
            n_marg += 1
        else:
            n_good += 1
        if expect == "reject" and r["verdict"] == "Good":
            miss.append(p.name)
        if expect == "good" and r["verdict"] == "Reject_SealVoid":
            miss.append(p.name)
    return n_reject, n_marg, n_good, miss


void_dir = r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void"
good_dir = r"D:\python\X-ray\X-Ray image inspection\Good"

print(f"{'DELTA':>5} | {'VOID(18)':<20} | {'GOOD(176)':<20} | notes")
print("-" * 75)
for delta in [8, 10, 12, 15, 18, 20, 25]:
    vr, vm, vg, v_miss = run(void_dir, "reject", delta)
    gr, gm, gg, g_fa = run(good_dir, "good", delta)
    print(f"{delta:>5} | "
          f"R={vr:2d} M={vm:2d} G={vg:2d}        | "
          f"R={gr:2d} M={gm:2d} G={gg:3d}      | "
          f"void_miss={len(v_miss)}  good_falsepos={gr}")
