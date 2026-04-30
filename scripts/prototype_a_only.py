"""Test Rule A alone (sum-area) with various thresholds."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
from pathlib import Path
from approaches.void_classifier import VoidClassifier


def run(folder, sum_thresh, expect):
    clf = VoidClassifier()
    n_rej = n_good = 0
    miss = []
    for p in sorted(Path(folder).glob("*.bmp")):
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        r = clf.classify(img)
        base_rej = r.label == "Reject_SealVoid"

        pkg = clf._last_pkg
        outer, inner = clf.roi_detector.get_void_ring_coords()
        mask = clf._build_ring_mask(pkg.shape, outer, inner)
        dark_t = clf._dark_thresh_used
        blobs, _ = clf._find_blobs(
            pkg, mask, dark_t,
            clf.thresholds["void_close_kernel"],
            clf.thresholds["void_min_blob_area"])
        area_sum = sum(b["area"] for b in blobs)
        final_rej = base_rej or (area_sum >= sum_thresh)
        if final_rej: n_rej += 1
        else: n_good += 1
        if expect == "reject" and not final_rej:
            miss.append((p.name, area_sum))
        if expect == "good" and final_rej:
            miss.append((p.name, area_sum))
    return n_rej, n_good, miss


void_dir = r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void"
good_dir = r"D:\python\X-ray\X-Ray image inspection\Good"

print(f"{'THRESH':>7} | {'VOID 18':<12} | {'GOOD 176':<15} | details")
print("-" * 80)
# Baseline for reference
r, g, m = run(void_dir, 1_000_000_000, "reject")  # effectively off
gr, gg, _ = run(good_dir, 1_000_000_000, "good")
print(f"{'OFF':>7} | R={r:2d} G={g:2d}       | R={gr:3d} G={gg:3d}        | (baseline only)")

for th in [20000, 25000, 30000, 35000, 40000, 50000, 60000, 80000]:
    r, g, m = run(void_dir, th, "reject")
    gr, gg, gfalse = run(good_dir, th, "good")
    extra = r - 13  # how many extra catches over baseline
    print(f"{th:>7} | R={r:2d} G={g:2d}       | R={gr:3d} G={gg:3d}        | "
          f"extras_over_baseline={extra}  good_false={gr}")
    if gr > 0 and gr <= 10:
        print(f"         false good: {[n for n,_ in gfalse]}")

print()
# What are the sum-areas of missed void files?
print("Sum-area of baseline-missed voids:")
_, _, missed_detail = run(void_dir, 10**9, "reject")
for n, s in sorted(missed_detail, key=lambda x: -x[1]):
    print(f"  {n:<10} sum={s}")
