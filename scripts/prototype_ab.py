"""Prototype A+B patch on top of existing VoidClassifier — dry run."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from pathlib import Path
from approaches.void_classifier import VoidClassifier

# A = sum-area rule | B = corner-count rule
SUM_REJECT = 15000        # Rule A
MIN_CORNER_AREA = 500     # Rule B
CORNER_BOX = 100
CORNER_HITS_REJECT = 3    # 3+ corners → reject
CORNER_HITS_MARG = 2


def run_patched(folder, expect):
    clf = VoidClassifier()
    n_rej = n_marg = n_good = 0
    miss = []
    extras = 0       # caught by A+B but not by baseline
    for p in sorted(Path(folder).glob("*.bmp")):
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        r = clf.classify(img)
        baseline_rej = r.label == "Reject_SealVoid"

        # Need intermediate data for A+B
        pkg = clf._last_pkg
        outer, inner = clf.roi_detector.get_void_ring_coords()
        mask = clf._build_ring_mask(pkg.shape, outer, inner)
        dark_t = clf._dark_thresh_used
        blobs, _ = clf._find_blobs(
            pkg, mask, dark_t,
            clf.thresholds["void_close_kernel"],
            clf.thresholds["void_min_blob_area"])

        # Rule A — sum
        area_sum = sum(b["area"] for b in blobs)
        a_trigger = area_sum >= SUM_REJECT

        # Rule B — corners hit
        h, w = pkg.shape
        or1, or2, oc1, oc2 = outer
        L = CORNER_BOX
        cboxes = {
            "TL": (or1, or1 + L, oc1, oc1 + L),
            "TR": (or1, or1 + L, oc2 - L, oc2),
            "BL": (or2 - L, or2, oc1, oc1 + L),
            "BR": (or2 - L, or2, oc2 - L, oc2),
        }
        corners_hit = 0
        for name, (r1, r2, c1, c2) in cboxes.items():
            for b in blobs:
                # overlap
                ox1 = max(b["x"], c1); oy1 = max(b["y"], r1)
                ox2 = min(b["x"] + b["w"], c2)
                oy2 = min(b["y"] + b["h"], r2)
                if ox2 > ox1 and oy2 > oy1 \
                        and b["area"] >= MIN_CORNER_AREA:
                    corners_hit += 1
                    break

        final_rej = baseline_rej or a_trigger or (corners_hit >= CORNER_HITS_REJECT)
        final_marg = (not final_rej) and corners_hit >= CORNER_HITS_MARG

        if final_rej: n_rej += 1
        elif final_marg: n_marg += 1
        else: n_good += 1
        if expect == "reject" and (not final_rej) and (not final_marg):
            miss.append(p.name)
        if expect == "good" and final_rej:
            miss.append(p.name)
        if not baseline_rej and final_rej and expect == "reject":
            extras += 1
    return n_rej, n_marg, n_good, miss, extras


void_dir = r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void"
good_dir = r"D:\python\X-ray\X-Ray image inspection\Good"

print("PATCH: baseline + A(sum>=15000) + B(corners>=3)\n")
r, m, g, miss, extra = run_patched(void_dir, "reject")
print(f"Reject_Seal void (18): R={r} M={m} G={g}   extras_caught={extra}")
print(f"  Missed: {miss}")

r, m, g, miss, _ = run_patched(good_dir, "good")
print(f"Good (176):            R={r} M={m} G={g}")
print(f"  False rejects: {miss}")
