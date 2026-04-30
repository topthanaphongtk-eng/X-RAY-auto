"""Trace 024.bmp scan — user reports bottom scan lines show RED (no bright)
but classification still says Good.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
from approaches.traditional_cv import TraditionalCVClassifier

img = cv2.imread("D:/python/X-ray/X-Ray image inspection/Good/024.bmp",
                 cv2.IMREAD_GRAYSCALE)
print(f"Shape: {img.shape}")

for name, wall in [
    ("TIGHT (90/410)", {"wall_top": 90, "wall_bottom": 410,
                        "wall_left": 90, "wall_right": 410}),
    ("TIGHTER (120/380)", {"wall_top": 120, "wall_bottom": 380,
                            "wall_left": 120, "wall_right": 380}),
    ("DEFAULT", None),
]:
    clf = TraditionalCVClassifier()
    if wall:
        clf.roi_detector.set_manual_wall(wall)
    r, f = clf.classify_with_features(img)
    die = clf.roi_detector.detected_die_coords
    w = clf.roi_detector.detected_wall_coords
    print(f"\n=== {name} ===")
    print(f"Label: {r.label}  {r.explanation}")
    print(f"Die: {die}   Wall: {w}")
    print(f"bright_thresh: {f['_bright_thresh']:.1f}")
    for side in ["top", "bottom", "left", "right"]:
        gap = f[f"epoxy_gap_px_{side}"]
        details = f["_scan_line_details"][side]
        raw = [d["gap"] for d in details]
        bs = [d["bright_start"] for d in details]
        print(f"  {side}: gap_final={gap:.0f}  per-line gaps={raw}  bright_starts={bs}")

# Also dump intensity profile at bottom (mid column) to show what's there
clf2 = TraditionalCVClassifier()
clf2.roi_detector.set_manual_wall({"wall_top": 90, "wall_bottom": 410,
                                    "wall_left": 90, "wall_right": 410})
pkg_norm = clf2.roi_detector.extract_package(img)
_, feats = clf2.classify_with_features(img)
die = clf2.roi_detector.detected_die_coords
dr1, dr2, dc1, dc2 = die
mid_c = (dc1 + dc2) // 2
print(f"\nBottom profile (col={mid_c}, rows {dr2} to 410):")
for r in range(dr2, 411, 2):
    val = float(pkg_norm[r, max(0, mid_c-2):min(pkg_norm.shape[1], mid_c+3)].mean())
    print(f"  r={r:3d}  mean={val:6.1f}")

# Also top profile
print(f"\nTop profile (col={mid_c}, rows {dr1} to 90 upward):")
for r in range(dr1, 89, -2):
    val = float(pkg_norm[r, max(0, mid_c-2):min(pkg_norm.shape[1], mid_c+3)].mean())
    print(f"  r={r:3d}  mean={val:6.1f}")
