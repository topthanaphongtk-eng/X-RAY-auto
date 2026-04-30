"""Trace 552.bmp with a tight manual wall (mimicking user's GUI teach)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from approaches.traditional_cv import TraditionalCVClassifier

img = cv2.imread("D:/python/X-ray/X-Ray image inspection/Good/552.bmp",
                 cv2.IMREAD_GRAYSCALE)

for trial_name, wall_coords in [
    ("TIGHT (around DAP ~90/410)", {"wall_top": 90, "wall_bottom": 410,
                                     "wall_left": 90, "wall_right": 410}),
    ("LOOSE (INNER_PAD default)", None),
]:
    clf = TraditionalCVClassifier()
    if wall_coords:
        clf.roi_detector.set_manual_wall(wall_coords)
    r, feats = clf.classify_with_features(img)
    die = clf.roi_detector.detected_die_coords
    wall = clf.roi_detector.detected_wall_coords
    print(f"\n=== {trial_name} ===")
    print(f"Label: {r.label}   conf={r.confidence:.2f}   {r.explanation}")
    print(f"Die: {die}   Wall: {wall}")
    print(f"Bright thresh: {feats.get('_bright_thresh'):.1f}")
    for side in ["top", "bottom", "left", "right"]:
        gap = feats.get(f"epoxy_gap_px_{side}")
        print(f"  {side}: gap={gap:.0f}px")

    # Show line details for top and bottom — user is concerned about small values
    details = feats.get("_scan_line_details", {})
    for side in ["top", "bottom"]:
        dets = details.get(side, [])
        raw = [d["gap"] for d in dets]
        print(f"  {side} per-line: {raw}")

# Raw intensity profile — bottom center column, with TIGHT wall
pkg = cv2.imread("D:/python/X-ray/X-Ray image inspection/Good/552.bmp",
                 cv2.IMREAD_GRAYSCALE)
clf2 = TraditionalCVClassifier()
clf2.roi_detector.set_manual_wall({"wall_top": 90, "wall_bottom": 410,
                                     "wall_left": 90, "wall_right": 410})
pkg_norm = clf2.roi_detector.extract_package(pkg)
_, _feats = clf2.classify_with_features(pkg)
die = clf2.roi_detector.detected_die_coords
dr1, dr2, dc1, dc2 = die
mid_c = (dc1 + dc2) // 2
print(f"\nBottom profile (col={mid_c}, from r={dr2} to r={410}):")
bt = _feats['_bright_thresh']
print(f"bright_thresh={bt:.1f}")
for r in range(dr2, 411, 2):
    val = float(pkg_norm[r, max(0, mid_c-2):min(pkg_norm.shape[1], mid_c+3)].mean())
    m = "*" if val > bt else ""
    print(f"  r={r:3d}  mean={val:6.1f}  {m}")
