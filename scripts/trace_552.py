"""Trace the scan behavior on 552.bmp to understand the reported numbers
vs. what the image shows.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from approaches.traditional_cv import TraditionalCVClassifier

img = cv2.imread("D:/python/X-ray/X-Ray image inspection/Good/552.bmp",
                 cv2.IMREAD_GRAYSCALE)
print(f"Input shape: {img.shape}")

clf = TraditionalCVClassifier()
# Simulate manual wall to match what user draws in GUI — tight around DAP
# (yellow box in their screenshot appears to be ~wt=80, wb=420, wl=80, wr=420,
# roughly at DAP edge). Use INNER_PAD defaults if we don't set manual.

r, feats = clf.classify_with_features(img)
print(f"\nLabel: {r.label}   conf={r.confidence:.2f}")
print(f"Explanation: {r.explanation}")

die = clf.roi_detector.detected_die_coords
wall = clf.roi_detector.detected_wall_coords
print(f"\nDie coords (r1,r2,c1,c2): {die}")
print(f"Wall coords: {wall}")
print(f"Bright thresh: {feats.get('_bright_thresh'):.1f}")

print("\nPer-side epoxy scan:")
for side in ["top", "bottom", "left", "right"]:
    gap = feats.get(f"epoxy_gap_px_{side}")
    print(f"  {side}: gap={gap:.0f}px")

print("\nLine details:")
details = feats.get("_scan_line_details", {})
for side, dets in details.items():
    print(f"  {side}:")
    for d in dets:
        print(f"    pos={d['pos']:3d}  gap={d['gap']:3d}  bright_start={d['bright_start']:3d}  bright_end={d['bright_end']:3d}")

# Sample raw intensity profile along the bottom scan for the middle column
pkg = clf.roi_detector.extract_package(img)
dr1, dr2, dc1, dc2 = die
mid_c = (dc1 + dc2) // 2
print(f"\nBottom raw profile (col={mid_c}, rows {dr2} downward):")
wb = wall.get("wall_bottom", 370)
for r in range(dr2, min(dr2 + 50, wb + 5)):
    val = float(pkg[r, max(0, mid_c-2):min(pkg.shape[1], mid_c+3)].mean())
    marker = "*" if val > feats['_bright_thresh'] else ""
    print(f"  r={r:3d}  mean={val:6.1f}  {marker}")
