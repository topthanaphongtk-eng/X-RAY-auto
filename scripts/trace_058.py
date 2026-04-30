import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
from approaches.traditional_cv import TraditionalCVClassifier

img = cv2.imread("D:/python/X-ray/X-Ray image inspection/Good/058.bmp",
                 cv2.IMREAD_GRAYSCALE)

clf = TraditionalCVClassifier()
clf.roi_detector.set_manual_wall({"wall_top": 90, "wall_bottom": 410,
                                    "wall_left": 90, "wall_right": 410})
r, f = clf.classify_with_features(img)
die = clf.roi_detector.detected_die_coords
print(f"Label: {r.label}  {r.explanation}")
print(f"Die: {die}")
print(f"bright_thresh: {f['_bright_thresh']:.1f}")
print(f"bright_low (hysteresis): {max(f['_bright_thresh']-45, 140):.1f}")

for side in ["top", "bottom", "left", "right"]:
    gap = f[f"epoxy_gap_px_{side}"]
    details = f["_scan_line_details"][side]
    raw = [(d["pos"], d["gap"], d["bright_start"], d["bright_end"]) for d in details]
    print(f"\n{side}: gap_final={gap:.0f}")
    for pos, g, bs, be in raw:
        print(f"  pos={pos:3d}  gap={g:3d}  bs={bs:3d}  be={be:3d}")

# Sample raw profile bottom at extremes
pkg_norm = clf.roi_detector.extract_package(img)
dr1, dr2, dc1, dc2 = die
print("\nBottom profile at EACH scan column (5-col wide mean, r=342..410):")
import numpy as np
col_positions = np.linspace(dc1 + 5, dc2 - 5, 7).astype(int).tolist()
for pos in col_positions:
    print(f"\ncol={pos}:")
    for r in range(dr2, 411, 3):
        val = float(pkg_norm[r, max(0, pos-2):min(pkg_norm.shape[1], pos+3)].mean())
        print(f"  r={r:3d}  mean={val:6.1f}")
