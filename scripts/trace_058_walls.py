"""Try different wall configs on 058.bmp to match the user's reported 8/8."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
from approaches.traditional_cv import TraditionalCVClassifier

img = cv2.imread("D:/python/X-ray/X-Ray image inspection/Good/058.bmp",
                 cv2.IMREAD_GRAYSCALE)

walls = [
    ("150/350", {"wall_top":150, "wall_bottom":350, "wall_left":150, "wall_right":350}),
    ("155/345", {"wall_top":155, "wall_bottom":345, "wall_left":155, "wall_right":345}),
    ("140/355", {"wall_top":140, "wall_bottom":355, "wall_left":140, "wall_right":355}),
    ("130/370 (INNER_PAD)", {"wall_top":130, "wall_bottom":370, "wall_left":130, "wall_right":370}),
    ("120/380", {"wall_top":120, "wall_bottom":380, "wall_left":120, "wall_right":380}),
]
for name, w in walls:
    clf = TraditionalCVClassifier()
    clf.roi_detector.set_manual_wall(w)
    r, f = clf.classify_with_features(img)
    print(f"\n=== {name} ===")
    print(f"Label: {r.label}  {r.explanation}")
    for side in ["top","bottom","left","right"]:
        details = f["_scan_line_details"][side]
        raw = [d["gap"] for d in details]
        print(f"  {side}: final={f[f'epoxy_gap_px_{side}']:.0f}  per-line={raw}")
