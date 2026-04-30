import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from approaches.traditional_cv import TraditionalCVClassifier

path = "d:/python/X-ray/X-Ray image inspection/Reject_Epoxy touch wall/524.bmp"
img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
print(f"Loaded shape={img.shape}")

for name, w in [
    ("TIGHT (145/355)", {"wall_top":145,"wall_bottom":355,"wall_left":145,"wall_right":355}),
    ("USER-like (130/370)", None),
    ("LOOSE (110/390)", {"wall_top":110,"wall_bottom":390,"wall_left":110,"wall_right":390}),
]:
    clf = TraditionalCVClassifier()
    if w:
        clf.roi_detector.set_manual_wall(w)
    r, f = clf.classify_with_features(img)
    die = clf.roi_detector.detected_die_coords
    wall = clf.roi_detector.detected_wall_coords
    pkg = clf.roi_detector.extract_package(img)
    print(f"\n=== {name} ===")
    print(f"Label: {r.label}  {r.explanation}")
    print(f"Die: {die}   Wall: {wall}")
    print(f"bright_thresh: {f['_bright_thresh']:.1f}")
    for side in ["top","bottom","left","right"]:
        gap = f[f"epoxy_gap_px_{side}"]
        zm = f[f"zone_median_{side}"]
        sb = f[f"zone_strong_bright_frac_{side}"]
        ef = f[f"zone_epoxy_frac_{side}"]
        dets = f["_scan_line_details"][side]
        raw = [d["gap"] for d in dets]
        print(f"  {side}: gap={gap:.0f}  median={zm:.0f}  strong_bright={sb:.2f}  epoxy={ef:.2f}")
        print(f"    per-line: {raw}")

# Profile bottom column for INNER_PAD wall
clf = TraditionalCVClassifier()
pkg_norm = clf.roi_detector.extract_package(img)
_, feats = clf.classify_with_features(img)
die = clf.roi_detector.detected_die_coords
dr1,dr2,dc1,dc2 = die
print(f"\nBottom profile (col={(dc1+dc2)//2}, r={dr2} to 410):")
bt = feats['_bright_thresh']
for r in range(dr2, 411, 2):
    val = float(pkg_norm[r, max(0,(dc1+dc2)//2-2):min(pkg_norm.shape[1],(dc1+dc2)//2+3)].mean())
    m = "*" if val > bt else ""
    print(f"  r={r:3d}  mean={val:6.1f}  {m}")
