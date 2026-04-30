import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from approaches.traditional_cv import TraditionalCVClassifier

img = cv2.imread("d:/python/X-ray/Data/LOT001/Reject_Epoxy/085.bmp", cv2.IMREAD_GRAYSCALE)

walls = [
    ("145/355 tight", {"wall_top":145,"wall_bottom":355,"wall_left":145,"wall_right":355}),
    ("135/365", {"wall_top":135,"wall_bottom":365,"wall_left":135,"wall_right":365}),
    ("130/370 INNER", None),
    ("110/390", {"wall_top":110,"wall_bottom":390,"wall_left":110,"wall_right":390}),
]
for name, w in walls:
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

    # Measure gap-zone intensity distribution
    dr1,dr2,dc1,dc2 = die
    wt=wall["wall_top"]; wb=wall["wall_bottom"]; wl=wall["wall_left"]; wr=wall["wall_right"]
    for sname, r1,r2,c1,c2 in [
        ("top", wt,dr1,dc1,dc2),
        ("bottom", dr2,wb,dc1,dc2),
        ("left", dr1,dr2,wl,dc1),
        ("right", dr1,dr2,dc2,wr),
    ]:
        zone = pkg[r1:r2, c1:c2]
        if zone.size == 0:
            continue
        dark_frac = float((zone < 120).sum() / zone.size)
        very_dark = float((zone < 100).sum() / zone.size)
        epoxy_frac = float(((zone >= 130) & (zone < 180)).sum() / zone.size)
        p50 = float(np.percentile(zone, 50))
        gap = f[f"epoxy_gap_px_{sname}"]
        print(f"  {sname}: gap={gap:.0f}  dark<120={dark_frac:.2f}  very_dark<100={very_dark:.2f}  epoxy(130-180)={epoxy_frac:.2f}  median={p50:.0f}")

print("\n\n=== Compare with 132.bmp Good (INNER_PAD) ===")
img2 = cv2.imread("Q:/WI/XRayInspector/Data/LOT001/Good/132.bmp", cv2.IMREAD_GRAYSCALE)
clf = TraditionalCVClassifier()
r, f = clf.classify_with_features(img2)
die = clf.roi_detector.detected_die_coords
wall = clf.roi_detector.detected_wall_coords
pkg = clf.roi_detector.extract_package(img2)
dr1,dr2,dc1,dc2 = die
wt=wall["wall_top"]; wb=wall["wall_bottom"]; wl=wall["wall_left"]; wr=wall["wall_right"]
print(f"Label: {r.label}  Die: {die}  Wall: {wall}")
for sname, r1,r2,c1,c2 in [
    ("top", wt,dr1,dc1,dc2),
    ("bottom", dr2,wb,dc1,dc2),
    ("left", dr1,dr2,wl,dc1),
    ("right", dr1,dr2,dc2,wr),
]:
    zone = pkg[r1:r2, c1:c2]
    if zone.size == 0: continue
    dark_frac = float((zone < 120).sum() / zone.size)
    very_dark = float((zone < 100).sum() / zone.size)
    epoxy_frac = float(((zone >= 130) & (zone < 180)).sum() / zone.size)
    p50 = float(np.percentile(zone, 50))
    gap = f[f"epoxy_gap_px_{sname}"]
    print(f"  {sname}: gap={gap:.0f}  dark<120={dark_frac:.2f}  very_dark<100={very_dark:.2f}  epoxy(130-180)={epoxy_frac:.2f}  median={p50:.0f}")
