"""Verify the polygon path — simulate a user-drawn Void Outer rect at
(30, 470, 30, 470), auto-snap it to the silhouette, feed back into the
classifier, and confirm the same void catches + same Good FPs.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import numpy as np
from pathlib import Path
from core.roi_detector import ROIDetector
from approaches.void_classifier import VoidClassifier


def auto_snap(pkg, void_clf, rect_coords):
    r1, r2, c1, c2 = rect_coords
    sil = void_clf._detect_pkg_silhouette(pkg)
    user_rect = np.zeros(pkg.shape, np.uint8)
    cv2.rectangle(user_rect, (c1, r1), (c2, r2), 255, -1)
    poly_mask = cv2.bitwise_and(user_rect, sil)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(poly_mask, 8)
    if n > 1:
        biggest = max(range(1, n), key=lambda i: stats[i, cv2.CC_STAT_AREA])
        poly_mask = (labels == biggest).astype(np.uint8) * 255
    return poly_mask


def run(folder, expect, use_polygon):
    clf = VoidClassifier()
    roi = ROIDetector()
    n_rej = n_good = 0
    miss = []
    for p in sorted(Path(folder).glob("*.bmp")):
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        if use_polygon:
            pkg = roi.extract_package(img)
            # Simulate user drew same rect that ROIDetector's default
            # uses, so we can compare apples-to-apples with fallback.
            poly = auto_snap(pkg, clf, (30, 470, 30, 470))
            clf.roi_detector.set_manual_void_outer_polygon(poly)
        else:
            clf.roi_detector.clear_manual_void_outer_polygon()
        r = clf.classify(img)
        is_rej = r.label == "Reject_SealVoid"
        if is_rej: n_rej += 1
        else: n_good += 1
        if expect == "reject" and not is_rej: miss.append(p.name)
        if expect == "good" and is_rej: miss.append(p.name)
    return n_rej, n_good, miss


void_dir = r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void"
good_dir = r"D:\python\X-ray\X-Ray image inspection\Good"

for use_poly in (False, True):
    tag = "POLYGON" if use_poly else "SILHOUETTE-CLIP"
    vr, vg, vm = run(void_dir, "reject", use_poly)
    gr, gg, gm = run(good_dir, "good", use_poly)
    print(f"[{tag:<16}] voids {vr}/{vr+vg}  good_FP {gr}/{gr+gg}  "
          f"missed={vm[:3]}...  FP_sample={gm[:3]}")
