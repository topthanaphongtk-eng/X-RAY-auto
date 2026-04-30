"""Verify the stored seed + tolerance flood-fill produces a DIFFERENT
region (and median) per image — proving the calibration adapts instead
of staying fixed to the first image."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from pathlib import Path
from core.roi_detector import ROIDetector
from approaches.traditional_cv import TraditionalCVClassifier


def flood_at(pkg, seed_xy, tol):
    h, w = pkg.shape
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    flags = (cv2.FLOODFILL_MASK_ONLY |
             cv2.FLOODFILL_FIXED_RANGE | (1 << 8))
    cv2.floodFill(pkg.copy(), ff_mask, tuple(seed_xy), 0,
                  loDiff=(tol,), upDiff=(tol,), flags=flags)
    mask = (ff_mask[1:-1, 1:-1] * 255).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    lbl = int(labels[seed_xy[1], seed_xy[0]])
    if lbl > 0:
        mask = (labels == lbl).astype(np.uint8) * 255
    return mask


seed = (250, 250)
tol = 15

files = [
    r"D:\python\X-ray\X-Ray image inspection\Good\007.bmp",
    r"D:\python\X-ray\X-Ray image inspection\Good\033.bmp",
    r"D:\python\X-ray\X-Ray image inspection\Good\063.bmp",
    r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void\183.bmp",
    r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void\195.bmp",
]

det = ROIDetector()
clf = TraditionalCVClassifier()

print(f"{'file':<14} {'mask_area':>9} {'median':>6} {'verdict':<20}")
print("-" * 60)
for f in files:
    if not os.path.exists(f): continue
    img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    pkg = det.extract_package(img)
    mask = flood_at(pkg, seed, tol)
    area = int((mask > 0).sum())
    median = float(np.percentile(pkg[mask > 0], 50)) if area else 0.0
    # Feed into classifier (simulates the main-window hook)
    clf.roi_detector.set_manual_brightness_from_mask(pkg, mask)
    r = clf.classify(img)
    print(f"{Path(f).name:<14} {area:>9d} {median:>6.1f} {r.label:<20}")
