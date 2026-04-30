"""Headless check — confirm the flood-fill + mask-based brightness
calibration pipeline works end-to-end without importing tkinter widgets.

This tests the underlying cv2.floodFill logic the popup uses plus the
new `set_manual_brightness_from_mask` path into ROIDetector.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import numpy as np
from core.roi_detector import ROIDetector


def flood_at(pkg, seed_xy, tol):
    """Reproduce the popup's flood-fill logic for one seed."""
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
    seed_lbl = int(labels[seed_xy[1], seed_xy[0]])
    if seed_lbl > 0:
        mask = (labels == seed_lbl).astype(np.uint8) * 255
    return mask


def main():
    path = r"D:\python\X-ray\X-Ray image inspection\Good\063.bmp"
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    det = ROIDetector()
    pkg = det.extract_package(img)
    # DAP is near the package centre in the normalized 500×500 pkg space.
    seed = (250, 250)

    for tol in (5, 10, 15, 20, 25, 30):
        mask = flood_at(pkg, seed, tol)
        area = int((mask > 0).sum())
        if area > 0:
            median = float(np.percentile(pkg[mask > 0], 50))
        else:
            median = 0.0
        det.set_manual_brightness_from_mask(pkg, mask)
        has = det.has_manual_brightness()
        mb = det._manual_brightness if has else None
        print(f"  tol={tol:2d}  area={area:6d} px  median={median:5.1f}  "
              f"manual_brightness={mb}")

    # Confirm classifier picks up the value
    print("\nClassifier pipeline check:")
    from approaches.traditional_cv import TraditionalCVClassifier
    clf = TraditionalCVClassifier()
    mask = flood_at(pkg, seed, 15)
    clf.roi_detector.set_manual_brightness_from_mask(pkg, mask)
    r = clf.classify(img)
    print(f"  verdict after flood-fill calib: {r.label}  conf={r.confidence:.0%}")


if __name__ == "__main__":
    main()
