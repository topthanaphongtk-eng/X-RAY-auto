"""Prototype — auto-detect the ACTUAL package silhouette so the void
ring mask can follow the rounded corners instead of using a rigid
rectangle (which clips through package corners → dark outside-package
pixels get counted as dark blobs).

Compares 4 methods on a handful of images, saves side-by-side overlays
to scripts/silhouette_output/ for visual inspection.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from pathlib import Path
from core.roi_detector import ROIDetector


OUT = Path(r"D:\python\X-ray\scripts\silhouette_output")
OUT.mkdir(exist_ok=True)


# ------------------------------------------------------------------ methods
def m1_fixed_thresh(pkg, thresh=50):
    """Threshold at a fixed low value. Everything above thresh =
    'package interior'. Simplest possible."""
    _, binm = cv2.threshold(pkg, thresh, 255, cv2.THRESH_BINARY)
    return _largest_contour(binm)


def m2_otsu(pkg):
    """Otsu — auto-threshold. Splits histogram bimodally."""
    _, binm = cv2.threshold(pkg, 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return _largest_contour(binm)


def m3_percentile(pkg, pct=10):
    """Threshold at the Nth percentile — ignore bottom N% (mostly
    background outside package)."""
    t = int(np.percentile(pkg, pct))
    _, binm = cv2.threshold(pkg, t, 255, cv2.THRESH_BINARY)
    return _largest_contour(binm)


def m4_gradient(pkg):
    """Morphological gradient — finds edges. Closes into a solid
    package mask."""
    blur = cv2.GaussianBlur(pkg, (5, 5), 0)
    _, binm = cv2.threshold(blur, 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Close to fill internal dark spots (voids, pin gaps) that would
    # otherwise break the silhouette
    binm = cv2.morphologyEx(
        binm, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    binm = cv2.morphologyEx(
        binm, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return _largest_contour(binm)


def _largest_contour(binm):
    """Return mask of largest connected component + its outer contour."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binm, 8)
    if n <= 1:
        return np.zeros_like(binm), None
    # Skip background (label 0)
    areas = [(i, stats[i, cv2.CC_STAT_AREA]) for i in range(1, n)]
    biggest = max(areas, key=lambda x: x[1])[0]
    mask = (labels == biggest).astype(np.uint8) * 255
    # Close internal holes so the package mask is solid even if voids
    # are present inside
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    contour = max(cnts, key=cv2.contourArea) if cnts else None
    return mask, contour


# ------------------------------------------------------------------ ring diff
def compare_vs_rect(pkg, mask, outer_rect):
    """Return dict with:
        - rect_px    : pixel count inside outer_rect
        - silhou_px  : pixel count inside detected silhouette
        - false_px   : pixels in rect but NOT in silhouette (corners
                       outside package — falsely counted as void zone)
        - false_frac : false_px / rect_px
    """
    or1, or2, oc1, oc2 = outer_rect
    rect_mask = np.zeros_like(pkg, np.uint8)
    cv2.rectangle(rect_mask, (oc1, or1), (oc2, or2), 255, -1)
    false_mask = cv2.bitwise_and(rect_mask, cv2.bitwise_not(mask))
    return {
        "rect_px": int((rect_mask > 0).sum()),
        "silhou_px": int(((rect_mask > 0) & (mask > 0)).sum()),
        "false_px": int((false_mask > 0).sum()),
        "false_frac": float((false_mask > 0).sum() /
                            max(1, (rect_mask > 0).sum())),
    }


# ------------------------------------------------------------------ vis
def visualize(pkg, outer_rect, inner_rect, results):
    """Create a 2x2 grid comparing 4 methods."""
    h, w = pkg.shape
    canvas = np.zeros((h * 2 + 40, w * 2 + 20, 3), np.uint8)
    or1, or2, oc1, oc2 = outer_rect
    ir1, ir2, ic1, ic2 = inner_rect

    for idx, (name, (mask, contour, diff)) in enumerate(results.items()):
        r, c = divmod(idx, 2)
        yoff = r * (h + 20) + 20
        xoff = c * (w + 10) + 10

        bg = cv2.cvtColor(pkg, cv2.COLOR_GRAY2BGR)

        # Dim the area OUTSIDE the detected silhouette (these are px
        # that the rect-based mask would falsely include)
        if mask is not None:
            dim = np.zeros_like(bg)
            dim[:] = (0, 0, 80)
            bg = np.where(mask[:, :, None] > 0, bg,
                          cv2.addWeighted(dim, 0.5, bg, 0.5, 0))

        # Draw old rigid rectangle (yellow)
        cv2.rectangle(bg, (oc1, or1), (oc2, or2), (0, 255, 255), 1)
        cv2.rectangle(bg, (ic1, ir1), (ic2, ir2), (0, 255, 255), 1)

        # Draw detected contour (green)
        if contour is not None:
            cv2.drawContours(bg, [contour], -1, (0, 255, 0), 2)

        # Header + metrics
        cv2.putText(bg, name, (6, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        if diff:
            cv2.putText(
                bg,
                f"false_corners={diff['false_px']}px "
                f"({diff['false_frac']*100:.1f}%)",
                (6, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 255, 255), 1)

        canvas[yoff:yoff + h, xoff:xoff + w] = bg

    cv2.putText(canvas,
                "YELLOW=old rigid rect   GREEN=detected silhouette   "
                "RED TINT=outside-package (false void zone)",
                (12, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (200, 200, 200), 1)
    return canvas


# ------------------------------------------------------------------ main
FILES = [
    r"D:\python\X-ray\X-Ray image inspection\Good\007.bmp",
    r"D:\python\X-ray\X-Ray image inspection\Good\063.bmp",
    r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void\183.bmp",
    r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void\195.bmp",
    r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void\544.bmp",
]


def main():
    roi = ROIDetector()
    outer, inner = roi.get_void_ring_coords()
    print(f"Default ring zone: outer={outer} inner={inner}")
    print()
    print(f"{'file':<12} {'method':<12} "
          f"{'silhou_px':>10} {'false_px':>10} {'false_frac':>10}")
    print("-" * 60)

    for f in FILES:
        if not os.path.exists(f):
            continue
        img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        pkg = roi.extract_package(img)

        results = {}
        for name, fn in [
            ("M1 fixed thresh=50", lambda p: m1_fixed_thresh(p, 50)),
            ("M2 Otsu", m2_otsu),
            ("M3 percentile 10", lambda p: m3_percentile(p, 10)),
            ("M4 Otsu+close(25)", m4_gradient),
        ]:
            mask, contour = fn(pkg)
            diff = compare_vs_rect(pkg, mask, outer)
            results[name] = (mask, contour, diff)
            print(f"{Path(f).name:<12} {name:<20} "
                  f"{diff['silhou_px']:>10d} {diff['false_px']:>10d} "
                  f"{diff['false_frac']*100:>9.1f}%")

        canvas = visualize(pkg, outer, inner, results)
        outp = OUT / f"{Path(f).stem}_silhouette.png"
        cv2.imwrite(str(outp), canvas)
        print(f"  -> {outp.name}")


if __name__ == "__main__":
    main()
