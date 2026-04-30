"""Save each method's silhouette as a SEPARATE 500x500 image so we can
inspect one at a time (the prior 2x2 grid got rendered too small to
see detail)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from pathlib import Path
from core.roi_detector import ROIDetector

OUT = Path(r"D:\python\X-ray\scripts\silhouette_output")
OUT.mkdir(exist_ok=True)


def largest_cc(binm):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binm, 8)
    if n <= 1:
        return np.zeros_like(binm), None
    areas = [(i, stats[i, cv2.CC_STAT_AREA]) for i in range(1, n)]
    biggest = max(areas, key=lambda x: x[1])[0]
    m = (labels == biggest).astype(np.uint8) * 255
    m = cv2.morphologyEx(
        m, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    contour = max(cnts, key=cv2.contourArea) if cnts else None
    return m, contour


def method(pkg, mode):
    if mode == "fixed50":
        _, binm = cv2.threshold(pkg, 50, 255, cv2.THRESH_BINARY)
    elif mode == "fixed80":
        _, binm = cv2.threshold(pkg, 80, 255, cv2.THRESH_BINARY)
    elif mode == "otsu":
        _, binm = cv2.threshold(pkg, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif mode == "pctl5":
        t = int(np.percentile(pkg, 5))
        _, binm = cv2.threshold(pkg, t, 255, cv2.THRESH_BINARY)
    elif mode == "pctl10":
        t = int(np.percentile(pkg, 10))
        _, binm = cv2.threshold(pkg, t, 255, cv2.THRESH_BINARY)
    elif mode == "blur_otsu":
        b = cv2.GaussianBlur(pkg, (11, 11), 0)
        _, binm = cv2.threshold(b, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binm = cv2.morphologyEx(
            binm, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    else:
        raise ValueError(mode)
    return largest_cc(binm)


def render_single(pkg, mask, contour, outer, inner, label):
    bg = cv2.cvtColor(pkg, cv2.COLOR_GRAY2BGR)
    if mask is not None:
        dim = np.full_like(bg, (0, 0, 100))
        bg = np.where(mask[:, :, None] > 0, bg,
                      cv2.addWeighted(dim, 0.6, bg, 0.4, 0))
    or1, or2, oc1, oc2 = outer
    ir1, ir2, ic1, ic2 = inner
    cv2.rectangle(bg, (oc1, or1), (oc2, or2), (0, 255, 255), 1)
    cv2.rectangle(bg, (ic1, ir1), (ic2, ir2), (0, 255, 255), 1)
    if contour is not None:
        cv2.drawContours(bg, [contour], -1, (0, 255, 0), 2)
    cv2.putText(bg, label, (6, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return bg


FILES = [
    r"D:\python\X-ray\X-Ray image inspection\Good\063.bmp",
    r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void\183.bmp",
]
MODES = ["fixed50", "fixed80", "otsu", "pctl5", "pctl10", "blur_otsu"]

roi = ROIDetector()
outer, inner = roi.get_void_ring_coords()
or1, or2, oc1, oc2 = outer
rect_mask = np.zeros((500, 500), np.uint8)
cv2.rectangle(rect_mask, (oc1, or1), (oc2, or2), 255, -1)

print(f"Outer rect area = {(rect_mask > 0).sum()} px (target: slightly less)")
print(f"{'file':<12} {'method':<11} {'area':>8} {'diff_from_rect':>15}")
print("-" * 55)

for f in FILES:
    if not os.path.exists(f):
        continue
    img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    pkg = roi.extract_package(img)
    stem = Path(f).stem
    for mode in MODES:
        mask, contour = method(pkg, mode)
        area = int((mask > 0).sum())
        outside = int(((rect_mask > 0) & (mask == 0)).sum())
        print(f"{stem:<12} {mode:<11} {area:>8d} {outside:>15d}")
        img_out = render_single(pkg, mask, contour, outer, inner, mode)
        cv2.imwrite(str(OUT / f"{stem}_{mode}.png"), img_out)
