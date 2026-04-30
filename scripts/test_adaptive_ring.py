"""Test a package-silhouette-based ring mask (adaptive) vs the current
rectangular ring, specifically on the 5 Good files that BVD currently
false-rejects. Does clipping the ring to the actual package silhouette
eliminate those corner false positives?
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from pathlib import Path
from core.roi_detector import ROIDetector
from approaches.void_classifier import VoidClassifier


def detect_pkg_silhouette(pkg, sat_thresh=250, margin_px=8):
    """Return a binary mask of the actual package silhouette.

    1. Flag saturated pixels as padding (pkg >= sat_thresh).
    2. Keep only saturated components that touch the 500×500 border
       (the padding IS connected to the border — an interior saturation
       cluster, rare, is NOT padding).
    3. Invert → package interior. Close internal holes from voids/leads.
    4. Erode by `margin_px` so the ring stays a few px inside the true
       edge, avoiding the bright transition band.
    """
    h, w = pkg.shape
    sat = (pkg >= sat_thresh).astype(np.uint8) * 255
    sat = cv2.dilate(sat,
                     cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    border = np.zeros_like(sat)
    border[:3, :] = 255; border[-3:, :] = 255
    border[:, :3] = 255; border[:, -3:] = 255
    n, labels, _, _ = cv2.connectedComponentsWithStats(sat, 8)
    padding = np.zeros_like(sat)
    for i in range(1, n):
        lm = (labels == i)
        if (lm & (border > 0)).any():
            padding[lm] = 255
    pkg_mask = cv2.bitwise_not(padding)
    # Close internal holes
    pkg_mask = cv2.morphologyEx(
        pkg_mask, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    if margin_px > 0:
        pkg_mask = cv2.erode(
            pkg_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (margin_px * 2 + 1,
                                       margin_px * 2 + 1)))
    return pkg_mask


def rect_ring_mask(shape, outer, inner):
    mask = np.zeros(shape, np.uint8)
    or1, or2, oc1, oc2 = outer
    ir1, ir2, ic1, ic2 = inner
    cv2.rectangle(mask, (oc1, or1), (oc2, or2), 255, -1)
    cv2.rectangle(mask, (ic1, ir1), (ic2, ir2), 0, -1)
    return mask


def run_bvd_with_mask(clf, pkg, ring_mask):
    """Monkey-patch: use the provided ring_mask for BVD instead of the
    default rectangle one."""
    # Re-implement _find_bright_voids with the provided ring_mask
    ring_px = pkg[ring_mask > 0]
    if ring_px.size < 100:
        return 0.0, 0.0, 0
    lo = np.percentile(ring_px, clf.thresholds["bvd_low_tail_pct"])
    hi = np.percentile(ring_px,
                       100 - clf.thresholds["bvd_high_tail_pct"])
    mid = ring_px[(ring_px >= lo) & (ring_px <= hi)]
    mold_base = float(np.median(mid if mid.size >= 50 else ring_px))
    delta = clf.thresholds["bvd_delta"]
    sat = clf.thresholds["bvd_sat_cutoff"]
    bright = ((pkg > mold_base + delta) & (ring_mask > 0)).astype(np.uint8) * 255
    bright[pkg >= sat] = 0
    ck = int(clf.thresholds["bvd_close_kernel"])
    ok = int(clf.thresholds["bvd_open_kernel"])
    bright = cv2.morphologyEx(
        bright, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck)))
    bright = cv2.morphologyEx(
        bright, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ok, ok)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
    areas = []
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a < clf.thresholds["bvd_min_area"]:
            continue
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        aspect = max(w, h) / max(1, min(w, h))
        fill = a / max(1, w * h)
        if aspect > clf.thresholds["bvd_max_aspect"]:
            continue
        if fill < clf.thresholds["bvd_min_fill"]:
            continue
        areas.append(a)
    return (max(areas, default=0),
            sum(areas),
            len(areas))


def main():
    roi = ROIDetector()
    clf = VoidClassifier()
    outer, inner = roi.get_void_ring_coords()

    files = [
        ("003", r"D:\python\X-ray\X-Ray image inspection\Good\003.bmp", "Good"),
        ("160", r"D:\python\X-ray\X-Ray image inspection\Good\160.bmp", "Good"),
        ("398", r"D:\python\X-ray\X-Ray image inspection\Good\398.bmp", "Good"),
        ("522", r"D:\python\X-ray\X-Ray image inspection\Good\522.bmp", "Good"),
        ("555", r"D:\python\X-ray\X-Ray image inspection\Good\555.bmp", "Good"),
        ("183", r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void\183.bmp",
         "Void"),
        ("195", r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void\195.bmp",
         "Void"),
        ("544", r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void\544.bmp",
         "Void"),
        ("779", r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void\779.bmp",
         "Void"),
    ]

    print(f"{'file':<8} {'label':<6} | "
          f"{'RECT bvd_max':>12} {'sum':>7} {'n':>3} | "
          f"{'ADAPT bvd_max':>13} {'sum':>7} {'n':>3}  {'status'}")
    print("-" * 85)
    for name, path, gt in files:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        pkg = roi.extract_package(img)

        # Rectangular ring (current production)
        rect_mask = rect_ring_mask(pkg.shape, outer, inner)
        r_max, r_tot, r_n = run_bvd_with_mask(clf, pkg, rect_mask)

        # Silhouette-clipped ring (larger margin)
        pkg_sil = detect_pkg_silhouette(pkg, sat_thresh=240, margin_px=25)
        adapt_mask = cv2.bitwise_and(rect_mask, pkg_sil)
        a_max, a_tot, a_n = run_bvd_with_mask(clf, pkg, adapt_mask)

        rect_rej = r_max >= 500 or r_tot >= 1500
        adapt_rej = a_max >= 500 or a_tot >= 1500
        status = ""
        if gt == "Good":
            if rect_rej and not adapt_rej:
                status = "FIXED (was FP, now OK)"
            elif rect_rej and adapt_rej:
                status = "still FP"
            elif not rect_rej and not adapt_rej:
                status = "OK both"
            else:
                status = "new FP (worse)"
        else:
            if rect_rej and adapt_rej:
                status = "OK both (caught)"
            elif rect_rej and not adapt_rej:
                status = "LOST CATCH"
            elif not rect_rej and adapt_rej:
                status = "now caught (better)"
            else:
                status = "missed both"

        print(f"{name:<8} {gt:<6} | {r_max:>12.0f} {r_tot:>7.0f} {r_n:>3} | "
              f"{a_max:>13.0f} {a_tot:>7.0f} {a_n:>3}  {status}")


if __name__ == "__main__":
    main()
