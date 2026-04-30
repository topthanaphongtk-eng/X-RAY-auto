"""Save 500×500 PNGs showing the rect ring vs adaptive-silhouette ring
side by side, with BVD blobs overlaid, so user can visually judge
whether the silhouette approach is worth integrating."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from pathlib import Path
from core.roi_detector import ROIDetector
from approaches.void_classifier import VoidClassifier
from scripts.test_adaptive_ring import detect_pkg_silhouette, rect_ring_mask

OUT = Path(r"D:\python\X-ray\scripts\ring_compare_output")
OUT.mkdir(exist_ok=True)


def run_bvd_return_blobs(clf, pkg, ring_mask):
    ring_px = pkg[ring_mask > 0]
    lo = np.percentile(ring_px, clf.thresholds["bvd_low_tail_pct"])
    hi = np.percentile(ring_px, 100 - clf.thresholds["bvd_high_tail_pct"])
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
    blobs = []
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a < clf.thresholds["bvd_min_area"]:
            continue
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        aspect = max(w, h) / max(1, min(w, h))
        fill = a / max(1, w * h)
        if aspect > clf.thresholds["bvd_max_aspect"] or fill < clf.thresholds["bvd_min_fill"]:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        blobs.append({"area": a, "x": x, "y": y, "w": w, "h": h})
    return blobs, mold_base


def render(pkg, ring_mask, blobs, title):
    bg = cv2.cvtColor(pkg, cv2.COLOR_GRAY2BGR)
    # Tint ring zone cyan
    tint = np.zeros_like(bg)
    tint[ring_mask > 0] = (200, 120, 0)
    bg = cv2.addWeighted(bg, 0.75, tint, 0.25, 0)
    # Draw blobs
    for b in blobs:
        color = (0, 0, 255) if b["area"] >= 500 else (0, 140, 255)
        cv2.rectangle(bg, (b["x"], b["y"]),
                      (b["x"] + b["w"], b["y"] + b["h"]), color, 2)
        cv2.putText(bg, str(b["area"]),
                    (b["x"], max(10, b["y"] - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
    cv2.putText(bg, title, (6, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return bg


def main():
    roi = ROIDetector()
    clf = VoidClassifier()
    outer, inner = roi.get_void_ring_coords()

    files = [
        ("003", r"D:\python\X-ray\X-Ray image inspection\Good\003.bmp"),
        ("160", r"D:\python\X-ray\X-Ray image inspection\Good\160.bmp"),
        ("398", r"D:\python\X-ray\X-Ray image inspection\Good\398.bmp"),
        ("522", r"D:\python\X-ray\X-Ray image inspection\Good\522.bmp"),
        ("555", r"D:\python\X-ray\X-Ray image inspection\Good\555.bmp"),
    ]
    for name, path in files:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        pkg = roi.extract_package(img)
        rect_mask = rect_ring_mask(pkg.shape, outer, inner)
        pkg_sil = detect_pkg_silhouette(pkg, sat_thresh=240, margin_px=20)
        adapt_mask = cv2.bitwise_and(rect_mask, pkg_sil)

        r_blobs, r_base = run_bvd_return_blobs(clf, pkg, rect_mask)
        a_blobs, a_base = run_bvd_return_blobs(clf, pkg, adapt_mask)

        side = np.zeros((500, 1010, 3), np.uint8)
        side[:, :500] = render(pkg, rect_mask, r_blobs,
                               f"{name}  RECT  blobs={len(r_blobs)}  "
                               f"sum={sum(b['area'] for b in r_blobs)}")
        side[:, 510:] = render(pkg, adapt_mask, a_blobs,
                               f"{name}  ADAPT m=20  blobs={len(a_blobs)}  "
                               f"sum={sum(b['area'] for b in a_blobs)}")
        cv2.imwrite(str(OUT / f"{name}_compare.png"), side)
        print(f"  {name}: rect={len(r_blobs)}blobs sum={sum(b['area'] for b in r_blobs)} | "
              f"adapt={len(a_blobs)}blobs sum={sum(b['area'] for b in a_blobs)} "
              f"-> {OUT / f'{name}_compare.png'}")


if __name__ == "__main__":
    main()
