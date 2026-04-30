"""Visualize what the auto-snap polygon method actually does on each
image, side-by-side with the old rigid-rect approach. Shows:

  Panel 1  — original pkg
  Panel 2  — rigid rect ring (old) with BVD blobs
  Panel 3  — auto-snapped polygon ring (new, rounded corners) with BVD blobs
  Panel 4  — diff: green = kept, red = clipped out by silhouette

Saved as single wide PNG per file so you can see the rounded-corner
snap and how it changes what BVD searches.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from pathlib import Path
from core.roi_detector import ROIDetector
from approaches.void_classifier import VoidClassifier

OUT = Path(r"D:\python\X-ray\scripts\polygon_vis")
OUT.mkdir(exist_ok=True)

# Simulated user Void Outer (same as default)
USER_RECT = (30, 470, 30, 470)  # r1, r2, c1, c2

roi = ROIDetector()
clf = VoidClassifier()


def get_blobs(pkg, ring_mask):
    """Re-run BVD with given ring_mask; return blob list."""
    ring_px = pkg[ring_mask > 0]
    if ring_px.size < 100:
        return [], 0.0
    lo = np.percentile(ring_px, 5)
    hi = np.percentile(ring_px, 98)
    mid = ring_px[(ring_px >= lo) & (ring_px <= hi)]
    mold_base = float(np.median(mid if mid.size >= 50 else ring_px))
    bright = ((pkg > mold_base + 30) & (ring_mask > 0)).astype(np.uint8) * 255
    bright[pkg >= 240] = 0
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
    blobs = []
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a < 300:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        aspect = max(w, h) / max(1, min(w, h))
        fill = a / max(1, w * h)
        if aspect > 3.0 or fill < 0.40:
            continue
        blobs.append({"area": a, "x": x, "y": y, "w": w, "h": h})
    return blobs, mold_base


def make_rect_mask(shape, rect, inner=(80, 420, 80, 420)):
    m = np.zeros(shape, np.uint8)
    r1, r2, c1, c2 = rect
    cv2.rectangle(m, (c1, r1), (c2, r2), 255, -1)
    ir1, ir2, ic1, ic2 = inner
    cv2.rectangle(m, (ic1, ir1), (ic2, ir2), 0, -1)
    return m


def make_polygon_mask(pkg, rect, inner=(80, 420, 80, 420)):
    """Same as main_window's auto-snap logic."""
    sil = clf._detect_pkg_silhouette(pkg)
    r1, r2, c1, c2 = rect
    user_rect = np.zeros(pkg.shape, np.uint8)
    cv2.rectangle(user_rect, (c1, r1), (c2, r2), 255, -1)
    poly = cv2.bitwise_and(user_rect, sil)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(poly, 8)
    if n > 1:
        biggest = max(range(1, n), key=lambda i: stats[i, cv2.CC_STAT_AREA])
        poly = (labels == biggest).astype(np.uint8) * 255
    # Subtract inner rect (same as classify does)
    ir1, ir2, ic1, ic2 = inner
    cv2.rectangle(poly, (ic1, ir1), (ic2, ir2), 0, -1)
    return poly


def overlay_ring(pkg_bgr, mask, tint_color, blobs, title):
    out = pkg_bgr.copy()
    tint = np.zeros_like(out)
    tint[mask > 0] = tint_color
    out = cv2.addWeighted(out, 0.70, tint, 0.30, 0)
    # Blob boxes
    for b in blobs:
        color = (0, 0, 255) if b["area"] >= 500 else (0, 160, 255)
        cv2.rectangle(out,
                      (b["x"], b["y"]),
                      (b["x"] + b["w"], b["y"] + b["h"]),
                      color, 2)
        cv2.putText(out, str(b["area"]), (b["x"], max(10, b["y"] - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
    # Outline the ring contour
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (0, 255, 255), 2)
    cv2.putText(out, title, (6, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return out


def make_diff(pkg_bgr, rect_mask, poly_mask):
    out = pkg_bgr.copy()
    kept = ((rect_mask > 0) & (poly_mask > 0))
    clipped = ((rect_mask > 0) & (poly_mask == 0))
    green = np.zeros_like(out); green[kept] = (0, 200, 0)
    red = np.zeros_like(out); red[clipped] = (0, 0, 220)
    out = cv2.addWeighted(out, 0.60, green, 0.20, 0)
    out = cv2.addWeighted(out, 1.0, red, 0.45, 0)
    cv2.putText(out, "green=kept  red=clipped",
                (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)
    return out


FILES = [
    ("003_GOOD_FP",
     r"D:\python\X-ray\X-Ray image inspection\Good\003.bmp"),
    ("063_GOOD_OK",
     r"D:\python\X-ray\X-Ray image inspection\Good\063.bmp"),
    ("160_GOOD_FIXED",
     r"D:\python\X-ray\X-Ray image inspection\Good\160.bmp"),
    ("522_GOOD_FP",
     r"D:\python\X-ray\X-Ray image inspection\Good\522.bmp"),
    ("183_VOID_OK",
     r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void\183.bmp"),
    ("195_VOID_OK",
     r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void\195.bmp"),
]

for tag, path in FILES:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    pkg = roi.extract_package(img)
    pkg_bgr = cv2.cvtColor(pkg, cv2.COLOR_GRAY2BGR)

    rect_mask = make_rect_mask(pkg.shape, USER_RECT)
    poly_mask = make_polygon_mask(pkg, USER_RECT)

    r_blobs, _ = get_blobs(pkg, rect_mask)
    p_blobs, _ = get_blobs(pkg, poly_mask)

    p1 = pkg_bgr.copy()
    cv2.putText(p1, f"{tag}  original", (6, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2)
    p2 = overlay_ring(pkg_bgr, rect_mask, (200, 180, 40), r_blobs,
                      f"OLD rigid rect  blobs={len(r_blobs)} "
                      f"sum={sum(b['area'] for b in r_blobs)}")
    p3 = overlay_ring(pkg_bgr, poly_mask, (40, 180, 200), p_blobs,
                      f"NEW polygon  blobs={len(p_blobs)} "
                      f"sum={sum(b['area'] for b in p_blobs)}")
    p4 = make_diff(pkg_bgr, rect_mask, poly_mask)

    row = np.zeros((500, 2030, 3), np.uint8)
    row[:, :500] = p1
    row[:, 510:1010] = p2
    row[:, 1020:1520] = p3
    row[:, 1530:2030] = p4

    outp = OUT / f"{tag}.png"
    cv2.imwrite(str(outp), row)
    verdict_old = ("REJECT" if any(b["area"] >= 500 for b in r_blobs) or
                              sum(b["area"] for b in r_blobs) >= 1500
                   else "GOOD")
    verdict_new = ("REJECT" if any(b["area"] >= 500 for b in p_blobs) or
                              sum(b["area"] for b in p_blobs) >= 1500
                   else "GOOD")
    print(f"  {tag}: OLD={verdict_old} ({len(r_blobs)}blobs) | "
          f"NEW={verdict_new} ({len(p_blobs)}blobs) -> {outp.name}")
