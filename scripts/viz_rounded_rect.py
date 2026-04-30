"""Show the NEW rounded-rect approach — measure per-corner radius
from the package silhouette, build a clean rounded-rect mask,
and visualize on 6 test images.

Each image: 4 panels wide
  1. pkg + user's rigid rect overlay
  2. silhouette (erode m=30) — gray = package interior
  3. rounded-rect mask built with measured radii
  4. difference (red = what got carved off the rect corners)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from pathlib import Path
from core.roi_detector import ROIDetector
from approaches.void_classifier import VoidClassifier

OUT = Path(r"D:\python\X-ray\scripts\rounded_vis")
OUT.mkdir(exist_ok=True)

# Simulate user drawing default Void Outer rect
USER_RECT = (30, 470, 30, 470)

roi = ROIDetector()
clf = VoidClassifier()


def panel(pkg_bgr, title, color=(255, 255, 255)):
    out = pkg_bgr.copy()
    cv2.putText(out, title, (6, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2)
    return out


FILES = [
    ("063", r"D:\python\X-ray\X-Ray image inspection\Good\063.bmp"),
    ("160", r"D:\python\X-ray\X-Ray image inspection\Good\160.bmp"),
    ("522", r"D:\python\X-ray\X-Ray image inspection\Good\522.bmp"),
    ("555", r"D:\python\X-ray\X-Ray image inspection\Good\555.bmp"),
    ("183", r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void\183.bmp"),
    ("195", r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void\195.bmp"),
]

for name, path in FILES:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    pkg = roi.extract_package(img)
    pkg_bgr = cv2.cvtColor(pkg, cv2.COLOR_GRAY2BGR)

    r1, r2, c1, c2 = USER_RECT

    # Panel 1 — rigid rect
    p1 = pkg_bgr.copy()
    cv2.rectangle(p1, (c1, r1), (c2 - 1, r2 - 1), (0, 200, 255), 2)
    p1 = panel(p1, f"{name} user rect (30,470,30,470)")

    # Panel 2 — silhouette
    sil = clf._detect_pkg_silhouette(pkg)
    p2 = pkg_bgr.copy()
    tint = np.zeros_like(p2); tint[sil > 0] = (0, 255, 100)
    p2 = cv2.addWeighted(p2, 0.70, tint, 0.30, 0)
    cv2.rectangle(p2, (c1, r1), (c2 - 1, r2 - 1), (0, 200, 255), 1)
    p2 = panel(p2, f"pkg silhouette (erode m=30)")

    # Panel 3 — rounded-rect
    radii = clf.measure_corner_radii(pkg, USER_RECT)
    rounded = clf.build_rounded_rect_mask(pkg.shape, USER_RECT, radii)
    p3 = pkg_bgr.copy()
    tint = np.zeros_like(p3); tint[rounded > 0] = (200, 120, 40)
    p3 = cv2.addWeighted(p3, 0.70, tint, 0.30, 0)
    cnts, _ = cv2.findContours(rounded, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(p3, cnts, -1, (0, 255, 255), 2)
    radii_txt = (f"TL={radii['TL']} TR={radii['TR']} "
                 f"BL={radii['BL']} BR={radii['BR']}")
    p3 = panel(p3, f"rounded-rect  {radii_txt}")

    # Panel 4 — diff vs rigid rect
    rect_mask = np.zeros(pkg.shape, np.uint8)
    cv2.rectangle(rect_mask, (c1, r1), (c2 - 1, r2 - 1), 255, -1)
    carved = (rect_mask > 0) & (rounded == 0)
    kept = (rect_mask > 0) & (rounded > 0)
    p4 = pkg_bgr.copy()
    g = np.zeros_like(p4); g[kept] = (0, 180, 0)
    r = np.zeros_like(p4); r[carved] = (0, 0, 220)
    p4 = cv2.addWeighted(p4, 0.60, g, 0.20, 0)
    p4 = cv2.addWeighted(p4, 1.0, r, 0.50, 0)
    p4 = panel(p4, f"green=kept red=carved",
               color=(255, 255, 255))

    row = np.zeros((500, 2030, 3), np.uint8)
    row[:, 0:500] = p1
    row[:, 510:1010] = p2
    row[:, 1020:1520] = p3
    row[:, 1530:2030] = p4
    cv2.imwrite(str(OUT / f"{name}_rounded.png"), row)
    print(f"  {name}: radii={radii}  rounded_area={int((rounded>0).sum())}")
