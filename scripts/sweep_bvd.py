"""Sweep BVD parameters to find best catch vs false-alarm tradeoff.

Adds shape filter: exclude elongated blobs (lead tips are long/thin,
voids are rounder). aspect = max(w,h) / min(w,h).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from pathlib import Path
from core.roi_detector import ROIDetector
import scripts.prototype_bright_void as P


def run(folder, delta, min_area, max_rej, tot_rej, max_aspect,
        min_fill):
    P.DELTA = delta
    P.MIN_BLOB_AREA = min_area
    P.AREA_MAX_REJECT = max_rej
    P.AREA_TOT_REJECT = tot_rej

    roi = ROIDetector()
    n_rej = n_good = 0
    for p in sorted(Path(folder).glob("*.bmp")):
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        pkg = roi.extract_package(img)
        outer, inner = roi.get_void_ring_coords()
        r = P.bvd(pkg, outer, inner)

        # Filter blobs by shape AFTER
        good_blobs = []
        for b in r["blobs"]:
            w, h = b["w"], b["h"]
            aspect = max(w, h) / max(1, min(w, h))
            fill = b["area"] / max(1, w * h)
            if aspect <= max_aspect and fill >= min_fill:
                good_blobs.append(b)
        area_total = sum(b["area"] for b in good_blobs)
        area_max = max((b["area"] for b in good_blobs), default=0)
        if area_max >= max_rej or area_total >= tot_rej:
            n_rej += 1
        else:
            n_good += 1
    return n_rej, n_good


void_dir = r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void"
good_dir = r"D:\python\X-ray\X-Ray image inspection\Good"

print(f"{'delta':>5} {'maxA':>5} {'totA':>5} {'maxR':>4} {'totR':>5} "
      f"{'asp':>4} {'fill':>4} | "
      f"{'void_catch':>10}/{'18':<3}  {'good_fp':>7}/{'176':<3}")
print("-" * 85)

configs = [
    # (DELTA, min_area, max_rej, tot_rej, max_aspect, min_fill)
    (20, 200, 500, 1500, 99, 0.00),   # no shape filter (baseline BVD)
    (25, 200, 500, 1500, 99, 0.00),
    (30, 200, 500, 1500, 99, 0.00),
    (20, 200, 500, 1500, 3.0, 0.40),  # with shape filter
    (25, 200, 500, 1500, 3.0, 0.40),
    (25, 300, 600, 2000, 3.0, 0.40),
    (25, 300, 800, 2500, 3.0, 0.40),
    (25, 300, 1000, 3000, 3.0, 0.50),
    (30, 300, 500, 1500, 3.0, 0.40),
    (30, 300, 800, 2500, 3.0, 0.40),
    (30, 300, 1000, 3000, 2.5, 0.45),
    (35, 300, 800, 2500, 3.0, 0.40),
    (35, 300, 500, 1500, 2.5, 0.50),
    (30, 400, 1000, 3000, 2.5, 0.50),
    (35, 400, 500, 1500, 2.5, 0.50),
    (35, 500, 800, 2000, 2.5, 0.50),
    (40, 500, 800, 2000, 2.5, 0.50),
]

for cfg in configs:
    delta, mn, mxR, tR, asp, fill = cfg
    vr, vg = run(void_dir, delta, mn, mxR, tR, asp, fill)
    gr, gg = run(good_dir, delta, mn, mxR, tR, asp, fill)
    print(f"{delta:>5} {mn:>5} {mxR:>5} {tR:>5} {asp:>4.1f} {fill:>4.2f} | "
          f"{vr:>10d}/18   {gr:>7d}/176")
