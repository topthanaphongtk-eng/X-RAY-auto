"""Bright-Void Detection (BVD) — uses the CORRECT X-ray physics model:
  Lead (metal, dense) = DARKER than mold
  Mold compound       = mid baseline
  Void (air gap)      = BRIGHTER than mold

Pipeline:
  1. Ring mask
  2. Mold baseline = median of ring pixels excluding top 2% (voids)
     and bottom 5% (leads).
  3. Bright mask = pkg > baseline + DELTA, inside ring.
  4. Morph close (5) to merge speckled void areas.
  5. Morph open (3) to drop lead-tip pixels that barely crossed.
  6. Connected components, filter by MIN_BLOB_AREA.
  7. Compute features: area_total, area_max, blob_count, corner hits.
  8. Reject rule: area_max >= AREA_MAX_REJECT
                OR area_total >= AREA_TOT_REJECT.
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from pathlib import Path
from core.roi_detector import ROIDetector


DELTA = 20               # pixel > mold_base + delta = void candidate
MIN_BLOB_AREA = 200      # drop tiny specks
CLOSE_KERNEL = 5
OPEN_KERNEL = 3
LOW_TAIL = 5             # % of darkest pixels to exclude (leads)
HIGH_TAIL = 2            # % of brightest pixels to exclude (void bias)

AREA_MAX_REJECT = 500
AREA_TOT_REJECT = 1500
AREA_MAX_MARG = 300
AREA_TOT_MARG = 800


def bvd(pkg: np.ndarray, outer, inner) -> dict:
    or1, or2, oc1, oc2 = outer
    ir1, ir2, ic1, ic2 = inner

    ring = np.zeros(pkg.shape, np.uint8)
    cv2.rectangle(ring, (oc1, or1), (oc2, or2), 255, -1)
    cv2.rectangle(ring, (ic1, ir1), (ic2, ir2), 0, -1)
    ring_px = pkg[ring > 0]

    # Mold baseline — exclude dark leads and brightest voids, take median
    # of the middle distribution. Gives a lot-exposure-adjusted reference
    # of the mold compound intensity.
    lo = np.percentile(ring_px, LOW_TAIL)
    hi = np.percentile(ring_px, 100 - HIGH_TAIL)
    mid = ring_px[(ring_px >= lo) & (ring_px <= hi)]
    mold_base = float(np.median(mid))

    # Bright candidate mask
    bright = ((pkg > mold_base + DELTA) & (ring > 0)).astype(np.uint8) * 255

    # Exclude saturated pixels that are definitely lead tip reflections
    # (voids rarely saturate the detector). This prevents lead spikes from
    # counting as voids.
    bright[pkg >= 240] = 0

    bright = cv2.morphologyEx(
        bright, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                  (CLOSE_KERNEL, CLOSE_KERNEL)))
    bright = cv2.morphologyEx(
        bright, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                  (OPEN_KERNEL, OPEN_KERNEL)))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
    blobs = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < MIN_BLOB_AREA:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        blobs.append({"area": area, "x": x, "y": y, "w": w, "h": h})

    area_total = sum(b["area"] for b in blobs)
    area_max = max((b["area"] for b in blobs), default=0)

    if area_max >= AREA_MAX_REJECT or area_total >= AREA_TOT_REJECT:
        verdict = "Reject_SealVoid"
    elif area_max >= AREA_MAX_MARG or area_total >= AREA_TOT_MARG:
        verdict = "Reject_Marginal"
    else:
        verdict = "Good"

    return {
        "verdict": verdict,
        "mold_base": mold_base,
        "area_total": area_total,
        "area_max": area_max,
        "blob_count": len(blobs),
        "blobs": blobs,
    }


def run_folder(folder, expect):
    roi = ROIDetector()
    n_rej = n_marg = n_good = 0
    miss = []
    detail = []
    for p in sorted(Path(folder).glob("*.bmp")):
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        pkg = roi.extract_package(img)
        outer, inner = roi.get_void_ring_coords()
        r = bvd(pkg, outer, inner)
        v = r["verdict"]
        if v == "Reject_SealVoid": n_rej += 1
        elif v == "Reject_Marginal": n_marg += 1
        else: n_good += 1
        detail.append((p.name, v, r["area_max"], r["area_total"],
                       r["blob_count"], r["mold_base"]))
        if expect == "reject" and v == "Good":
            miss.append(p.name)
        if expect == "good" and v == "Reject_SealVoid":
            miss.append(p.name)
    return n_rej, n_marg, n_good, miss, detail


if __name__ == "__main__":
    void_dir = r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void"
    good_dir = r"D:\python\X-ray\X-Ray image inspection\Good"

    print(f"BVD params: DELTA={DELTA} MIN_BLOB={MIN_BLOB_AREA} "
          f"MAX_REJ={AREA_MAX_REJECT} TOT_REJ={AREA_TOT_REJECT}\n")
    print(f"{'file':<13} {'verdict':<18} {'max':>6} {'total':>6} "
          f"{'blobs':>5} {'mold_b':>6}")
    print("-" * 60)

    print("\n-- Reject_Seal void (expect: all REJECT) --")
    r, m, g, miss, det = run_folder(void_dir, "reject")
    for n, v, amx, atot, bc, mb in det:
        tag = " " if v != "Good" else "*"
        print(f"{tag}{n:<12} {v:<18} {amx:>6d} {atot:>6d} {bc:>5d} {mb:>6.0f}")
    print(f"  -> R={r} M={m} G={g}  missed={miss}")

    print("\n-- Good (expect: all GOOD, sampling first 30) --")
    r, m, g, miss, det = run_folder(good_dir, "good")
    for n, v, amx, atot, bc, mb in det[:30]:
        tag = " " if v == "Good" else "*"
        print(f"{tag}{n:<12} {v:<18} {amx:>6d} {atot:>6d} {bc:>5d} {mb:>6.0f}")
    print(f"  -> R={r} M={m} G={g} (out of {r+m+g})")
    if miss:
        print(f"  False-rejects: {miss}")
