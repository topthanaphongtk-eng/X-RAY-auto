"""Check 183.bmp at the 3 user-marked corner void locations:
If user's model is right, those corners should contain pixels
SIGNIFICANTLY BRIGHTER than the surrounding mold baseline.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from core.roi_detector import ROIDetector

path = r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void\183.bmp"
img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
roi = ROIDetector()
pkg = roi.extract_package(img)
outer, inner = roi.get_void_ring_coords()
or1, or2, oc1, oc2 = outer
ir1, ir2, ic1, ic2 = inner

# Ring mask
ring = np.zeros(pkg.shape, np.uint8)
cv2.rectangle(ring, (oc1, or1), (oc2, or2), 255, -1)
cv2.rectangle(ring, (ic1, ir1), (ic2, ir2), 0, -1)
ring_px = pkg[ring > 0]

# Mold baseline — exclude top 2% (in case voids pull it up)
cutoff_hi = np.percentile(ring_px, 98)
cutoff_lo = np.percentile(ring_px, 5)   # exclude darkest (leads)
mold_like = ring_px[(ring_px > cutoff_lo) & (ring_px < cutoff_hi)]
mold_base = float(np.median(mold_like))
print(f"Ring pixel distribution: p5={cutoff_lo:.0f}  "
      f"median={np.median(ring_px):.0f}  p98={cutoff_hi:.0f}  "
      f"max={ring_px.max()}")
print(f"Mold baseline (median excluding top/bottom tails): {mold_base:.0f}")
print()

# Corner boxes — 120×120 at each outer corner (from user's red circles)
L = 120
corners = {
    "TL": (or1, or1 + L, oc1, oc1 + L),
    "TR": (or1, or1 + L, oc2 - L, oc2),
    "BL": (or2 - L, or2, oc1, oc1 + L),
    "BR": (or2 - L, or2, oc2 - L, oc2),
}

print(f"{'corner':<6} {'mean':>6} {'median':>6} {'p75':>6} {'p90':>6} "
      f"{'p95':>6} {'max':>6} | {'>base+15 px':>12} {'>base+25 px':>12}")
print("-" * 85)
for name, (r1, r2, c1, c2) in corners.items():
    box_mask = np.zeros(pkg.shape, np.uint8)
    box_mask[r1:r2, c1:c2] = 255
    cb_mask = cv2.bitwise_and(box_mask, ring)
    px = pkg[cb_mask > 0]
    bright_15 = int(((pkg > mold_base + 15) & (cb_mask > 0)).sum())
    bright_25 = int(((pkg > mold_base + 25) & (cb_mask > 0)).sum())
    print(f"{name:<6} {px.mean():>6.0f} {np.median(px):>6.0f} "
          f"{np.percentile(px,75):>6.0f} {np.percentile(px,90):>6.0f} "
          f"{np.percentile(px,95):>6.0f} {px.max():>6} | "
          f"{bright_15:>12d} {bright_25:>12d}")

print()
# How many bright-above-baseline pixels total in ring?
for delta in [10, 15, 20, 25, 30]:
    bright = ((pkg > mold_base + delta) & (ring > 0)).sum()
    frac = bright / (ring > 0).sum()
    print(f"  px > mold_base+{delta}: {bright:6d} ({frac:5.1%} of ring)")

# Localize the bright regions
bright_mask = ((pkg > mold_base + 20) & (ring > 0)).astype(np.uint8) * 255
bright_mask = cv2.morphologyEx(
    bright_mask, cv2.MORPH_CLOSE,
    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
bright_mask = cv2.morphologyEx(
    bright_mask, cv2.MORPH_OPEN,
    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
n, labels, stats, _ = cv2.connectedComponentsWithStats(bright_mask, 8)
print()
print(f"Bright blobs (>{mold_base+20:.0f}) after morph:")
blobs = []
for i in range(1, n):
    area = int(stats[i, cv2.CC_STAT_AREA])
    if area < 100:
        continue
    x = int(stats[i, cv2.CC_STAT_LEFT])
    y = int(stats[i, cv2.CC_STAT_TOP])
    w = int(stats[i, cv2.CC_STAT_WIDTH])
    h = int(stats[i, cv2.CC_STAT_HEIGHT])
    cx, cy = x + w//2, y + h//2
    # Which corner?
    corner_tag = "-"
    for nm, (r1, r2, c1, c2) in corners.items():
        if r1 <= cy < r2 and c1 <= cx < c2:
            corner_tag = nm; break
    blobs.append((area, x, y, w, h, cx, cy, corner_tag))

for a, x, y, w, h, cx, cy, cn in sorted(blobs, key=lambda b: -b[0])[:15]:
    print(f"  area={a:5d}  bbox=({x:3d},{y:3d},{w:3d},{h:3d})  "
          f"center=({cx},{cy})  corner={cn}")
