"""Verify X-ray intensity model per user's domain input:
    LEAD (metal under mold)  = DARKER than mold baseline
    MOLD COMPOUND             = mid baseline
    VOID (air gap in mold)    = BRIGHTER than mold

If true, current method (pkg < dark_t) is looking at the WRONG feature.
Voids should be found as pkg > (mold_baseline + delta).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from pathlib import Path
from core.roi_detector import ROIDetector


def analyse(path, label):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    roi = ROIDetector()
    pkg = roi.extract_package(img)
    outer, inner = roi.get_void_ring_coords()
    mask = np.zeros(pkg.shape, np.uint8)
    cv2.rectangle(mask, (outer[2], outer[0]), (outer[3], outer[1]), 255, -1)
    cv2.rectangle(mask, (inner[2], inner[0]), (inner[3], inner[1]), 0, -1)
    ring_px = pkg[mask > 0]
    return {
        "name": path.name,
        "label": label,
        "p5": np.percentile(ring_px, 5),
        "p25": np.percentile(ring_px, 25),
        "p50": np.percentile(ring_px, 50),
        "p75": np.percentile(ring_px, 75),
        "p95": np.percentile(ring_px, 95),
        "p99": np.percentile(ring_px, 99),
        "max": ring_px.max(),
    }


void_dir = Path(r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void")
good_dir = Path(r"D:\python\X-ray\X-Ray image inspection\Good")

hdr = f"{'file':<12} {'p5':>5} {'p25':>5} {'p50':>5} {'p75':>5} {'p95':>5} {'p99':>5} {'max':>5}"
print(hdr); print("-" * len(hdr))
print("-- REJECT_SEAL_VOID --")
voids = []
for p in sorted(void_dir.glob("*.bmp")):
    r = analyse(p, "void")
    if r: voids.append(r)
    print(f"{r['name']:<12} {r['p5']:>5.0f} {r['p25']:>5.0f} "
          f"{r['p50']:>5.0f} {r['p75']:>5.0f} {r['p95']:>5.0f} "
          f"{r['p99']:>5.0f} {r['max']:>5.0f}")

print("-- GOOD (first 10) --")
goods = []
for p in sorted(good_dir.glob("*.bmp"))[:10]:
    r = analyse(p, "good")
    if r: goods.append(r)
    print(f"{r['name']:<12} {r['p5']:>5.0f} {r['p25']:>5.0f} "
          f"{r['p50']:>5.0f} {r['p75']:>5.0f} {r['p95']:>5.0f} "
          f"{r['p99']:>5.0f} {r['max']:>5.0f}")

print()
print("SUMMARY (mean across folder)")
for lab, grp in [("VOID", voids), ("GOOD10", goods)]:
    avg = lambda k: np.mean([r[k] for r in grp])
    print(f"  {lab:<7} p5={avg('p5'):5.1f} p25={avg('p25'):5.1f} "
          f"p50={avg('p50'):5.1f} p75={avg('p75'):5.1f} "
          f"p95={avg('p95'):5.1f} p99={avg('p99'):5.1f} "
          f"max={avg('max'):5.1f}")
print()
print("EXPECTED SIGNATURE if user model is correct:")
print("  VOID p95 / p99 should be HIGHER than GOOD p95 / p99")
print("  (voids are BRIGHT patches that pull the upper tail up)")
