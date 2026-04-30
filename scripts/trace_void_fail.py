"""Trace void classifier on specific failure cases."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import numpy as np
from pathlib import Path
from approaches.void_classifier import VoidClassifier


def trace(img_path, expected):
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"  {img_path.name}: CANNOT LOAD")
        return
    v = VoidClassifier()
    r = v.classify(img)

    pkg = v._last_pkg
    outer, inner = v.roi_detector.get_void_ring_coords()
    mask = v._build_ring_mask(pkg.shape, outer, inner)
    ring_px = pkg[mask > 0]

    ring_p50 = float(np.percentile(ring_px, 50))
    ring_p75 = float(np.percentile(ring_px, 75))
    ring_p90 = float(np.percentile(ring_px, 90))

    # Blobs at current threshold
    n_below_dark = int((ring_px < v._dark_thresh_used).sum())
    frac_below_dark = n_below_dark / ring_px.size

    n_below_vdark = int((ring_px < v._verydark_thresh_used).sum())
    frac_below_vdark = n_below_vdark / ring_px.size

    feat = v._last_features
    is_rej = r.label == "Reject_SealVoid"
    verdict = "OK" if (is_rej == (expected == "void")) else "WRONG"

    print(f"  [{verdict}] {img_path.name:<12} "
          f"bright_ref={v._bright_ref:5.1f} dark_t={v._dark_thresh_used:3d} "
          f"vdark_t={v._verydark_thresh_used:3d} | "
          f"max_primary={feat['void_max_primary']:7.0f} "
          f"max_deep={feat['void_max_deep']:7.0f}  "
          f"ring_p50={ring_p50:.0f} p75={ring_p75:.0f} p90={ring_p90:.0f}  "
          f"frac<dark={frac_below_dark:.2f} frac<vdark={frac_below_vdark:.2f}  "
          f"-> {r.label}")


base = Path("d:/python/X-ray/X-Ray image inspection")

print("=== Good folder FALSE REJECTS ===")
for fn in ["025.bmp", "039.bmp", "069.bmp", "114.bmp", "128.bmp"]:
    p = base / "Good" / fn
    if p.exists():
        trace(p, "good")

print("\n=== R264AAS1.1 dim REMAINING FALSE REJECTS ===")
for fn in ["088.bmp", "184.bmp", "266.bmp", "313.bmp"]:
    p = base / "R264AAS1.1 CLCC-020" / fn
    if p.exists():
        trace(p, "good")

print("\n=== Reject_Seal_void MISSED ===")
for fn in ["195.bmp", "248.bmp", "544.bmp", "575.bmp", "779.bmp"]:
    p = base / "Reject_Seal void" / fn
    if p.exists():
        trace(p, "void")

print("\n=== Good reference (correctly classified) ===")
for fn in ["003.bmp", "013.bmp", "020.bmp"]:
    p = base / "Good" / fn
    if p.exists():
        trace(p, "good")

print("\n=== Reject_Seal_void reference (correctly classified) ===")
for fn in ["018.bmp", "060.bmp", "092.bmp"]:
    p = base / "Reject_Seal void" / fn
    if p.exists():
        trace(p, "void")
