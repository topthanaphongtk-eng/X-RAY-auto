"""One-off trace for 183.bmp — void at 3 corners (TL/TR/BR)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from approaches.void_classifier import VoidClassifier

path = r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void\183.bmp"
img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
clf = VoidClassifier()
r = clf.classify(img)

pkg = clf._last_pkg
outer, inner = clf.roi_detector.get_void_ring_coords()
mask = clf._build_ring_mask(pkg.shape, outer, inner)
ring_px = pkg[mask > 0]
dark_t = clf._dark_thresh_used
vdark_t = clf._verydark_thresh_used

print(f"VERDICT     : {r.label} ({r.confidence:.0%})")
print(f"bright_ref  : {clf._bright_ref:.1f}")
print(f"dark_t      : {dark_t}")
print(f"verydark_t  : {vdark_t}")
print(f"max_primary : {clf._last_features['void_max_primary']:.0f}  (reject >= 40000)")
print(f"max_deep    : {clf._last_features['void_max_deep']:.0f}  (reject >=  8500)")
print(f"n_blobs     : {int(clf._last_features['void_blob_count'])}")
print()
print(f"ring px stats:")
print(f"  min / p10 / p25 / p50 / p75 / p90 / max")
print(f"  {ring_px.min()} / {np.percentile(ring_px,10):.0f} / "
      f"{np.percentile(ring_px,25):.0f} / {np.percentile(ring_px,50):.0f} / "
      f"{np.percentile(ring_px,75):.0f} / {np.percentile(ring_px,90):.0f} / "
      f"{ring_px.max()}")
print()

# Full blob dump at primary threshold
blobs, _ = clf._find_blobs(pkg, mask, dark_t,
                           clf.thresholds["void_close_kernel"],
                           clf.thresholds["void_min_blob_area"])
print(f"Primary blobs (dark_t={dark_t}): {len(blobs)}")
for i, b in enumerate(sorted(blobs, key=lambda b: -b['area'])[:10]):
    cx, cy = b['x'] + b['w']//2, b['y'] + b['h']//2
    print(f"  #{i}  area={b['area']:6d}  bbox=({b['x']:3d},{b['y']:3d},"
          f"{b['w']:3d},{b['h']:3d})  center=({cx},{cy})")

# Deep blobs
blobs_d, _ = clf._find_blobs(pkg, mask, vdark_t,
                             clf.thresholds["void_verydark_close"],
                             clf.thresholds["void_min_blob_area"])
print(f"\nDeep blobs (verydark_t={vdark_t}): {len(blobs_d)}")
for i, b in enumerate(sorted(blobs_d, key=lambda b: -b['area'])[:10]):
    cx, cy = b['x'] + b['w']//2, b['y'] + b['h']//2
    print(f"  #{i}  area={b['area']:6d}  bbox=({b['x']:3d},{b['y']:3d},"
          f"{b['w']:3d},{b['h']:3d})  center=({cx},{cy})")

# Sample intensities at corners (user-reported void locations)
h, w = pkg.shape
corners = {
    "TL": (50, 50),
    "TR": (50, w - 50),
    "BR": (h - 50, w - 50),
    "BL": (h - 50, 50),
}
print("\nCorner region mean intensity (20x20 window):")
for name, (cy, cx) in corners.items():
    y1, y2 = max(0, cy-10), min(h, cy+10)
    x1, x2 = max(0, cx-10), min(w, cx+10)
    region = pkg[y1:y2, x1:x2]
    print(f"  {name} center=({cy},{cx})  mean={region.mean():.1f}  "
          f"min={region.min()}  max={region.max()}")
