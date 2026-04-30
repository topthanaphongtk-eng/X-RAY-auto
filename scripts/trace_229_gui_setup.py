"""Trace 229.bmp with user's GUI setup hints from screenshot:
  - Die + Wall + Brightness all taught (title shows "SET")
  - Params: Good>=3px Marginal>=2px — ultra-low gap thresholds
  - Bright chip "171" (user set manually)
  - Top reported 17 but scoring says Reject (score=1.86, tf=1.50).

Reproduce + explain why scoring fires despite wide gap.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from approaches.traditional_cv import TraditionalCVClassifier

path = "d:/python/X-ray/X-Ray image inspection/Good/229.bmp"
img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

clf = TraditionalCVClassifier()
# Simulate user's brightness teach = 171 (from GUI chip display)
# Use the set method via a synthetic ROI sampling directly
class _Fake:
    pass
clf.roi_detector._manual_brightness = 171.0

# Match user thresholds
clf.thresholds.update({
    "ep_gap_good": 3,
    "ep_gap_marginal": 2,
})

r, f = clf.classify_with_features(img)
print(f"Verdict: {r.label}")
print(f"Reason:  {r.explanation}\n")

print("Per-side breakdown:")
for side in ["top", "bottom", "left", "right"]:
    gap = f[f"epoxy_gap_px_{side}"]
    zm = f[f"zone_median_{side}"]
    ef = f[f"zone_epoxy_frac_{side}"]
    sb = f[f"zone_strong_bright_frac_{side}"]
    nwm = f[f"zone_near_wall_median_{side}"]
    tf = f[f"tail_epoxy_frac_{side}"]
    score, parts = clf._score_side(f, side)
    print(f"  {side:6s} gap={gap:4.0f}  zm={zm:5.1f} ef={ef:.2f} sb={sb:.2f} nwm={nwm:5.1f} tf={tf:.2f}  "
          f"score={score:.2f}  "
          f"parts: " + " ".join(f"{k}={v:.2f}" for k,v in parts.items() if v > 0))

bright = f["_bright_thresh"]
bright_low = max(bright - 45, 140)
epoxy_lo = max(bright_low - 15, 100)
epoxy_hi = min(bright_low + 25, 175)
print(f"\nCalibration: bright={bright:.1f}  bright_low={bright_low:.1f}")
print(f"Epoxy grey band = [{epoxy_lo:.0f}, {epoxy_hi:.0f})")

# Show a few TOP scan line details
print("\nTOP scan lines (what tf=? is looking at):")
top = f.get("_scan_line_details", {}).get("top", [])
inner = top[2:-2] if len(top) >= 7 else top
wall = clf.roi_detector.detected_wall_coords
wt = wall["wall_top"] if wall else 130
wt_e = max(wt, min(30, img.shape[0] // 16))
pkg = clf.roi_detector.extract_package(img)
for i, d in enumerate(inner[:6]):
    gap, bs, be, pos = d["gap"], d["bright_start"], d["bright_end"], d["pos"]
    c1, c2 = max(0, pos - 2), min(pkg.shape[1], pos + 3)
    if be >= 0:
        tail = pkg[max(0, wt_e):be, c1:c2]
        tail_med = float(np.median(tail)) if tail.size else -1
    else:
        tail_med = -1
    in_epo = "EPOXY" if epoxy_lo <= tail_med < epoxy_hi else ""
    print(f"  L{i:02d} col={pos:3d}  gap={gap:2.0f}  bright={bs}->{be}  tail_med={tail_med:5.1f}  {in_epo}")
