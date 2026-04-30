"""Trace 229.bmp to understand why it's flagged as Reject_Epoxy."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import numpy as np
from approaches.traditional_cv import TraditionalCVClassifier

path = "d:/python/X-ray/X-Ray image inspection/Good/229.bmp"
img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
print(f"Shape={img.shape}  mean={img.mean():.1f}")

clf = TraditionalCVClassifier()
r, f = clf.classify_with_features(img)
print(f"\nVerdict: {r.label}   Confidence: {r.confidence:.2f}")
print(f"Reason: {r.explanation}")

bright = f["_bright_thresh"]
bright_low = max(bright - 45, 140)
epoxy_lo = max(bright_low - 15, 100)
epoxy_hi = min(bright - 10, bright_low + 25)
print(f"\nbright_thresh={bright:.1f}  bright_low={bright_low:.1f}")
print(f"Epoxy grey band = [{epoxy_lo:.0f}, {epoxy_hi:.0f})")

pkg = clf._last_pkg
wall = clf.roi_detector.detected_wall_coords
die = clf.roi_detector.detected_die_coords
dr1, dr2, dc1, dc2 = die
print(f"\nDie: {die}   Wall: {wall}")

for side in ["top", "bottom", "left", "right"]:
    gap = f[f"epoxy_gap_px_{side}"]
    tf = f[f"tail_epoxy_frac_{side}"]
    zm = f[f"zone_median_{side}"]
    ef = f[f"zone_epoxy_frac_{side}"]
    sb = f[f"zone_strong_bright_frac_{side}"]
    nwm = f[f"zone_near_wall_median_{side}"]
    score, parts = clf._score_side(f, side)
    print(f"\n--- {side.upper()} ---")
    print(f"  gap={gap:.0f}  zone_median={zm:.0f}  ef={ef:.2f}  sb={sb:.2f}  nwm={nwm:.0f}  tf={tf:.2f}")
    print(f"  score={score:.2f}  parts: " +
          " ".join(f"{k}={v:.2f}" for k, v in parts.items()))

# Detail the TOP scan lines — most suspicious side per overlay
print("\n\n=== TOP side scan line details ===")
top_lines = f.get("_scan_line_details", {}).get("top", [])
wt = wall.get("wall_top", dr1 - 40)
wt_e = max(wt, min(30, pkg.shape[0]//16))
for i, d in enumerate(top_lines):
    gap = d["gap"]
    bs, be, pos = d["bright_start"], d["bright_end"], d["pos"]
    is_inner = not (i < 2 or i >= len(top_lines) - 2)
    # Tail samples from bright_end → wall_top
    if be >= 0:
        c1, c2 = max(0, pos-2), min(pkg.shape[1], pos+3)
        tail = pkg[max(0, wt_e):be, c1:c2]
        tail_med = float(np.median(tail)) if tail.size else -1
    else:
        tail_med = -1
    mark = "*" if is_inner else " "
    print(f"  {mark}L{i:02d} col={pos:3d}  gap={gap:2.0f}  bright_span={bs}->{be}  tail_med={tail_med:5.1f}"
          f"  {'EPOXY' if epoxy_lo<=tail_med<epoxy_hi else 'air/lead' if tail_med>=0 else '-'}")

# Sample a mid-column vertical profile to see raw intensities
print("\n--- Mid-column raw intensity profile (top-to-die) ---")
mid_c = (dc1 + dc2) // 2
for r in range(max(0, wt_e), dr1 + 2):
    v = float(pkg[r, max(0, mid_c-2):min(pkg.shape[1], mid_c+3)].mean())
    band = ("air<epo_lo" if v < epoxy_lo
            else "EPOXY" if v < epoxy_hi
            else "lead/bright")
    print(f"  r={r:3d}  v={v:5.1f}  [{band}]")
