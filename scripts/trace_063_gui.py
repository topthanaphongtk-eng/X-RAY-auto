"""Reproduce user's GUI result on 063.bmp to find the real cause.

User's GUI state (from screenshot title + Classification panel):
  - Die: (151, 343, 193, 299)          # r1, r2, c1, c2
  - Wall: T=124 B=360 L=137 R=366
  - Brightness SET (manual) — value not visible, guess from lead sample
  - Void Bright: 170                   # separate teach
  - Params: Good>=3px Marginal>=2px    # unusually loose
  - Verdict (user sees): Reject_Epoxy on top, score=1.86
  - Signals: tf=1.50, nwm=0.23, sb=0.13

Expected: reproduce the same decision, then explain where the signal comes from.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from approaches.traditional_cv import TraditionalCVClassifier

path = "d:/python/X-ray/X-Ray image inspection/Good/063.bmp"
img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
print(f"Image: {os.path.basename(path)}  shape={img.shape}  mean={img.mean():.1f}")

clf = TraditionalCVClassifier()
det = clf.roi_detector

# --- Match user's setup exactly ---
# Die ROI (user-taught)
pkg_tmp = det.extract_package(img)
template = pkg_tmp[151:343, 193:299]
det._die_template = template
det._manual_roi_size = (343 - 151, 299 - 193)
det._manual_roi_origin = (151, 193)

# Wall ROI (user-taught)
det.set_manual_wall({"wall_top": 124, "wall_bottom": 360,
                      "wall_left": 137, "wall_right": 366})

# Brightness teach — try several plausible values to see which matches
# the observed score=1.86. User's main brightness chip is not visible
# in screenshot, but chip "Void Bright: 170" is. Pick lead brightness
# from a sample region near a typical lead pin.
# Quick scan: sample a strong-bright patch near the wall on top side.
sample = pkg_tmp[100:125, 200:260]   # strip just above wall_top
bright_samples = sample[sample > 180]
if bright_samples.size:
    guess_manual_b = float(np.median(bright_samples))
else:
    guess_manual_b = 220.0
print(f"Guessed manual_brightness from lead sample: {guess_manual_b:.0f}")
det._manual_brightness = guess_manual_b

# User's gap thresholds
clf.thresholds.update({"ep_gap_good": 3, "ep_gap_marginal": 2})

r, f = clf.classify_with_features(img)
print(f"\nVerdict: {r.label}")
print(f"Reason:  {r.explanation}")

bright = f["_bright_thresh"]
bright_low = max(bright - 45, 140)
epoxy_lo = max(bright_low - 15, 100)
epoxy_hi = min(bright_low + 25, 175)
print(f"\nCalibration: bright={bright:.0f}  bright_low={bright_low:.0f}")
print(f"  epoxy grey band = [{epoxy_lo:.0f}, {epoxy_hi:.0f})")

print("\nPer-side breakdown:")
print(f"  {'side':<7}{'gap':>5}{'zm':>6}{'ef':>6}{'sb':>6}{'nwm':>6}{'tf':>6}"
      f"  {'score':>6}   driving signals")
for side in ["top", "bottom", "left", "right"]:
    gap = f[f"epoxy_gap_px_{side}"]
    zm = f[f"zone_median_{side}"]
    ef = f[f"zone_epoxy_frac_{side}"]
    sb = f[f"zone_strong_bright_frac_{side}"]
    nwm = f[f"zone_near_wall_median_{side}"]
    tf = f[f"tail_epoxy_frac_{side}"]
    s, parts = clf._score_side(f, side)
    nz = " ".join(f"{k}={v:.2f}" for k, v in parts.items() if v > 0.05)
    print(f"  {side:<7}{gap:>5.0f}{zm:>6.0f}{ef:>6.2f}{sb:>6.2f}{nwm:>6.0f}{tf:>6.2f}"
          f"  {s:>6.2f}   {nz}")

# Tail inspection for TOP — the side driving the verdict
print("\nTOP tail inspection — what does the scan see between lead end and wall?")
pkg = pkg_tmp
top_lines = f["_scan_line_details"]["top"]
inner = top_lines[2:-2]
wt_e = max(124, min(30, pkg.shape[0] // 16))
for i, d in enumerate(inner[:8]):
    be, pos = d["bright_end"], d["pos"]
    if be < 0:
        continue
    c1, c2 = max(0, pos - 2), min(pkg.shape[1], pos + 3)
    tail = pkg[max(0, wt_e):be, c1:c2]
    tail_med = float(np.median(tail)) if tail.size else -1
    band = ("AIR" if tail_med < epoxy_lo
            else "EPOXY" if tail_med < epoxy_hi
            else "LEAD")
    tail_len = be - max(0, wt_e)
    print(f"  L{i:02d} col={pos:3d}  bright_end={be:3d}  wall_top={wt_e}  "
          f"tail_len={tail_len:2d}px  tail_med={tail_med:5.1f}  [{band}]")

# Raw intensity profile at mid-column top
print("\nMid-column intensity profile (top → die):")
mid_c = (193 + 299) // 2
for r in range(wt_e, 160):
    v = float(pkg[r, max(0, mid_c - 2):min(pkg.shape[1], mid_c + 3)].mean())
    band = ("AIR" if v < epoxy_lo
            else "epoxy" if v < epoxy_hi
            else "LEAD" if v < bright_low else "BRIGHT")
    print(f"  r={r:3d}  v={v:5.1f}  [{band}]")
