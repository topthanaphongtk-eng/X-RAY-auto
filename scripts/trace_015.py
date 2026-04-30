import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from approaches.traditional_cv import TraditionalCVClassifier

path = "d:/python/X-ray/X-Ray image inspection/Reject_Epoxy touch wall/015.bmp"
img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
print(f"Loaded shape={img.shape}")

# Run with auto-detect (default INNER_PAD wall 130/370 — close to what user
# typically draws). This is what the app uses without manual wall teach.
clf = TraditionalCVClassifier()
r, f = clf.classify_with_features(img)
die = clf.roi_detector.detected_die_coords
wall = clf.roi_detector.detected_wall_coords
pkg = clf.roi_detector.extract_package(img)

print(f"\nClassifier result: {r.label}")
print(f"Reason: {r.explanation}")
print(f"Die: {die}    Wall: {wall}")
print(f"bright_thresh={f['_bright_thresh']:.1f}  bright_low(hyst)=157\n")

dr1,dr2,dc1,dc2 = die
for side in ["top","bottom","left","right"]:
    gap = f[f"epoxy_gap_px_{side}"]
    zm  = f[f"zone_median_{side}"]
    sb  = f[f"zone_strong_bright_frac_{side}"]
    ef  = f[f"zone_epoxy_frac_{side}"]
    nwm = f[f"zone_near_wall_median_{side}"]
    nwsb = f[f"zone_near_wall_strong_frac_{side}"]
    tf  = f[f"tail_epoxy_frac_{side}"]
    print(f"{side}:")
    print(f"  gap (bright band width)   = {gap:.0f}px")
    print(f"  zone median               = {zm:.0f}")
    print(f"  zone strong-bright frac   = {sb:.2f}")
    print(f"  zone epoxy-grey frac      = {ef:.2f}")
    print(f"  near-wall median (40%)    = {nwm:.0f}")
    print(f"  near-wall strong frac     = {nwsb:.2f}")
    print(f"  tail-epoxy frac (per-line)= {tf:.2f}")

# Raw intensity profile at mid columns for all 4 sides
print("\n--- Raw profile at die MIDDLE, bottom -> wall ---")
mid_c = (dc1+dc2)//2
wb = wall['wall_bottom']
for r in range(dr2, wb+3):
    v = float(pkg[r, max(0,mid_c-2):min(pkg.shape[1],mid_c+3)].mean())
    band = ("air<130" if v<130 else "epoxy 130-185" if v<185 else "lead>185")
    print(f"  r={r:3d}  mean={v:6.1f}   [{band}]")

# Check with TIGHT user wall (as they'd probably set in GUI)
print("\n\n--- With TIGHT manual wall (145/355) ---")
clf2 = TraditionalCVClassifier()
clf2.roi_detector.set_manual_wall({"wall_top":145,"wall_bottom":355,
                                    "wall_left":145,"wall_right":355})
r2, f2 = clf2.classify_with_features(img)
print(f"Result: {r2.label}   {r2.explanation}")
for side in ["top","bottom","left","right"]:
    gap = f2[f"epoxy_gap_px_{side}"]
    tf  = f2[f"tail_epoxy_frac_{side}"]
    nwm = f2[f"zone_near_wall_median_{side}"]
    print(f"  {side}: gap={gap:.0f}  tail_epoxy_frac={tf:.2f}  near_wall_median={nwm:.0f}")
