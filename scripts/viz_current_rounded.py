"""Generate FRESH composite overlays using the CURRENT production code
(rounded-rect per image) so we can see exactly what the GUI displays.
Crops and upscales the 4 corners so the rounding is unambiguous.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import numpy as np
from pathlib import Path
from approaches.void_classifier import VoidClassifier
from approaches.traditional_cv import TraditionalCVClassifier

OUT = Path(r"D:\python\X-ray\scripts\current_rounded_vis")
OUT.mkdir(exist_ok=True)


def generate_composite(img):
    tc = TraditionalCVClassifier()
    vc = VoidClassifier()
    # Clear any stale polygon
    vc.roi_detector.clear_manual_void_outer_polygon()
    rtc = tc.classify(img)
    rvc = vc.classify(img)
    pkg_bgr = cv2.cvtColor(vc._last_pkg, cv2.COLOR_GRAY2BGR)
    composite = pkg_bgr.copy()
    for ov in [rtc.overlay, rvc.overlay]:
        if ov.shape == pkg_bgr.shape:
            diff = np.any(ov != pkg_bgr, axis=2)
            composite[diff] = ov[diff]
    return composite, getattr(vc, "_corner_radii", None)


def zoom_corners(composite, scale=3):
    h, w = composite.shape[:2]
    SZ = 100  # crop 100×100 at each corner
    tl = composite[0:SZ, 0:SZ]
    tr = composite[0:SZ, w - SZ:w]
    bl = composite[h - SZ:h, 0:SZ]
    br = composite[h - SZ:h, w - SZ:w]
    tl_u = cv2.resize(tl, (SZ * scale, SZ * scale), interpolation=cv2.INTER_NEAREST)
    tr_u = cv2.resize(tr, (SZ * scale, SZ * scale), interpolation=cv2.INTER_NEAREST)
    bl_u = cv2.resize(bl, (SZ * scale, SZ * scale), interpolation=cv2.INTER_NEAREST)
    br_u = cv2.resize(br, (SZ * scale, SZ * scale), interpolation=cv2.INTER_NEAREST)
    top = np.hstack([tl_u, tr_u])
    bot = np.hstack([bl_u, br_u])
    return np.vstack([top, bot])


FILES = [
    ("063", r"D:\python\X-ray\X-Ray image inspection\Good\063.bmp"),
    ("160", r"D:\python\X-ray\X-Ray image inspection\Good\160.bmp"),
    ("522", r"D:\python\X-ray\X-Ray image inspection\Good\522.bmp"),
    ("555", r"D:\python\X-ray\X-Ray image inspection\Good\555.bmp"),
    ("183", r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void\183.bmp"),
]

for name, path in FILES:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    comp, radii = generate_composite(img)
    zoom = zoom_corners(comp, scale=3)
    # Annotate
    cv2.putText(zoom, f"{name} corners x3  radii={radii}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imwrite(str(OUT / f"{name}_zoom.png"), zoom)
    cv2.imwrite(str(OUT / f"{name}_full.png"), comp)
    print(f"  {name}: radii={radii}  (files: {name}_full.png, {name}_zoom.png)")
