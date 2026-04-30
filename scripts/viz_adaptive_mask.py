"""Save larger 500x500 PNGs showing JUST the ring mask coverage so we
can see if the silhouette is clipping the BR corner enough.

Left pane : pkg + rect ring overlay (cyan)
Right pane: pkg + adaptive ring overlay (red where clipped out)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from pathlib import Path
from core.roi_detector import ROIDetector
from approaches.void_classifier import VoidClassifier

OUT = Path(r"D:\python\X-ray\scripts\ring_mask_output")
OUT.mkdir(exist_ok=True)

roi = ROIDetector()
clf = VoidClassifier()
outer, inner = roi.get_void_ring_coords()

files = [
    ("003", r"D:\python\X-ray\X-Ray image inspection\Good\003.bmp"),
    ("160", r"D:\python\X-ray\X-Ray image inspection\Good\160.bmp"),
    ("398", r"D:\python\X-ray\X-Ray image inspection\Good\398.bmp"),
    ("522", r"D:\python\X-ray\X-Ray image inspection\Good\522.bmp"),
    ("555", r"D:\python\X-ray\X-Ray image inspection\Good\555.bmp"),
]

for name, path in files:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    pkg = roi.extract_package(img)
    rect_mask = clf._build_ring_mask(pkg.shape, outer, inner)
    adapt_mask = clf._apply_silhouette_clip(pkg, rect_mask)

    # Left: pkg + rect ring
    left = cv2.cvtColor(pkg, cv2.COLOR_GRAY2BGR)
    ring_tint = np.zeros_like(left)
    ring_tint[rect_mask > 0] = (255, 255, 0)  # cyan
    left = cv2.addWeighted(left, 0.7, ring_tint, 0.3, 0)

    # Right: pkg + adapt ring (kept = blue, clipped = red)
    right = cv2.cvtColor(pkg, cv2.COLOR_GRAY2BGR)
    kept_tint = np.zeros_like(right)
    kept_tint[adapt_mask > 0] = (255, 140, 0)  # orange-blue kept
    clipped = (rect_mask > 0) & (adapt_mask == 0)
    clip_tint = np.zeros_like(right)
    clip_tint[clipped] = (0, 0, 255)  # red clipped
    right = cv2.addWeighted(right, 0.7, kept_tint, 0.25, 0)
    right = cv2.addWeighted(right, 1.0, clip_tint, 0.5, 0)

    cv2.putText(left, f"{name}  RECT ring",
                (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(right, f"{name}  ADAPT ring (red=clipped)",
                (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    side = np.zeros((500, 1010, 3), np.uint8)
    side[:, :500] = left
    side[:, 510:] = right
    # Draw a separator
    side[:, 500:510] = (50, 50, 50)

    cv2.imwrite(str(OUT / f"{name}_mask.png"), side)
    rect_px = int((rect_mask > 0).sum())
    adapt_px = int((adapt_mask > 0).sum())
    clipped_px = int(clipped.sum())
    print(f"  {name}: rect={rect_px} adapt={adapt_px} clipped={clipped_px} "
          f"({clipped_px/max(1,rect_px)*100:.1f}%)")
