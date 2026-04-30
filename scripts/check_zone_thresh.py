"""Measure zone_median for a sample of Good + Reject to pick a safe threshold."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
from approaches.traditional_cv import TraditionalCVClassifier
from pathlib import Path

checks = [
    ("Q:/WI/XRayInspector/Data/LOT001/Good/132.bmp", "Good"),
    ("Q:/WI/XRayInspector/Data/LOT001/Good/013.bmp", "Good"),
    ("Q:/WI/XRayInspector/Data/LOT001/Good/020.bmp", "Good"),
    ("Q:/WI/XRayInspector/Data/LOT001/Good/055.bmp", "Good"),
    ("Q:/WI/XRayInspector/Data/LOT001/Good/135.bmp", "Good"),
    ("d:/python/X-ray/Data/LOT001/Reject_Epoxy/085.bmp", "Reject_Epoxy"),
    ("Q:/WI/XRayInspector/Data/LOT001/Reject_Epoxy/047.bmp", "Reject_Epoxy"),
    ("Q:/WI/XRayInspector/Data/LOT001/Reject_Epoxy/058.bmp", "Reject_Epoxy"),
    ("Q:/WI/XRayInspector/Data/LOT001/Reject_Epoxy/115.bmp", "Reject_Epoxy"),
]
for path, exp in checks:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"SKIP: {path}")
        continue
    clf = TraditionalCVClassifier()
    r, f = clf.classify_with_features(img)
    print(f"\n{Path(path).name} (exp={exp}) -> {r.label}")
    for s in ["top","bottom","left","right"]:
        g = f[f"epoxy_gap_px_{s}"]
        m = f[f"zone_median_{s}"]
        ef = f[f"zone_epoxy_frac_{s}"]
        flag = "X" if m < 180 and g < 12 else " "
        print(f"  {flag} {s}: gap={g:.0f}  zone_median={m:.0f}  epoxy_frac={ef:.2f}")
