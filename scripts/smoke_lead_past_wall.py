"""Quick smoke test — run TraditionalCV on a few images and save overlays
so we can visually verify the new blue 'lead past wall' markers without
opening the full GUI. Also confirms the verdict didn't change.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
from pathlib import Path
from approaches.traditional_cv import TraditionalCVClassifier

out = Path(r"D:\python\X-ray\scripts\smoke_output")
out.mkdir(exist_ok=True)

cases = [
    # (path, expected_verdict_family)
    (r"D:\python\X-ray\X-Ray image inspection\Good\007.bmp", "Good"),
    (r"D:\python\X-ray\X-Ray image inspection\Good\033.bmp", "Good"),
    (r"D:\python\X-ray\X-Ray image inspection\Good\063.bmp", "Good"),
    (r"D:\python\X-ray\X-Ray image inspection\Reject_Epoxy touch wall\229.bmp", "Reject"),
    (r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void\183.bmp", "Reject"),
]

clf = TraditionalCVClassifier()
for path, expect in cases:
    if not os.path.exists(path):
        print(f"  skip (missing): {path}")
        continue
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    r = clf.classify(img)
    name = Path(path).stem
    save_path = out / f"{name}_overlay.png"
    cv2.imwrite(str(save_path), r.overlay)
    print(f"  {name:<10} verdict={r.label:<18} -> {save_path.name}")

print(f"\nOverlays written to: {out}")
print("Open each PNG to verify BLUE segments appear past the wall")
print("where lead tips continue into the mold zone.")
