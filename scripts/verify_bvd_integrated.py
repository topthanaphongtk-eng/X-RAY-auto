"""Verify integrated VoidClassifier now matches the BVD-OR-gate target.
Should get 16/18 void + 5/176 Good false-reject."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
from pathlib import Path
from approaches.void_classifier import VoidClassifier


def run(folder, expect):
    clf = VoidClassifier()
    n_rej = n_good = 0
    miss = []
    rejected = []
    for p in sorted(Path(folder).glob("*.bmp")):
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        r = clf.classify(img)
        is_rej = r.label == "Reject_SealVoid"
        if is_rej:
            n_rej += 1; rejected.append(p.name)
        else: n_good += 1
        if expect == "reject" and not is_rej:
            miss.append(p.name)
        if expect == "good" and is_rej:
            miss.append((p.name, clf._last_features["bvd_max"],
                         clf._last_features["bvd_total"]))
    return n_rej, n_good, miss, rejected


void_dir = r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void"
good_dir = r"D:\python\X-ray\X-Ray image inspection\Good"

r, g, miss, _ = run(void_dir, "reject")
print(f"Reject_Seal void (18): REJECT={r}  GOOD={g}")
print(f"  Missed: {miss}")

r, g, miss, _ = run(good_dir, "good")
print(f"Good (176):            REJECT={r}  GOOD={g}")
print(f"  False-rejects:")
for item in miss:
    print(f"    {item}")
