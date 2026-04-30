"""Benchmark: production VoidClassifier  vs  prototype LMAVD  vs  LMAVD+A+B.

Catch rate on Reject_Seal void folder (higher=better) + false-alarm rate
on Good folder (lower=better). All methods at their default params.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
from pathlib import Path
from approaches.void_classifier import VoidClassifier
from core.roi_detector import ROIDetector
import scripts.prototype_lmavd as P


def run_baseline(folder, expect):
    clf = VoidClassifier()
    n_rej = n_good = 0
    miss = []
    for p in sorted(Path(folder).glob("*.bmp")):
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        r = clf.classify(img)
        if r.label == "Reject_SealVoid": n_rej += 1
        else: n_good += 1
        if expect == "reject" and r.label != "Reject_SealVoid":
            miss.append(p.name)
        if expect == "good" and r.label == "Reject_SealVoid":
            miss.append(p.name)
    return n_rej, n_good, miss


def run_lmavd(folder, expect, delta=15):
    P.DARKNESS_DELTA = delta
    roi = ROIDetector()
    n_rej = n_marg = n_good = 0
    miss = []
    for p in sorted(Path(folder).glob("*.bmp")):
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        pkg = roi.extract_package(img)
        outer, inner = roi.get_void_ring_coords()
        r = P.lmavd(pkg, outer, inner)
        v = r["verdict"]
        if v == "Reject_SealVoid": n_rej += 1
        elif v == "Reject_Marginal": n_marg += 1
        else: n_good += 1
        if expect == "reject" and v == "Good":
            miss.append(p.name)
        if expect == "good" and v == "Reject_SealVoid":
            miss.append(p.name)
    return n_rej, n_marg, n_good, miss


void_dir = r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void"
good_dir = r"D:\python\X-ray\X-Ray image inspection\Good"

print("=" * 70)
print("BASELINE — production VoidClassifier")
print("=" * 70)
br, bg, bm = run_baseline(void_dir, "reject")
print(f"  Reject_Seal void (18): {br} reject  {bg} good")
print(f"    Missed void: {bm}")
br2, bg2, bm2 = run_baseline(good_dir, "good")
print(f"  Good (176):            {br2} reject  {bg2} good")
print(f"    False rejects: {bm2[:10]}{'...' if len(bm2)>10 else ''}")

print()
print("=" * 70)
print("LMAVD prototype — DELTA=15")
print("=" * 70)
for d in [12, 15, 18]:
    pr, pm, pg, _ = run_lmavd(void_dir, "reject", d)
    gr, gm, gg, gfalse = run_lmavd(good_dir, "good", d)
    catch = pr + pm
    fa = gr
    print(f"  DELTA={d:2d}  void_catch={catch:2d}/18 "
          f"(R={pr} M={pm}) | good_false={fa:3d}/176  "
          f"(R={gr} M={gm} G={gg})")
    if d == 15:
        print(f"    False-positive Good files: {gfalse}")
