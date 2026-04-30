"""QA: run VoidClassifier on every folder, count Good/Reject_SealVoid.

Also double-check that epoxy's bright_thresh is stable (independent of void
calibration). If calibration "leaks" into epoxy scan, bright_thr would shift.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import numpy as np
from pathlib import Path
from approaches.void_classifier import VoidClassifier
from approaches.traditional_cv import TraditionalCVClassifier


def run_folder(folder, label, expected_void):
    folder = Path(folder)
    if not folder.exists():
        print(f"  (missing: {folder})")
        return None
    items = sorted(folder.glob("*.bmp"))
    if not items:
        return None
    v = VoidClassifier()
    t = TraditionalCVClassifier()
    good = rej = 0
    br_refs, bright_thrs = [], []
    mismatches = []
    for p in items:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        r = v.classify(img)
        _, f = t.classify_with_features(img)
        br_refs.append(v._bright_ref)
        bright_thrs.append(f["_bright_thresh"])
        if r.label == "Reject_SealVoid":
            rej += 1
            if not expected_void:
                mismatches.append((p.name, "False REJECT", v._bright_ref,
                                    v._dark_thresh_used,
                                    f["_bright_thresh"]))
        else:
            good += 1
            if expected_void:
                mismatches.append((p.name, "Missed VOID", v._bright_ref,
                                    v._dark_thresh_used,
                                    f["_bright_thresh"]))
    total = good + rej
    br_mean = np.mean(br_refs) if br_refs else 0
    bt_mean = np.mean(bright_thrs) if bright_thrs else 0
    bt_std = np.std(bright_thrs) if bright_thrs else 0
    verdict = "PASS"
    if expected_void and good > total * 0.1:
        verdict = "FAIL (misses)"
    if not expected_void and rej > total * 0.1:
        verdict = "FAIL (false rej)"
    print(f"\n{label}  [{folder.name}]")
    print(f"  n={total:3d}  Good={good:3d}  Reject_Void={rej:3d}  {verdict}")
    print(f"  bright_ref(void)={br_mean:5.1f}   bright_thr(epoxy)={bt_mean:5.1f} +/-{bt_std:.1f}")
    if mismatches[:5]:
        for name, why, br, dt, bt in mismatches[:5]:
            print(f"   - {name}: {why}  void_ref={br:.0f} dark_t={dt}  epoxy_thr={bt:.0f}")
        if len(mismatches) > 5:
            print(f"   ... and {len(mismatches)-5} more")
    return good, rej, total


base = Path("d:/python/X-ray/X-Ray image inspection")
print("=" * 65)
print("VOID CLASSIFIER QA (all folders)")
print("=" * 65)
run_folder(base / "Good", "Good (should NOT flag void)", expected_void=False)
run_folder(base / "R264AAS1.1 CLCC-020", "R264AAS1.1 dim lot (should NOT flag void)", expected_void=False)
run_folder(base / "Reject_Epoxy touch wall", "Reject_Epoxy (should NOT flag void)", expected_void=False)
run_folder(base / "Reject_Marginal_Epoxy touch wall", "Reject_Marginal (should NOT flag void)", expected_void=False)
run_folder(base / "Reject_Seal void", "Reject_Seal_void (SHOULD flag)", expected_void=True)
