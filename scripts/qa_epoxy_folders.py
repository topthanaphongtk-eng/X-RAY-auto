"""QA: Epoxy classifier on all folders (independent of void)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
from pathlib import Path
from approaches.traditional_cv import TraditionalCVClassifier


def run_folder(folder, label, expected_epoxy):
    """expected_epoxy=True  -> Reject_Epoxy OR Reject_Marginal is a catch
       expected_epoxy=False -> Good is correct; Reject_* is a false reject"""
    folder = Path(folder)
    if not folder.exists():
        print(f"  (missing: {folder})")
        return
    items = sorted(folder.glob("*.bmp"))
    if not items:
        return
    t = TraditionalCVClassifier()
    good = epoxy_rej = marginal_rej = 0
    mismatches = []
    for p in items:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        r, _ = t.classify_with_features(img)
        if r.label == "Good":
            good += 1
            if expected_epoxy:
                mismatches.append((p.name, "Missed", r.explanation[:80]))
        elif r.label == "Reject_Epoxy":
            epoxy_rej += 1
            if not expected_epoxy:
                mismatches.append((p.name, "False Epoxy", r.explanation[:80]))
        elif r.label == "Reject_Marginal":
            marginal_rej += 1
            if not expected_epoxy:
                mismatches.append((p.name, "False Marginal", r.explanation[:80]))
    total = good + epoxy_rej + marginal_rej
    catch = epoxy_rej + marginal_rej
    verdict = "PASS"
    if expected_epoxy and good > total * 0.25:
        verdict = f"FAIL (miss {good}/{total})"
    if not expected_epoxy and epoxy_rej > total * 0.03:
        verdict = f"FAIL (false {epoxy_rej}/{total})"
    catch_pct = 100.0 * catch / total if total else 0
    print(f"\n{label}  [{folder.name}]")
    print(f"  n={total:3d}  Good={good:3d}  Epoxy={epoxy_rej:3d}  "
          f"Marginal={marginal_rej:3d}  (catch={catch_pct:.1f}%)  {verdict}")
    for name, why, expl in mismatches[:5]:
        print(f"   - {name}: {why}  | {expl}")
    if len(mismatches) > 5:
        print(f"   ... and {len(mismatches)-5} more")


base = Path("d:/python/X-ray/X-Ray image inspection")
print("=" * 65)
print("EPOXY CLASSIFIER QA (all folders)")
print("=" * 65)
run_folder(base / "Good", "Good (should NOT flag epoxy)", expected_epoxy=False)
run_folder(base / "R264AAS1.1 CLCC-020", "R264AAS1.1 dim (should NOT flag epoxy)", expected_epoxy=False)
run_folder(base / "Reject_Epoxy touch wall", "Reject_Epoxy (SHOULD flag)", expected_epoxy=True)
run_folder(base / "Reject_Marginal_Epoxy touch wall", "Reject_Marginal_Epoxy (SHOULD flag)", expected_epoxy=True)
run_folder(base / "Reject_Seal void", "Reject_Void (should NOT flag epoxy)", expected_epoxy=False)
