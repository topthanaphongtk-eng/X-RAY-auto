"""Batch verification of the _scan_side_multi epoxy aggregation rule.

Runs TraditionalCVClassifier against Good + Reject_Epoxy folders and
reports per-image gap_min + predicted label. Walls default to INNER_PAD
(auto-detect fallback) — mirrors running the app with no manual teach.
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
from collections import Counter

from approaches.traditional_cv import TraditionalCVClassifier


def load_gray(path: str):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return img


def run_one(clf: TraditionalCVClassifier, path: Path):
    img = load_gray(path)
    if img is None:
        return None
    r, feats = clf.classify_with_features(img)
    side_gaps = {s: feats.get(f"epoxy_gap_px_{s}", -1)
                 for s in ["top", "bottom", "left", "right"]}
    return {
        "file": str(path),
        "label": r.label,
        "conf": r.confidence,
        "gap_min": feats.get("epoxy_gap_px_min", -1),
        "sides": side_gaps,
    }


def run_folder(clf: TraditionalCVClassifier, folder: Path, expected: str,
               limit: int = None):
    files = sorted(folder.glob("*.bmp"))
    if limit:
        files = files[:limit]
    results = []
    counts = Counter()
    for p in files:
        r = run_one(clf, p)
        if r is None:
            continue
        counts[r["label"]] += 1
        results.append(r)
    total = len(results)
    correct = counts[expected]
    print(f"\n=== {folder.name} (expected={expected}) — {correct}/{total} correct ===")
    print(f"  distribution: {dict(counts)}")
    # Outliers: wrong label OR very-close gap to threshold
    wrong = [r for r in results if r["label"] != expected]
    if wrong:
        print(f"  wrong ({len(wrong)}):")
        for r in wrong[:25]:
            name = os.path.basename(r["file"])
            sides = ",".join(f"{s[0]}={v:.0f}" for s, v in r["sides"].items())
            print(f"    {name:<16} -> {r['label']:<16} gap_min={r['gap_min']:.1f}  {sides}")
    return results, counts


def main():
    clf = TraditionalCVClassifier()

    base = Path("Q:/WI/XRayInspector/Data")
    targets = []
    for lot in ["LOT001", "LOT002", "123"]:
        gdir = base / lot / "Good"
        edir = base / lot / "Reject_Epoxy"
        if gdir.exists():
            targets.append((gdir, "Good"))
        if edir.exists():
            targets.append((edir, "Reject_Epoxy"))

    # Also the specific 132.bmp the user flagged
    flagged = [
        ("Q:/WI/XRayInspector/Data/LOT001/Good/132.bmp", "Good"),
        ("Q:/WI/XRayInspector/Data/123/Good/132.bmp", "Good"),
    ]
    print("=== Flagged samples ===")
    for path, exp in flagged:
        p = Path(path)
        if p.exists():
            r = run_one(clf, p)
            if r:
                sides = ",".join(f"{s[0]}={v:.0f}" for s, v in r["sides"].items())
                status = "OK" if r["label"] == exp else "FAIL"
                print(f"  [{status}] {path}  -> {r['label']:<16} gap_min={r['gap_min']:.1f}  {sides}")

    total_correct = 0
    total_count = 0
    for folder, exp in targets:
        _, c = run_folder(clf, folder, exp, limit=None)
        total_correct += c[exp]
        total_count += sum(c.values())

    print(f"\n=== TOTAL: {total_correct}/{total_count} correct ===")


if __name__ == "__main__":
    main()
