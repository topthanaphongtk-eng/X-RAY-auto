"""Distribution of worst_score (and each signal) per folder."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import numpy as np
from pathlib import Path
from approaches.traditional_cv import TraditionalCVClassifier


def score_folder(folder, label, max_n=60):
    folder = Path(folder)
    if not folder.exists():
        return None
    items = sorted(folder.glob("*.bmp"))[:max_n]
    t = TraditionalCVClassifier()
    rows = []
    for p in items:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        _, f = t.classify_with_features(img)
        gap_min = f.get("epoxy_gap_px_min", 99)
        # Compute per-side score manually (replicate _score_side)
        worst = 0.0
        worst_side = ""
        worst_parts = None
        for side in ["top", "bottom", "left", "right"]:
            s, parts = t._score_side(f, side)
            if s > worst:
                worst = s
                worst_side = side
                worst_parts = parts
        rows.append((p.name, gap_min, worst, worst_side, worst_parts))
    # distribution
    scores = [r[2] for r in rows]
    gaps = [r[1] for r in rows]
    if not scores:
        return None
    pcts = np.percentile(scores, [10, 25, 50, 75, 90, 99])
    gap_pcts = np.percentile(gaps, [10, 25, 50, 75, 90, 99])
    print(f"\n=== {label} [{folder.name}] n={len(rows)} ===")
    print(f"  score: min={min(scores):.2f} p10={pcts[0]:.2f} p25={pcts[1]:.2f} "
          f"p50={pcts[2]:.2f} p75={pcts[3]:.2f} p90={pcts[4]:.2f} max={max(scores):.2f}")
    print(f"  gap:   min={min(gaps):.0f} p10={gap_pcts[0]:.0f} p25={gap_pcts[1]:.0f} "
          f"p50={gap_pcts[2]:.0f} p75={gap_pcts[3]:.0f} p90={gap_pcts[4]:.0f} max={max(gaps):.0f}")
    return rows


base = Path("d:/python/X-ray/X-Ray image inspection")
good_rows = score_folder(base / "Good", "GOOD")
r264_rows = score_folder(base / "R264AAS1.1 CLCC-020", "DIM (R264)")
ep_rows = score_folder(base / "Reject_Epoxy touch wall", "REJECT_EPOXY")
mar_rows = score_folder(base / "Reject_Marginal_Epoxy touch wall", "REJECT_MARGINAL")
void_rows = score_folder(base / "Reject_Seal void", "REJECT_VOID")

# Show the top 5 scores in Good and bottom 5 scores in Reject_Epoxy —
# the area where the threshold must sit.
print("\n--- Good top-5 scores (must stay BELOW threshold) ---")
for name, gap, s, side, parts in sorted(good_rows, key=lambda r: -r[2])[:10]:
    print(f"  s={s:.2f} gap={gap:.0f} {side} {name}  | zm={parts['zm']:.2f} nwm={parts['nwm']:.2f} ef={parts['ef']:.2f} sb={parts['sb']:.2f} tf={parts['tf']:.2f} z={parts['zeros']:.2f} g={parts['gap']:.2f}")

print("\n--- Reject_Epoxy bottom-10 scores (must ALL be above threshold to catch) ---")
for name, gap, s, side, parts in sorted(ep_rows, key=lambda r: r[2])[:10]:
    print(f"  s={s:.2f} gap={gap:.0f} {side} {name}  | zm={parts['zm']:.2f} nwm={parts['nwm']:.2f} ef={parts['ef']:.2f} sb={parts['sb']:.2f} tf={parts['tf']:.2f} z={parts['zeros']:.2f} g={parts['gap']:.2f}")

print("\n--- Reject_Marginal bottom-10 (to see if signals exist at all) ---")
for name, gap, s, side, parts in sorted(mar_rows, key=lambda r: r[2])[:10]:
    print(f"  s={s:.2f} gap={gap:.0f} {side} {name}  | zm={parts['zm']:.2f} nwm={parts['nwm']:.2f} ef={parts['ef']:.2f} sb={parts['sb']:.2f} tf={parts['tf']:.2f} z={parts['zeros']:.2f} g={parts['gap']:.2f}")

print("\n--- Reject_Void top-10 (should they really score as epoxy?) ---")
for name, gap, s, side, parts in sorted(void_rows, key=lambda r: -r[2])[:10]:
    print(f"  s={s:.2f} gap={gap:.0f} {side} {name}  | zm={parts['zm']:.2f} nwm={parts['nwm']:.2f} ef={parts['ef']:.2f} sb={parts['sb']:.2f} tf={parts['tf']:.2f} z={parts['zeros']:.2f} g={parts['gap']:.2f}")
