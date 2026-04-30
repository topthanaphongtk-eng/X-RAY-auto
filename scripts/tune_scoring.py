"""Design/tune a scoring-based reject rule that catches borderline cases."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
from pathlib import Path
from approaches.traditional_cv import TraditionalCVClassifier


def compute_score(f, side):
    """Return per-side epoxy score — higher = more suspicious."""
    gap = f.get(f"epoxy_gap_px_{side}", 99)
    zm = f.get(f"zone_median_{side}", 200.0)
    sb = f.get(f"zone_strong_bright_frac_{side}", 1.0)
    ef = f.get(f"zone_epoxy_frac_{side}", 0.0)
    nwm = f.get(f"zone_near_wall_median_{side}", 200.0)
    nwsb = f.get(f"zone_near_wall_strong_frac_{side}", 1.0)
    tf = f.get(f"tail_epoxy_frac_{side}", 0.0)

    dets = f.get("_scan_line_details", {}).get(side, [])
    inner = dets[2:-2] if len(dets) >= 7 else dets
    gaps = [d["gap"] for d in inner] if inner else []
    zeros = sum(1 for g in gaps if g == 0)
    touch = sum(1 for g in gaps if 0 <= g < 5)

    # Signals (each 0..~2, heavier where the physics is clearest)
    s_zm = max(0.0, (180 - zm) / 20)        # zm=180→0, 160→1, 140→2
    s_nwm = max(0.0, (190 - nwm) / 25)      # nwm=190→0, 165→1
    s_ef = max(0.0, (ef - 0.30) * 2.0)      # ef=0.30→0, 0.80→1.0
    s_sb = max(0.0, (0.60 - sb) * 1.5)      # sb=0.60→0, 0.20→0.6
    s_tf = tf * 1.5
    s_zeros = min(2.0, zeros * 0.6)          # 2 zeros → 1.2, 3 → 1.8
    s_gap = max(0.0, (6 - gap) * 0.3)        # gap=6→0, 0→1.8

    total = s_zm + s_nwm + s_ef + s_sb + s_tf + s_zeros + s_gap
    return total, {"zm": s_zm, "nwm": s_nwm, "ef": s_ef, "sb": s_sb,
                   "tf": s_tf, "zeros": s_zeros, "gap": s_gap}


def classify_side(f):
    """Return max score across 4 sides + which side."""
    best = (-1.0, None, None)
    for s in ["top", "bottom", "left", "right"]:
        score, parts = compute_score(f, s)
        if score > best[0]:
            best = (score, s, parts)
    return best


def run_folder(folder, expected):
    if not folder.exists():
        return
    scores = []
    for p in sorted(folder.glob("*.bmp"))[:50]:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        clf = TraditionalCVClassifier()
        clf.classify(img)
        f = clf._last_features
        s, side, parts = classify_side(f)
        scores.append((p.name, s, side, parts))
    # Sort by score
    scores.sort(key=lambda x: x[1], reverse=True)
    print(f"\n=== {expected} — {folder.name} top/bottom by score ===")
    for name, s, side, parts in scores[:10]:
        print(f"  {s:.2f} {side:7s} {name}  | zm={parts['zm']:.2f} nwm={parts['nwm']:.2f} ef={parts['ef']:.2f} sb={parts['sb']:.2f} tf={parts['tf']:.2f} z={parts['zeros']:.2f} g={parts['gap']:.2f}")
    if len(scores) > 10:
        print("  ...")
        for name, s, side, parts in scores[-5:]:
            print(f"  {s:.2f} {side:7s} {name}  | zm={parts['zm']:.2f} nwm={parts['nwm']:.2f} ef={parts['ef']:.2f} sb={parts['sb']:.2f} tf={parts['tf']:.2f} z={parts['zeros']:.2f} g={parts['gap']:.2f}")
    return scores


# Good vs Reject folders from user's local dataset
base = Path("d:/python/X-ray/X-Ray image inspection")
good = run_folder(base / "Good", "Good")
rej_e = run_folder(base / "Reject_Epoxy touch wall", "Reject_Epoxy")

# Compute ROC-like separation at thresholds
print("\n\n=== Threshold sweep ===")
print("thr | GoodRej/Total | RejAccept/Total")
for thr in [1.5, 1.8, 2.0, 2.2, 2.5, 2.8, 3.0]:
    gr = sum(1 for _, s, _, _ in good if s >= thr)
    rr = sum(1 for _, s, _, _ in rej_e if s >= thr)
    print(f"  {thr:.1f} | FR={gr}/{len(good)}  RejCatch={rr}/{len(rej_e)}")
