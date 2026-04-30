"""Measure candidate void-calibration references on multiple folders.

For each image, report:
  die_p75    -- current reference (die-center p75)
  ring_p90   -- ring masked p90 (should represent lead brightness)
  ring_lead  -- median of ring pixels > 180 (lead-only, if any exist)
  bright_thr -- epoxy's `_bright_thresh` from FeatureExtractor
                (MUST not change when we only touch void calibration)

Purpose: confirm the two calibration paths are independent, and find a
ratio that works for both normal and dim lots.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import numpy as np
from pathlib import Path
from approaches.void_classifier import VoidClassifier
from approaches.traditional_cv import TraditionalCVClassifier


def candidates_for(img):
    v = VoidClassifier()
    pkg = v.roi_detector.extract_package(img)
    outer, inner = v.roi_detector.get_void_ring_coords()
    mask = v._build_ring_mask(pkg.shape, outer, inner)

    die = getattr(v.roi_detector, "detected_die_coords", None)
    if die is None:
        from config.settings import ROI_DIE_CENTER
        die = ROI_DIE_CENTER
    dr1, dr2, dc1, dc2 = die
    dr1 = max(0, dr1); dr2 = min(pkg.shape[0], dr2)
    dc1 = max(0, dc1); dc2 = min(pkg.shape[1], dc2)
    die_p75 = float(np.percentile(pkg[dr1:dr2, dc1:dc2], 75))

    ring_px = pkg[mask > 0]
    ring_p90 = float(np.percentile(ring_px, 90)) if ring_px.size else 0.0

    lead_pop = ring_px[ring_px > 180]
    ring_lead = float(np.median(lead_pop)) if lead_pop.size > 100 else -1.0

    # Independent check: epoxy classifier's bright_thresh
    t = TraditionalCVClassifier()
    _, f = t.classify_with_features(img)
    bright_thr = float(f.get("_bright_thresh", -1))

    return die_p75, ring_p90, ring_lead, bright_thr


def run_folder(folder, label, max_n=20):
    folder = Path(folder)
    if not folder.exists():
        print(f"  (missing: {folder})")
        return
    items = sorted(folder.glob("*.bmp"))[:max_n]
    print(f"\n=== {label} [{folder.name}] n={len(items)} ===")
    print(f"  {'file':<14} {'die_p75':>8} {'ring_p90':>9} {'ring_lead':>10} {'bright_thr':>11}")
    rows = []
    for p in items:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        d, rp90, rl, bt = candidates_for(img)
        rows.append((p.name, d, rp90, rl, bt))
        print(f"  {p.name:<14} {d:8.1f} {rp90:9.1f} {rl:10.1f} {bt:11.1f}")
    if rows:
        arr = np.array([(r[1], r[2], r[3], r[4]) for r in rows if r[3] > 0])
        if arr.size:
            d_m, rp_m, rl_m, bt_m = arr.mean(axis=0)
            print(f"  {'mean':<14} {d_m:8.1f} {rp_m:9.1f} {rl_m:10.1f} {bt_m:11.1f}")


base = Path("d:/python/X-ray/X-Ray image inspection")
run_folder(base / "Good", "NORMAL LOT (Good)", 12)
run_folder(base / "R264AAS1.1 CLCC-020", "DIM LOT (R264AAS1.1)", 12)
run_folder(base / "Reject_Epoxy touch wall", "REJECT_EPOXY", 10)
run_folder(base / "Reject_Seal void", "REJECT_VOID", 10)
