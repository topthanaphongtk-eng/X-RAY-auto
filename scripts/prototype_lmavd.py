"""Prototype of Lead-Masked Adaptive Void Detection (LMAVD).

Dry-run ONLY — does not modify VoidClassifier. Runs the proposed new
method on every image in a folder and prints per-file detection results
plus a catch-rate summary. Lets us see if the redesign is worth the
effort BEFORE touching production code.

Usage:
    python scripts/prototype_lmavd.py
        [--folder "X-Ray image inspection/Reject_Seal void"]
        [--expect reject|good]
"""
from __future__ import annotations
import os
import sys
import argparse
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from core.roi_detector import ROIDetector


# ------------------------------------------------------------------ tunables
# All numbers here are "prototype defaults" — the point of the test is to
# see whether the structural approach works, not final tuning. If the
# approach looks right we'll sweep these later.
LEAD_BRIGHT_RATIO = 0.90      # > this * bright_ref → lead pin
LOCAL_BG_SIGMA = 30           # pixels — local background blur
DARKNESS_DELTA = 20           # pixel must be darker than local bg by >= this
MIN_BLOB_AREA = 300

# Score weights + thresholds
W_AREA_MAX_HIGH = 1.0         # area_max ≥ 20000
W_AREA_TOT_HIGH = 0.6         # area_total ≥ 30000
W_CORNERS_3 = 0.4             # ≥ 3 of 4 corners hit
W_CORNERS_2 = 0.3             # ≥ 2 corners hit
W_COVERAGE_15 = 0.3           # coverage ≥ 15%
W_SIDES_3 = 0.4               # ≥ 3 sides have void

SCORE_REJECT = 1.0
SCORE_MARGINAL = 0.5

# Corner box size (square from the outer corner, inwards)
CORNER_BOX = 100
MIN_CORNER_AREA = 300
MIN_SIDE_AREA = 1000


# ------------------------------------------------------------------ helpers
def estimate_bright_ref(pkg: np.ndarray, ring_mask: np.ndarray) -> float:
    """Use die-center p75 as the lot-exposure reference (same as the
    production VoidClassifier). Falls back to 175 if no die detected.
    """
    from config.settings import ROI_DIE_CENTER
    dr1, dr2, dc1, dc2 = ROI_DIE_CENTER
    dr1 = max(0, dr1); dr2 = min(pkg.shape[0], dr2)
    dc1 = max(0, dc1); dc2 = min(pkg.shape[1], dc2)
    if dr2 > dr1 + 5 and dc2 > dc1 + 5:
        return float(np.percentile(pkg[dr1:dr2, dc1:dc2], 75))
    return 175.0


def build_ring_mask(shape, outer, inner):
    mask = np.zeros(shape, dtype=np.uint8)
    or1, or2, oc1, oc2 = outer
    ir1, ir2, ic1, ic2 = inner
    cv2.rectangle(mask, (oc1, or1), (oc2, or2), 255, -1)
    cv2.rectangle(mask, (ic1, ir1), (ic2, ir2), 0, -1)
    return mask


def build_side_masks(shape, outer, inner):
    """Return {top,bottom,left,right} binary masks (uint8 255) — strips of
    the ring along each edge, not overlapping corners intentionally; we
    handle corners separately.
    """
    h, w = shape
    or1, or2, oc1, oc2 = outer
    ir1, ir2, ic1, ic2 = inner
    sides = {}
    # Top band    : rows [or1..ir1]
    # Bottom band : rows [ir2..or2]
    # Left band   : cols [oc1..ic1]
    # Right band  : cols [ic2..oc2]
    m = np.zeros((h, w), np.uint8); m[or1:ir1, oc1:oc2] = 255
    sides["top"] = m
    m = np.zeros((h, w), np.uint8); m[ir2:or2, oc1:oc2] = 255
    sides["bottom"] = m
    m = np.zeros((h, w), np.uint8); m[or1:or2, oc1:ic1] = 255
    sides["left"] = m
    m = np.zeros((h, w), np.uint8); m[or1:or2, ic2:oc2] = 255
    sides["right"] = m
    return sides


def build_corner_masks(shape, outer):
    """4 squares anchored at each outer corner, size CORNER_BOX."""
    h, w = shape
    or1, or2, oc1, oc2 = outer
    L = CORNER_BOX
    corners = {}
    m = np.zeros((h, w), np.uint8)
    m[or1:or1 + L, oc1:oc1 + L] = 255
    corners["TL"] = m
    m = np.zeros((h, w), np.uint8)
    m[or1:or1 + L, oc2 - L:oc2] = 255
    corners["TR"] = m
    m = np.zeros((h, w), np.uint8)
    m[or2 - L:or2, oc1:oc1 + L] = 255
    corners["BL"] = m
    m = np.zeros((h, w), np.uint8)
    m[or2 - L:or2, oc2 - L:oc2] = 255
    corners["BR"] = m
    return corners


# ------------------------------------------------------------------ core
def lmavd(pkg: np.ndarray, outer, inner) -> dict:
    """Run LMAVD pipeline — return dict of features + verdict."""
    ring_mask = build_ring_mask(pkg.shape, outer, inner)
    bright_ref = estimate_bright_ref(pkg, ring_mask)

    # 1. Lead mask — bright pixels inside ring. Dilate so lead EDGES
    # (which are still brighter than voids but dimmer than lead centre)
    # also get excluded from the epoxy region.
    lead_thresh = bright_ref * LEAD_BRIGHT_RATIO
    lead_mask = ((pkg >= lead_thresh) & (ring_mask > 0)).astype(np.uint8) * 255
    lead_mask = cv2.dilate(
        lead_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    epoxy_mask = cv2.bitwise_and(ring_mask,
                                 cv2.bitwise_not(lead_mask))

    # 2. Local background = "expected epoxy intensity at each location",
    # computed ONLY from epoxy pixels so lead brightness doesn't inflate
    # the mean. Weighted Gaussian blur: numerator = blur(pkg * epoxy_mask),
    # denominator = blur(epoxy_mask). This gives a per-pixel average of
    # the nearby epoxy, ignoring leads entirely. Without this, every
    # epoxy pixel looks 30–40 levels darker than its (lead-inflated)
    # neighbourhood → every image is flagged.
    em = (epoxy_mask > 0).astype(np.float32)
    pkg_f = pkg.astype(np.float32) * em
    sum_blur = cv2.GaussianBlur(pkg_f, (0, 0), sigmaX=LOCAL_BG_SIGMA,
                                sigmaY=LOCAL_BG_SIGMA)
    wt_blur = cv2.GaussianBlur(em, (0, 0), sigmaX=LOCAL_BG_SIGMA,
                               sigmaY=LOCAL_BG_SIGMA)
    local_bg = sum_blur / np.maximum(wt_blur, 1e-3)

    # 3. Darkness = local_bg − pkg. Positive = darker than the epoxy
    # baseline around this pixel. We compare as float and clip to uint8
    # before thresholding so large subtractions don't wrap.
    darkness_f = local_bg - pkg.astype(np.float32)
    darkness = np.clip(darkness_f, 0, 255).astype(np.uint8)

    # 4. Void candidate = darkness ≥ DELTA AND inside epoxy_mask
    void_bin = ((darkness >= DARKNESS_DELTA) &
                (epoxy_mask > 0)).astype(np.uint8) * 255

    # 5. Clean up — small close to connect neighbours, small open to drop
    # single-pixel speckles.  Kernel sizes kept small so we DON'T fuse
    # voids from different corners.
    void_bin = cv2.morphologyEx(
        void_bin, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    void_bin = cv2.morphologyEx(
        void_bin, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    # 6. Connected components
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        void_bin, connectivity=8)
    blobs = []
    for lbl in range(1, n_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < MIN_BLOB_AREA:
            continue
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        blobs.append({"area": area, "x": x, "y": y, "w": w, "h": h,
                      "label": lbl})

    # 7. Features
    area_total = sum(b["area"] for b in blobs)
    area_max = max((b["area"] for b in blobs), default=0)

    # Corner hits — a corner counts if ANY blob has ≥ MIN_CORNER_AREA
    # px intersecting that corner mask.
    corner_masks = build_corner_masks(pkg.shape, outer)
    corners_hit = []
    for name, cmask in corner_masks.items():
        for b in blobs:
            # Blob pixels = labels == b.label
            blob_in_corner = int(
                ((labels == b["label"]) & (cmask > 0)).sum())
            if blob_in_corner >= MIN_CORNER_AREA:
                corners_hit.append(name)
                break

    # Side hits — a side counts if TOTAL void pixels on that side ≥ MIN_SIDE_AREA
    side_masks = build_side_masks(pkg.shape, outer, inner)
    sides_hit = []
    side_totals = {}
    for name, smask in side_masks.items():
        total = int(((void_bin > 0) & (smask > 0)).sum())
        side_totals[name] = total
        if total >= MIN_SIDE_AREA:
            sides_hit.append(name)

    epoxy_px = int((epoxy_mask > 0).sum())
    coverage = area_total / max(1, epoxy_px)

    # 8. Score
    score = 0.0
    reasons = []
    if area_max >= 20000:
        score += W_AREA_MAX_HIGH
        reasons.append(f"area_max={area_max}≥20000(+{W_AREA_MAX_HIGH})")
    if area_total >= 30000:
        score += W_AREA_TOT_HIGH
        reasons.append(f"area_total={area_total}≥30000(+{W_AREA_TOT_HIGH})")
    if len(corners_hit) >= 3:
        score += W_CORNERS_3
        reasons.append(f"corners={len(corners_hit)}≥3(+{W_CORNERS_3})")
    elif len(corners_hit) >= 2:
        score += W_CORNERS_2
        reasons.append(f"corners={len(corners_hit)}≥2(+{W_CORNERS_2})")
    if coverage >= 0.15:
        score += W_COVERAGE_15
        reasons.append(f"cov={coverage:.1%}≥15%(+{W_COVERAGE_15})")
    if len(sides_hit) >= 3:
        score += W_SIDES_3
        reasons.append(f"sides={len(sides_hit)}≥3(+{W_SIDES_3})")

    if score >= SCORE_REJECT:
        verdict = "Reject_SealVoid"
    elif score >= SCORE_MARGINAL:
        verdict = "Reject_Marginal"
    else:
        verdict = "Good"

    return {
        "verdict": verdict,
        "score": score,
        "reasons": reasons,
        "bright_ref": bright_ref,
        "area_total": area_total,
        "area_max": area_max,
        "blob_count": len(blobs),
        "corners_hit": corners_hit,
        "sides_hit": sides_hit,
        "side_totals": side_totals,
        "coverage": coverage,
        "epoxy_px": epoxy_px,
    }


# ------------------------------------------------------------------ runner
def run_folder(folder: str, expect: str):
    roi = ROIDetector()
    paths = sorted(Path(folder).glob("*.bmp"))
    caught = 0
    missed = []
    marginal = []
    print(f"\nFolder   : {folder}")
    print(f"Expect   : {expect}")
    print(f"Files    : {len(paths)}\n")
    print(f"{'file':<12} {'verdict':<18} {'score':>5} "
          f"{'max':>7} {'total':>7} {'cov':>5} "
          f"{'corners':<12} {'sides':<14}")
    print("-" * 100)

    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        pkg = roi.extract_package(img)
        outer, inner = roi.get_void_ring_coords()
        r = lmavd(pkg, outer, inner)

        is_reject = r["verdict"] == "Reject_SealVoid"
        is_marginal = r["verdict"] == "Reject_Marginal"
        if expect == "reject":
            ok = is_reject
            if is_marginal:
                marginal.append(p.name)
        else:
            ok = (not is_reject) and (not is_marginal)

        if ok:
            caught += 1
            mark = "OK"
        elif is_marginal and expect == "reject":
            caught += 0  # marginal is partial
            mark = "MARG"
        else:
            missed.append(p.name)
            mark = "MISS"

        corners_s = ",".join(r["corners_hit"]) or "-"
        sides_s = ",".join(r["sides_hit"]) or "-"
        print(f"{p.name:<12} {r['verdict']:<18} {r['score']:>5.2f} "
              f"{r['area_max']:>7d} {r['area_total']:>7d} "
              f"{r['coverage']:>5.1%} {corners_s:<12} {sides_s:<14} [{mark}]")

    total = len(paths)
    print("-" * 100)
    print(f"Caught     : {caught}/{total} ({caught/max(1,total):.0%})")
    if marginal:
        print(f"Marginal   : {len(marginal)} ({', '.join(marginal)})")
    if missed:
        print(f"Missed     : {len(missed)} ({', '.join(missed)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default=r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void")
    ap.add_argument("--expect", choices=["reject", "good"], default="reject")
    args = ap.parse_args()
    run_folder(args.folder, args.expect)


if __name__ == "__main__":
    main()
