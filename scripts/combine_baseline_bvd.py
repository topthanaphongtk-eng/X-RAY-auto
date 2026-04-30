"""OR-gate: baseline_reject OR bvd_reject. Best-of-both.

Also tests position filter (blobs must be near corners) to reduce FP.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from pathlib import Path
from approaches.void_classifier import VoidClassifier
from core.roi_detector import ROIDetector
import scripts.prototype_bright_void as P


def bvd_with_shape(pkg, outer, inner,
                   delta=30, min_area=300, max_rej=500, tot_rej=1500,
                   max_aspect=3.0, min_fill=0.40, corner_only=False,
                   corner_box=150):
    P.DELTA = delta
    P.MIN_BLOB_AREA = min_area
    r = P.bvd(pkg, outer, inner)

    or1, or2, oc1, oc2 = outer
    cboxes = {
        "TL": (or1, or1 + corner_box, oc1, oc1 + corner_box),
        "TR": (or1, or1 + corner_box, oc2 - corner_box, oc2),
        "BL": (or2 - corner_box, or2, oc1, oc1 + corner_box),
        "BR": (or2 - corner_box, or2, oc2 - corner_box, oc2),
    }

    kept = []
    for b in r["blobs"]:
        w, h = b["w"], b["h"]
        aspect = max(w, h) / max(1, min(w, h))
        fill = b["area"] / max(1, w * h)
        if aspect > max_aspect or fill < min_fill:
            continue
        if corner_only:
            cx, cy = b["x"] + w // 2, b["y"] + h // 2
            in_corner = False
            for (r1, r2, c1, c2) in cboxes.values():
                if r1 <= cy < r2 and c1 <= cx < c2:
                    in_corner = True
                    break
            if not in_corner:
                continue
        kept.append(b)

    area_total = sum(b["area"] for b in kept)
    area_max = max((b["area"] for b in kept), default=0)
    is_rej = area_max >= max_rej or area_total >= tot_rej
    return is_rej, area_max, area_total, len(kept)


def run(folder, expect, corner_only=False):
    clf = VoidClassifier()
    roi = clf.roi_detector
    n_rej = n_good = 0
    missed_base = []
    missed_bvd = []
    missed_final = []
    fp_bvd_only = []     # Good but BVD flags
    fp_final = []        # Good but final-OR flags
    b_catch = bvd_catch = final_catch = 0
    for p in sorted(Path(folder).glob("*.bmp")):
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        r_base = clf.classify(img)
        base_rej = r_base.label == "Reject_SealVoid"

        pkg = clf._last_pkg
        outer, inner = roi.get_void_ring_coords()
        bvd_rej, amx, atot, bc = bvd_with_shape(
            pkg, outer, inner, corner_only=corner_only)

        final_rej = base_rej or bvd_rej
        if expect == "reject":
            if base_rej: b_catch += 1
            if bvd_rej: bvd_catch += 1
            if final_rej: final_catch += 1
            if not base_rej: missed_base.append(p.name)
            if not bvd_rej: missed_bvd.append(p.name)
            if not final_rej: missed_final.append(p.name)
        else:
            if base_rej: b_catch += 1
            if bvd_rej: bvd_catch += 1
            if final_rej: final_catch += 1
            if bvd_rej and not base_rej:
                fp_bvd_only.append((p.name, amx, atot, bc))
            if final_rej:
                fp_final.append((p.name, amx, atot, bc))

        if final_rej: n_rej += 1
        else: n_good += 1
    return {
        "n_rej": n_rej, "n_good": n_good,
        "base_catch": b_catch, "bvd_catch": bvd_catch,
        "final_catch": final_catch,
        "missed_base": missed_base,
        "missed_bvd": missed_bvd,
        "missed_final": missed_final,
        "fp_bvd_only": fp_bvd_only,
        "fp_final": fp_final,
    }


void_dir = r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void"
good_dir = r"D:\python\X-ray\X-Ray image inspection\Good"

for co in [False, True]:
    lab = "CORNER-ONLY" if co else "ANYWHERE-IN-RING"
    print(f"\n=== BVD blob position filter: {lab} ===")
    rv = run(void_dir, "reject", corner_only=co)
    rg = run(good_dir, "good", corner_only=co)
    print(f"VOID (18):  base={rv['base_catch']:2d}  "
          f"bvd={rv['bvd_catch']:2d}  OR={rv['final_catch']:2d}")
    print(f"  baseline missed: {rv['missed_base']}")
    print(f"  BVD      missed: {rv['missed_bvd']}")
    print(f"  OR       missed: {rv['missed_final']}")
    print(f"GOOD (176): base_FP={rg['base_catch']:3d}  "
          f"bvd_FP={rg['bvd_catch']:3d}  OR_FP={rg['final_catch']:3d}")
    print(f"  FP files (OR): ")
    for name, amx, atot, bc in rg["fp_final"]:
        print(f"    {name:<14} max={amx:5d}  total={atot:6d}  blobs={bc}")
