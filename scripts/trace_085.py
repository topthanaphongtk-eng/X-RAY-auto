import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
from approaches.traditional_cv import TraditionalCVClassifier

for path in [
    "d:/python/X-ray/Data/LOT001/Reject_Epoxy/085.bmp",
    "Q:/WI/R264AAR1.1 CLCC-020/085.bmp",
]:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is not None:
        print(f"Loaded from {path}")
        break

for name, w in [
    ("TIGHT (90/410)", {"wall_top":90,"wall_bottom":410,"wall_left":90,"wall_right":410}),
    ("INNER_PAD (130/370)", None),
]:
    clf = TraditionalCVClassifier()
    if w:
        clf.roi_detector.set_manual_wall(w)
    r, f = clf.classify_with_features(img)
    die = clf.roi_detector.detected_die_coords
    wall = clf.roi_detector.detected_wall_coords
    print(f"\n=== {name} ===")
    print(f"Label: {r.label}  {r.explanation}")
    print(f"Die: {die}   Wall: {wall}")

    for side in ["top", "bottom", "left", "right"]:
        gap = f[f"epoxy_gap_px_{side}"]
        dets = f["_scan_line_details"][side]
        if not dets:
            continue
        # Compute bright_to_wall distance per line
        if side == "top":
            wall_pos = wall["wall_top"]
            b2w = [abs(d["bright_end"] - wall_pos) if d["bright_end"] >= 0 else -1 for d in dets]
        elif side == "bottom":
            wall_pos = wall["wall_bottom"]
            b2w = [abs(wall_pos - d["bright_end"]) if d["bright_end"] >= 0 else -1 for d in dets]
        elif side == "left":
            wall_pos = wall["wall_left"]
            b2w = [abs(d["bright_end"] - wall_pos) if d["bright_end"] >= 0 else -1 for d in dets]
        else:
            wall_pos = wall["wall_right"]
            b2w = [abs(wall_pos - d["bright_end"]) if d["bright_end"] >= 0 else -1 for d in dets]
        raw = [d["gap"] for d in dets]
        print(f"  {side}: final={gap:.0f}  wall={wall_pos}")
        print(f"    bright_width:   {raw}")
        print(f"    bright_to_wall: {b2w}")
