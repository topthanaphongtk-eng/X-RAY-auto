import cv2
import numpy as np
from approaches.base_classifier import BaseClassifier, ClassificationResult
from core.roi_detector import ROIDetector
from core.feature_extractor import FeatureExtractor
from config.settings import (
    SEAL_VOID_GLOBAL_MEAN_THRESHOLD, SEAL_VOID_SEAL_MEAN_THRESHOLD,
    SEAL_VOID_DARK_BLOB_THRESHOLD, SEAL_VOID_DARK_PIXEL_RATIO_THRESHOLD,
    EPOXY_GAP_DIE_RATIO_REJECT, EPOXY_GAP_DIE_RATIO_MARGINAL,
    EPOXY_DIE_MEAN_THRESHOLD, SEAL_VOID_DARK_PIXEL_INTENSITY,
)
from config.class_labels import LABEL_COLORS


class TraditionalCVClassifier(BaseClassifier):
    """Rule-based classification using thresholds on extracted features."""

    def __init__(self, thresholds: dict = None):
        self.roi_detector = ROIDetector()
        self.feature_extractor = FeatureExtractor()
        self.thresholds = thresholds or self._default_thresholds()

    def _default_thresholds(self) -> dict:
        return {
            "sv_global_mean": SEAL_VOID_GLOBAL_MEAN_THRESHOLD,
            "sv_seal_mean": SEAL_VOID_SEAL_MEAN_THRESHOLD,
            "sv_dark_blob": SEAL_VOID_DARK_BLOB_THRESHOLD,
            "sv_dark_ratio": SEAL_VOID_DARK_PIXEL_RATIO_THRESHOLD,
            "ep_ratio_reject": EPOXY_GAP_DIE_RATIO_REJECT,
            "ep_ratio_marginal": EPOXY_GAP_DIE_RATIO_MARGINAL,
            "ep_die_mean": EPOXY_DIE_MEAN_THRESHOLD,
            "sv_ring_mean": 142,       # ring zone mean < this = Seal Void (legacy, unused)
            "ep_gap_good": 3,          # gap >= 3px = Good (fallback rule)
            "ep_gap_marginal": 2,      # gap >= 2px = Marginal (fallback rule)
            # Score-based decision thresholds — PRIMARY rule. The scoring
            # rule fires before the gap fallback, so these numbers drive
            # almost every Detect/AutoRun decision. Exposed in the dict so
            # the AutoRun slider changes actually propagate here. Raised
            # 1.2→1.5 in Apr-2026 tuning — the 1.2 threshold was catching
            # borderline Good images on the 567-image LOT set.
            "ep_score_reject": 1.5,
            "ep_score_marginal": 0.95,
        }

    def get_name(self) -> str:
        return "Traditional CV"

    def classify(self, img: np.ndarray) -> ClassificationResult:
        pkg, regions = self.roi_detector.extract_package_and_regions(img)
        features = self.feature_extractor.extract_all(pkg, regions)
        label, confidence, explanation = self._apply_rules(features)
        overlay = self._generate_overlay(pkg, regions, features, label)
        probs = self._estimate_probabilities(features, label, confidence)
        # Store for visualization
        self._last_pkg = pkg
        self._last_regions = regions
        self._last_features = features
        return ClassificationResult(
            label=label,
            confidence=confidence,
            probabilities=probs,
            explanation=explanation,
            overlay=overlay,
        )

    def classify_with_features(self, img: np.ndarray) -> tuple:
        """Returns (ClassificationResult, features_dict)."""
        pkg, regions = self.roi_detector.extract_package_and_regions(img)
        features = self.feature_extractor.extract_all(pkg, regions)
        label, confidence, explanation = self._apply_rules(features)
        overlay = self._generate_overlay(pkg, regions, features, label)
        probs = self._estimate_probabilities(features, label, confidence)
        result = ClassificationResult(label, confidence, probs, explanation, overlay)
        return result, features

    def _score_side(self, f: dict, side: str) -> tuple:
        """Composite "epoxy reject" score for one side. Lot-exposure aware:
        each intensity-based signal is compared to the lot's adaptive bright
        threshold (f["_bright_thresh"]) so a dim lot (R264AAS1.1, lead ~190)
        isn't scored as "epoxy" just because zone_median reads lower than a
        normal-lot baseline. Fraction-based signals (ef, sb, tf, gap count)
        stay absolute because physics doesn't change with exposure.
        """
        gap = f.get(f"epoxy_gap_px_{side}", 99)
        zm = f.get(f"zone_median_{side}", 200.0)
        sb = f.get(f"zone_strong_bright_frac_{side}", 1.0)
        ef = f.get(f"zone_epoxy_frac_{side}", 0.0)
        nwm = f.get(f"zone_near_wall_median_{side}", 200.0)
        tf = f.get(f"tail_epoxy_frac_{side}", 0.0)
        dets = f.get("_scan_line_details", {}).get(side, [])
        inner = dets[2:-2] if len(dets) >= 7 else dets
        gaps = [d["gap"] for d in inner] if inner else []
        zeros = sum(1 for g in gaps if g == 0)

        # Lot-exposure baseline. When `_bright_thresh` is low (dim lot), the
        # "dim zone" thresholds move with it so a lot-typical intensity
        # scores 0, not 1.
        bright_ref = f.get("_bright_thresh", 200.0)
        lead_ref = bright_ref + 20        # lead peak ~20 above scan thresh
        epoxy_mid = bright_ref - 20        # midpoint of epoxy grey for lot

        s_zm = max(0.0, (epoxy_mid - zm) / 20)   # zm below lot-epoxy mid
        s_nwm = max(0.0, (lead_ref - 20 - nwm) / 25)  # nwm below lot-lead
        s_ef = max(0.0, (ef - 0.30) * 2.0)    # epoxy grey fraction
        s_sb = max(0.0, (0.60 - sb) * 1.5)    # few strong-bright pixels
        s_tf = tf * 1.5                        # epoxy between lead & wall
        s_zeros = min(2.0, zeros * 0.6)        # dead columns
        s_gap = max(0.0, (6 - gap) * 0.3)      # narrow bright band
        total = s_zm + s_nwm + s_ef + s_sb + s_tf + s_zeros + s_gap
        return total, {"zm": s_zm, "nwm": s_nwm, "ef": s_ef,
                       "sb": s_sb, "tf": s_tf, "zeros": s_zeros, "gap": s_gap}

    def _apply_rules(self, f: dict) -> tuple:
        t = self.thresholds
        gap_min = f.get("epoxy_gap_px_min", 0)
        ep_good = t.get("ep_gap_good", 7)
        ep_marginal = t.get("ep_gap_marginal", 5)

        # Composite scoring — see _score_side. Thresholds read from the
        # classifier's threshold dict so AutoRun sliders propagate.
        # Tuning reference (from analyze_epoxy_scores.py):
        #   Good p90=0.95, max=1.09      → REJECT must be > 1.09
        #   Marginal p50=0.55, p90=1.16  → MARGINAL tier fills 0.9-1.2
        #   Epoxy p25=1.25, p50=1.51     → REJECT at 1.2 catches 75%+
        SCORE_REJECT = float(t.get("ep_score_reject", 1.2))
        SCORE_MARGINAL = float(t.get("ep_score_marginal", 0.95))
        worst_score = 0.0
        worst_side = None
        worst_parts = None
        for side in ["top", "bottom", "left", "right"]:
            score, parts = self._score_side(f, side)
            if score > worst_score:
                worst_score = score
                worst_side = side
                worst_parts = parts

        # "Hard" discriminators — signals that can ONLY fire when epoxy
        # physically reaches the wall:
        #   zeros — ≥2 scan columns found NO bright (epoxy covering pins)
        #   tf    — tail between last bright pixel and wall is epoxy-grey
        #   nwm   — near-wall zone median is dim (epoxy occupying the
        #           outer 40 % of the die↔wall gap, where lead should be)
        # Zone signals (zm/ef/sb) and `s_gap` (short bright band) are
        # CORRELATED signals — they fire on dim-package-body samples too.
        # 007.bmp bottom: gap=4 (short lead tip) + zm=0.83 + sb=0.45 got
        # score=1.88 despite nwm=220 (bright lead at wall, no touching).
        # s_gap excluded from hard-signal because "short bright band"
        # just means user's wall is past the lead tip end, not touching.
        hard_signal = 0.0
        if worst_parts is not None:
            hard_signal = (worst_parts.get("zeros", 0) +
                           worst_parts.get("tf", 0) +
                           worst_parts.get("nwm", 0))

        # LEAD-AT-WALL OVERRIDE — bypass zone-signal rejection when ALL
        # four sides show lead pins clearly dominating the near-wall
        # strip (strong-bright fraction ≥ 0.80). Measured distribution:
        #   Good        near-wall strong_frac min: p10=0.81, p50=0.87
        #   Reject_Epoxy                          : p10=0.52, p50=0.65
        # Threshold 0.80 separates them cleanly on the user's dataset.
        # Only `zeros` (dead scan columns, localized pin-cover) or `tf`
        # (tail epoxy) override this — they fire on single-column
        # intrusions even when 4-side median still reads lead-dominant.
        sides_strong = [f.get(f"zone_near_wall_strong_frac_{s}", 0.0)
                        for s in ["top", "bottom", "left", "right"]]
        lead_dominates_all = all(v >= 0.80 for v in sides_strong)
        strong_touching = 0.0
        if worst_parts is not None:
            strong_touching = (worst_parts.get("zeros", 0) +
                               worst_parts.get("tf", 0))
        if (lead_dominates_all and strong_touching < 0.3
                and worst_parts is not None):
            conf = 0.80
            sf_summary = "/".join(f"{v:.2f}" for v in sides_strong)
            return ("Good", conf,
                    f"Good: lead dominates wall "
                    f"(strong_frac T/B/L/R={sf_summary}>=0.80)")

        # Primary Reject — require BOTH a high score AND a hard signal
        # so pure zone-dimness doesn't auto-reject a sample where lead
        # is physically visible at the wall. Very high scores (≥ 2 × the
        # reject threshold) bypass the hard-signal gate because those
        # samples are unambiguously defective regardless.
        very_strong = worst_score >= SCORE_REJECT * 2.0
        if (worst_score >= SCORE_REJECT and worst_parts is not None
                and (hard_signal >= 0.3 or very_strong)):
            conf = min(0.95, 0.55 + (worst_score - SCORE_REJECT) * 0.2)
            top3 = sorted(worst_parts.items(), key=lambda kv: -kv[1])[:3]
            sig_txt = ", ".join(f"{k}={v:.2f}" for k, v in top3)
            return ("Reject_Epoxy", conf,
                    f"Epoxy on {worst_side}: score={worst_score:.2f}"
                    f">={SCORE_REJECT:.2f} ({sig_txt})")

        # Demote-to-Marginal path — high score but NO hard signal. This
        # happens when a zone looks dim (zm/ef fire) but there's no
        # near-wall or scan-column evidence of actual touching. Flag for
        # human review rather than autoreject.
        if (worst_score >= SCORE_REJECT and worst_parts is not None
                and hard_signal < 0.3):
            conf = min(0.65, 0.4 + (worst_score - SCORE_REJECT) * 0.15)
            top3 = sorted(worst_parts.items(), key=lambda kv: -kv[1])[:3]
            sig_txt = ", ".join(f"{k}={v:.2f}" for k, v in top3)
            return ("Reject_Marginal", conf,
                    f"Marginal on {worst_side}: score={worst_score:.2f} "
                    f"soft-only ({sig_txt})")

        # Marginal tier — lower score bracket. Still needs hard signal
        # confirmation so dim-lot samples don't cascade into marginal.
        if (worst_score >= SCORE_MARGINAL and worst_parts is not None
                and hard_signal >= 0.3):
            conf = min(0.7, 0.45 + (worst_score - SCORE_MARGINAL) * 0.3)
            top3 = sorted(worst_parts.items(), key=lambda kv: -kv[1])[:3]
            sig_txt = ", ".join(f"{k}={v:.2f}" for k, v in top3)
            return ("Reject_Marginal", conf,
                    f"Marginal on {worst_side}: score={worst_score:.2f} "
                    f"({sig_txt})")

        # Gap-width fallback for the clearly-touching cases where bright
        # band is narrower than user's marginal threshold. Tight-wall
        # guard: when the user's wall is right at the lead tip (scan
        # window < ep_good px), the scan can't measure clearance — trust
        # the zone/scoring verdict that already cleared the image.
        per_side_gaps = [f.get(f"epoxy_gap_px_{s}", 99)
                          for s in ["top", "bottom", "left", "right"]]
        min_gap_actual = min(per_side_gaps) if per_side_gaps else gap_min
        # If ALL sides have very short scan windows, gap values are just
        # the scan_range — not a real clearance measurement. Don't reject
        # on gap in that case.
        all_tight_wall = all(g <= ep_good for g in per_side_gaps)
        if all_tight_wall and worst_score < SCORE_REJECT * 0.7:
            conf = 0.7
            return ("Good", conf,
                    f"Good: tight user wall (min gap={min_gap_actual:.0f}px "
                    f"= scan range), zone clean (score={worst_score:.2f})")

        if gap_min < ep_marginal:
            conf = min(0.95, 0.5 + (ep_marginal - gap_min) / 10)
            return ("Reject_Epoxy", conf,
                    f"Epoxy touch wall: gap={gap_min:.0f}px < {ep_marginal}px")
        if gap_min < ep_good:
            conf = 0.4 + (ep_good - gap_min) / max(1, ep_good - ep_marginal) * 0.3
            conf = min(0.7, max(0.3, conf))
            return ("Reject_Marginal", conf,
                    f"Marginal: gap={gap_min:.0f}px in [{ep_marginal}, {ep_good})px")

        conf = min(0.95, 0.6 + (gap_min - ep_good) / 15)
        conf = max(0.6, conf)
        return ("Good", conf,
                f"Good: gap={gap_min:.0f}px >= {ep_good}px | "
                f"worst_score={worst_score:.2f}@{worst_side}<{SCORE_REJECT:.2f}")

    def _estimate_probabilities(self, f: dict, label: str, conf: float) -> dict:
        probs = {"Good": 0.0, "Reject_Epoxy": 0.0,
                 "Reject_Marginal": 0.0, "Reject_SealVoid": 0.0}
        probs[label] = conf
        remaining = 1.0 - conf
        others = [k for k in probs if k != label]
        for k in others:
            probs[k] = remaining / len(others)
        return probs

    def _generate_overlay(self, pkg: np.ndarray, regions: dict,
                          features: dict, label: str) -> np.ndarray:
        """Generate overlay showing die, wall, gap focus areas, and dark% per side."""
        overlay = cv2.cvtColor(pkg, cv2.COLOR_GRAY2BGR)
        label_color = LABEL_COLORS.get(label, (255, 255, 255))

        die_coords = self.roi_detector.detected_die_coords
        wall = self.roi_detector.detected_wall_coords

        if die_coords and wall:
            dr1, dr2, dc1, dc2 = die_coords
            wt, wb = wall["wall_top"], wall["wall_bottom"]
            wl, wr = wall["wall_left"], wall["wall_right"]
            die_ang = getattr(self.roi_detector, "detected_die_angle", 0.0)

            # 1) Wall — cyan (moved from yellow to avoid collision with Void
            # Zone outer/inner rectangles in the composite single-canvas view).
            cv2.rectangle(overlay, (wl, wt), (wr, wb), (255, 255, 0), 1)
            cv2.putText(overlay, "Wall", (wl + 2, wt - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 0), 1)

            # 2) Die — orange (axis-aligned in rotated pkg frame)
            cv2.rectangle(overlay, (dc1, dr1), (dc2, dr2), (0, 140, 255), 1)
            tag = f"Die ({die_ang:+.1f}\u00b0)" if abs(die_ang) >= 0.3 else "Die"
            cv2.putText(overlay, tag, (dc1 + 2, dr1 - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 140, 255), 1)

            # 2.5) Regional red tint — paints only pixels that are CLEARLY
            # epoxy (below the hysteresis low threshold by ~15). DAP fringe
            # (180–200) is NOT painted so the tint no longer floods Good
            # samples. This visualizes the areas driving the decision rule.
            ps = pkg.shape[0]
            bright_ref = features.get("_bright_thresh", 200)
            epoxy_paint_thresh = max(bright_ref - 60, 140)
            gap_regions = [
                (wt, dr1, dc1, dc2),
                (dr2, wb, dc1, dc2),
                (dr1, dr2, wl, dc1),
                (dr1, dr2, dc2, wr),
            ]
            for gr1, gr2, gc1, gc2 in gap_regions:
                gr1, gr2 = max(0, gr1), min(ps, gr2)
                gc1, gc2 = max(0, gc1), min(ps, gc2)
                if gr2 <= gr1 + 2 or gc2 <= gc1 + 2:
                    continue
                strip = pkg[gr1:gr2, gc1:gc2]
                dark_mask = (strip < epoxy_paint_thresh).astype(np.uint8)
                if dark_mask.sum() > 0:
                    tint = np.zeros((gr2 - gr1, gc2 - gc1, 3), dtype=np.uint8)
                    tint[dark_mask > 0] = [0, 0, 200]
                    region = overlay[gr1:gr2, gc1:gc2]
                    mask3 = np.stack([dark_mask] * 3, axis=-1)
                    overlay[gr1:gr2, gc1:gc2] = np.where(
                        mask3 > 0,
                        cv2.addWeighted(tint, 0.30, region, 0.70, 0),
                        region)

            # 3) Visualize gap scan per side
            ep_good = self.thresholds.get("ep_gap_good", 7)
            ep_mar = self.thresholds.get("ep_gap_marginal", 5)
            ps = pkg.shape[0]
            skip = 10
            bright = 215
            mid_c = (dc1 + dc2) // 2
            mid_r = (dr1 + dr2) // 2

            # 3) Draw multi-line gap scan
            line_details = features.get("_scan_line_details", {})

            # Inner positions (non-extreme) drive the reported gap. Mark them
            # prominently; drop the 2 extreme die-corner lines on each side
            # to a thinner stroke so the user can see they're informational.
            n_total = len(line_details.get("top", [])) or 17
            extreme_idx = set(range(2)) | set(range(max(0, n_total - 2), n_total))

            for side in ["top", "bottom", "left", "right"]:
                # ALWAYS show the feature value — this is the number the
                # scoring rule actually used. Previously on Reject we
                # showed min(inner_gaps) which is the bright band width,
                # giving e.g. "17 px" on top while the scan internally
                # returned 0 (touching rule fired). Users rightfully
                # questioned why a 17-px-labelled side got flagged. The
                # overlay must report the same number the decision uses.
                gap_px = features.get(f"epoxy_gap_px_{side}", 0)
                details = line_details.get(side, [])

                if gap_px >= ep_good:
                    sc = (0, 200, 0)
                elif gap_px >= ep_mar:
                    sc = (0, 200, 200)
                else:
                    sc = (0, 0, 255)

                for idx, d in enumerate(details):
                    lg = d["gap"]
                    bs = d["bright_start"]
                    be = d["bright_end"]
                    pos = d["pos"]
                    is_extreme = idx in extreme_idx
                    stroke = 1 if is_extreme else 2
                    dot_r = 2 if is_extreme else 3

                    # a = die edge, w = wall edge (in scan direction)
                    if side == "top":
                        a = (pos, dr1)
                        w = (pos, max(wt, 0))
                    elif side == "bottom":
                        a = (pos, dr2)
                        w = (pos, min(wb, ps - 1))
                    elif side == "left":
                        a = (dc1, pos)
                        w = (max(wl, 0), pos)
                    else:
                        a = (dc2, pos)
                        w = (min(wr, ps - 1), pos)

                    green = (0, 200, 0)
                    red = (0, 0, 220)
                    grey = (80, 80, 80)

                    if bs >= 0 and be >= 0 and lg > 0:
                        # GREEN segment = bright lead/DAP band (bs→be).
                        if side in ("top", "bottom"):
                            bright_a = (pos, bs)
                            bright_b = (pos, be)
                        else:
                            bright_a = (bs, pos)
                            bright_b = (be, pos)
                        cv2.line(overlay, bright_a, bright_b, green, stroke)
                        cv2.circle(overlay, bright_a, dot_r, green, -1)
                        cv2.circle(overlay, bright_b, dot_r, green, -1)
                        # RED segment = epoxy region, from bright band END to
                        # the wall. Makes the lead-vs-epoxy boundary obvious.
                        cv2.line(overlay, bright_b, w, red, stroke)
                        cv2.circle(overlay, w, dot_r, red, -1)
                        # GREY segment = die-edge shadow (die edge → bright start)
                        cv2.line(overlay, a, bright_a, grey, 1)
                    else:
                        # No bright found — entire scan is red (epoxy touching).
                        cv2.line(overlay, a, w, red, stroke)
                        cv2.circle(overlay, a, dot_r, red, -1)
                        cv2.circle(overlay, w, dot_r, red, -1)

                # Min gap label — larger font + padded background so the number
                # is readable on top of the scan overlay.
                txt = f"{gap_px:.0f}px"
                font = cv2.FONT_HERSHEY_SIMPLEX
                fscale, fthick = 0.55, 2
                (tw, th), _ = cv2.getTextSize(txt, font, fscale, fthick)
                pad = 3
                if side == "top":
                    tx, ty = mid_c + 12, max(dr1 - 28, th + pad)
                elif side == "bottom":
                    tx, ty = mid_c + 12, min(dr2 + th + 28, ps - pad)
                elif side == "left":
                    tx, ty = max(pad, dc1 - tw - 18), mid_r - 10
                else:
                    tx, ty = min(dc2 + 18, ps - tw - pad), mid_r - 10
                cv2.rectangle(overlay,
                               (tx - pad, ty - th - pad),
                               (tx + tw + pad, ty + pad),
                               (0, 0, 0), -1)
                cv2.putText(overlay, txt, (tx, ty), font, fscale, sc, fthick)

        # Text info — header label + overall minimum gap + version marker
        cv2.putText(overlay, f"{label}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, label_color, 2)
        # Show the feature value the decision rule actually used — no
        # reshuffle for Reject. Prior code replaced gap_min with
        # min(inner_gaps) on Reject which made the displayed number
        # diverge from what scoring used (e.g. shown 17 px while feature
        # was 0). Honest display > pretty display.
        gap_min = features.get('epoxy_gap_px_min', 0)
        cv2.putText(overlay, f"gap_min={gap_min:.0f}px", (10, 46),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        # Legend — compact
        y = pkg.shape[0] - 8
        cv2.putText(overlay, "Wall", (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.25, (255, 255, 0), 1)
        cv2.putText(overlay, "Die", (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.25, (0, 140, 255), 1)
        cv2.putText(overlay, "Gap", (70, y), cv2.FONT_HERSHEY_SIMPLEX, 0.25, (0, 200, 0), 1)

        return overlay

    def _draw_epoxy_front(self, overlay, pkg, die_coords, olm, ps):
        """Highlight epoxy inside wall only.
        Scan between wall and die. Red = epoxy, Green = epoxy front line.
        """
        dr1, dr2, dc1, dc2 = die_coords
        wall = self.roi_detector.detected_wall_coords
        if not wall:
            return
        wt, wb = wall["wall_top"], wall["wall_bottom"]
        wl, wr = wall["wall_left"], wall["wall_right"]
        epoxy_thresh = 180

        # Top: wall_top → die_top (inside wall, toward die)
        r_start, r_end = wt, dr1
        if r_end > r_start + 2:
            epoxy_front_r = r_start
            for r in range(r_start, r_end):
                strip = pkg[r, dc1:dc2]
                if strip.size > 0 and np.mean(strip < epoxy_thresh) > 0.25:
                    cv2.line(overlay, (dc1, r), (dc2, r), (0, 0, 200), 1)
                    epoxy_front_r = r
            if epoxy_front_r > r_start:
                cv2.line(overlay, (dc1, epoxy_front_r), (dc2, epoxy_front_r), (0, 255, 0), 2)

        # Bottom: die_bottom → wall_bottom
        r_start, r_end = dr2, wb
        if r_end > r_start + 2:
            epoxy_front_r = r_end
            for r in range(r_end - 1, r_start - 1, -1):
                strip = pkg[r, dc1:dc2]
                if strip.size > 0 and np.mean(strip < epoxy_thresh) > 0.25:
                    cv2.line(overlay, (dc1, r), (dc2, r), (0, 0, 200), 1)
                    epoxy_front_r = r
            if epoxy_front_r < r_end:
                cv2.line(overlay, (dc1, epoxy_front_r), (dc2, epoxy_front_r), (0, 255, 0), 2)

        # Left: wall_left → die_left
        c_start, c_end = wl, dc1
        if c_end > c_start + 2:
            epoxy_front_c = c_start
            for c in range(c_start, c_end):
                strip = pkg[dr1:dr2, c]
                if strip.size > 0 and np.mean(strip < epoxy_thresh) > 0.25:
                    cv2.line(overlay, (c, dr1), (c, dr2), (0, 0, 200), 1)
                    epoxy_front_c = c
            if epoxy_front_c > c_start:
                cv2.line(overlay, (epoxy_front_c, dr1), (epoxy_front_c, dr2), (0, 255, 0), 2)

        # Right: die_right → wall_right
        c_start, c_end = dc2, wr
        if c_end > c_start + 2:
            epoxy_front_c = c_end
            for c in range(c_end - 1, c_start - 1, -1):
                strip = pkg[dr1:dr2, c]
                if strip.size > 0 and np.mean(strip < epoxy_thresh) > 0.25:
                    cv2.line(overlay, (c, dr1), (c, dr2), (0, 0, 200), 1)
                    epoxy_front_c = c
            if epoxy_front_c < c_end:
                cv2.line(overlay, (epoxy_front_c, dr1), (epoxy_front_c, dr2), (0, 255, 0), 2)

    def set_thresholds(self, thresholds: dict):
        self.thresholds.update(thresholds)
