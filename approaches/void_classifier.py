import cv2
import numpy as np

from approaches.base_classifier import BaseClassifier, ClassificationResult
from core.roi_detector import ROIDetector
from config.class_labels import LABEL_COLORS


class VoidClassifier(BaseClassifier):
    """Seal-void detection — dual-path dark-blob + bright-void analysis.

    Two independent pipelines in the ring zone, OR'd into the final verdict:

    1. DARK-BLOB path (legacy): voids that FUSE with lead shadows appear
       as wide dark masses. Two thresholds (primary 0.80x bright_ref,
       deep 0.69x) catch different severities. Reject when the blob
       area ≥ 40000 (primary) or ≥ 8500 (deep) px².

    2. BVD (Bright-Void Detection): air gaps in mold compound are LESS
       dense than the mold → X-rays pass more → **BRIGHTER** than the
       mold baseline on the detector. Looks for pixels > mold_base + 30
       after masking out saturated lead tips, filters by shape
       (aspect ≤ 3, fill ≥ 0.40) to distinguish from linear lead
       reflections. Reject when max bright blob ≥ 500 or sum ≥ 1500 px².

    Background: from the Reject_Seal void + Good benchmark, dark-only
    path catches 13/18 voids with 0/176 false rejects; adding BVD in OR
    catches 16/18 voids with 5/176 false rejects (borderline cases).
    """

    def __init__(self, thresholds: dict = None):
        self.roi_detector = ROIDetector()
        self.thresholds = thresholds or self._default_thresholds()
        # BVD diagnostics — populated on every classify() call.
        self._bvd_mold_base = 0.0
        self._bvd_blobs: list = []
        self._bvd_max = 0.0
        self._bvd_total = 0.0

    def _default_thresholds(self) -> dict:
        return {
            "void_dark_thresh": 140,
            "void_close_kernel": 15,
            # Tuned after contourArea→connected-components area fix.
            # Old 25000/7000 was on inflated areas (donut-shaped blobs
            # reported as outer-rect area). Honest pixel counts push the
            # borderline Good envelope to ~22k primary / ~8k deep, so
            # thresholds must clear that envelope.
            "void_area_reject": 45493,
            "void_verydark_thresh": 120,
            "void_verydark_close": 25,
            "void_verydark_reject": 6689,
            "void_min_blob_area": 300,
            # Bright-Void Detection params — re-tuned Apr 2026 on the
            # full 567-image LOT set. Delta lowered from 30→25 to catch
            # the marginal bright-blob cases; max_reject and tot_reject
            # dropped (500/1500 → 271/1999) after scanning the Good vs
            # Void blob distributions for the cleanest separation line.
            "bvd_delta": 25,
            "bvd_low_tail_pct": 5,         # exclude darkest N% (leads)
            "bvd_high_tail_pct": 2,        # exclude brightest N% (voids)
            "bvd_close_kernel": 5,
            "bvd_open_kernel": 3,
            "bvd_min_area": 300,
            "bvd_max_aspect": 3.0,
            "bvd_min_fill": 0.40,
            "bvd_sat_cutoff": 240,         # saturated pixels ignored
            "bvd_max_reject": 271,
            "bvd_tot_reject": 1999,
            # Adaptive ring — clip the rectangular ring to the actual
            # package silhouette so rounded corners aren't falsely
            # counted. Without this, the bright transition band between
            # package body (~180) and saturated padding (255) flagged as
            # bright voids on Good parts (160/555 FPs). Erode the
            # silhouette a few px inward to stay clear of the transition
            # gradient itself.
            "ring_sat_thresh": 240,
            "ring_margin_px": 30,
            # Measuring corner radii — use a NEARLY-non-eroded silhouette
            # so the measurement reflects the true package edge, not the
            # safety-zone boundary used for clipping. Small enough to
            # still exclude the bright transition gradient.
            "ring_measure_margin_px": 5,
            # Minimum corner rounding applied even when the measurement
            # returns 0. Without this, images where the silhouette
            # already covers the rect corner get rendered as a rigid
            # rectangle (no visible rounding). Baked at 38 after the
            # Apr-2026 round of corner-FP cleanup across the 567-image
            # set — big enough to carve the rounded-package corners
            # convincingly, small enough to leave the ring detection
            # surface intact.
            "ring_min_corner_radius": 38,
        }

    def get_name(self) -> str:
        return "Void Detection"

    def classify(self, img: np.ndarray) -> ClassificationResult:
        pkg = self.roi_detector.extract_package(img)
        outer, inner = self.roi_detector.get_void_ring_coords()
        # Build ring mask. Always apply rounded-rect — measure per-corner
        # radius against the package silhouette, carve the corners, then
        # subtract the inner rect. Rounding is PER-IMAGE so it follows
        # package geometry even if the user never manually drew Void
        # Outer. The manual polygon override (set via
        # set_manual_void_outer_polygon at draw time) still takes
        # precedence when present — useful if the user wants to freeze
        # the shape from a specific reference frame.
        # Both outer and inner boundaries get rounded — keeps the ring
        # mask visually consistent and prevents sharp corners from
        # including/excluding artifacts near die edges or pkg edges.
        floor = int(self.thresholds.get("ring_min_corner_radius", 35))
        inner_radii = {"TL": floor, "TR": floor,
                       "BL": floor, "BR": floor}
        inner_mask = self.build_rounded_rect_mask(
            pkg.shape, inner, inner_radii)

        if self.roi_detector.has_manual_void_outer_polygon():
            outer_poly = self.roi_detector._manual_void_outer_polygon
            mask = outer_poly.copy()
        else:
            radii = self.measure_corner_radii(pkg, outer)
            self._corner_radii = radii
            mask = self.build_rounded_rect_mask(pkg.shape, outer, radii)

        # Subtract the rounded inner hole from the outer mask — using
        # boolean indexing instead of cv2.rectangle so the die corners
        # are smoothly curved, matching the outer corner style.
        mask[inner_mask > 0] = 0

        # Brightness calibration — default thresholds (140/120) were tuned
        # on lots with die-center p75 ~175. Dim lots (R264AAS1.1 die p75
        # ~130) had the whole ring reading below 140 and reported a fake
        # 193 000 px void. Calibrate by anchoring to die-center p75 (the
        # DAP/die region always has lead+epoxy mix, giving a clean lot-
        # exposure signal). Scale thresholds proportionally.
        bright_ref = self._estimate_bright_ref(pkg, mask)
        # Ratios from tuning: normal 175 → 140/120 → 0.80 / 0.69.
        dark_t = int(np.clip(bright_ref * 0.80, 85, 150))
        verydark_t = int(np.clip(bright_ref * 0.69, 65, 130))
        self._bright_ref = bright_ref
        self._dark_thresh_used = dark_t
        self._verydark_thresh_used = verydark_t

        blobs_primary, max_primary = self._find_blobs(
            pkg, mask,
            dark_thresh=dark_t,
            close_kernel=self.thresholds["void_close_kernel"],
            min_area=self.thresholds["void_min_blob_area"],
        )
        blobs_deep, max_deep = self._find_blobs(
            pkg, mask,
            dark_thresh=verydark_t,
            close_kernel=self.thresholds["void_verydark_close"],
            min_area=self.thresholds["void_min_blob_area"],
        )
        dark_reject = (
            max_primary >= self.thresholds["void_area_reject"]
            or max_deep >= self.thresholds["void_verydark_reject"])

        # BVD path — bright patches above mold baseline catch voids
        # that the dark-blob path misses (e.g. 195, 544, 779).
        bvd_blobs, bvd_max, bvd_total = self._find_bright_voids(pkg, mask)
        self._bvd_blobs = bvd_blobs
        self._bvd_max = float(bvd_max)
        self._bvd_total = float(bvd_total)
        bvd_reject = (
            bvd_max >= self.thresholds["bvd_max_reject"]
            or bvd_total >= self.thresholds["bvd_tot_reject"])

        is_reject = dark_reject or bvd_reject
        cal_txt = (f" [ref={bright_ref:.0f} t={dark_t}/{verydark_t} "
                   f"mold={self._bvd_mold_base:.0f}]")
        if is_reject:
            label = "Reject_SealVoid"
            # Confidence scales with how far the triggering feature is
            # past its reject line. Bright-void ratio gets equal weight.
            p_ratio = max_primary / max(1, self.thresholds["void_area_reject"])
            d_ratio = max_deep / max(1, self.thresholds["void_verydark_reject"])
            b_ratio = bvd_max / max(1, self.thresholds["bvd_max_reject"])
            confidence = float(min(0.98, 0.55 + 0.15 *
                                   max(p_ratio, d_ratio, b_ratio)))
            parts = []
            if dark_reject:
                parts.append(f"dark_blob={max_primary:.0f}/{max_deep:.0f}")
            if bvd_reject:
                parts.append(f"bright_blob={bvd_max:.0f} "
                             f"sum={bvd_total:.0f}")
            explanation = "Void: " + " + ".join(parts) + cal_txt
        else:
            label = "Good"
            margin = max(
                1.0 - max_primary / self.thresholds["void_area_reject"],
                1.0 - max_deep / self.thresholds["void_verydark_reject"],
                1.0 - bvd_max / max(1, self.thresholds["bvd_max_reject"]),
            )
            confidence = float(max(0.55, min(0.95, 0.6 + 0.35 * margin)))
            explanation = (f"No void: dark={max_primary:.0f}/{max_deep:.0f} "
                           f"bright={bvd_max:.0f}" + cal_txt)

        probs = self._estimate_probabilities(label, confidence)
        overlay = self._generate_overlay(
            pkg, outer, inner, blobs_primary, blobs_deep, label,
            max_primary, max_deep, bvd_blobs, bvd_reject,
            ring_mask=mask,
        )

        ring_px = pkg[mask > 0]
        ring_mean = float(ring_px.mean()) if ring_px.size > 0 else 0.0

        # Track which path(s) fired so the UI can offer a user-override
        # only on the weakest signal — deep-only. Deep path is most
        # susceptible to lot-exposure false positives (a dim image can
        # read DAP shadow as a deep-dark void), so operators sometimes
        # need to veto it. Primary and BVD paths don't get overrides —
        # they're more robust.
        rejected_by_primary = bool(
            max_primary >= self.thresholds["void_area_reject"])
        rejected_by_deep = bool(
            max_deep >= self.thresholds["void_verydark_reject"])
        rejected_by_bvd = bool(bvd_reject)
        deep_only_reject = bool(
            rejected_by_deep
            and not rejected_by_primary
            and not rejected_by_bvd)

        self._last_pkg = pkg
        self._last_features = {
            "void_max_primary": float(max_primary),
            "void_max_deep": float(max_deep),
            "void_blob_count": len(blobs_primary),
            "bvd_max": float(bvd_max),
            "bvd_total": float(bvd_total),
            "bvd_blob_count": len(bvd_blobs),
            "bvd_mold_base": float(self._bvd_mold_base),
            "void_ring_mean_all": ring_mean,
            "void_rejected_by_primary": rejected_by_primary,
            "void_rejected_by_deep": rejected_by_deep,
            "void_rejected_by_bvd": rejected_by_bvd,
            "void_deep_only_reject": deep_only_reject,
        }
        return ClassificationResult(
            label=label,
            confidence=confidence,
            probabilities=probs,
            explanation=explanation,
            overlay=overlay,
        )

    def _estimate_bright_ref(self, pkg: np.ndarray, mask: np.ndarray) -> float:
        """Per-image lot-exposure reference for void thresholds.

        Priority:
          1. User-taught `manual_void_brightness` — sampled directly from
             the ring zone (most representative for void detection since
             ring material differs from die center: lead tips + seal epoxy
             vs DAP + die metal).
          2. Shared `manual_brightness` (global lead reference).
          3. Die-center p75 auto-detect — tracks lot exposure.
          4. Default 175 matching the original tuning.
        """
        manual_void = getattr(self.roi_detector, "_manual_void_brightness", None)
        if manual_void is not None:
            return float(manual_void)
        manual_b = getattr(self.roi_detector, "_manual_brightness", None)
        if manual_b is not None:
            return float(manual_b)
        die = getattr(self.roi_detector, "detected_die_coords", None)
        if die is None:
            from config.settings import ROI_DIE_CENTER
            die = ROI_DIE_CENTER
        dr1, dr2, dc1, dc2 = die
        dr1 = max(0, dr1); dr2 = min(pkg.shape[0], dr2)
        dc1 = max(0, dc1); dc2 = min(pkg.shape[1], dc2)
        if dr2 > dr1 + 5 and dc2 > dc1 + 5:
            die_region = pkg[dr1:dr2, dc1:dc2]
            return float(np.percentile(die_region, 75))
        return 175.0

    def _build_ring_mask(self, shape: tuple, outer: tuple, inner: tuple) -> np.ndarray:
        mask = np.zeros(shape, dtype=np.uint8)
        or1, or2, oc1, oc2 = outer
        ir1, ir2, ic1, ic2 = inner
        cv2.rectangle(mask, (oc1, or1), (oc2, or2), 255, -1)
        cv2.rectangle(mask, (ic1, ir1), (ic2, ir2), 0, -1)
        return mask

    def _detect_pkg_silhouette(self, pkg: np.ndarray) -> np.ndarray:
        """Return a binary mask of the actual package interior.

        `extract_package` pads pixels outside the rotated package with
        saturated white (255). Threshold those out, keep only padding
        components that touch the 500×500 frame border (so an isolated
        saturated cluster inside the package — rare, from very bright
        leads — is NOT excluded), invert, close internal holes from
        voids/leads, and erode by `ring_margin_px` to stay clear of
        the bright package-edge transition band.
        """
        sat_thresh = int(self.thresholds.get("ring_sat_thresh", 240))
        margin_px = int(self.thresholds.get("ring_margin_px", 20))

        sat = (pkg >= sat_thresh).astype(np.uint8) * 255
        # Small dilate so the saturated-region boundary consumes the
        # gradient edge between package and padding.
        sat = cv2.dilate(
            sat,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

        h, w = pkg.shape
        border = np.zeros_like(sat)
        border[:3, :] = 255
        border[-3:, :] = 255
        border[:, :3] = 255
        border[:, -3:] = 255

        n_lbl, labels, _stats, _ = cv2.connectedComponentsWithStats(sat, 8)
        padding = np.zeros_like(sat)
        for i in range(1, n_lbl):
            comp = (labels == i)
            if (comp & (border > 0)).any():
                padding[comp] = 255

        pkg_mask = cv2.bitwise_not(padding)
        pkg_mask = cv2.morphologyEx(
            pkg_mask, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        if margin_px > 0:
            ks = margin_px * 2 + 1
            pkg_mask = cv2.erode(
                pkg_mask,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks)))
        return pkg_mask

    def measure_corner_radii(self, pkg: np.ndarray,
                             rect: tuple) -> dict:
        """Measure the rounding radius needed at each corner of `rect`
        to hug the package silhouette. Walk diagonally from each rect
        corner INWARD until we hit a silhouette pixel; that distance
        = how many pixels the corner has to be carved.

        Uses a NEARLY-NON-ERODED silhouette (margin = `ring_measure_
        margin_px`, default 5) for measurement so the radius reflects
        the actual package edge rather than the safety-zone boundary
        (the 30 px safety margin used for detection clipping would
        bury the measured radius).

        A floor of `ring_min_corner_radius` is applied so corners stay
        visibly rounded even when the measurement returns 0 (the
        silhouette already covers the rect corner — common on packages
        that align tight with the 30-470 frame).

        Returns {"TL": px, "TR": px, "BL": px, "BR": px}.
        """
        # Temporarily run silhouette at the MEASUREMENT margin so the
        # walk hits the real package edge, not the eroded clip zone.
        saved_margin = int(self.thresholds.get("ring_margin_px", 30))
        measure_margin = int(
            self.thresholds.get("ring_measure_margin_px", 5))
        self.thresholds["ring_margin_px"] = measure_margin
        try:
            sil = self._detect_pkg_silhouette(pkg)
        finally:
            self.thresholds["ring_margin_px"] = saved_margin

        r1, r2, c1, c2 = rect
        max_scan = min(80, max(1, (r2 - r1) // 2), max(1, (c2 - c1) // 2))
        h, w = pkg.shape
        floor_px = int(self.thresholds.get("ring_min_corner_radius", 0))

        def scan(cr, cc, dr, dc):
            for d in range(0, max_scan):
                rr = cr + d * dr
                cc2 = cc + d * dc
                if 0 <= rr < h and 0 <= cc2 < w:
                    if sil[rr, cc2] > 0:
                        return d
            return 0

        raw = {
            "TL": scan(r1, c1, +1, +1),
            "TR": scan(r1, c2 - 1, +1, -1),
            "BL": scan(r2 - 1, c1, -1, +1),
            "BR": scan(r2 - 1, c2 - 1, -1, -1),
        }
        return {k: max(v, floor_px) for k, v in raw.items()}

    def build_rounded_rect_mask(self, shape: tuple, rect: tuple,
                                radii: dict) -> np.ndarray:
        """Build a binary mask of the user's `rect` with each corner
        carved by a quarter-circle of the given per-corner radius.

        Works by filling the full rectangle, zeroing the bounding square
        of each corner, then filling back the quarter-ellipse that
        represents the rounded portion.
        """
        r1, r2, c1, c2 = rect
        mask = np.zeros(shape, dtype=np.uint8)
        cv2.rectangle(mask, (c1, r1), (c2 - 1, r2 - 1), 255, -1)

        for corner, rad in radii.items():
            if rad <= 0:
                continue
            if corner == "TL":
                cr, cc = r1 + rad, c1 + rad
                mask[r1:cr + 1, c1:cc + 1] = 0
                cv2.ellipse(mask, (cc, cr), (rad, rad),
                            0, 180, 270, 255, -1)
            elif corner == "TR":
                cr, cc = r1 + rad, c2 - 1 - rad
                mask[r1:cr + 1, cc:c2] = 0
                cv2.ellipse(mask, (cc, cr), (rad, rad),
                            0, 270, 360, 255, -1)
            elif corner == "BL":
                cr, cc = r2 - 1 - rad, c1 + rad
                mask[cr:r2, c1:cc + 1] = 0
                cv2.ellipse(mask, (cc, cr), (rad, rad),
                            0, 90, 180, 255, -1)
            else:  # BR
                cr, cc = r2 - 1 - rad, c2 - 1 - rad
                mask[cr:r2, cc:c2] = 0
                cv2.ellipse(mask, (cc, cr), (rad, rad),
                            0, 0, 90, 255, -1)
        return mask

    def _apply_silhouette_clip(self, pkg: np.ndarray,
                               rect_mask: np.ndarray) -> np.ndarray:
        """AND the rectangular ring with the detected package silhouette.

        If the silhouette shrinks the ring by more than 70 % — which
        usually means the silhouette detection failed (no saturated
        padding present, or pkg was passed in unexpected form) — fall
        back to the rectangle. This keeps the void pipeline robust on
        images that don't follow the standard extract_package output.
        """
        pkg_sil = self._detect_pkg_silhouette(pkg)
        adapt = cv2.bitwise_and(rect_mask, pkg_sil)
        rect_px = int((rect_mask > 0).sum())
        adapt_px = int((adapt > 0).sum())
        if rect_px == 0 or adapt_px < 0.30 * rect_px:
            return rect_mask
        return adapt

    def _find_blobs(self, pkg: np.ndarray, mask: np.ndarray,
                    dark_thresh: int, close_kernel: int,
                    min_area: int) -> tuple:
        dk = ((pkg < dark_thresh) & (mask > 0)).astype(np.uint8) * 255
        if close_kernel >= 3:
            dk = cv2.morphologyEx(
                dk, cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                           (close_kernel, close_kernel)),
            )
            dk = cv2.morphologyEx(
                dk, cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            )
        # Connected components gives ACTUAL pixel count per blob.
        # `cv2.contourArea` returns the area enclosed by the contour
        # perimeter, which inflates for ring / donut shapes that wrap
        # around the die — a blob hugging the die edge is reported as the
        # full outer rectangle area, triggering false rejects on dim lots
        # where the whole ring is below threshold.
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            dk, connectivity=8)
        blobs = []
        max_area = 0.0
        for lbl in range(1, n_labels):  # 0 is background
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            w = int(stats[lbl, cv2.CC_STAT_WIDTH])
            h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            blob_mask = (labels == lbl).astype(np.uint8) * 255
            c_list, _ = cv2.findContours(
                blob_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contour = c_list[0] if c_list else None
            blobs.append({"area": area, "x": x, "y": y, "w": w, "h": h,
                           "contour": contour})
            max_area = max(max_area, float(area))
        return blobs, max_area

    def _find_bright_voids(self, pkg: np.ndarray, ring_mask: np.ndarray) -> tuple:
        """BVD path — find bright blobs above mold baseline.

        Returns (blobs, max_area, total_area). Sets `self._bvd_mold_base`
        so the overlay can annotate it.
        """
        ring_px = pkg[ring_mask > 0]
        if ring_px.size < 100:
            self._bvd_mold_base = 0.0
            return [], 0.0, 0.0

        # Mold baseline — middle of the distribution, excluding darkest
        # (leads under mold) and brightest (voids themselves) tails so
        # the baseline tracks mold only.
        lo = np.percentile(ring_px, self.thresholds["bvd_low_tail_pct"])
        hi = np.percentile(ring_px,
                           100 - self.thresholds["bvd_high_tail_pct"])
        mid = ring_px[(ring_px >= lo) & (ring_px <= hi)]
        if mid.size < 50:
            self._bvd_mold_base = float(np.median(ring_px))
        else:
            self._bvd_mold_base = float(np.median(mid))

        delta = self.thresholds["bvd_delta"]
        sat = self.thresholds["bvd_sat_cutoff"]
        bright = ((pkg > self._bvd_mold_base + delta)
                  & (ring_mask > 0)).astype(np.uint8) * 255
        # Mask saturated pixels — lead tips can reflect to detector
        # saturation; those are not voids.
        bright[pkg >= sat] = 0

        ck = int(self.thresholds["bvd_close_kernel"])
        ok = int(self.thresholds["bvd_open_kernel"])
        if ck >= 3:
            bright = cv2.morphologyEx(
                bright, cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck)))
        if ok >= 3:
            bright = cv2.morphologyEx(
                bright, cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ok, ok)))

        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            bright, connectivity=8)
        blobs = []
        min_area = self.thresholds["bvd_min_area"]
        max_aspect = self.thresholds["bvd_max_aspect"]
        min_fill = self.thresholds["bvd_min_fill"]
        for lbl in range(1, n_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            w = int(stats[lbl, cv2.CC_STAT_WIDTH])
            h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            aspect = max(w, h) / max(1, min(w, h))
            fill = area / max(1, w * h)
            # Shape gate — voids are roundish; lead-tip reflections are
            # long/thin strips oriented radially. Reject elongated /
            # hollow shapes.
            if aspect > max_aspect or fill < min_fill:
                continue
            blob_mask = (labels == lbl).astype(np.uint8) * 255
            c_list, _ = cv2.findContours(
                blob_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contour = c_list[0] if c_list else None
            blobs.append({"area": area, "x": x, "y": y, "w": w, "h": h,
                          "contour": contour})

        area_total = float(sum(b["area"] for b in blobs))
        area_max = float(max((b["area"] for b in blobs), default=0))
        return blobs, area_max, area_total

    def _estimate_probabilities(self, label: str, confidence: float) -> dict:
        probs = {"Good": 0.0, "Reject_Epoxy": 0.0,
                 "Reject_Marginal": 0.0, "Reject_SealVoid": 0.0}
        probs[label] = confidence
        remaining = 1.0 - confidence
        others = [k for k in probs if k != label]
        for k in others:
            probs[k] = remaining / len(others)
        return probs

    def _generate_overlay(self, pkg: np.ndarray, outer: tuple, inner: tuple,
                          blobs_primary: list, blobs_deep: list, label: str,
                          max_primary: float, max_deep: float,
                          bvd_blobs: list = None,
                          bvd_reject: bool = False,
                          ring_mask: np.ndarray = None) -> np.ndarray:
        overlay = cv2.cvtColor(pkg, cv2.COLOR_GRAY2BGR)
        or1, or2, oc1, oc2 = outer
        ir1, ir2, ic1, ic2 = inner

        # Ring boundary outlines — draw the ADAPTIVE boundary (the
        # actual mask used for detection), not the rigid outer
        # rectangle. This lets the operator see the ring hugging the
        # rounded package edge, matching what the detector actually
        # searched. The inner rectangle stays rigid (user-drawn die
        # zone, not derived from the package silhouette).
        if ring_mask is not None and int((ring_mask > 0).sum()) > 0:
            # RETR_CCOMP returns BOTH the outer boundary and any
            # internal holes (the rounded inner rect). Both get drawn
            # with the same cyan at 2 px so the user sees the ring as
            # one consistent rounded-corner shape.
            cnts, _ = cv2.findContours(
                ring_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, cnts, -1, (0, 255, 255), 2)
        else:
            cv2.rectangle(overlay, (oc1, or1), (oc2, or2),
                          (0, 255, 255), 2)
            cv2.rectangle(overlay, (ic1, ir1), (ic2, ir2),
                          (0, 255, 255), 1)
        cv2.putText(overlay, "Void Zone", (oc1 + 3, or1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)

        # Ring mask — confines all void highlighting to the search zone so a
        # U-shaped void blob (ring-wide dark region) doesn't paint the inner
        # die/DAP area when its contour is filled.
        ring_mask = self._build_ring_mask(pkg.shape, outer, inner)

        # Paint each void blob's actual shape with a semi-transparent tint so
        # the user can see the exact region flagged. Rectangles alone hide
        # the blob boundary.
        def _fill_blob(blob, fill_bgr, outline_bgr, thickness, alpha=0.35):
            c = blob["contour"]
            # Build a per-blob mask clipped to the ring, then blend just that
            # region. Filling the raw contour would bleed into the inner
            # hole for ring-shaped (ouroboros) blobs.
            blob_mask = np.zeros(pkg.shape, dtype=np.uint8)
            cv2.drawContours(blob_mask, [c], -1, 255, thickness=cv2.FILLED)
            blob_mask = cv2.bitwise_and(blob_mask, ring_mask)
            if blob_mask.any():
                tint = np.zeros_like(overlay)
                tint[blob_mask > 0] = fill_bgr
                overlay[:] = np.where(blob_mask[:, :, None] > 0,
                                       cv2.addWeighted(tint, alpha,
                                                        overlay, 1 - alpha, 0),
                                       overlay)
            cv2.drawContours(overlay, [c], -1, outline_bgr, thickness)
            x, y, w, h = blob["x"], blob["y"], blob["w"], blob["h"]
            cv2.putText(overlay, f"{int(blob['area'])}",
                        (x, max(10, y - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, outline_bgr, 1)

        # Primary blobs (<140) — red fill when past reject area, orange
        # outline for sub-threshold blobs.
        for b in blobs_primary:
            is_rejecting = b["area"] >= self.thresholds["void_area_reject"]
            if is_rejecting:
                _fill_blob(b, (0, 0, 255), (0, 0, 255), 2, alpha=0.40)
            else:
                # Just outline sub-threshold blobs so the user can still see
                # them without them dominating the overlay.
                cv2.drawContours(overlay, [b["contour"]], -1,
                                  (0, 140, 255), 1)

        # Deep blobs (<120) — magenta fill when triggering reject. Skip if
        # primary already flagged to avoid double-drawing.
        if max_deep >= self.thresholds["void_verydark_reject"] \
                and max_primary < self.thresholds["void_area_reject"]:
            for b in blobs_deep:
                if b["area"] < self.thresholds["void_verydark_reject"]:
                    continue
                _fill_blob(b, (255, 0, 255), (255, 0, 255), 2, alpha=0.40)

        # Bright-Void blobs — cyan outline always shown (so user can see
        # what BVD saw), filled cyan when BVD triggers a reject. Distinct
        # from red/orange dark-path so the user can tell which path fired.
        bvd_max_rej = self.thresholds["bvd_max_reject"]
        for b in (bvd_blobs or []):
            if b.get("contour") is None:
                continue
            is_rej_contrib = bvd_reject and (b["area"] >= bvd_max_rej)
            if is_rej_contrib:
                _fill_blob(b, (255, 255, 0), (255, 255, 0), 2, alpha=0.40)
            else:
                cv2.drawContours(overlay, [b["contour"]], -1,
                                 (200, 200, 0), 1)
            cv2.putText(overlay, f"B{int(b['area'])}",
                        (b["x"], max(10, b["y"] - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                        (255, 255, 0), 1)

        # Header — positioned at BOTTOM-LEFT so the composite single-canvas
        # view can show both the epoxy verdict (top-left) and the void
        # verdict together without overlap. Standalone view still readable.
        label_color = LABEL_COLORS.get(label, (255, 255, 255))
        ps_h = overlay.shape[0]
        cv2.putText(overlay, f"Void: {label}", (10, ps_h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, label_color, 2)
        cv2.putText(
            overlay,
            f"dark={int(max_primary)}/{int(max_deep)}  "
            f"bright={int(self._bvd_max)}/{int(self._bvd_total)}",
            (10, ps_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
            (255, 255, 255), 1)
        return overlay

    def set_thresholds(self, thresholds: dict):
        self.thresholds.update(thresholds)
