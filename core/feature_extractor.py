import cv2
import numpy as np
from config.settings import SEAL_VOID_DARK_PIXEL_INTENSITY


class FeatureExtractor:
    """Extract handcrafted features from X-ray images for classification."""

    def extract_all(self, pkg: np.ndarray, regions: dict) -> dict:
        """Extract complete feature vector from normalized package + regions."""
        features = {}

        # --- Global features ---
        features["global_mean"] = float(pkg.mean())
        features["global_std"] = float(pkg.std())

        # --- Seal void features ---
        seal = regions["seal_area"]
        features["seal_mean"] = float(seal.mean())
        features["seal_std"] = float(seal.std())
        features["seal_min"] = float(seal.min())
        features["dark_pixel_ratio"] = self._dark_pixel_ratio(seal)
        features["dark_blob_max"] = self._dark_blob_max_area(seal)

        # --- Die center features ---
        die = regions["die_center"]
        features["die_mean"] = float(die.mean())
        features["die_std"] = float(die.std())

        # --- Gap features (per side) ---
        gap_names = ["gap_top", "gap_bottom", "gap_left", "gap_right"]
        gap_means = []
        for gname in gap_names:
            g = regions[gname]
            gm = float(g.mean())
            features[f"{gname}_mean"] = gm
            gap_means.append(gm)

        features["gap_mean_avg"] = float(np.mean(gap_means))
        features["gap_asymmetry"] = float(np.std(gap_means))
        features["gap_range"] = float(max(gap_means) - min(gap_means))

        # --- Ratio features (key discriminators) ---
        die_mean = features["die_mean"]
        if die_mean > 0:
            features["gap_die_ratio"] = features["gap_mean_avg"] / die_mean
            features["gap_die_ratio_min"] = min(gap_means) / die_mean
        else:
            features["gap_die_ratio"] = 1.0
            features["gap_die_ratio_min"] = 1.0

        # --- Inner pad features ---
        pad = regions["inner_pad"]
        features["inner_pad_mean"] = float(pad.mean())
        features["inner_pad_std"] = float(pad.std())

        # --- Texture features (GLCM-inspired simplified) ---
        features.update(self._texture_features(seal, prefix="seal"))

        # --- Edge density ---
        features["seal_edge_density"] = self._edge_density(seal)
        gap_edges = [self._edge_density(regions[g]) for g in gap_names]
        features["gap_edge_density"] = float(np.mean(gap_edges))

        # --- Package aspect ---
        features["pkg_aspect"] = float(pkg.shape[1]) / float(pkg.shape[0])

        # --- Wall-based features (lead tip proximity) ---
        if "wall_coords" in regions:
            self._extract_wall_features(features, pkg, regions)

        # --- Epoxy scoring (multi-signal) ---
        if "wall_coords" in regions and "die_coords" in regions:
            self._compute_epoxy_scores(features, pkg, regions)

        return features

    def _extract_wall_features(self, features: dict, pkg: np.ndarray,
                              regions: dict):
        """Extract features based on detected wall (lead tip) positions."""
        wall = regions["wall_coords"]
        dr1, dr2, dc1, dc2 = regions["die_coords"]
        die_mean = features["die_mean"]

        wt = wall["wall_top"]
        wb = wall["wall_bottom"]
        wl = wall["wall_left"]
        wr = wall["wall_right"]

        # Gap distance: die edge to wall (lead tips) in pixels
        features["wall_die_gap_top"] = float(max(0, dr1 - wt))
        features["wall_die_gap_bottom"] = float(max(0, wb - dr2))
        features["wall_die_gap_left"] = float(max(0, dc1 - wl))
        features["wall_die_gap_right"] = float(max(0, wr - dc2))
        gaps = [features["wall_die_gap_top"], features["wall_die_gap_bottom"],
                features["wall_die_gap_left"], features["wall_die_gap_right"]]
        features["wall_die_gap_min"] = float(min(gaps))
        features["wall_die_gap_avg"] = float(np.mean(gaps))

        # Near-wall intensity: mean intensity in 15px strip adjacent to wall
        # (between wall and die). Lower = more epoxy present near wall.
        strip_w = 15
        nw_strips = {
            "top": pkg[max(0, wt - strip_w):wt, dc1:dc2],
            "bottom": pkg[wb:min(pkg.shape[0], wb + strip_w), dc1:dc2],
            "left": pkg[dr1:dr2, max(0, wl - strip_w):wl],
            "right": pkg[dr1:dr2, wr:min(pkg.shape[1], wr + strip_w)],
        }
        for side, strip in nw_strips.items():
            if strip.size > 0:
                features[f"near_wall_{side}_mean"] = float(strip.mean())
                ratio = float(strip.mean()) / die_mean if die_mean > 0 else 1.0
                features[f"near_wall_{side}_ratio"] = ratio
            else:
                features[f"near_wall_{side}_mean"] = die_mean
                features[f"near_wall_{side}_ratio"] = 1.0

        nw_ratios = [features[f"near_wall_{s}_ratio"] for s in ["top", "bottom", "left", "right"]]
        features["near_wall_ratio_min"] = float(min(nw_ratios))
        features["near_wall_ratio_avg"] = float(np.mean(nw_ratios))

    def _compute_epoxy_scores(self, features: dict, pkg: np.ndarray,
                              regions: dict):
        """Epoxy detection: measure bright gap distance (px) from die outward.
        Scan multiple lines across each side (not just center) to catch
        epoxy touching leads at corners/edges. Use minimum gap per side.
        """
        dr1, dr2, dc1, dc2 = regions["die_coords"]
        wall = regions.get("wall_coords", {})
        skip = 10
        # Dense sampling — 17 lines per side so every ~5 px of die width is
        # probed. Catches local epoxy intrusions that a 7-line scan would
        # skip over. Drops the 2 extreme lines per side (die-corner features
        # inflate/deflate min), leaving 13 lines that vote on the reported gap.
        n_lines = 17

        # Adaptive bright threshold — use Otsu on the die-to-wall gap region
        # to find the epoxy/lead intensity valley. Invariant to overall exposure
        # while still picking the physical transition. Clipped to [195, 220].
        wt_g = wall.get("wall_top", dr1 - 40)
        wb_g = wall.get("wall_bottom", dr2 + 40)
        wl_g = wall.get("wall_left", dc1 - 40)
        wr_g = wall.get("wall_right", dc2 + 40)
        gap_samples = []
        for r1, r2, c1, c2 in [
            (wt_g, dr1, dc1, dc2),
            (dr2, wb_g, dc1, dc2),
            (dr1, dr2, wl_g, dc1),
            (dr1, dr2, dc2, wr_g),
        ]:
            r1, r2 = max(0, r1), min(pkg.shape[0], r2)
            c1, c2 = max(0, c1), min(pkg.shape[1], c2)
            if r2 > r1 and c2 > c1:
                gap_samples.append(pkg[r1:r2, c1:c2].flatten())
        manual_b = regions.get("manual_brightness")
        if manual_b is not None:
            # User calibrated the lead brightness explicitly for this lot.
            # Threshold sits 12% below that reference — low enough to catch
            # the full lead band, high enough to stay clear of the epoxy.
            bright = float(np.clip(manual_b * 0.88, 120, 230))
        elif gap_samples:
            all_gap = np.concatenate(gap_samples)
            # Auto fallback: IQR midpoint - 5.
            p25 = np.percentile(all_gap, 25)
            p75 = np.percentile(all_gap, 75)
            bright = float(np.clip((p25 + p75) / 2 - 5, 150, 215))
        else:
            bright = 200.0
        features["_bright_thresh"] = float(bright)
        # Hysteresis low threshold — DAP has a very bright peak (225–245) and
        # a dimmer fringe (180–200) that's still visibly clean metal. A single
        # hard threshold cuts the stripe off at the fringe and reports only
        # the peak (e.g. 11 px) when visible clearance is really ~50 px. Low
        # threshold stays ≥ 140 so real epoxy (typically ≤ 140) never counts
        # as bright.
        bright_low = float(max(bright - 45, 140))

        def _scan_gap_single(start, end, step, get_strip):
            bright_start = -1
            bright_end = -1
            for i in range(start, end, step):
                v = get_strip(i).mean()
                if bright_start < 0:
                    # Haven't entered bright yet — need to exceed HIGH thresh.
                    if v > bright:
                        bright_start = i
                        bright_end = i
                else:
                    # Inside bright run — stay while above LOW thresh.
                    if v > bright_low:
                        bright_end = i
                    else:
                        break
            gap = abs(bright_end - bright_start) + 1 if bright_start >= 0 else 0
            return gap, bright_start, bright_end

        ph, pw = pkg.shape[0], pkg.shape[1]

        def _scan_side_multi(start, end, step, positions, horiz=True):
            """Scan multiple lines. Uses 5px-wide strip for robustness.

            Returns (gap_px, line_details). The scan is honest even when the
            user's wall leaves very little room: gap=0 means the scan found
            no bright pixel (= touching), while a line filling its whole
            scan window is treated as "full clearance" so a short scan
            range doesn't false-reject a clean side.
            """
            scan_range = abs(end - start)
            if scan_range < 1:
                # Wall crosses the die edge — report touching.
                return 0, []

            line_details = []
            for pos in positions:
                if horiz:
                    p1, p2 = max(0, pos - 2), min(pw - 1, pos + 3)
                    if p2 <= p1:
                        p1, p2 = max(0, pos), min(pw, pos + 1)
                    gap, bs, be = _scan_gap_single(start, end, step,
                                                    lambda r, a=p1, b=p2: pkg[r, a:b])
                else:
                    p1, p2 = max(0, pos - 2), min(ph - 1, pos + 3)
                    if p2 <= p1:
                        p1, p2 = max(0, pos), min(ph, pos + 1)
                    gap, bs, be = _scan_gap_single(start, end, step,
                                                    lambda c, a=p1, b=p2: pkg[a:b, c])
                line_details.append({"gap": gap, "bright_start": bs, "bright_end": be, "pos": pos})

            # Drop 2 extreme positions each side (die-corner artifacts).
            # With 17 lines total we keep 13 inner lines.
            if len(line_details) >= 7:
                inner = line_details[2:-2]
            elif len(line_details) >= 5:
                inner = line_details[1:-1]
            else:
                inner = line_details
            gaps = [d["gap"] for d in inner]
            if not gaps:
                return 0, line_details

            zeros = sum(1 for g in gaps if g == 0)
            full_bright = sum(1 for g in gaps if g >= scan_range)
            partial = sum(1 for g in gaps if 0 < g < scan_range)
            ep_mar_guess = 5
            touch_count = sum(1 for g in gaps if 0 <= g < ep_mar_guess)
            tight = min(gaps)

            # PIN PATTERN EXCLUSION — must run BEFORE any touching rule.
            # CLCC / QFN packages have DISCRETE lead pins with gaps between
            # pins. Inter-pin columns read gap=0 (no bright in that column)
            # and pins that stop short of the wall read 0 < gap < scan_range
            # (partial-bright). Both are normal, not epoxy-touching.
            #
            # The smoking gun for epoxy intrusion is a MIX of zeros and
            # partials — "some pins visible, some pins covered" — because
            # a clean layout never has that combo:
            #   Good CLCC (tight wall):      full_bright ≥ 2, partial = 0
            #   Good CLCC (wall past tips):  full_bright = 0, zeros = 0
            #                                partial only  (lead tip length)
            #   Good CLCC (mixed):           full_bright + zeros, no partial
            #   Epoxy touching:              partial > 0 AND zeros > 0
            #                                (lead partially covered + some
            #                                 columns fully covered)
            #
            # Case A — clean full-pin layout
            if full_bright >= 2 and partial == 0 and scan_range >= 4:
                return float(scan_range), line_details
            # Case B — wall placed farther than lead tips; tight bright
            # band IS the honest lead-tip width. No epoxy signal here.
            if zeros == 0 and partial > 0:
                return float(tight), line_details
            # Case C — pin+gap+pin pattern with NO partial-bright columns.
            # This was 007.bmp / 033.bmp / 063.bmp pattern that drove the
            # "snake eating its tail" loop: every fix for one broke another
            # because `zeros >= 2` kept misfiring on inter-pin gaps.
            if full_bright >= 1 and partial == 0 and scan_range >= 4:
                return float(scan_range), line_details

            # Touching checks — apply only when the pin pattern isn't clean
            # (partial-bright columns present AND some zero-gap columns).
            if zeros == len(gaps):
                return 0, line_details
            if zeros >= 2:
                return 0, line_details
            if touch_count >= 2 and scan_range >= 6:
                return 0, line_details
            if tight <= 2 and scan_range >= 6:
                return 0, line_details
            if zeros >= len(gaps) / 2 and scan_range >= 6:
                return 0, line_details

            # No touching signals fired. Return the HONEST number so the
            # displayed "gap" matches what the scan actually measured.
            if full_bright >= 1:
                return float(scan_range), line_details

            return tight, line_details

        # Generate scan positions spread across die width/height.
        # Padding of 2 px at each end leaves tight margin — earlier code
        # used 5 px which left a 10 px unscanned band at each die corner
        # (user-visible "free space" at side edges). 2 px is enough to
        # stay clear of rounded-corner chamfers without losing coverage.
        # The first/last 2 line_details are still dropped from the scoring
        # aggregator as "extreme" to keep corner artifacts out of the
        # decision, but overlay now draws scan lines closer to the edges.
        edge_pad = 2
        col_positions = np.linspace(
            dc1 + edge_pad, dc2 - edge_pad, n_lines).astype(int).tolist()
        row_positions = np.linspace(
            dr1 + edge_pad, dr2 - edge_pad, n_lines).astype(int).tolist()

        # Use Wall (inner lead tips) as scan limit — not InnerRing (too far)
        wt = wall.get("wall_top", 130)
        wb = wall.get("wall_bottom", 370)
        wl = wall.get("wall_left", 130)
        wr = wall.get("wall_right", 370)

        # Clamp the scan-start positions: the original `dr1 - skip` / etc.
        # push the start 10 px into the gap so we don't grab die pixels, but
        # when the die is close to the wall (≤ skip px apart) that push lands
        # PAST the wall, making `range(start, end, step)` iterate zero times
        # and every scan line incorrectly reports gap=0. Clamping keeps at
        # least 1 pixel of scan range whenever there's any die-to-wall space.
        margin = min(30, ph // 16, pw // 16)
        wt_e = max(wt, margin); wb_e = min(wb, ph - margin)
        wl_e = max(wl, margin); wr_e = min(wr, pw - margin)
        top_start = max(dr1 - skip, wt_e + 1)
        bot_start = min(dr2 + skip, wb_e - 1)
        left_start = max(dc1 - skip, wl_e + 1)
        right_start = min(dc2 + skip, wr_e - 1)

        # Top: scan upward from die, stop at wall_top
        gap_top, top_lines = _scan_side_multi(top_start, wt_e, -1, col_positions, horiz=True)
        features["epoxy_gap_px_top"] = float(gap_top)

        # Bottom: scan downward from die, stop at wall_bottom
        gap_bot, bot_lines = _scan_side_multi(bot_start, wb_e, 1, col_positions, horiz=True)
        features["epoxy_gap_px_bottom"] = float(gap_bot)

        # Left: scan leftward from die, stop at wall_left
        gap_left, left_lines = _scan_side_multi(left_start, wl_e, -1, row_positions, horiz=False)
        features["epoxy_gap_px_left"] = float(gap_left)

        # Right: scan rightward from die, stop at wall_right
        gap_right, right_lines = _scan_side_multi(right_start, wr_e, 1, row_positions, horiz=False)
        features["epoxy_gap_px_right"] = float(gap_right)

        gaps = [gap_top, gap_bot, gap_left, gap_right]
        features["epoxy_gap_px_min"] = float(min(gaps))
        features["epoxy_gap_px_avg"] = float(np.mean(gaps))

        # Per-side tail analysis — for each scan line, measure what fills the
        # space between the bright band end and the wall. Epoxy is grey
        # material that sits BELOW lead and ABOVE air.
        #   epoxy_lo: tracks lot exposure so dim lots don't false-fire on
        #             their naturally lower background.
        #   epoxy_hi: HARD-CAPPED at 175. Lead fringe sits at ~175-200
        #             across all lots; a lot-adaptive upper bound crept
        #             into fringe when the user taught a bright reference
        #             (229.bmp Good case: bright=220 → hi=200 → fringe
        #             pixels counted as epoxy → tf=1.5 false reject).
        #             Fringe stays clean metal on X-ray regardless of
        #             exposure, so a fixed ceiling is physically honest.
        epoxy_lo = float(max(bright_low - 15, 100))
        epoxy_hi = float(min(bright_low + 25, 175))
        def _tail_epoxy_frac(lines, side):
            if not lines:
                return 0.0
            inner = lines[2:-2] if len(lines) >= 7 else lines
            epoxy_hits = 0
            counted = 0
            for d in inner:
                be = d["bright_end"]
                pos = d["pos"]
                if be < 0:
                    continue
                # Sample the 5 px strip perpendicular to scan axis, from
                # bright_end → wall.
                if side == "top":
                    r1, r2 = max(0, wt_e), be
                    c1, c2 = max(0, pos - 2), min(pw, pos + 3)
                elif side == "bottom":
                    r1, r2 = be, min(ph, wb_e)
                    c1, c2 = max(0, pos - 2), min(pw, pos + 3)
                elif side == "left":
                    r1, r2 = max(0, pos - 2), min(ph, pos + 3)
                    c1, c2 = max(0, wl_e), be
                else:  # right
                    r1, r2 = max(0, pos - 2), min(ph, pos + 3)
                    c1, c2 = be, min(pw, wr_e)
                if r2 <= r1 + 1 or c2 <= c1 + 1:
                    continue
                counted += 1
                tail = pkg[r1:r2, c1:c2]
                tail_med = float(np.median(tail))
                if epoxy_lo <= tail_med < epoxy_hi:
                    epoxy_hits += 1
            return epoxy_hits / counted if counted else 0.0

        side_lines = {
            "top": top_lines, "bottom": bot_lines,
            "left": left_lines, "right": right_lines,
        }
        for sname, lines in side_lines.items():
            features[f"tail_epoxy_frac_{sname}"] = _tail_epoxy_frac(lines, sname)

        # Zone-based check — catches cases the 1D bright-width scan misses:
        # a thin lead still shows bright, but the AREA around it is flooded
        # with epoxy (medium grey ~150–180). Median of each side's gap zone
        # is bright (200+) when DAP dominates, dim (<180) when epoxy does.
        zone_regions = {
            "top":    (wt_e,  dr1, dc1, dc2),
            "bottom": (dr2,   wb_e, dc1, dc2),
            "left":   (dr1,   dr2, wl_e, dc1),
            "right":  (dr1,   dr2, dc2, wr_e),
        }
        for sname, (zr1, zr2, zc1, zc2) in zone_regions.items():
            zr1, zr2 = max(0, zr1), min(ph, zr2)
            zc1, zc2 = max(0, zc1), min(pw, zc2)
            if zr2 > zr1 + 2 and zc2 > zc1 + 2:
                zone = pkg[zr1:zr2, zc1:zc2]
                features[f"zone_median_{sname}"] = float(np.median(zone))
                features[f"zone_bright_frac_{sname}"] = float(
                    (zone > bright_low).sum() / zone.size)
                # "strong bright" = clearly lead/DAP (>185), above the fringe
                # band. This is the metric the zone-flood rule uses because
                # `bright_low` (~157) lets too much epoxy fringe count as
                # bright.
                features[f"zone_strong_bright_frac_{sname}"] = float(
                    (zone > 185).sum() / zone.size)
                # "epoxy grey" band — between clearly-dark (die shadow/air)
                # and clearly-bright (lead). Lot-calibrated to match the
                # hysteresis band (epoxy_lo..epoxy_hi) so dim lots don't
                # read their natural background as "epoxy".
                features[f"zone_epoxy_frac_{sname}"] = float(
                    ((zone >= epoxy_lo) & (zone < epoxy_hi)).sum()
                    / zone.size)
                # Near-wall slice — the outer 40 % of the gap nearest the
                # wall. This is where "epoxy touch wall" physically shows up.
                # A loose user-wall dilutes the full-zone metrics because
                # bright leads dominate, but the near-wall strip stays
                # epoxy-grey when touching, bright when clear. 40 % wide so
                # the band reliably includes the real epoxy strip even when
                # the user's wall sits a few pixels inside it.
                dim = zr2 - zr1
                span = zc2 - zc1
                nw_frac = 0.40
                if sname == "top":
                    near = zone[: max(1, int(dim * nw_frac)), :]
                elif sname == "bottom":
                    near = zone[-max(1, int(dim * nw_frac)):, :]
                elif sname == "left":
                    near = zone[:, : max(1, int(span * nw_frac))]
                else:  # right
                    near = zone[:, -max(1, int(span * nw_frac)):]
                features[f"zone_near_wall_median_{sname}"] = float(
                    np.median(near)) if near.size else 200.0
                features[f"zone_near_wall_strong_frac_{sname}"] = (float(
                    (near > 185).sum() / near.size) if near.size else 1.0)
            else:
                features[f"zone_median_{sname}"] = 200.0
                features[f"zone_bright_frac_{sname}"] = 1.0
                features[f"zone_strong_bright_frac_{sname}"] = 1.0
                features[f"zone_epoxy_frac_{sname}"] = 0.0
                features[f"zone_near_wall_median_{sname}"] = 200.0
                features[f"zone_near_wall_strong_frac_{sname}"] = 1.0

        # Store scan details for overlay visualization
        features["_scan_line_details"] = {
            "top": top_lines, "bottom": bot_lines,
            "left": left_lines, "right": right_lines,
        }

    def _dark_pixel_ratio(self, region: np.ndarray,
                          threshold: int = None) -> float:
        threshold = threshold or SEAL_VOID_DARK_PIXEL_INTENSITY
        dark = np.sum(region < threshold)
        return float(dark) / region.size if region.size > 0 else 0.0

    def _dark_blob_max_area(self, region: np.ndarray,
                            threshold: int = None) -> int:
        threshold = threshold or SEAL_VOID_DARK_PIXEL_INTENSITY
        binary = (region < threshold).astype(np.uint8) * 255
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 0
        return int(max(cv2.contourArea(c) for c in contours))

    def _edge_density(self, region: np.ndarray) -> float:
        if region.dtype != np.uint8:
            region = (region * 255).clip(0, 255).astype(np.uint8)
        edges = cv2.Canny(region, 50, 150)
        return float(np.sum(edges > 0)) / edges.size if edges.size > 0 else 0.0

    def _texture_features(self, region: np.ndarray, prefix: str = "") -> dict:
        """Simplified texture features using local variance and gradient."""
        features = {}
        if region.dtype != np.uint8:
            region = (region * 255).clip(0, 255).astype(np.uint8)

        # Local variance (3x3 window)
        mean_local = cv2.blur(region.astype(np.float32), (3, 3))
        sq_local = cv2.blur((region.astype(np.float32)) ** 2, (3, 3))
        local_var = sq_local - mean_local ** 2
        features[f"{prefix}_texture_var_mean"] = float(local_var.mean())
        features[f"{prefix}_texture_var_std"] = float(local_var.std())

        # Gradient magnitude
        gx = cv2.Sobel(region, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(region, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx ** 2 + gy ** 2)
        features[f"{prefix}_grad_mean"] = float(grad_mag.mean())
        features[f"{prefix}_grad_std"] = float(grad_mag.std())

        return features

    def get_feature_names(self) -> list:
        """Return ordered list of all feature names."""
        return [
            "global_mean", "global_std",
            "seal_mean", "seal_std", "seal_min",
            "dark_pixel_ratio", "dark_blob_max",
            "die_mean", "die_std",
            "gap_top_mean", "gap_bottom_mean", "gap_left_mean", "gap_right_mean",
            "gap_mean_avg", "gap_asymmetry", "gap_range",
            "gap_die_ratio", "gap_die_ratio_min",
            "inner_pad_mean", "inner_pad_std",
            "seal_texture_var_mean", "seal_texture_var_std",
            "seal_grad_mean", "seal_grad_std",
            "seal_edge_density", "gap_edge_density",
            "pkg_aspect",
            "wall_die_gap_top", "wall_die_gap_bottom",
            "wall_die_gap_left", "wall_die_gap_right",
            "wall_die_gap_min", "wall_die_gap_avg",
            "near_wall_top_mean", "near_wall_top_ratio",
            "near_wall_bottom_mean", "near_wall_bottom_ratio",
            "near_wall_left_mean", "near_wall_left_ratio",
            "near_wall_right_mean", "near_wall_right_ratio",
            "near_wall_ratio_min", "near_wall_ratio_avg",
            "epoxy_gap_px_top", "epoxy_gap_px_bottom",
            "epoxy_gap_px_left", "epoxy_gap_px_right",
            "epoxy_gap_px_min", "epoxy_gap_px_avg",
        ]
