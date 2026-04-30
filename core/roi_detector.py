import cv2
import numpy as np
from config.settings import (
    PACKAGE_BLUR_KERNEL, PACKAGE_NORMALIZED_SIZE,
    ROI_GAP_TOP, ROI_GAP_BOTTOM, ROI_GAP_LEFT, ROI_GAP_RIGHT,
    ROI_SEAL_AREA, ROI_DIE_CENTER, ROI_INNER_PAD,
)


class ROIDetector:
    """Detects QFN package bounding box and extracts sub-regions."""

    def __init__(self, normalized_size: int = None):
        self.normalized_size = normalized_size or PACKAGE_NORMALIZED_SIZE
        self.detected_die_coords = None  # stores last detected die ROI
        self.detected_wall_coords = None  # stores last detected wall (lead tips)
        self._die_template = None        # manual die template for matching
        # Tunable wall detection params
        self._wall_params = {
            "clahe_clip": 2.0,
            "canny_low": 40,
            "canny_high": 120,
            "search_range": 20,
            "edge_thresh": 0.15,
        }
        self._manual_roi_size = None     # (h, w) of the manual ROI
        self._manual_roi_origin = None   # (r, c) of original manual ROI
        self._manual_wall = None         # manual wall coords (top, bottom, left, right)
        self._manual_brightness = None   # user-taught lead brightness reference
        self._manual_void_brightness = None  # separate ref for void ring zone
        self._angle_offset = 0.0         # user bias added on top of auto-detected angle
        self._last_rotation_angle = 0.0  # angle applied by the most recent extract_package
        # Void detection — user draws two rectangles (outer + inner); ring zone
        # for void search is the area between them.
        self._manual_void_outer = None   # (r1, r2, c1, c2) in normalized space
        self._manual_void_inner = None   # (r1, r2, c1, c2) in normalized space
        # Auto-snapped polygon shape for the void outer boundary.
        # Binary uint8 mask (500×500) where >0 = inside ring. Computed
        # from the user's Void Outer rect AND the detected package
        # silhouette so the shape follows the rounded package corners.
        # When set, VoidClassifier uses this instead of the rigid
        # rectangle to build the ring mask.
        self._manual_void_outer_polygon = None

    def detect_package_bbox(self, img: np.ndarray) -> tuple:
        """Detect QFN package bounding box using Otsu + largest contour.
        Returns (x, y, w, h).
        """
        blurred = cv2.GaussianBlur(img, PACKAGE_BLUR_KERNEL, 0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            # Fallback: use center crop
            h, w = img.shape
            margin = int(min(h, w) * 0.05)
            return (margin, margin, w - 2 * margin, h - 2 * margin)
        largest = max(contours, key=cv2.contourArea)
        return cv2.boundingRect(largest)

    def detect_package_orientation(self, img: np.ndarray) -> float:
        """Detect in-plane rotation (degrees) of the QFN package using the
        minimum-area oriented rectangle of the largest contour. Returns an
        angle in (-45, 45] so we always rotate by the shortest path to axis-
        aligned. Square-ish packages are ambiguous up to multiples of 90°,
        so we normalize to the nearest axis.
        """
        blurred = cv2.GaussianBlur(img, PACKAGE_BLUR_KERNEL, 0)
        _, binary = cv2.threshold(blurred, 0, 255,
                                   cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 0.0
        largest = max(contours, key=cv2.contourArea)
        if len(largest) < 5:
            return 0.0
        (_cx, _cy), (_w, _h), angle = cv2.minAreaRect(largest)
        # cv2 returns angle in [-90, 0). Fold into (-45, 45].
        while angle <= -45:
            angle += 90
        while angle > 45:
            angle -= 90
        return float(angle)

    def extract_package(self, img: np.ndarray) -> np.ndarray:
        """Rotate the image so the QFN package is axis-aligned, then crop
        to the package bbox and resize to the normalized square. Rotation =
        detected package orientation + user slider offset. Normalizing the
        orientation at this stage makes all downstream algorithms (template
        match, scan, overlay) work in a consistent axis-aligned frame.
        """
        detected = self.detect_package_orientation(img)
        total = detected + self._angle_offset
        self._last_rotation_angle = total

        if abs(total) < 0.3:
            src = img
        else:
            h, w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2, h / 2), total, 1.0)
            src = cv2.warpAffine(img, M, (w, h),
                                  flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)

        x, y, w, h = self.detect_package_bbox(src)
        pad = 5
        y1 = max(0, y - pad)
        y2 = min(src.shape[0], y + h + pad)
        x1 = max(0, x - pad)
        x2 = min(src.shape[1], x + w + pad)
        cropped = src[y1:y2, x1:x2]
        resized = cv2.resize(cropped,
                              (self.normalized_size, self.normalized_size),
                              interpolation=cv2.INTER_LINEAR)
        return resized

    def set_angle_offset(self, degrees: float):
        """User bias added on top of the auto-detected package angle."""
        self._angle_offset = float(np.clip(degrees, -15.0, 15.0))

    def clear_angle_offset(self):
        self._angle_offset = 0.0

    def set_manual_die_roi(self, pkg_ref: np.ndarray, roi_coords: tuple):
        """Set a manual die ROI from a reference image.
        pkg_ref: normalized 500x500 reference package image.
        roi_coords: (r1, r2, c1, c2) in normalized package space.

        The user's drawn box is treated as a region-of-interest hint — the
        actual die is auto-detected inside that box (darkest rectangular
        region). Template is stored as the die itself, not the whole drawn
        box. This keeps the template die-sized even when the user draws
        generously, so downstream template matching lands tight on the die.
        """
        r1, r2, c1, c2 = roi_coords
        drawn = pkg_ref[r1:r2, c1:c2]
        die_local = self._find_die_in_region(drawn)
        if die_local is not None:
            dlr1, dlr2, dlc1, dlc2 = die_local
            ar1 = r1 + dlr1
            ar2 = r1 + dlr2
            ac1 = c1 + dlc1
            ac2 = c1 + dlc2
            self._die_template = pkg_ref[ar1:ar2, ac1:ac2].copy()
            self._manual_roi_size = (ar2 - ar1, ac2 - ac1)
            self._manual_roi_origin = (ar1, ac1)
        else:
            # Fallback: user drew a box without a detectable die inside.
            self._die_template = drawn.copy()
            self._manual_roi_size = (r2 - r1, c2 - c1)
            self._manual_roi_origin = (r1, c1)

    def _find_die_in_region(self, region: np.ndarray):
        """Locate the actual die inside a user-drawn region. Returns a
        (r1, r2, c1, c2) tuple relative to the region, or None if the drawn
        region is already die-tight (no shrinking needed) or no die-shaped
        blob is found.
        """
        if region.shape[0] < 40 or region.shape[1] < 40:
            return None
        blur = cv2.GaussianBlur(region, (5, 5), 0)
        # Use Otsu to split bright (epoxy/DAP/lead) from dark (die). Works
        # well when the drawn region contains both — which is exactly when
        # shrinking is useful. If the region is already all-die, Otsu's
        # split is unstable, and we'll fall through to "don't shrink".
        _, binary = cv2.threshold(blur, 0, 255,
                                   cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        reg_area = region.shape[0] * region.shape[1]
        cx_r = region.shape[1] / 2
        cy_r = region.shape[0] / 2

        def score(cnt):
            area = cv2.contourArea(cnt)
            if area < reg_area * 0.08:
                return -1
            x, y, w, h = cv2.boundingRect(cnt)
            aspect = w / h if h > 0 else 1.0
            if aspect < 0.4 or aspect > 1.3:
                return -1
            bx = x + w / 2
            by = y + h / 2
            dist = abs(bx - cx_r) + abs(by - cy_r)
            return area - dist * 50

        best = max(contours, key=score)
        if score(best) < 0:
            return None
        x, y, w, h = cv2.boundingRect(best)
        if w < 30 or h < 30:
            return None
        # If the detected blob already fills most of the drawn region, the
        # user drew tight — don't shrink, keep the drawn box so the template
        # covers the full die (including brighter features like bond pads).
        if w > region.shape[1] * 0.85 and h > region.shape[0] * 0.85:
            return None
        return (y, y + h, x, x + w)

    def clear_manual_die_roi(self):
        """Clear manual die ROI, reverting to auto-detection."""
        self._die_template = None
        self._manual_roi_size = None
        self._manual_roi_origin = None
        self.detected_die_coords = None

    def has_manual_die_roi(self) -> bool:
        return self._die_template is not None

    def set_manual_wall(self, wall_coords: dict):
        """Set manual wall reference position from user drawing.
        This is used as the center for edge detection fine-tuning (±20px).
        wall_coords: dict with wall_top, wall_bottom, wall_left, wall_right
        in normalized 500x500 package space.
        """
        self._manual_wall = wall_coords

    def clear_manual_wall(self):
        self._manual_wall = None
        self.detected_wall_coords = None

    def has_manual_wall(self) -> bool:
        return self._manual_wall is not None

    def set_manual_brightness(self, pkg_ref: np.ndarray, roi_coords: tuple):
        """Store a lead-brightness reference sampled from a user-drawn ROI on
        a known-good lead area. Used as the anchor for the epoxy-scan bright
        threshold so it adapts per-lot instead of using the global heuristic.
        roi_coords: (r1, r2, c1, c2) in normalized package space.
        """
        r1, r2, c1, c2 = roi_coords
        sample = pkg_ref[r1:r2, c1:c2]
        if sample.size == 0:
            self._manual_brightness = None
            return
        self._manual_brightness = float(np.percentile(sample, 50))

    def set_manual_brightness_from_mask(self, pkg_ref: np.ndarray,
                                        mask: np.ndarray):
        """Store a lead-brightness reference using a flood-fill mask
        instead of a rectangle. Same semantics as `set_manual_brightness`
        but the sample can be an arbitrary connected region — useful
        when the DAP isn't axis-aligned or has a non-rectangular shape.

        `mask` is uint8 HxW where >0 marks pixels to include.
        """
        if pkg_ref is None or mask is None:
            self._manual_brightness = None
            return
        if pkg_ref.shape[:2] != mask.shape[:2]:
            self._manual_brightness = None
            return
        sample = pkg_ref[mask > 0]
        if sample.size == 0:
            self._manual_brightness = None
            return
        self._manual_brightness = float(np.percentile(sample, 50))

    def clear_manual_brightness(self):
        self._manual_brightness = None

    def has_manual_brightness(self) -> bool:
        return self._manual_brightness is not None

    def set_manual_void_brightness(self, pkg_ref: np.ndarray, roi_coords: tuple):
        """Store a separate brightness reference sampled from the VOID RING
        zone. Used by VoidClassifier only. The ring zone can have different
        baseline brightness than the die center (different material mix:
        lead tips + seal epoxy vs DAP + die). When the user teaches here,
        void detection uses this value directly instead of a proxy.
        roi_coords: (r1, r2, c1, c2) in normalized package space.
        """
        r1, r2, c1, c2 = roi_coords
        sample = pkg_ref[r1:r2, c1:c2]
        if sample.size == 0:
            self._manual_void_brightness = None
            return
        self._manual_void_brightness = float(np.percentile(sample, 50))

    def clear_manual_void_brightness(self):
        self._manual_void_brightness = None

    def has_manual_void_brightness(self) -> bool:
        return self._manual_void_brightness is not None

    def set_manual_void_outer(self, coords: tuple):
        """Outer rectangle for the void search ring (r1, r2, c1, c2)."""
        self._manual_void_outer = tuple(coords)

    def set_manual_void_inner(self, coords: tuple):
        """Inner rectangle for the void search ring (r1, r2, c1, c2)."""
        self._manual_void_inner = tuple(coords)

    def clear_manual_void_outer(self):
        self._manual_void_outer = None

    def clear_manual_void_inner(self):
        self._manual_void_inner = None

    def has_manual_void_outer(self) -> bool:
        return self._manual_void_outer is not None

    def has_manual_void_inner(self) -> bool:
        return self._manual_void_inner is not None

    def set_manual_void_outer_polygon(self, mask: np.ndarray):
        """Store an auto-snapped outer polygon (binary 500×500 mask).

        When set, VoidClassifier uses this mask directly as the void
        ring outer boundary instead of building a rectangle + silhouette
        clip on every frame — the polygon was already computed at draw
        time and accounts for the rounded package corners.
        """
        if mask is None:
            self._manual_void_outer_polygon = None
            return
        self._manual_void_outer_polygon = mask.copy()

    def clear_manual_void_outer_polygon(self):
        self._manual_void_outer_polygon = None

    def has_manual_void_outer_polygon(self) -> bool:
        return self._manual_void_outer_polygon is not None

    def get_void_ring_coords(self) -> tuple:
        """Return (outer, inner) rectangles for the void ring. Falls back to
        sensible defaults if user hasn't drawn them yet so detection still
        runs on lots that haven't been fully taught.
        """
        outer = self._manual_void_outer if self._manual_void_outer else (30, 470, 30, 470)
        inner = self._manual_void_inner if self._manual_void_inner else (80, 420, 80, 420)
        return outer, inner

    def set_detection_params(self, params: dict):
        """Update wall detection parameters."""
        self._wall_params.update(params)

    def get_detection_params(self) -> dict:
        return dict(self._wall_params)

    def _match_template_die(self, pkg: np.ndarray) -> tuple:
        """Template match on an already-axis-aligned pkg (extract_package
        handles chip rotation upstream). Falls back to the taught position
        if match confidence is low — same lot, same die location.
        """
        h, w = self._manual_roi_size
        orig_r, orig_c = self._manual_roi_origin
        taught_box = (orig_r, orig_r + h, orig_c, orig_c + w)
        # Wide enough to absorb per-chip placement drift in a lot (~±12px
        # seen on CLCC-020). Match confidence still filters out wild hits.
        search_margin = 15

        sr1 = max(0, orig_r - search_margin)
        sc1 = max(0, orig_c - search_margin)
        sr2 = min(pkg.shape[0], orig_r + h + search_margin)
        sc2 = min(pkg.shape[1], orig_c + w + search_margin)

        search_region = pkg[sr1:sr2, sc1:sc2]

        tpl = self._die_template
        if tpl is None or search_region.shape[0] < h or search_region.shape[1] < w:
            return taught_box

        result = cv2.matchTemplate(search_region, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)

        if max_val < 0.3:
            return taught_box

        match_x, match_y = max_loc
        r1 = sr1 + match_y
        r2 = r1 + h
        c1 = sc1 + match_x
        c2 = c1 + w

        r1 = max(0, r1)
        r2 = min(pkg.shape[0], r2)
        c1 = max(0, c1)
        c2 = min(pkg.shape[1], c2)

        return (r1, r2, c1, c2)

    def _snap_box_to_die(self, pkg: np.ndarray, box: tuple):
        """Refine a die box to the actual die boundary using intensity levels.
        The die is the DARKEST region in the die area; epoxy sits in a medium
        intensity band, DAP/lead is brightest. A percentile threshold (not
        Otsu) isolates only the die so the box doesn't grow into epoxy, even
        when the user taught a generous box that includes the epoxy area.
        The search window is centered on the matched box but sized to a
        known-reasonable die range so a too-large taught box can't prevent
        shrinking.
        Returns None if no die-like blob is found.
        """
        r1, r2, c1, c2 = box
        # Center the search on the matched box and size it to a reasonable
        # die-fit window (decoupled from taught size). This lets snap shrink
        # a wildly-oversized taught box down to the real die.
        cr = (r1 + r2) // 2
        cc = (c1 + c2) // 2
        half_h = 130
        half_w = 100
        rr1 = max(0, cr - half_h); rr2 = min(pkg.shape[0], cr + half_h)
        cc1 = max(0, cc - half_w); cc2 = min(pkg.shape[1], cc + half_w)
        if rr2 - rr1 < 40 or cc2 - cc1 < 40:
            return None
        roi = pkg[rr1:rr2, cc1:cc2]
        blur = cv2.GaussianBlur(roi, (5, 5), 0)
        # Die occupies the darkest ~25% of the window. This band excludes the
        # epoxy (mid-intensity) by construction.
        thresh = int(np.percentile(blur, 25))
        binary = (blur <= thresh).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        roi_cx = (cc2 - cc1) / 2
        roi_cy = (rr2 - rr1) / 2

        def score(cnt):
            area = cv2.contourArea(cnt)
            if area < 2000:
                return -1
            x, y, w, h = cv2.boundingRect(cnt)
            aspect = w / h if h > 0 else 1.0
            # Die aspect ~0.6–0.85 (taller than wide on this package).
            if aspect < 0.45 or aspect > 1.1:
                return -1
            bx_c = x + w / 2
            by_c = y + h / 2
            dist = abs(bx_c - roi_cx) + abs(by_c - roi_cy)
            return area - dist * 50

        best = max(contours, key=score)
        if score(best) < 0:
            return None
        bx, by, bw, bh = cv2.boundingRect(best)
        nr1 = rr1 + by
        nr2 = rr1 + by + bh
        nc1 = cc1 + bx
        nc2 = cc1 + bx + bw
        return (nr1, nr2, nc1, nc2)

    def detect_die_oriented_box(self, pkg: np.ndarray, bbox: tuple):
        """Inside an axis-aligned die bbox, refine to an ORIENTED box via
        Otsu threshold + largest contour + minAreaRect. The die is darker
        than the surrounding lead area, so a binary split separates it
        cleanly; Canny fragments on die surface defects.
        Returns (4x2 corner points, angle in deg) or (None, 0.0).
        """
        r1, r2, c1, c2 = bbox
        r1 = max(0, r1); r2 = min(pkg.shape[0], r2)
        c1 = max(0, c1); c2 = min(pkg.shape[1], c2)
        # Grow the window slightly so the die boundary isn't clipped
        grow = 8
        rr1 = max(0, r1 - grow); rr2 = min(pkg.shape[0], r2 + grow)
        cc1 = max(0, c1 - grow); cc2 = min(pkg.shape[1], c2 + grow)
        if rr2 <= rr1 + 10 or cc2 <= cc1 + 10:
            return None, 0.0
        roi = pkg[rr1:rr2, cc1:cc2]
        blur = cv2.GaussianBlur(roi, (5, 5), 0)
        # Otsu splits die (darker) from lead area (brighter)
        _, binary = cv2.threshold(blur, 0, 255,
                                   cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # Close small gaps in the die mask from cracks/texture
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, 0.0
        best = max(contours, key=cv2.contourArea)
        roi_area = roi.shape[0] * roi.shape[1]
        best_area = cv2.contourArea(best)
        if best_area < roi_area * 0.15 or len(best) < 5:
            return None, 0.0
        (cx, cy), (w, h), angle = cv2.minAreaRect(best)
        # Fold angle into (-45, 45] so the reported rotation is the short path
        # to axis-aligned regardless of which side minAreaRect treats as "width".
        while angle <= -45:
            angle += 90
        while angle > 45:
            angle -= 90
        box = cv2.boxPoints(((cx, cy), (w, h), angle))
        box[:, 0] += cc1
        box[:, 1] += rr1
        return box, float(angle)

    def detect_die_region(self, pkg: np.ndarray) -> tuple:
        """Detect die bounding box within the normalized package image.
        If a manual die template is set, uses template matching.
        Otherwise falls back to Canny edge detection.
        Returns (row_start, row_end, col_start, col_end).
        Also populates self.detected_die_oriented (4 corner points) and
        self.detected_die_angle when an oriented fit succeeds.
        """
        # pkg is already axis-aligned by extract_package — surface the image
        # rotation on detected_die_angle so the overlay can show it as a tag.
        self.detected_die_oriented = None
        self.detected_die_angle = float(self._last_rotation_angle)
        # Try template matching first if manual ROI is set
        if self._die_template is not None:
            matched = self._match_template_die(pkg)
            if matched is not None:
                return matched

        from config.settings import ROI_SEAL_AREA

        r1_s, r2_s, c1_s, c2_s = ROI_SEAL_AREA
        seal = pkg[r1_s:r2_s, c1_s:c2_s]

        # Edge detection to find die boundary
        blurred = cv2.GaussianBlur(seal, (5, 5), 0)
        edges = cv2.Canny(blurred, 30, 80)

        # Dilate edges to connect them into closed contours
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.dilate(edges, kernel, iterations=2)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return ROI_DIE_CENTER

        seal_area = seal.shape[0] * seal.shape[1]

        # Score each contour: prefer rectangular, centered, appropriately sized
        best = None
        best_score = 0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < seal_area * 0.02 or area > seal_area * 0.50:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            rect_fill = area / (w * h) if w * h > 0 else 0
            cx, cy = x + w / 2, y + h / 2
            center_dist = abs(cx - seal.shape[1] / 2) + abs(cy - seal.shape[0] / 2)
            center_score = max(0, 1 - center_dist / 200)
            score = rect_fill * 0.5 + center_score * 0.3 + (area / seal_area) * 0.2
            if score > best_score:
                best_score = score
                best = (x, y, w, h)

        if best is None:
            return ROI_DIE_CENTER

        x, y, w, h = best

        # Add small padding
        pad = 5
        y1 = max(0, y - pad)
        y2 = min(seal.shape[0], y + h + pad)
        x1 = max(0, x - pad)
        x2 = min(seal.shape[1], x + w + pad)

        # Convert back to full package coordinates
        die_r1 = r1_s + y1
        die_r2 = r1_s + y2
        die_c1 = c1_s + x1
        die_c2 = c1_s + x2

        # Sanity check: Canny result should not be much larger than default
        # If detected die is too big, fall back to default
        def_r1, def_r2, def_c1, def_c2 = ROI_DIE_CENTER
        def_h = def_r2 - def_r1
        def_w = def_c2 - def_c1
        det_h = die_r2 - die_r1
        det_w = die_c2 - die_c1
        if det_h > def_h * 1.5 or det_w > def_w * 1.5:
            return ROI_DIE_CENTER

        return (die_r1, die_r2, die_c1, die_c2)

    def snap_wall_to_edges(self, pkg: np.ndarray, wall_coords: dict,
                           die_coords: tuple = None, search_range: int = 20) -> dict:
        """Snap wall positions to the nearest intensity transition around the
        user-drawn position. Works whether the user is tracing the DAP edge
        (recommended — stable across lead retraction) or the lead tip.
        """
        die = die_coords or self.detected_die_coords or ROI_DIE_CENTER
        dr1, dr2, dc1, dc2 = die
        snapped = {}
        grad_thresh = 3.0

        def _snap_row(center_row, col_start, col_end, scan_toward_die=True):
            r_lo = max(30, center_row - search_range)
            r_hi = min(pkg.shape[0] - 30, center_row + search_range)
            rows = list(range(r_lo, r_hi))
            if len(rows) < 3:
                return center_row
            profile = [float(pkg[r, col_start:col_end].mean()) for r in rows]
            grads = [abs(profile[i + 1] - profile[i]) for i in range(len(profile) - 1)]
            # Pick the STRONGEST gradient in the search window — lead-tip
            # boundaries have sharper transitions than the package outline.
            # Fall back to center if no significant edge is present.
            best_i = max(range(len(grads)), key=lambda k: grads[k])
            if grads[best_i] <= grad_thresh:
                return center_row
            return rows[best_i]

        def _snap_col(center_col, row_start, row_end, scan_toward_die=True):
            c_lo = max(30, center_col - search_range)
            c_hi = min(pkg.shape[1] - 30, center_col + search_range)
            cols = list(range(c_lo, c_hi))
            if len(cols) < 3:
                return center_col
            profile = [float(pkg[row_start:row_end, c].mean()) for c in cols]
            grads = [abs(profile[i + 1] - profile[i]) for i in range(len(profile) - 1)]
            best_i = max(range(len(grads)), key=lambda k: grads[k])
            if grads[best_i] <= grad_thresh:
                return center_col
            return cols[best_i]

        snapped["wall_top"] = _snap_row(
            wall_coords["wall_top"], dc1, dc2, scan_toward_die=True)
        snapped["wall_bottom"] = _snap_row(
            wall_coords["wall_bottom"], dc1, dc2, scan_toward_die=False)
        snapped["wall_left"] = _snap_col(
            wall_coords["wall_left"], dr1, dr2, scan_toward_die=True)
        snapped["wall_right"] = _snap_col(
            wall_coords["wall_right"], dr1, dr2, scan_toward_die=False)

        return snapped

    def refine_wall_to_lead_tips(self, pkg: np.ndarray, wall: dict,
                                  die_coords: tuple,
                                  bright: float = 180.0,
                                  fraction: int = 4,
                                  min_clearance: int = 20) -> dict:
        """Retract each side of the wall to the MEDIAN actual lead-tip
        position (scanned column-by-column / row-by-row). Straight walls
        miss that lead tips vary per column (retracted leads, protruding
        leads, empty inter-lead positions). A median-of-first-bright line
        sits on real lead tips so scan lines stop at lead tips instead of
        drifting through inter-lead gaps into the package body.
        `min_clearance` preserves enough scan range from the die edge so
        the epoxy scan can still find the bright DAP band.
        """
        dr1, dr2, dc1, dc2 = die_coords
        refined = dict(wall)

        def _side_tips(rows_or_cols, along_values, get_val):
            tips = []
            for v in along_values:
                for rc in rows_or_cols:
                    if get_val(rc, v) > bright:
                        tips.append(rc)
                        break
            return tips

        # Top side: for each column, scan from die_top upward
        cols_top = range(dc1, dc2, max(1, (dc2 - dc1) // 40))
        rows_top = range(dr1 - 5, max(refined["wall_top"] - 5, 20), -1)
        tips = _side_tips(rows_top, cols_top, lambda r, c: float(pkg[r, c]))
        if len(tips) >= fraction:
            new_wt = int(np.median(tips))
            # Keep wall at least min_clearance from die to preserve scan range
            refined["wall_top"] = min(new_wt, dr1 - min_clearance)

        # Bottom side
        cols_bot = range(dc1, dc2, max(1, (dc2 - dc1) // 40))
        rows_bot = range(dr2 + 5, min(refined["wall_bottom"] + 5, pkg.shape[0] - 20))
        tips = _side_tips(rows_bot, cols_bot, lambda r, c: float(pkg[r, c]))
        if len(tips) >= fraction:
            new_wb = int(np.median(tips))
            refined["wall_bottom"] = max(new_wb, dr2 + min_clearance)

        # Left side
        rows_left = range(dr1, dr2, max(1, (dr2 - dr1) // 40))
        cols_left = range(dc1 - 5, max(refined["wall_left"] - 5, 20), -1)
        tips = _side_tips(cols_left, rows_left, lambda c, r: float(pkg[r, c]))
        if len(tips) >= fraction:
            new_wl = int(np.median(tips))
            refined["wall_left"] = min(new_wl, dc1 - min_clearance)

        # Right side
        rows_right = range(dr1, dr2, max(1, (dr2 - dr1) // 40))
        cols_right = range(dc2 + 5, min(refined["wall_right"] + 5, pkg.shape[1] - 20))
        tips = _side_tips(cols_right, rows_right, lambda c, r: float(pkg[r, c]))
        if len(tips) >= fraction:
            new_wr = int(np.median(tips))
            refined["wall_right"] = max(new_wr, dc2 + min_clearance)

        return refined

    def detect_dap_edge(self, pkg: np.ndarray, die_coords: tuple,
                        max_scan: int = 60, drop: float = 18.0) -> dict:
        """Detect the DAP (Die Attach Pad) boundary around a die.
        Scans outward from the die on each side and returns the first row /
        column where intensity drops significantly below the near-die level
        (bright DAP → darker epoxy gap). More stable than lead-tip detection
        because DAP size is fixed per package even when leads retract.
        """
        dr1, dr2, dc1, dc2 = die_coords

        def _scan_row(start, direction, col_lo, col_hi):
            col_lo = max(0, col_lo)
            col_hi = min(pkg.shape[1], col_hi)
            if col_hi <= col_lo:
                return start
            # Anchor intensity from the first pixel row just off the die
            anchor_r = start + direction
            if 0 <= anchor_r < pkg.shape[0]:
                anchor = float(pkg[anchor_r, col_lo:col_hi].mean())
            else:
                return start
            fallen = 0
            for i in range(1, max_scan + 1):
                r = start + direction * i
                if r < 0 or r >= pkg.shape[0]:
                    return start + direction * (i - 1)
                row_mean = float(pkg[r, col_lo:col_hi].mean())
                if anchor - row_mean >= drop:
                    fallen += 1
                    if fallen >= 2:
                        return start + direction * (i - 1)
                else:
                    fallen = 0
                    anchor = max(anchor, row_mean)
            return start + direction * max_scan

        def _scan_col(start, direction, row_lo, row_hi):
            row_lo = max(0, row_lo)
            row_hi = min(pkg.shape[0], row_hi)
            if row_hi <= row_lo:
                return start
            anchor_c = start + direction
            if 0 <= anchor_c < pkg.shape[1]:
                anchor = float(pkg[row_lo:row_hi, anchor_c].mean())
            else:
                return start
            fallen = 0
            for i in range(1, max_scan + 1):
                c = start + direction * i
                if c < 0 or c >= pkg.shape[1]:
                    return start + direction * (i - 1)
                col_mean = float(pkg[row_lo:row_hi, c].mean())
                if anchor - col_mean >= drop:
                    fallen += 1
                    if fallen >= 2:
                        return start + direction * (i - 1)
                else:
                    fallen = 0
                    anchor = max(anchor, col_mean)
            return start + direction * max_scan

        dap = {
            "wall_top": _scan_row(dr1, -1, dc1, dc2),
            "wall_bottom": _scan_row(dr2, +1, dc1, dc2),
            "wall_left": _scan_col(dc1, -1, dr1, dr2),
            "wall_right": _scan_col(dc2, +1, dr1, dr2),
        }
        return dap

    def detect_lead_tips(self, pkg: np.ndarray) -> dict:
        """Return wall position.
        If manual wall is set (user teach — recommended at the DAP edge for
        stable scan range that ignores lead retraction), use it as-is.
        Otherwise fall back to INNER_PAD defaults.
        """
        if self._manual_wall is not None:
            self.detected_wall_coords = dict(self._manual_wall)
            return self.detected_wall_coords

        # Default: INNER_PAD
        wall = {
            "wall_top": ROI_INNER_PAD[0],
            "wall_bottom": ROI_INNER_PAD[1],
            "wall_left": ROI_INNER_PAD[2],
            "wall_right": ROI_INNER_PAD[3],
        }
        self.detected_wall_coords = wall
        return wall

    def extract_regions_placeholder(self):
        # Dead code removed - was old edge/dark guard logic
        def_top, def_bot = ROI_INNER_PAD[0], ROI_INNER_PAD[1]
        def_left, def_right = ROI_INNER_PAD[2], ROI_INNER_PAD[3]

        def _find_best_edge_row(edges, r_range, c1, c2):
            best_r, best_d = None, 0
            for r in r_range:
                d = np.mean(edges[r, c1:c2] > 0)
                if d > best_d:
                    best_d = d
                    best_r = r
            return best_r, best_d

        def _find_best_edge_col(edges, c_range, r1, r2):
            best_c, best_d = None, 0
            for c in c_range:
                d = np.mean(edges[r1:r2, c] > 0)
                if d > best_d:
                    best_d = d
                    best_c = c
            return best_c, best_d

        # Fine-tune each side
        r, d = _find_best_edge_row(edges, range(max(30, def_top - search), min(470, def_top + search)), dc1, dc2)
        wall_top = r if d > edge_thresh else def_top

        r, d = _find_best_edge_row(edges, range(max(30, def_bot - search), min(470, def_bot + search)), dc1, dc2)
        wall_bottom = r if d > edge_thresh else def_bot

        c, d = _find_best_edge_col(edges, range(max(30, def_left - search), min(470, def_left + search)), dr1, dr2)
        wall_left = c if d > edge_thresh else def_left

        c, d = _find_best_edge_col(edges, range(max(30, def_right - search), min(470, def_right + search)), dr1, dr2)
        wall_right = c if d > edge_thresh else def_right

        wall = {
            "wall_top": wall_top,
            "wall_bottom": wall_bottom,
            "wall_left": wall_left,
            "wall_right": wall_right,
        }

        # Dark guard: push wall out of LEAD area (very dark < 140)
        # Max push = 15px from reference to prevent overshooting into die area
        dark_thresh = 140
        dark_limit = 0.30
        max_push = 15

        ref_top = wall["wall_top"]
        while wall["wall_top"] < dr1 - 5 and wall["wall_top"] - ref_top < max_push:
            if np.mean(pkg[wall["wall_top"], dc1:dc2] < dark_thresh) > dark_limit:
                wall["wall_top"] += 1
            else:
                break

        ref_bot = wall["wall_bottom"]
        while wall["wall_bottom"] > dr2 + 5 and ref_bot - wall["wall_bottom"] < max_push:
            if np.mean(pkg[wall["wall_bottom"], dc1:dc2] < dark_thresh) > dark_limit:
                wall["wall_bottom"] -= 1
            else:
                break

        ref_left = wall["wall_left"]
        while wall["wall_left"] < dc1 - 5 and wall["wall_left"] - ref_left < max_push:
            if np.mean(pkg[dr1:dr2, wall["wall_left"]] < dark_thresh) > dark_limit:
                wall["wall_left"] += 1
            else:
                break

        ref_right = wall["wall_right"]
        while wall["wall_right"] > dc2 + 5 and ref_right - wall["wall_right"] < max_push:
            if np.mean(pkg[dr1:dr2, wall["wall_right"]] < dark_thresh) > dark_limit:
                wall["wall_right"] -= 1
            else:
                break

        self.detected_wall_coords = wall
        return wall

    def extract_regions(self, pkg: np.ndarray) -> dict:
        """Extract named ROIs from a normalized package image.
        Input must be normalized_size x normalized_size.
        Returns dict of region name -> np.ndarray.
        """
        regions = {}
        # Auto-detect die region and wall (lead tips)
        detected_die = self.detect_die_region(pkg)
        self.detected_die_coords = detected_die
        wall = self.detect_lead_tips(pkg)
        roi_map = {
            "gap_top": ROI_GAP_TOP,
            "gap_bottom": ROI_GAP_BOTTOM,
            "gap_left": ROI_GAP_LEFT,
            "gap_right": ROI_GAP_RIGHT,
            "seal_area": ROI_SEAL_AREA,
            "die_center": detected_die,
            "inner_pad": ROI_INNER_PAD,
        }
        for name, (r1, r2, c1, c2) in roi_map.items():
            r1 = min(r1, pkg.shape[0])
            r2 = min(r2, pkg.shape[0])
            c1 = min(c1, pkg.shape[1])
            c2 = min(c2, pkg.shape[1])
            regions[name] = pkg[r1:r2, c1:c2]
        # Include wall coords and die coords for feature extraction
        regions["wall_coords"] = wall
        regions["die_coords"] = detected_die
        if self._manual_brightness is not None:
            regions["manual_brightness"] = self._manual_brightness
        return regions

    def extract_package_and_regions(self, img: np.ndarray) -> tuple:
        """Convenience: extract package then all regions.
        Returns (normalized_package, regions_dict).
        """
        pkg = self.extract_package(img)
        regions = self.extract_regions(pkg)
        return pkg, regions
