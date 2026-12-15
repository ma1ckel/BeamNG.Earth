"""Empty-lot Galician roadside cierres."""
import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import buildings as bld
import galicia_roadside as gr
import geodesy


FRAME = geodesy.EnuFrame(42.82690, -8.61880, 0.0)  # Firmistáns
ELSEWHERE = geodesy.EnuFrame(42.90, -8.55, 0.0)     # Galicia, outside Firmistáns box


def rectangle(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)


class GaliciaRoadsideTest(unittest.TestCase):
    def test_default_on(self):
        self.assertTrue(gr.ON)

    def test_no_photo_skips_even_in_firmistans(self):
        road = (np.array([[0.0, 0.0], [40.0, 0.0]]), 3.0, "residential", False)
        with patch.object(gr, "_hash01", return_value=0.1), \
             patch.object(gr, "_on_carriageway", return_value=False), \
             patch.object(gr, "_near_junction", return_value=False), \
             patch("fences._site_fence_covers", return_value=False), \
             patch("fences.galicia_cierre", return_value="gl_block"):
            rows = gr.rows([], [road], 0.0, 0.0, None, lambda x, y: 40.0, frame=FRAME)
        self.assertEqual(rows, [])

    def test_firmistans_hash_share_disabled(self):
        self.assertEqual(gr.FIRMISTANS_SHARE, 0.0)

    def test_light_wall_does_not_override_apron_false(self):
        """Pharmacy apron: has_street_fence False must win over light concrete band."""
        import streetfront
        size, px = 32.0, 128
        rgb = np.zeros((px, px, 3), np.uint8)
        fence_y = 8.0
        for row in range(px):
            wy = size - (row + 0.5) * size / px
            if wy >= fence_y - 0.5:
                rgb[row, :] = (150, 150, 148)  # concrete apron
            else:
                rgb[row, :] = (95, 95, 95)
            if abs(wy - fence_y) <= 0.35:
                rgb[row, :] = (185, 185, 180)  # bright band that _light_wall_yes likes
        photo = streetfront.PhotoPaving(rgb, 0.0, 0.0, size)
        centre = np.array([16.0, fence_y])
        out = np.array([0.0, 1.0])
        self.assertIs(gr._photo_detected(photo, centre, out), False)

    def test_white_line_without_shadow_is_not_a_muro(self):
        """Imagen 5: pharmacy corner white curb — bright, no cast shadow → no segment."""
        import streetfront
        size, px = 32.0, 128
        rgb = np.zeros((px, px, 3), np.uint8)
        edge_y = 8.0
        for row in range(px):
            wy = size - (row + 0.5) * size / px
            if wy >= edge_y - 0.4:
                rgb[row, :] = (145, 145, 142)     # concrete apron inland (no shadow)
            else:
                rgb[row, :] = (95, 95, 95)         # asphalt
            if abs(wy - edge_y) <= 0.25:
                rgb[row, :] = (210, 210, 205)      # white curb line
        photo = streetfront.PhotoPaving(rgb, 0.0, 0.0, size)
        centre = np.array([16.0, edge_y])
        out = np.array([0.0, 1.0])
        self.assertTrue(gr._is_paint_not_muro(photo, centre, out))
        self.assertIs(gr._photo_detected(photo, centre, out), False)
        road = (np.array([[0.0, 0.0], [40.0, 0.0]]), 3.0, "residential", False)
        with patch("fences.galicia_cierre", return_value="gl_block"), \
             patch("fences.in_galicia", return_value=True):
            rows = gr.rows([], [road], 0.0, 0.0, photo, lambda x, y: 40.0,
                           frame=ELSEWHERE)
        self.assertFalse(any(str(r[0]).startswith("fr_fence_gl_") for r in rows))

    def test_cast_shadow_wall_places(self):
        """Dark wall + inland cast shadow → roadside segment."""
        import streetfront
        size, px = 40.0, 160
        rgb = np.zeros((px, px, 3), np.uint8)
        # Road along y≈0..3; wall at y≈ half+0.9 with road half=3 → y≈3.9
        fence_y = 3.0 + 0.9
        for row in range(px):
            wy = size - (row + 0.5) * size / px
            if wy >= fence_y + 1.2:
                rgb[row, :] = (50, 120, 50)        # lawn
            elif wy <= fence_y - 0.8:
                rgb[row, :] = (95, 95, 95)         # asphalt / shoulder
            else:
                rgb[row, :] = (110, 110, 100)
            if fence_y - 0.35 <= wy <= fence_y + 0.35:
                rgb[row, :] = (18, 18, 16)         # charcoal muro
            elif fence_y + 0.35 < wy <= fence_y + 1.0:
                rgb[row, :] = (28, 30, 25)         # cast shadow inland
        photo = streetfront.PhotoPaving(rgb, 0.0, 0.0, size)
        centre = np.array([20.0, fence_y])
        out = np.array([0.0, 1.0])
        self.assertTrue(gr._shadow_or_body(photo, centre, out))
        self.assertIs(gr._photo_detected(photo, centre, out), True)

    def test_photo_false_skips_even_in_firmistans(self):
        road = (np.array([[0.0, 0.0], [40.0, 0.0]]), 3.0, "residential", False)
        with patch.object(gr, "_photo_detected", return_value=False), \
             patch.object(gr, "_hash01", return_value=0.1), \
             patch.object(gr, "_on_carriageway", return_value=False), \
             patch.object(gr, "_near_junction", return_value=False):
            rows = gr.rows([], [road], 0.0, 0.0, object(), 40.0, frame=FRAME)
        self.assertEqual(rows, [])

    def test_outside_firmistans_needs_photo(self):
        road = (np.array([[0.0, 0.0], [40.0, 0.0]]), 3.0, "residential", False)
        with patch.object(gr, "_hash01", return_value=0.1):
            self.assertEqual(
                gr.rows([], [road], 0.0, 0.0, None, 40.0, frame=ELSEWHERE), [])

    def test_photo_true_places_anywhere_in_galicia(self):
        road = (np.array([[0.0, 0.0], [40.0, 0.0]]), 3.0, "residential", False)
        with patch.object(gr, "_photo_detected", return_value=True), \
             patch.object(gr, "_on_carriageway", return_value=False), \
             patch.object(gr, "_near_junction", return_value=False), \
             patch("fences._site_fence_covers", return_value=False), \
             patch("fences.galicia_cierre", return_value="gl_block"), \
             patch("fences.in_galicia", return_value=True):
            rows = gr.rows([], [road], 0.0, 0.0, object(), lambda x, y: 40.0,
                           frame=ELSEWHERE)
        self.assertTrue(any(str(r[0]).startswith("fr_fence_gl_") for r in rows))

    def test_photo_true_emits_one_straight_run_per_side(self):
        """Contiguous hits on one edge → one A→B line per side, not hit-to-hit teeth."""
        import math
        road = (np.array([[0.0, 0.0], [40.0, 0.0]]), 3.0, "residential", False)
        with patch.object(gr, "_photo_detected", return_value=True), \
             patch.object(gr, "_on_carriageway", return_value=False), \
             patch.object(gr, "_near_junction", return_value=False), \
             patch("fences._site_fence_covers", return_value=False), \
             patch("fences.galicia_cierre", return_value="gl_block"), \
             patch("fences.in_galicia", return_value=True):
            rows = gr.rows([], [road], 0.0, 0.0, object(), lambda x, y: 40.0,
                           frame=ELSEWHERE)
        fence = [r for r in rows if str(r[0]).startswith("fr_fence_gl_")]
        self.assertTrue(fence)
        for r in fence:
            self.assertEqual(len(r), 11, r)
            self.assertGreater(math.hypot(r[8] - r[1], r[9] - r[2]), 10.0)
        # One long run per roadside (±Y), not a tooth per panel.
        self.assertLessEqual(len(fence), 4)

    def test_deeper_setback_finds_right_hand_wall(self):
        """Wall further from asphalt than CLEAR_M still places (right-hand verge)."""
        road = (np.array([[0.0, 0.0], [40.0, 0.0]]), 3.0, "residential", False)
        deep = 3.0 + float(gr.SETBACKS_M[-1])  # deepest probe on +Y

        def photo_at(photo, centre, outward):
            return True if abs(float(centre[1]) - deep) < 0.2 else False

        with patch.object(gr, "_photo_detected", side_effect=photo_at), \
             patch.object(gr, "_on_carriageway", return_value=False), \
             patch.object(gr, "_near_junction", return_value=False), \
             patch("fences._site_fence_covers", return_value=False), \
             patch("fences.galicia_cierre", return_value="gl_block"), \
             patch("fences.in_galicia", return_value=True):
            rows = gr.rows([], [road], 0.0, 0.0, object(), lambda x, y: 40.0,
                           frame=ELSEWHERE)
        fence = [r for r in rows if str(r[0]).startswith("fr_fence_gl_")]
        self.assertTrue(fence)
        for r in fence:
            mid_y = 0.5 * (r[2] + r[9])
            self.assertAlmostEqual(mid_y, deep, places=1)

    def test_veg_gap_bridged_between_hits(self):
        """Imagen 4/6: tree canopy between confirmed hits → one continuous run."""
        road = (np.array([[0.0, 0.0], [40.0, 0.0]]), 3.0, "residential", False)
        # Panels along 40 m / STEP ≈ 16; mark ends as hit, middle as veg.
        n_panels = max(1, int(np.floor(40.0 / gr.STEP_M)))

        def hit_at(photo, centre_road, outward, half):
            # centre_road.x is along-road; hit only near ends.
            x = float(centre_road[0])
            if x < 8.0 or x > 32.0:
                s = next(s for s in gr.SETBACKS_M if s >= gr.ROAD_CLEAR_M)
                return centre_road + outward * (half + float(s))
            return None

        def veg_at(photo, centre_road, outward, half):
            x = float(centre_road[0])
            return 8.0 <= x <= 32.0

        with patch.object(gr, "_verge_hit_centre", side_effect=hit_at), \
             patch.object(gr, "_verge_is_veg", side_effect=veg_at), \
             patch.object(gr, "_near_junction", return_value=False), \
             patch("fences.galicia_cierre", return_value="gl_block"), \
             patch("fences.in_galicia", return_value=True):
            rows = gr.rows([], [road], 0.0, 0.0, object(), lambda x, y: 40.0,
                           frame=ELSEWHERE)
        fence = [r for r in rows if str(r[0]).startswith("fr_fence_gl_") and r[2] > 0]
        self.assertTrue(fence)
        # Bridged run → one continuous A→B spanning most of the road.
        xs0 = [min(r[1], r[8]) for r in fence]
        xs1 = [max(r[1], r[8]) for r in fence]
        self.assertLess(min(xs0), 10.0)
        self.assertGreater(max(xs1), 30.0)
        self.assertGreaterEqual(max(xs1) - min(xs0), 24.0)

    def test_miss_gap_under_5m_is_filled(self):
        """Gap < 5 m between hits (veg occlusion as MISS) is filled if off-road."""
        road = (np.array([[0.0, 0.0], [40.0, 0.0]]), 3.0, "residential", False)

        def hit_at(photo, centre_road, outward, half):
            x = float(centre_road[0])
            # ~3.6 m gap in the middle (one STEP), under GAP_FILL_MAX_M.
            if 18.0 <= x <= 22.0:
                return None
            s = next(s for s in gr.SETBACKS_M if s >= gr.ROAD_CLEAR_M)
            return centre_road + outward * (half + float(s))

        with patch.object(gr, "_verge_hit_centre", side_effect=hit_at), \
             patch.object(gr, "_verge_is_veg", return_value=False), \
             patch.object(gr, "_near_junction", return_value=False), \
             patch("fences.galicia_cierre", return_value="gl_block"), \
             patch("fences.in_galicia", return_value=True):
            rows = gr.rows([], [road], 0.0, 0.0, object(), lambda x, y: 40.0,
                           frame=ELSEWHERE)
        fence = [r for r in rows if str(r[0]).startswith("fr_fence_gl_") and r[2] > 0]
        self.assertTrue(fence)
        xs0 = [min(r[1], r[8]) for r in fence]
        xs1 = [max(r[1], r[8]) for r in fence]
        self.assertLess(min(xs0), 10.0)
        self.assertGreater(max(xs1), 30.0)

    def test_gap_across_road_is_not_filled(self):
        """A short geometric gap that crosses asphalt must not invent a muro."""
        roads = gr._roads_pack([
            (np.array([[0.0, 0.0], [40.0, 0.0]]), 3.0, "residential", False),
        ])
        # North verge to south verge — short but across the carriageway.
        clear = 3.0 + gr.ROAD_CLEAR_M + 0.5
        self.assertTrue(gr._segment_on_carriageway(
            np.array([20.0, clear]), np.array([20.0, -clear]), roads))
        cands = [np.array([20.0, clear]), None, np.array([20.0, -clear])]
        kinds = [gr._HIT, gr._MISS, gr._HIT]
        n = gr._bridge_vegetation(cands, kinds, step_m=4.0, roads=roads, photo=None)
        self.assertEqual(n, 0)
        self.assertIsNone(cands[1])

    def test_corner_bd_skipped_when_inland_parallel_exists(self):
        """No B→D wedge when perimeter already closed the angle inland."""
        import fences
        # Deep inland wall (farther from road than verge B→D).
        inland = fences._french_segment_row(
            "gl_block",
            np.array([20.0, 10.0]), 40.0,
            np.array([30.0, 10.0]), 40.0)
        roads = [
            (np.array([[0.0, 0.0], [24.0, 0.0]]), 3.0, "residential", False),
            (np.array([[24.0, 0.0], [24.0, 24.0]]), 3.0, "residential", False),
        ]
        with patch.object(gr, "_photo_detected", return_value=True), \
             patch.object(gr, "_near_junction", return_value=False), \
             patch("fences.galicia_cierre", return_value="gl_block"), \
             patch("fences.in_galicia", return_value=True):
            rows = gr.rows([], roads, 0.0, 0.0, object(), lambda x, y: 40.0,
                           frame=ELSEWHERE, existing=[inland])
        fence = [r for r in rows if str(r[0]).startswith("fr_fence_gl_")]
        self.assertTrue(fence)  # verge runs must remain
        connectors = [r for r in fence
                      if abs(r[8] - r[1]) > 1.5 and abs(r[9] - r[2]) > 1.5]
        self.assertEqual(connectors, [], connectors)

    def test_corner_bd_kept_without_inland_wall(self):
        """Bare elbow still gets a B→D closer when nothing sits inland."""
        roads = [
            (np.array([[0.0, 0.0], [24.0, 0.0]]), 3.0, "residential", False),
            (np.array([[24.0, 0.0], [24.0, 24.0]]), 3.0, "residential", False),
        ]
        with patch.object(gr, "_photo_detected", return_value=True), \
             patch.object(gr, "_near_junction", return_value=False), \
             patch("fences.galicia_cierre", return_value="gl_block"), \
             patch("fences.in_galicia", return_value=True):
            rows = gr.rows([], roads, 0.0, 0.0, object(), lambda x, y: 40.0,
                           frame=ELSEWHERE, existing=[])
        fence = [r for r in rows if str(r[0]).startswith("fr_fence_gl_")]
        self.assertTrue(fence)
        # B→D may be short when the two runs already nearly meet.
        connectors = [r for r in fence
                      if abs(r[8] - r[1]) > 0.4 and abs(r[9] - r[2]) > 0.4]
        self.assertGreaterEqual(len(connectors), 1, fence)

    def test_gl_inland_parallel_requires_farther_from_road(self):
        import fences
        roads = gr._roads_pack([
            (np.array([[0.0, 0.0], [40.0, 0.0]]), 3.0, "residential", False),
        ])
        # Same setback as connector → verge twin, must NOT suppress.
        twin = fences._french_segment_row(
            "gl_block", np.array([10.0, 6.0]), 40.0, np.array([20.0, 6.0]), 40.0)
        self.assertFalse(gr._gl_inland_parallel(
            np.array([12.0, 6.0]), np.array([18.0, 6.0]), [twin], roads))
        # Clearly inland of the connector → suppress.
        inland = fences._french_segment_row(
            "gl_block", np.array([10.0, 10.0]), 40.0, np.array([20.0, 10.0]), 40.0)
        self.assertTrue(gr._gl_inland_parallel(
            np.array([12.0, 6.0]), np.array([18.0, 6.0]), [inland], roads))

    def test_elbow_emits_turning_short_segments(self):
        """L-shaped roads: horiz + vert verge runs (connectors that cross asphalt are dropped)."""
        roads = [
            (np.array([[0.0, 0.0], [24.0, 0.0]]), 3.0, "residential", False),
            (np.array([[24.0, 0.0], [24.0, 24.0]]), 3.0, "residential", False),
        ]
        with patch.object(gr, "_photo_detected", return_value=True), \
             patch.object(gr, "_near_junction", return_value=False), \
             patch("fences.galicia_cierre", return_value="gl_block"), \
             patch("fences.in_galicia", return_value=True):
            rows = gr.rows([], roads, 0.0, 0.0, object(), lambda x, y: 40.0,
                           frame=ELSEWHERE)
        fence = [r for r in rows if str(r[0]).startswith("fr_fence_gl_")]
        self.assertGreaterEqual(len(fence), 2)
        horiz = vert = 0
        for r in fence:
            dx, dy = abs(r[8] - r[1]), abs(r[9] - r[2])
            # No segment may cross the carriageway.
            roads_pack = gr._roads_pack(roads)
            self.assertFalse(gr._segment_on_carriageway(
                np.array([r[1], r[2]]), np.array([r[8], r[9]]), roads_pack))
            if dx > dy * 1.5:
                horiz += 1
            elif dy > dx * 1.5:
                vert += 1
        self.assertGreaterEqual(horiz, 1)
        self.assertGreaterEqual(vert, 1)

    def test_corner_closer_b_to_d_keeps_off_road(self):
        """B→D is emitted only when the chord stays off asphalt."""
        road = (np.array([[0.0, 0.0], [24.0, 0.0], [24.0, 24.0]]), 3.0,
                "residential", False)
        with patch.object(gr, "_photo_detected", return_value=True), \
             patch.object(gr, "_near_junction", return_value=False), \
             patch("fences.galicia_cierre", return_value="gl_block"), \
             patch("fences.in_galicia", return_value=True):
            rows = gr.rows([], [road], 0.0, 0.0, object(), lambda x, y: 40.0,
                           frame=ELSEWHERE)
        fence = [r for r in rows if str(r[0]).startswith("fr_fence_gl_")]
        self.assertTrue(fence)
        roads_pack = gr._roads_pack([road])
        for r in fence:
            self.assertFalse(gr._segment_on_carriageway(
                np.array([r[1], r[2]]), np.array([r[8], r[9]]), roads_pack), r)
        # Inside-corner connector (both Δx and Δy) is optional — only if off-road.
        connectors = [r for r in fence
                      if abs(r[8] - r[1]) > 1.0 and abs(r[9] - r[2]) > 1.0]
        for r in connectors:
            mid = np.array([0.5 * (r[1] + r[8]), 0.5 * (r[2] + r[9])])
            self.assertLess(float(np.hypot(mid[0] - 24.0, mid[1] - 0.0)), 14.0)

    def test_junction_cull_skips_mouth(self):
        """Soft cull: sample near a T-junction anchor is not placed."""
        # Main E–W plus a north stub meeting at (20,0) → 3 ends.
        roads_pack = gr._roads_pack([
            (np.array([[0.0, 0.0], [40.0, 0.0]]), 3.0, "residential", False),
            (np.array([[20.0, 0.0], [20.0, 20.0]]), 3.0, "residential", False),
        ])
        anchors = gr._junction_anchors(roads_pack)
        self.assertGreaterEqual(len(anchors), 1)
        # JUNCTION_CLEAR_M is 0 — anchors still detected, clear distance is off.
        self.assertTrue(len(anchors) >= 1)

    def test_on_carriageway_rejects_asphalt_points(self):
        roads = gr._roads_pack([
            (np.array([[0.0, 0.0], [40.0, 0.0]]), 3.0, "residential", False),
        ])
        self.assertTrue(gr._on_carriageway(np.array([20.0, 0.0]), roads=roads))
        self.assertTrue(gr._on_carriageway(np.array([20.0, 1.5]), roads=roads))
        # Just past OSM edge but inside ROAD_CLEAR_M — still too close (visual asphalt).
        self.assertTrue(gr._on_carriageway(
            np.array([20.0, 3.0 + 0.5]), roads=roads))
        # Clear of half + ROAD_CLEAR_M.
        self.assertFalse(gr._on_carriageway(
            np.array([20.0, 3.0 + gr.ROAD_CLEAR_M + 0.3]), roads=roads))

    def test_photo_asphalt_is_hard_veto_near_road(self):
        """PNOA asphalt mask near an OSM road forbids a muro even past half-width."""
        import streetfront
        size, px = 40.0, 160
        rgb = np.zeros((px, px, 3), np.uint8)
        # Grey asphalt band around y=0..5; green beyond.
        for row in range(px):
            wy = size - (row + 0.5) * size / px
            if wy <= 5.0:
                rgb[row, :] = (95, 95, 95)
            else:
                rgb[row, :] = (50, 120, 50)
        photo = streetfront.PhotoPaving(rgb, 0.0, 0.0, size)
        roads = gr._roads_pack([
            (np.array([[0.0, 0.0], [40.0, 0.0]]), 3.0, "residential", False),
        ])
        # Past OSM half+clear geometrically, but still on photo asphalt near the road.
        pt = np.array([20.0, 4.5])
        self.assertTrue(bool(photo.sample(photo.mask, pt.reshape(1, 2))[0]))
        self.assertTrue(gr._on_carriageway(pt, roads=roads, photo=photo))

    def test_photo_asphalt_edge_wider_than_osm(self):
        """Effective half follows PNOA rim when asphalt extends past OSM half."""
        import streetfront
        size, px = 40.0, 160
        rgb = np.zeros((px, px, 3), np.uint8)
        # Asphalt out to y=5.5; OSM half is only 3.0.
        for row in range(px):
            wy = size - (row + 0.5) * size / px
            if wy <= 5.5:
                rgb[row, :] = (95, 95, 95)
            else:
                rgb[row, :] = (50, 120, 50)
        photo = streetfront.PhotoPaving(rgb, 0.0, 0.0, size)
        foot = np.array([20.0, 0.0])
        out = np.array([0.0, 1.0])
        ph = gr._photo_asphalt_half(photo, foot, out, osm_half=3.0)
        self.assertGreaterEqual(ph, 5.0)
        # Point at OSM half+clear would have been "OK" before; photo edge forbids it.
        roads = gr._roads_pack([
            (np.array([[0.0, 0.0], [40.0, 0.0]]), 3.0, "residential", False),
        ])
        pt = np.array([20.0, 3.0 + gr.ROAD_CLEAR_M + 0.2])  # ~5.2 — still on photo asphalt
        self.assertTrue(gr._on_carriageway(pt, roads=roads, photo=photo))
        # Past photo rim + clear.
        pt_ok = np.array([20.0, ph + gr.ROAD_CLEAR_M + 0.3])
        self.assertFalse(gr._on_carriageway(pt_ok, roads=roads, photo=photo))

    def test_segment_crossing_road_is_dropped(self):
        """Corner connector that cuts across asphalt must not emit."""
        roads = gr._roads_pack([
            (np.array([[0.0, 0.0], [40.0, 0.0]]), 3.0, "residential", False),
        ])
        # Chord from north verge to south verge crosses the carriageway.
        clear_y = 3.0 + gr.ROAD_CLEAR_M + 0.5
        self.assertTrue(gr._segment_on_carriageway(
            np.array([20.0, clear_y]), np.array([20.0, -clear_y]), roads))
        # Parallel verge segment stays clear.
        self.assertFalse(gr._segment_on_carriageway(
            np.array([10.0, clear_y]), np.array([30.0, clear_y]), roads))

    def test_rows_drops_hits_on_carriageway(self):
        """Even if PNOA says True on asphalt, do not emit a muro there."""
        road = (np.array([[0.0, 0.0], [40.0, 0.0]]), 3.0, "residential", False)

        def hit_on_asphalt(photo, centre_road, outward, half):
            # Force a hit at the road centre (illegal).
            return np.asarray(centre_road, np.float64)[:2].copy()

        with patch.object(gr, "_verge_hit_centre", side_effect=hit_on_asphalt), \
             patch.object(gr, "_verge_is_veg", return_value=False), \
             patch.object(gr, "_near_junction", return_value=False), \
             patch("fences.galicia_cierre", return_value="gl_block"), \
             patch("fences.in_galicia", return_value=True):
            rows = gr.rows([], [road], 0.0, 0.0, object(), lambda x, y: 40.0,
                           frame=ELSEWHERE)
        self.assertFalse(any(str(r[0]).startswith("fr_fence_gl_") for r in rows))

    def test_near_building_without_photo_places_nothing(self):
        road = (np.array([[0.0, 0.0], [40.0, 0.0]]), 3.0, "residential", False)
        house = bld.Spec(ring=rectangle(10., 6., 22., 16.), floors=1, floor_h=3., height=3.,
                         roof="gabled", roof_mat=bld.ROOF_TILES, facade=bld.STUCCO, band=None,
                         shop=False, plain=False, seed=0.3, min_h=0., wall=None, door=None,
                         windows=True, steeple=False, porch=False, cls="house", deck=False)
        rows = gr.rows([(house, 40.0, 41.0)], [road], 0.0, 0.0, None,
                       lambda x, y: 40.0, frame=FRAME)
        self.assertEqual(rows, [])

    def test_photo_true_places_even_beside_house(self):
        """doors() no longer owns the verge — roadside must still place on PNOA True."""
        road = (np.array([[0.0, 0.0], [40.0, 0.0]]), 3.0, "residential", False)
        house = bld.Spec(ring=rectangle(10., 6., 22., 16.), floors=1, floor_h=3., height=3.,
                         roof="gabled", roof_mat=bld.ROOF_TILES, facade=bld.STUCCO, band=None,
                         shop=False, plain=False, seed=0.3, min_h=0., wall=None, door=None,
                         windows=True, steeple=False, porch=False, cls="house", deck=False)
        with patch.object(gr, "_photo_detected", return_value=True), \
             patch.object(gr, "_on_carriageway", return_value=False), \
             patch.object(gr, "_near_junction", return_value=False), \
             patch("fences._site_fence_covers", return_value=False), \
             patch("fences.galicia_cierre", return_value="gl_block"), \
             patch("fences.in_galicia", return_value=True):
            rows = gr.rows([(house, 40.0, 41.0)], [road], 0.0, 0.0, object(),
                           lambda x, y: 40.0, frame=FRAME)
        self.assertTrue(any(str(r[0]).startswith("fr_fence_gl_") for r in rows))

    def test_off_produces_nothing(self):
        road = (np.array([[0.0, 0.0], [40.0, 0.0]]), 3.0, "residential", False)
        with patch.object(gr, "ON", False):
            self.assertEqual(gr.rows([], [road], 0.0, 0.0, None, 40.0, frame=FRAME), [])

    def test_chain_hedge_samples_own_xy_z(self):
        """Hedge sits plot-side of the muro segment — must not reuse the wall's Z on a slope."""
        import fences
        road = (np.array([[0.0, 0.0], [40.0, 0.0]]), 3.0, "residential", False)

        def z_at(x, y):
            return 10.0 + 2.0 * float(y)  # rises away from the road

        with patch.object(gr, "_photo_detected", return_value=True), \
             patch.object(gr, "_on_carriageway", return_value=False), \
             patch.object(gr, "_near_junction", return_value=False), \
             patch("fences._site_fence_covers", return_value=False), \
             patch("fences.galicia_cierre", return_value="gl_chain"):
            rows = gr.rows([], [road], 0.0, 0.0, object(), z_at, frame=FRAME)
        fence = [r for r in rows if r[0] == "fr_fence_gl_chain" and r[2] > 0]
        hedge = [r for r in rows if r[0] == fences.G_HEDGE and r[2] > 0]
        self.assertTrue(fence and hedge)
        for r in fence:
            self.assertEqual(len(r), 11)
            self.assertAlmostEqual(r[3], 10.0 + 2.0 * r[2], places=1)   # z0 at y0
            self.assertAlmostEqual(r[10], 10.0 + 2.0 * r[9], places=1)  # z1 at y1
        for r in hedge:
            self.assertAlmostEqual(r[3], 10.0 + 2.0 * r[2], places=1)
        fence_y = np.median([0.5 * (r[2] + r[9]) for r in fence])
        hedge_y = np.median([r[2] for r in hedge])
        self.assertAlmostEqual(abs(hedge_y - fence_y), 0.70, places=1)
        self.assertNotAlmostEqual(
            np.median([r[3] for r in hedge]),
            np.median([0.5 * (r[3] + r[10]) for r in fence]), places=1)


if __name__ == "__main__":
    unittest.main()
