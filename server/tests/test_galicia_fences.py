"""Galician property cierres (gl_chain / gl_hercules / gl_block)."""
import math
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import buildings as bld
import fences
import geodesy
import roads


FRAME = geodesy.EnuFrame(42.82690, -8.61880, 0.0)  # Firmistáns / Ames
STREET = roads.Spec(6., "paved", True, "residential")
STREETS = [("street", STREET, np.array([[-20., 0., 0.], [40., 0., 0.]]), -8.61880)]


def flat(x, y):
    return np.zeros(len(np.atleast_1d(x)))


def rectangle(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)


class GaliciaSegmentRowTest(unittest.TestCase):
    def test_french_segment_row_wire(self):
        row = fences._french_segment_row("gl_block", (1.0, 2.0), 10.0, (5.0, 2.0), 11.0)
        self.assertEqual(row[0], "fr_fence_gl_block")
        self.assertEqual(len(row), 11)
        self.assertEqual(row[1:4], [1.0, 2.0, 10.0])
        self.assertEqual(row[8:11], [5.0, 2.0, 11.0])
        self.assertAlmostEqual(row[4], 0.0, places=1)  # eastbound
        self.assertEqual(row[6], fences.FR_HEIGHTS["gl_block"])


class GaliciaCierrePickTest(unittest.TestCase):
    def test_thickness_follows_setback(self):
        # Tight setback → solid block wall most often.
        with patch("furniture._h01", return_value=0.2):
            self.assertEqual(fences.galicia_cierre(0.1, depth=2.0, local=True), "gl_block")
        # Deep yard → thin chain+hedge.
        with patch("furniture._h01", return_value=0.2):
            self.assertEqual(fences.galicia_cierre(0.1, depth=10.0), "gl_chain")
        # Medium yard mid-hash → Hércules.
        with patch("furniture._h01", return_value=0.2):
            self.assertEqual(fences.galicia_cierre(0.1, depth=5.0), "gl_hercules")

    def test_all_three_styles_reachable(self):
        styles = set()
        for r in (0.1, 0.5, 0.9):
            with patch("furniture._h01", return_value=r):
                styles.add(fences.galicia_cierre(0.1, depth=5.0))
                styles.add(fences.galicia_cierre(0.1, depth=2.0))
                styles.add(fences.galicia_cierre(0.1, depth=12.0))
        self.assertEqual(styles, {"gl_chain", "gl_hercules", "gl_block"})

    def test_catalog_heights_and_thickness(self):
        for style in ("gl_chain", "gl_hercules", "gl_block"):
            self.assertIn(style, fences.FR_HEIGHTS)
            self.assertIn(style, fences.GL_THICK_HALF_M)
        # Reality: chain thinnest, block/hercules thicker.
        self.assertLess(fences.GL_THICK_HALF_M["gl_chain"], fences.GL_THICK_HALF_M["gl_block"])
        self.assertLessEqual(fences.GL_THICK_HALF_M["gl_chain"], fences.GL_THICK_HALF_M["gl_hercules"])

    def test_in_galicia(self):
        self.assertTrue(fences.in_galicia(42.827, -8.619))
        self.assertFalse(fences.in_galicia(40.4, -3.7))  # Madrid
        self.assertFalse(fences.in_galicia(48.82, 7.78))  # Alsace


class GaliciaRowsTest(unittest.TestCase):
    def test_garden_gets_a_galician_cierre_with_gate_gap(self):
        ring = rectangle(4., 12., 17., 23.)
        house = SimpleNamespace(door=(0, 6.5), seed=0.42, cls="house", roof="gabled", shop=False)
        green = [rectangle(4., 4., 17., 12.)]
        args = (FRAME, [(house, ring)], [ring], [], STREETS, [], [], green)
        with patch("furniture._h01", return_value=0.25), \
             patch("fences._site_fence_covers", return_value=False):
            rows = fences.galicia_rows(*args, [], flat, None)
        self.assertGreaterEqual(len(rows), 3)
        groups = {r[0] for r in rows}
        self.assertTrue(groups & {"fr_fence_gl_chain", "fr_fence_gl_hercules", "fr_fence_gl_block",
                                  fences.G_HEDGE})
        # Gate gap: no panel centred on the entry (~x=10.5 like the French test).
        self.assertTrue(all(abs(r[1] - 10.5) > 1.5 for r in rows if r[0].startswith("fr_fence_")))

    def test_chain_style_places_a_hedge_behind(self):
        ring = rectangle(4., 12., 17., 23.)
        house = SimpleNamespace(door=(0, 6.5), seed=0.1, cls="house", roof="gabled", shop=False)
        green = [rectangle(4., 4., 17., 12.)]
        args = (FRAME, [(house, ring)], [ring], [], STREETS, [], [], green)
        with patch("furniture._h01", return_value=0.25), \
             patch("fences.galicia_cierre", return_value="gl_chain"), \
             patch("fences._site_fence_covers", return_value=False):
            rows = fences.galicia_rows(*args, [], flat, None)
        self.assertTrue(any(r[0] == "fr_fence_gl_chain" for r in rows))
        self.assertTrue(any(r[0] == fences.G_HEDGE for r in rows))
        # Hedge sits plot-inward (larger y) of the fence.
        fence_y = np.median([r[2] for r in rows if r[0] == "fr_fence_gl_chain"])
        hedge_y = np.median([r[2] for r in rows if r[0] == fences.G_HEDGE])
        self.assertGreater(hedge_y, fence_y)

    def test_site_fence_parcel_is_skipped(self):
        ring = rectangle(4., 12., 17., 23.)
        house = SimpleNamespace(door=(0, 6.5), seed=0.42, cls="house", roof="gabled", shop=False)
        green = [rectangle(4., 4., 17., 12.)]
        args = (FRAME, [(house, ring)], [ring], [], STREETS, [], [], green)
        with patch("furniture._h01", return_value=0.25), \
             patch("fences._site_fence_covers", return_value=True):
            self.assertEqual(fences.galicia_rows(*args, [], flat, None), [])

    def test_outside_galicia_is_skipped(self):
        madrid = geodesy.EnuFrame(40.42, -3.70, 0.0)
        ring = rectangle(4., 12., 17., 23.)
        house = SimpleNamespace(door=(0, 6.5), seed=0.42, cls="house", roof="gabled", shop=False)
        streets = [("street", STREET, np.array([[-20., 0., 0.], [40., 0., 0.]]), -3.70)]
        args = (madrid, [(house, ring)], [ring], [], streets, [], [], [rectangle(4., 4., 17., 12.)])
        with patch("furniture._h01", return_value=0.25):
            self.assertEqual(fences.galicia_rows(*args, [], flat, None), [])


class GaliciaFrontFenceViaDoorsTest(unittest.TestCase):
    """Primary path: buildings.doors(galicia_fences=True) — no BNE_EU_ROAD_DETAILS needed."""

    def test_flat_roof_house_gets_a_cierre(self):
        # d is a UNIT tangent (same as doors() passes).
        a, d = np.array([10.0, 8.0]), np.array([1.0, 0.0])
        spec = bld.Spec(ring=rectangle(10., 8., 22., 18.), floors=2, floor_h=3., height=6.,
                        roof="flat", roof_mat=bld.ROOF_FLAT, facade=bld.STUCCO, band=None,
                        shop=False, plain=False, seed=0.3, min_h=0., wall=None, door=None,
                        windows=True, steeple=False, porch=False, cls="house", deck=False)
        A, D, L2, half = np.array([-50.0, 0.0]), np.array([250.0, 0.0]), 250.0 ** 2, 4.0
        rows = bld._galicia_front_fence(spec, a, d, 12.0, 0.5, A, D, L2, half, 40.0, False, None)
        self.assertTrue(rows)
        groups = {r[0] for r in rows}
        self.assertTrue(groups & {"fr_fence_gl_chain", "fr_fence_gl_hercules", "fr_fence_gl_block"})
        self.assertTrue(all(abs(r[2] - (4.0 + bld.GALICIA_FENCE_BACK_M)) < 0.05
                            for r in rows if r[0].startswith("fr_fence_")))

    def test_fence_yaw_follows_house_wall_not_road(self):
        """Skewed house vs road: muro stays parallel to the facade (like 43B / finca line)."""
        # House street wall along ~26.5°, road along x-axis.
        ang = math.radians(26.5)
        d = np.array([math.cos(ang), math.sin(ang)])
        a = np.array([10.0, 9.0])
        spec = SimpleNamespace(seed=0.3)
        A, D, L2, half = np.array([-50.0, 0.0]), np.array([250.0, 0.0]), 250.0 ** 2, 3.5
        rows = bld._galicia_front_fence(spec, a, d, 12.0, 0.5, A, D, L2, half, 40.0, False, None)
        self.assertTrue(rows)
        fence = [r for r in rows if str(r[0]).startswith("fr_fence_")]
        self.assertTrue(fence)
        want = round(math.degrees(ang) % 360.0, 1)
        for r in fence:
            self.assertAlmostEqual(r[4], want, places=1)
        # Must NOT follow the road tangent (yaw 0).
        self.assertGreater(abs(want), 5.0)

    def test_panels_stay_clear_of_carriageway(self):
        a, d = np.array([10.0, 8.0]), np.array([1.0, 0.0])
        spec = SimpleNamespace(seed=0.3)
        A, D, L2, half = np.array([-50.0, 0.0]), np.array([250.0, 0.0]), 250.0 ** 2, 4.0
        # Road pack covering y≈0 with half=4 → edge at y=4; fence must stay ≥ ROAD_CLEAR past that.
        roads = (np.array([[-50.0, 0.0]]), np.array([[200.0, 0.0]]), np.array([4.0]))
        rows = bld._galicia_front_fence(spec, a, d, 12.0, 0.5, A, D, L2, half, 40.0, False, roads)
        fence = [r for r in rows if str(r[0]).startswith("fr_fence_")]
        self.assertTrue(fence)
        min_y = 4.0 + bld.GALICIA_ROAD_CLEAR_M - 0.05
        self.assertTrue(all(r[2] >= min_y for r in fence))

    def test_panels_sample_ground_z_not_house_gmin(self):
        """Road-cut slopes: each panel/hedge uses z_at at its own XY, not the house pad (Firmistáns float)."""
        a, d = np.array([10.0, 8.0]), np.array([1.0, 0.0])
        spec = SimpleNamespace(seed=0.3)
        A, D, L2, half = np.array([-50.0, 0.0]), np.array([250.0, 0.0]), 250.0 ** 2, 4.0
        house_gmin = 100.0

        def z_at(x, y):
            return 10.0 + 0.5 * float(x)   # sloping verge well below the pad

        with patch("fences.galicia_cierre", return_value="gl_chain"):
            rows = bld._galicia_front_fence(
                spec, a, d, 12.0, 0.5, A, D, L2, half, house_gmin, False, None, z_at=z_at)
        self.assertTrue(rows)
        for r in rows:
            self.assertNotAlmostEqual(r[3], house_gmin, places=1)
            self.assertAlmostEqual(r[3], 10.0 + 0.5 * r[1], places=1)
            if str(r[0]).startswith("fr_fence_gl_") and len(r) >= 11:
                self.assertAlmostEqual(r[10], 10.0 + 0.5 * r[8], places=1)

    def test_doors_places_galicia_fence_with_photo(self):
        """Legacy doors front fence only when galicia_roadside is off."""
        ring = rectangle(10., 8., 22., 18.)
        spec = bld.Spec(ring=ring, floors=2, floor_h=3., height=6., roof="flat",
                        roof_mat=bld.ROOF_FLAT, facade=bld.STUCCO, band=None, shop=False,
                        plain=False, seed=0.11, min_h=0., wall=None, door=None, windows=True,
                        steeple=False, porch=False, cls="house", deck=False)
        road = (np.array([(-50.0, 0.0), (200.0, 0.0)]), 4.0, "residential", False)
        fence_y = 4.0 + bld.GALICIA_FENCE_BACK_M
        photo = OrthoFenceDetectTest()._photo(with_fence=True, fence_y=fence_y)
        with patch("galicia_roadside.ON", False):
            rows = bld.doors([(spec, 40.0, 41.0)], [road], 0.0, 0.0,
                             infer_fences=False, galicia_fences=True, photo=photo,
                             z_at=lambda x, y: 40.0)
        fence = [r for r in rows if str(r[0]).startswith("fr_fence_gl_")]
        self.assertTrue(fence, "Galician cierre must appear when orthophoto confirms")
        self.assertTrue(any(r[0] == "door" for r in rows))

    def test_doors_skips_galicia_fence_when_roadside_on(self):
        """PNOA verge is owned by galicia_roadside — doors must not double-place."""
        ring = rectangle(10., 8., 22., 18.)
        spec = bld.Spec(ring=ring, floors=2, floor_h=3., height=6., roof="flat",
                        roof_mat=bld.ROOF_FLAT, facade=bld.STUCCO, band=None, shop=False,
                        plain=False, seed=0.11, min_h=0., wall=None, door=None, windows=True,
                        steeple=False, porch=False, cls="house", deck=False)
        road = (np.array([(-50.0, 0.0), (200.0, 0.0)]), 4.0, "residential", False)
        fence_y = 4.0 + bld.GALICIA_FENCE_BACK_M
        photo = OrthoFenceDetectTest()._photo(with_fence=True, fence_y=fence_y)
        with patch("galicia_roadside.ON", True):
            rows = bld.doors([(spec, 40.0, 41.0)], [road], 0.0, 0.0,
                             infer_fences=False, galicia_fences=True, photo=photo,
                             z_at=lambda x, y: 40.0)
        self.assertFalse(any(str(r[0]).startswith("fr_fence_gl_") for r in rows))
        self.assertTrue(any(r[0] == "door" for r in rows))

    def test_doors_skips_shop_galicia_fence(self):
        ring = rectangle(10., 8., 22., 18.)
        spec = bld.Spec(ring=ring, floors=1, floor_h=3., height=3., roof="flat",
                        roof_mat=bld.ROOF_FLAT, facade=bld.STUCCO, band=None, shop=True,
                        plain=False, seed=0.11, min_h=0., wall=None, door=None, windows=True,
                        steeple=False, porch=False, cls="retail", deck=False)
        road = (np.array([(-50.0, 0.0), (200.0, 0.0)]), 4.0, "residential", False)
        fence_y = 4.0 + bld.GALICIA_FENCE_BACK_M
        photo = OrthoFenceDetectTest()._photo(with_fence=True, fence_y=fence_y)
        rows = bld.doors([(spec, 40.0, 41.0)], [road], 0.0, 0.0,
                         infer_fences=False, galicia_fences=True, photo=photo,
                         z_at=lambda x, y: 40.0)
        self.assertFalse(any(str(r[0]).startswith("fr_fence_gl_") for r in rows))

    def test_doors_skips_galicia_fence_without_z_at(self):
        """No z_at → no street fence (would float on house gmin over a road cut)."""
        ring = rectangle(10., 8., 22., 18.)
        spec = bld.Spec(ring=ring, floors=2, floor_h=3., height=6., roof="flat",
                        roof_mat=bld.ROOF_FLAT, facade=bld.STUCCO, band=None, shop=False,
                        plain=False, seed=0.11, min_h=0., wall=None, door=None, windows=True,
                        steeple=False, porch=False, cls="house", deck=False)
        road = (np.array([(-50.0, 0.0), (200.0, 0.0)]), 4.0, "residential", False)
        rows = bld.doors([(spec, 100.0, 101.0)], [road], 0.0, 0.0,
                         infer_fences=False, galicia_fences=True)
        self.assertFalse(any(str(r[0]).startswith("fr_fence_gl_") for r in rows))
        self.assertFalse(any(r[0] == fences.G_HEDGE for r in rows))
        self.assertTrue(any(r[0] == "door" for r in rows))

    def test_chain_adds_hedge_behind(self):
        a, d = np.array([10.0, 8.0]), np.array([1.0, 0.0])
        spec = SimpleNamespace(seed=0.3)
        A, D, L2, half = np.array([-50.0, 0.0]), np.array([250.0, 0.0]), 250.0 ** 2, 4.0
        with patch("fences.galicia_cierre", return_value="gl_chain"):
            rows = bld._galicia_front_fence(spec, a, d, 12.0, 0.5, A, D, L2, half, 40.0, False, None)
        self.assertTrue(any(r[0] == "fr_fence_gl_chain" for r in rows))
        self.assertTrue(any(r[0] == fences.G_HEDGE for r in rows))
        fy = np.median([r[2] for r in rows if r[0] == "fr_fence_gl_chain"])
        hy = np.median([r[2] for r in rows if r[0] == fences.G_HEDGE])
        self.assertAlmostEqual(hy - fy, bld.GALICIA_HEDGE_IN_M, places=2)


class OrthoFenceDetectTest(unittest.TestCase):
    """Phase A: detect street-front cierres from a synthetic orthophoto."""

    def _photo(self, with_fence, fence_y=10.0, size=32.0, px=128):
        """Synthetic orthophoto: dry field south of fence_y, green lawn north; optional dark fence."""
        import streetfront
        rgb = np.zeros((px, px, 3), np.uint8)
        # sample(): row 0 is north (y0+size), last row is south (y0).
        for row in range(px):
            wy = size - (row + 0.5) * size / px
            if wy >= fence_y + 0.55:
                rgb[row, :] = (50, 120, 50)       # lawn
            elif wy <= fence_y - 0.9:
                rgb[row, :] = (160, 125, 75)      # dry field
            else:
                rgb[row, :] = (95, 105, 70)       # soft open edge (no dark line)
        if with_fence:
            for row in range(px):
                wy = size - (row + 0.5) * size / px
                if fence_y - 0.35 <= wy <= fence_y + 0.35:
                    rgb[row, :] = (18, 18, 16)    # charcoal fence
                elif fence_y + 0.35 < wy <= fence_y + 0.95:
                    rgb[row, :] = (32, 34, 28)    # shadow on lawn side
        return streetfront.PhotoPaving(rgb, 0.0, 0.0, size)

    def test_dark_fence_line_scores_high(self):
        import streetfront
        photo = self._photo(with_fence=True, fence_y=10.0)
        centre = np.array([16.0, 10.0])
        out = np.array([0.0, 1.0])       # toward house / lawn
        score = float(photo.fence_score([centre - out * 1.2], [out])[0])
        self.assertGreaterEqual(score, streetfront.FENCE_SCORE_YES)
        self.assertIs(streetfront.has_street_fence(photo, centre, out, depth=8.0), True)

    def test_open_lawn_scores_low(self):
        import streetfront
        photo = self._photo(with_fence=False, fence_y=10.0)
        centre = np.array([16.0, 10.0])
        out = np.array([0.0, 1.0])
        score = float(photo.fence_score([centre - out * 1.2], [out])[0])
        self.assertLessEqual(score, streetfront.FENCE_SCORE_NO)
        self.assertIs(streetfront.has_street_fence(photo, centre, out, depth=8.0), False)

    def test_white_road_edge_paint_is_not_a_muro(self):
        """PNOA curb paint: bright ribbon on asphalt — looks like a wall from nadir."""
        import streetfront
        size, px = 32.0, 128
        rgb = np.zeros((px, px, 3), np.uint8)
        edge_y = 8.0
        for row in range(px):
            wy = size - (row + 0.5) * size / px
            if wy >= edge_y + 0.4:
                rgb[row, :] = (50, 120, 50)        # lawn (plot)
            elif wy <= edge_y - 1.2:
                rgb[row, :] = (95, 95, 95)         # asphalt
            else:
                rgb[row, :] = (110, 110, 108)      # soft shoulder
            if abs(wy - edge_y) <= 0.25:
                rgb[row, :] = (210, 210, 205)      # white edge line on pavement
        photo = streetfront.PhotoPaving(rgb, 0.0, 0.0, size)
        centre = np.array([16.0, edge_y])
        out = np.array([0.0, 1.0])
        self.assertTrue(streetfront.looks_like_road_paint(photo, centre, out))
        self.assertIs(streetfront.has_street_fence(photo, centre, out, depth=8.0), False)

    def test_paved_apron_is_not_a_muro(self):
        """Pharmacy plaza: concrete from verge to facade — no cierre (Guimaráns)."""
        import streetfront
        size, px = 32.0, 128
        rgb = np.zeros((px, px, 3), np.uint8)
        fence_y = 8.0
        for row in range(px):
            wy = size - (row + 0.5) * size / px
            if wy >= fence_y + 6.0:
                rgb[row, :] = (180, 180, 175)      # building roof / pale
            elif wy >= fence_y - 0.5:
                rgb[row, :] = (140, 140, 138)      # concrete apron
            else:
                rgb[row, :] = (95, 95, 95)         # asphalt
            # Dark curb line that would otherwise score as a fence valley.
            if abs(wy - fence_y) <= 0.3:
                rgb[row, :] = (25, 25, 22)
        photo = streetfront.PhotoPaving(rgb, 0.0, 0.0, size)
        centre = np.array([16.0, fence_y])
        out = np.array([0.0, 1.0])
        self.assertTrue(streetfront.looks_like_paved_apron(photo, centre, out, depth=8.0))
        self.assertFalse(streetfront.looks_like_cast_shadow(photo, centre, out, reach_m=8.0))
        self.assertIs(streetfront.has_street_fence(photo, centre, out, depth=8.0), False)

    def test_cast_shadow_wall_is_a_muro(self):
        """Guimaráns: dark wall + inland cast shadow — place even with short gravel hardscape."""
        import streetfront
        size, px = 32.0, 128
        rgb = np.zeros((px, px, 3), np.uint8)
        fy = 8.0
        for row in range(px):
            wy = size - (row + 0.5) * size / px
            if wy >= fy + 3.5:
                rgb[row, :] = (50, 120, 50)        # lawn behind
            elif wy >= fy + 0.9:
                rgb[row, :] = (145, 145, 142)      # short gravel strip
            elif wy >= fy - 0.4:
                rgb[row, :] = (20, 20, 18)         # wall
            elif wy >= fy - 1.0:
                rgb[row, :] = (35, 35, 30)
            else:
                rgb[row, :] = (95, 95, 95)         # asphalt
            if fy + 0.35 < wy <= fy + 1.0:
                rgb[row, :] = (28, 30, 25)         # cast shadow inland
        photo = streetfront.PhotoPaving(rgb, 0.0, 0.0, size)
        centre = np.array([16.0, fy])
        out = np.array([0.0, 1.0])
        self.assertFalse(streetfront.looks_like_paved_apron(photo, centre, out, depth=8.0))
        self.assertIs(streetfront.has_street_fence(photo, centre, out, depth=8.0), True)

    def test_thick_dark_wall_flush_to_facade_is_a_muro(self):
        """Tight setback: thick charcoal strip then roof — not an open pharmacy apron."""
        import streetfront
        size, px = 32.0, 128
        rgb = np.zeros((px, px, 3), np.uint8)
        fy = 8.0
        for row in range(px):
            wy = size - (row + 0.5) * size / px
            if wy >= fy + 2.0:
                rgb[row, :] = (170, 165, 160)      # roof
            elif wy >= fy - 0.35:
                rgb[row, :] = (18, 18, 16)
            elif wy >= fy - 0.9:
                rgb[row, :] = (30, 30, 28)
            else:
                rgb[row, :] = (95, 95, 95)
            if fy + 0.35 < wy <= fy + 1.1:
                rgb[row, :] = (25, 25, 22)
        photo = streetfront.PhotoPaving(rgb, 0.0, 0.0, size)
        centre = np.array([16.0, fy])
        out = np.array([0.0, 1.0])
        self.assertTrue(streetfront.looks_like_dark_wall_body(photo, centre, out))
        self.assertTrue(streetfront.looks_like_cast_shadow(photo, centre, out, reach_m=8.0))
        self.assertIs(streetfront.has_street_fence(photo, centre, out, depth=8.0), True)

    def test_cast_shadow_beats_road_paint_reject(self):
        """Wall ~1 m off asphalt: paved_share toward road looks like paint — cast must win."""
        import streetfront
        size, px = 32.0, 128
        rgb = np.zeros((px, px, 3), np.uint8)
        fy = 8.0
        for row in range(px):
            wy = size - (row + 0.5) * size / px
            if wy >= fy + 3.0:
                rgb[row, :] = (50, 120, 50)
            elif wy >= fy - 0.4:
                rgb[row, :] = (18, 18, 16)         # thick dark wall
            else:
                rgb[row, :] = (95, 95, 95)         # asphalt close — paint trap
            if fy + 0.35 < wy <= fy + 1.2:
                rgb[row, :] = (28, 28, 26)
        photo = streetfront.PhotoPaving(rgb, 0.0, 0.0, size)
        centre = np.array([16.0, fy])
        out = np.array([0.0, 1.0])
        # Toward-road samples are paved asphalt — would False without cast-first.
        self.assertTrue(streetfront.looks_like_road_paint(photo, centre, out)
                        or streetfront.looks_like_dark_wall_body(photo, centre, out))
        self.assertTrue(streetfront.looks_like_dark_wall_body(photo, centre, out))
        self.assertIs(streetfront.has_street_fence(photo, centre, out, depth=8.0), True)

    def test_no_photo_skips_fence(self):
        a, d = np.array([10.0, 8.0]), np.array([1.0, 0.0])
        A, D, L2, half = np.array([-50.0, 0.0]), np.array([250.0, 0.0]), 250.0 ** 2, 4.0
        self.assertFalse(bld._galicia_want_fence(None, a, d, 12.0, A, D, L2, half, 0.11))
        fence_y = 4.0 + bld.GALICIA_FENCE_BACK_M
        photo = self._photo(with_fence=True, fence_y=fence_y)
        self.assertTrue(bld._galicia_want_fence(photo, a, d, 12.0, A, D, L2, half, 0.5))

    def test_photo_false_suppresses_fence(self):
        """Open apron / no dark line → no invented muro (Guimaráns pharmacy)."""
        a, d = np.array([10.0, 8.0]), np.array([1.0, 0.0])
        A, D, L2, half = np.array([-50.0, 0.0]), np.array([250.0, 0.0]), 250.0 ** 2, 4.0
        fence_y = 4.0 + bld.GALICIA_FENCE_BACK_M
        photo = self._photo(with_fence=False, fence_y=fence_y)
        self.assertFalse(bld._galicia_want_fence(photo, a, d, 12.0, A, D, L2, half, 0.11))
        self.assertEqual(bld.GALICIA_FENCE_SHARE, 0.0)

    def test_doors_respects_photo_true(self):
        """doors() only places gl_* when roadside is OFF; roadside owns the verge when ON."""
        ring = rectangle(10., 8., 22., 18.)
        spec = bld.Spec(ring=ring, floors=2, floor_h=3., height=6., roof="flat",
                        roof_mat=bld.ROOF_FLAT, facade=bld.STUCCO, band=None, shop=False,
                        plain=False, seed=0.5, min_h=0., wall=None, door=None, windows=True,
                        steeple=False, porch=False, cls="house", deck=False)
        road = (np.array([(-50.0, 0.0), (200.0, 0.0)]), 4.0, "residential", False)
        fence_y = 4.0 + bld.GALICIA_FENCE_BACK_M
        with patch("buildings._hash01", side_effect=lambda seed, *rest: (
                0.99 if rest and rest[0] == "es-fence" else 0.1)), \
             patch("galicia_roadside.ON", False):
            none_rows = bld.doors([(spec, 40.0, 41.0)], [road], 0.0, 0.0,
                                  infer_fences=False, galicia_fences=True, photo=None,
                                  z_at=lambda x, y: 40.0)
            self.assertFalse(any(str(r[0]).startswith("fr_fence_gl_") for r in none_rows))
            yes_rows = bld.doors([(spec, 40.0, 41.0)], [road], 0.0, 0.0,
                                 infer_fences=False, galicia_fences=True,
                                 photo=self._photo(with_fence=True, fence_y=fence_y),
                                 z_at=lambda x, y: 40.0)
            self.assertTrue(any(str(r[0]).startswith("fr_fence_gl_") for r in yes_rows))
        # With roadside ON, doors must not emit verge murros (roadside owns them).
        with patch("galicia_roadside.ON", True):
            owned = bld.doors([(spec, 40.0, 41.0)], [road], 0.0, 0.0,
                              infer_fences=False, galicia_fences=True,
                              photo=self._photo(with_fence=True, fence_y=fence_y),
                              z_at=lambda x, y: 40.0)
            self.assertFalse(any(str(r[0]).startswith("fr_fence_gl_") for r in owned))

    def test_zat_failure_skips_panel_not_gmin(self):
        """If drawn_ground fails at a panel, omit it — never stamp house gmin."""
        a, d = np.array([10.0, 8.0]), np.array([1.0, 0.0])
        spec = SimpleNamespace(seed=0.3)
        A, D, L2, half = np.array([-50.0, 0.0]), np.array([250.0, 0.0]), 250.0 ** 2, 4.0
        house_gmin = 100.0

        def z_at(x, y):
            if float(x) > 12.0:
                raise RuntimeError("dem hole")
            return 10.0 + 0.5 * float(x)

        with patch("fences.galicia_cierre", return_value="gl_block"):
            rows = bld._galicia_front_fence(
                spec, a, d, 12.0, 0.5, A, D, L2, half, house_gmin, False, None, z_at=z_at)
        self.assertTrue(rows)
        for r in rows:
            self.assertNotAlmostEqual(r[3], house_gmin, places=1)
            self.assertLess(r[1], 12.0 + 0.01)

    def test_tight_setback_still_gets_a_cierre(self):
        # House wall only ~3.5 m past the painted edge — common in Firmistáns.
        a, d = np.array([10.0, 7.5]), np.array([1.0, 0.0])
        A, D, L2, half = np.array([-50.0, 0.0]), np.array([250.0, 0.0]), 250.0 ** 2, 3.5
        # road edge at y=3.5; house at y=7.5 → 4.0 m yard; clear 1.15 → depth ≈ 2.85.
        # Photo required for want_fence; geometry of the panel line still places clear of the road.
        fence_y = half + bld.GALICIA_FENCE_BACK_M
        photo = self._photo(with_fence=True, fence_y=fence_y)
        self.assertTrue(bld._galicia_want_fence(photo, a, d, 12.0, A, D, L2, half, 0.11))
        rows = bld._galicia_front_fence(SimpleNamespace(seed=0.11), a, d, 12.0, 0.5,
                                        A, D, L2, half, 40.0, False, None)
        self.assertTrue(rows)
        self.assertTrue(all(r[2] >= half + bld.GALICIA_ROAD_CLEAR_M - 0.05
                            for r in rows if str(r[0]).startswith("fr_fence_")))


class GaliciaPerimeterTest(unittest.TestCase):
    """Phase B: footprint-edge perimeters gated by a synthetic fence ring in the orthophoto."""

    def _ring_photo(self, with_fence, size=40.0, px=160):
        """House lawn in centre; with_fence adds a dark square ring, else continuous lawn (no edge)."""
        import streetfront
        rgb = np.zeros((px, px, 3), np.uint8)
        # World box [0,size]². House footprint ~[14,26]². Fence ring around ~[10,30]².
        cx = cy = size * 0.5
        for row in range(px):
            wy = size - (row + 0.5) * size / px
            for col in range(px):
                wx = (col + 0.5) * size / px
                dx, dy = abs(wx - cx), abs(wy - cy)
                m = max(dx, dy)
                if with_fence:
                    if m < 9.5:
                        rgb[row, col] = (50, 120, 50)
                    elif m > 10.8:
                        rgb[row, col] = (160, 125, 75)
                    else:
                        rgb[row, col] = (95, 105, 70)
                    if 9.6 <= m <= 10.5:
                        rgb[row, col] = (18, 18, 16)
                    elif 10.5 < m <= 11.0:
                        rgb[row, col] = (32, 34, 28)
                else:
                    # Open yard: continuous lawn, no dark line and no abrupt lawn/field ring.
                    rgb[row, col] = (55, 115, 55)
        return streetfront.PhotoPaving(rgb, 0.0, 0.0, size)

    def test_trace_finds_ring_when_fence_present(self):
        import galicia_perimeter as gp
        photo = self._ring_photo(with_fence=True)
        house = rectangle(14., 14., 26., 26.)
        pts, scores, _ = gp.trace_yard_ring(photo, house, street_dir=np.array([0.0, -1.0]))
        self.assertIsNotNone(pts)
        self.assertGreaterEqual(float((scores >= gp.ARC_MIN_SCORE).mean()), gp.RING_COVER)

    def test_trace_rejects_open_yard(self):
        import galicia_perimeter as gp
        photo = self._ring_photo(with_fence=False)
        house = rectangle(14., 14., 26., 26.)
        pts, scores, _ = gp.trace_yard_ring(photo, house, street_dir=np.array([0.0, -1.0]))
        self.assertIsNone(pts)

    def test_edge_arcs_parallel_to_footprint(self):
        import galicia_perimeter as gp
        house = rectangle(14., 14., 26., 26.)
        arcs = gp.edge_arcs(house, street_dir=np.array([0.0, -1.0]), photo=None, yard_out=3.5,
                            close_all=True)
        self.assertGreaterEqual(len(arcs), 2)
        # South (street) edge skipped; remaining arcs are axis-aligned with the house.
        for arc in arcs:
            dx = abs(float(arc[1, 0] - arc[0, 0]))
            dy = abs(float(arc[1, 1] - arc[0, 1]))
            self.assertTrue(dx < 0.05 or dy < 0.05)
            # Offset outward: west → x≈10.5, east → x≈29.5, north → y≈29.5.
            mid = arc.mean(0)
            self.assertFalse(mid[1] < 12.0)  # no street-front arc

    def test_one_face_closes_full_non_street_perimeter(self):
        """Shadow on one face is enough — perpendicular faces still get murros."""
        import galicia_perimeter as gp
        house = rectangle(14., 14., 26., 26.)
        photo = SimpleNamespace(fence_score=lambda *a, **k: np.array([0.5]))

        # Only the north face confirms; sides would fail per-edge photo.
        def only_north(photo, a, b, outward, yard_out):
            mid = 0.5 * (np.asarray(a) + np.asarray(b))
            return float(mid[1]) > 25.0

        with patch.object(gp, "_edge_photo_ok", side_effect=only_north), \
             patch.object(gp, "_edge_hard_reject", return_value=False):
            self.assertTrue(gp._any_face_photo_ok(photo, house, 3.5))
            arcs = gp.edge_arcs(house, street_dir=np.array([0.0, -1.0]), photo=photo,
                                yard_out=3.5, close_all=True)
        # West + east + north (street/south skipped) → 3 arcs.
        self.assertEqual(len(arcs), 3)

    def test_rows_place_side_panels_not_street(self):
        import galicia_perimeter as gp
        photo = self._ring_photo(with_fence=True)
        house = rectangle(14., 14., 26., 26.)
        spec = bld.Spec(ring=house, floors=1, floor_h=3., height=3.,
                        roof="flat", roof_mat=bld.ROOF_FLAT, facade=bld.STUCCO, band=None,
                        shop=False, plain=False, seed=0.3, min_h=0., wall=None, door=None,
                        windows=True, steeple=False, porch=False, cls="house", deck=False)
        road = (np.array([[0.0, 2.0], [40.0, 2.0]]), 3.0, "residential", False)
        with patch("fences._site_fence_covers", return_value=False):
            rows = gp.rows([(spec, 40.0, 41.0)], [road], 0.0, 0.0, photo, lambda x, y: 40.0,
                           frame=FRAME)
        self.assertTrue(rows)
        self.assertTrue(any(str(r[0]).startswith("fr_fence_gl_") for r in rows))
        fence = [r for r in rows if str(r[0]).startswith("fr_fence_gl_")]
        for r in fence:
            self.assertEqual(len(r), 11, "perimeter muro must be an A→B segment")
        # Street sector skipped; segments sit on side/back offsets (mid y >= ~14 or x offsets).
        south = [r for r in fence if 0.5 * (r[2] + r[9]) < 12.0]
        other = [r for r in fence if 0.5 * (r[2] + r[9]) >= 12.0]
        self.assertGreater(len(other), len(south))
        # Yaws are axis-aligned (0/90/180/270), not radial zig-zag.
        for r in fence:
            yaw = float(r[4]) % 180.0
            self.assertTrue(abs(yaw) < 2.0 or abs(yaw - 90.0) < 2.0)

    def test_off_switch(self):
        import galicia_perimeter as gp
        prev = gp.ON
        try:
            gp.ON = False
            photo = self._ring_photo(with_fence=True)
            house = rectangle(14., 14., 26., 26.)
            spec = bld.Spec(ring=house, floors=1, floor_h=3., height=3., roof="flat",
                            roof_mat=bld.ROOF_FLAT, facade=bld.STUCCO, band=None, shop=False,
                            plain=False, seed=0.3, min_h=0., wall=None, door=None, windows=True,
                            steeple=False, porch=False, cls="house", deck=False)
            road = (np.array([[0.0, 2.0], [40.0, 2.0]]), 3.0, "residential", False)
            self.assertEqual(gp.rows([(spec, 40.0, 41.0)], [road], 0.0, 0.0, photo, 40.0), [])
        finally:
            gp.ON = prev

    def test_rows_skip_without_callable_z_at(self):
        """Constant / missing z_at must not place panels at house gmin."""
        import galicia_perimeter as gp
        photo = self._ring_photo(with_fence=True)
        house = rectangle(14., 14., 26., 26.)
        spec = bld.Spec(ring=house, floors=1, floor_h=3., height=3.,
                        roof="flat", roof_mat=bld.ROOF_FLAT, facade=bld.STUCCO, band=None,
                        shop=False, plain=False, seed=0.3, min_h=0., wall=None, door=None,
                        windows=True, steeple=False, porch=False, cls="house", deck=False)
        road = (np.array([[0.0, 2.0], [40.0, 2.0]]), 3.0, "residential", False)
        with patch("fences._site_fence_covers", return_value=False):
            self.assertEqual(
                gp.rows([(spec, 100.0, 101.0)], [road], 0.0, 0.0, photo, None, frame=FRAME), [])
            self.assertEqual(
                gp.rows([(spec, 100.0, 101.0)], [road], 0.0, 0.0, photo, 100.0, frame=FRAME), [])


if __name__ == "__main__":
    unittest.main()
