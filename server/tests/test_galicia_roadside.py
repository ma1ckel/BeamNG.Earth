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

    def test_firmistans_hash_without_photo(self):
        road = (np.array([[0.0, 0.0], [40.0, 0.0]]), 3.0, "residential", False)
        with patch.object(gr, "_hash01", return_value=0.1), \
             patch.object(gr, "_on_carriageway", return_value=False), \
             patch.object(gr, "_near_junction", return_value=False), \
             patch("fences._site_fence_covers", return_value=False), \
             patch("fences.galicia_cierre", return_value="gl_block"):
            rows = gr.rows([], [road], 0.0, 0.0, None, lambda x, y: 40.0, frame=FRAME)
        fence = [r for r in rows if str(r[0]).startswith("fr_fence_gl_")]
        self.assertTrue(fence)
        self.assertTrue(any(r[2] > 3.0 for r in fence))

    def test_firmistans_hash_share_is_sparse(self):
        self.assertLessEqual(gr.FIRMISTANS_SHARE, 0.35)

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

    def test_near_building_suppresses_that_side(self):
        road = (np.array([[0.0, 0.0], [40.0, 0.0]]), 3.0, "residential", False)
        house = bld.Spec(ring=rectangle(10., 6., 22., 16.), floors=1, floor_h=3., height=3.,
                         roof="gabled", roof_mat=bld.ROOF_TILES, facade=bld.STUCCO, band=None,
                         shop=False, plain=False, seed=0.3, min_h=0., wall=None, door=None,
                         windows=True, steeple=False, porch=False, cls="house", deck=False)
        with patch.object(gr, "_hash01", return_value=0.1), \
             patch.object(gr, "_on_carriageway", return_value=False), \
             patch.object(gr, "_near_junction", return_value=False), \
             patch("fences._site_fence_covers", return_value=False), \
             patch("fences.galicia_cierre", return_value="gl_block"):
            rows = gr.rows([(house, 40.0, 41.0)], [road], 0.0, 0.0, None,
                           lambda x, y: 40.0, frame=FRAME)
        north = [r for r in rows if str(r[0]).startswith("fr_fence_gl_") and r[2] > 0]
        near_house = [r for r in north if 8.0 <= r[1] <= 24.0]
        self.assertEqual(near_house, [])

    def test_off_produces_nothing(self):
        road = (np.array([[0.0, 0.0], [40.0, 0.0]]), 3.0, "residential", False)
        with patch.object(gr, "ON", False):
            self.assertEqual(gr.rows([], [road], 0.0, 0.0, None, 40.0, frame=FRAME), [])

    def test_chain_hedge_samples_own_xy_z(self):
        """Hedge sits plot-side of the panel — must not reuse the panel's Z on a slope."""
        import fences
        road = (np.array([[0.0, 0.0], [40.0, 0.0]]), 3.0, "residential", False)

        def z_at(x, y):
            return 10.0 + 2.0 * float(y)  # rises away from the road

        with patch.object(gr, "_hash01", return_value=0.1), \
             patch.object(gr, "_on_carriageway", return_value=False), \
             patch.object(gr, "_near_junction", return_value=False), \
             patch("fences._site_fence_covers", return_value=False), \
             patch("fences.galicia_cierre", return_value="gl_chain"):
            rows = gr.rows([], [road], 0.0, 0.0, None, z_at, frame=FRAME)
        fence = [r for r in rows if r[0] == "fr_fence_gl_chain"]
        hedge = [r for r in rows if r[0] == fences.G_HEDGE]
        self.assertTrue(fence and hedge)
        for r in fence + hedge:
            self.assertAlmostEqual(r[3], 10.0 + 2.0 * r[2], places=1)
        # Hedge is offset ~0.7 m from the panel; shared panel-Z would force equal heights.
        self.assertAlmostEqual(
            abs(np.median([r[2] for r in hedge]) - np.median([r[2] for r in fence])),
            0.70, places=1)
        self.assertNotAlmostEqual(
            np.median([r[3] for r in hedge]), np.median([r[3] for r in fence]), places=1)


if __name__ == "__main__":
    unittest.main()
