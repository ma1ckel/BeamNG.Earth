"""Site-specific building patches (site_buildings.py): Firmistáns parking block."""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import buildings as bld
import geodesy
import site_buildings


class FirmistansParkingTest(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(42.82690, -8.61880, 0.0)
        site = site_buildings.FIRMISTANS_PARKING
        te, tn, _ = self.frame.geodetic_to_enu(site["lat"], site["lon"], 0.0)
        self.x0, self.y0 = te - 40.0, tn - 40.0
        ring = np.array([
            [te - self.x0 - 4.0, tn - self.y0 - 3.0],
            [te - self.x0 + 4.0, tn - self.y0 - 3.0],
            [te - self.x0 + 4.0, tn - self.y0 + 3.0],
            [te - self.x0 - 4.0, tn - self.y0 + 3.0],
        ], np.float64)
        spec = bld.Spec(ring=ring, floors=1, floor_h=3.0, height=3.0, roof="gabled",
                        roof_mat=bld.ROOF_TILES, facade=bld.STUCCO, band=None, shop=False,
                        plain=False, seed=0.5, min_h=0.0, wall=None, door=(0, 2.0),
                        windows=True, steeple=False, porch=True, cls="house", deck=False)
        self.items = [(spec, 40.0, 41.0)]

    def test_raises_a_thin_slab_and_marks_pilotis(self):
        site_buildings.patch_items(self.items, self.frame, self.x0, self.y0)
        spec, _, _ = self.items[0]
        self.assertTrue(spec.pilotis)
        self.assertAlmostEqual(spec.min_h, site_buildings.FIRMISTANS_PARKING["clear_h"])
        self.assertAlmostEqual(spec.height, 0.50)
        self.assertEqual(spec.roof, "flat")
        self.assertTrue(str(spec.roof_mat).startswith(bld.ROOF_GRAVEL))
        self.assertFalse(spec.windows)
        self.assertIsNone(spec.door)
        self.assertFalse(spec.porch)
        self.assertTrue(str(spec.facade).startswith(bld.SIDING))
        self.assertGreaterEqual(len(spec.ring), 8)
        self.assertEqual(len(self.items), 1)

    def _obb_frame(self, g):
        c, u, hl, hw = bld.oriented_box(g)
        u = np.asarray(u, np.float64)
        v = np.array([-u[1], u[0]], np.float64)
        into = site_buildings._LAVADERO_INTO
        if abs(float(np.dot(u, into))) >= abs(float(np.dot(v, into))):
            depth_ax, along_ax, depth_h, along_h = u, v, float(hl), float(hw)
        else:
            depth_ax, along_ax, depth_h, along_h = v, u, float(hw), float(hl)
        if float(np.dot(depth_ax, into)) < 0:
            depth_ax = -depth_ax
        return c, depth_ax, along_ax, depth_h, along_h

    def test_lavadero_is_back_strip_like_43c(self):
        """Both 43B and 43C: strip against the back wall, street side left open."""
        for ring_ll in (site_buildings.FIRMISTANS_GARAGE_RING, site_buildings.NEIGHBOR_GARAGE_RING):
            g = site_buildings._ring_tile(self.frame, ring_ll, self.x0, self.y0)
            lav = site_buildings.lavadero_rect(g)
            c, depth_ax, along_ax, depth_h, along_h = self._obb_frame(g)
            pd = (lav - c) @ depth_ax
            pa = (lav - c) @ along_ax
            # Against the back (+depth), ~3.2 m deep toward the street.
            self.assertAlmostEqual(float(pd.max()), depth_h, delta=0.05)
            self.assertAlmostEqual(float(np.ptp(pd)), site_buildings.LAVADERO_DEPTH_M, delta=0.35)
            # Spans nearly the full width; street half of the depth axis stays clear.
            self.assertGreater(float(np.ptp(pa)), 2.0 * along_h * 0.85)
            self.assertGreater(float(pd.min()), depth_h - site_buildings.LAVADERO_DEPTH_M - 0.2)

    def test_lavadero_43b_aligns_with_roof_and_matches_43c_layout(self):
        g_b = site_buildings._ring_tile(
            self.frame, site_buildings.FIRMISTANS_GARAGE_RING, self.x0, self.y0)
        g_c = site_buildings._ring_tile(
            self.frame, site_buildings.NEIGHBOR_GARAGE_RING, self.x0, self.y0)
        lav_b = site_buildings.lavadero_rect(g_b)
        lav_c = site_buildings.lavadero_rect(g_c)
        _, u, _, _ = bld.oriented_box(g_b)
        u = np.asarray(u, np.float64)
        edges = [lav_b[(i + 1) % 4] - lav_b[i] for i in range(4)]
        dirs = [e / np.linalg.norm(e) for e in edges]
        for d in dirs:
            ang = abs(float(np.degrees(np.arccos(np.clip(abs(np.dot(d, u)), 0, 1)))))
            self.assertTrue(ang < 2.0 or abs(ang - 90.0) < 2.0)
        cb, db, _, _, _ = self._obb_frame(g_b)
        cc, dc, _, _, _ = self._obb_frame(g_c)
        self.assertAlmostEqual(float(np.ptp((lav_b - cb) @ db)),
                               float(np.ptp((lav_c - cc) @ dc)), delta=0.4)

    def test_43b_east_wall_pulled_1m_west(self):
        g = site_buildings._ring_tile(
            self.frame, site_buildings.FIRMISTANS_GARAGE_RING, self.x0, self.y0)
        base = site_buildings.lavadero_rect(g, east_inset_m=0.0)
        tuned = site_buildings.lavadero_rect(
            g, east_inset_m=site_buildings.LAVADERO_EAST_INSET_43B_M)
        self.assertAlmostEqual(float(base[:, 0].max() - tuned[:, 0].max()), 2.2, delta=0.30)
        site_buildings.patch_items(self.items, self.frame, self.x0, self.y0)
        self.assertAlmostEqual(self.items[0][0].lavadero_east_inset, 2.2, places=2)

    def test_house_gets_flat_gravel_roof(self):
        house = site_buildings.FIRMISTANS_HOUSE
        he, hn, _ = self.frame.geodetic_to_enu(house["lat"], house["lon"], 0.0)
        hring = np.array([
            [he - self.x0 - 5.0, hn - self.y0 - 4.0],
            [he - self.x0 + 5.0, hn - self.y0 - 4.0],
            [he - self.x0 + 5.0, hn - self.y0 + 4.0],
            [he - self.x0 - 5.0, hn - self.y0 + 4.0],
        ], np.float64)
        hspec = bld.Spec(ring=hring, floors=1, floor_h=3.2, height=3.2, roof="gabled",
                         roof_mat=bld.ROOF_TILES, facade=bld.STUCCO, band=None, shop=False,
                         plain=False, seed=0.3, min_h=0.0, wall=None, door=(0, 2.0),
                         windows=True, steeple=False, porch=True, cls="house", deck=False)
        items = list(self.items) + [(hspec, 40.0, 41.0)]
        site_buildings.patch_items(items, self.frame, self.x0, self.y0)
        garage, dwelling = items[0][0], items[1][0]
        self.assertTrue(garage.pilotis)
        self.assertFalse(getattr(dwelling, "pilotis", None))
        self.assertEqual(dwelling.roof, "flat")
        self.assertTrue(str(dwelling.roof_mat).startswith(bld.ROOF_GRAVEL))
        self.assertFalse(dwelling.porch)
        self.assertEqual(dwelling.house_type, site_buildings.TYPE_43B)

    def test_marked_flat_house_is_type_43b(self):
        """Cadastre 1219811NH3411N (map example): same 43B gravel look, no carport."""
        house = site_buildings.FLAT_43B_1219811
        he, hn, _ = self.frame.geodetic_to_enu(house["lat"], house["lon"], 0.0)
        hring = np.array([
            [he - self.x0 - 6.0, hn - self.y0 - 5.0],
            [he - self.x0 + 6.0, hn - self.y0 - 5.0],
            [he - self.x0 + 6.0, hn - self.y0 + 5.0],
            [he - self.x0 - 6.0, hn - self.y0 + 5.0],
        ], np.float64)
        hspec = bld.Spec(ring=hring, floors=1, floor_h=3.2, height=3.2, roof="hipped",
                         roof_mat=bld.ROOF_TILES, facade=bld.STUCCO, band=None, shop=False,
                         plain=False, seed=0.4, min_h=0.0, wall=None, door=(0, 2.0),
                         windows=True, steeple=False, porch=True, cls="house", deck=False)
        items = [(hspec, 40.0, 41.0)]
        site_buildings.patch_items(items, self.frame, self.x0, self.y0)
        dwelling = items[0][0]
        self.assertEqual(dwelling.house_type, site_buildings.TYPE_43B)
        self.assertEqual(dwelling.roof, "flat")
        self.assertTrue(str(dwelling.roof_mat).startswith(bld.ROOF_GRAVEL))
        granite = f"{bld.STONE}|{site_buildings.TYPE_43B_GRANITE_TINT}"
        self.assertEqual(dwelling.facade, granite)
        self.assertEqual(dwelling.wall, granite)
        self.assertFalse(dwelling.porch)
        self.assertFalse(getattr(dwelling, "pilotis", None))

    def test_zone_upgrades_flat_roof_villa_to_43b(self):
        """Already-flat villa inside TYPE_43B_ZONE (not a pin) → gravel 43B."""
        # Mid-corridor, west of the road, away from explicit house pins.
        la, lo = 42.82720, -8.61920
        he, hn, _ = self.frame.geodetic_to_enu(la, lo, 0.0)
        hring = np.array([
            [he - self.x0 - 5.5, hn - self.y0 - 4.5],
            [he - self.x0 + 5.5, hn - self.y0 - 4.5],
            [he - self.x0 + 5.5, hn - self.y0 + 4.5],
            [he - self.x0 - 5.5, hn - self.y0 + 4.5],
        ], np.float64)
        hspec = bld.Spec(ring=hring, floors=1, floor_h=3.0, height=3.0, roof="flat",
                         roof_mat=f"{bld.ROOF_FLAT}|0", facade=bld.STUCCO, band=None,
                         shop=False, plain=False, seed=0.1, min_h=0.0, wall=None,
                         door=(0, 2.0), windows=True, steeple=False, porch=False,
                         cls="house", deck=False)
        items = [(hspec, 40.0, 41.0)]
        site_buildings.patch_items(items, self.frame, self.x0, self.y0)
        dwelling = items[0][0]
        self.assertEqual(dwelling.house_type, site_buildings.TYPE_43B)
        self.assertTrue(str(dwelling.roof_mat).startswith(bld.ROOF_GRAVEL))
        self.assertFalse(getattr(dwelling, "pilotis", None))

    def test_zone_leaves_pitched_roof_alone(self):
        """Tiled pitched house in the corridor is not force-flattened by the zone."""
        la, lo = 42.82725, -8.61890  # east of road, near tiled neighbours
        he, hn, _ = self.frame.geodetic_to_enu(la, lo, 0.0)
        hring = np.array([
            [he - self.x0 - 5.0, hn - self.y0 - 4.0],
            [he - self.x0 + 5.0, hn - self.y0 - 4.0],
            [he - self.x0 + 5.0, hn - self.y0 + 4.0],
            [he - self.x0 - 5.0, hn - self.y0 + 4.0],
        ], np.float64)
        hspec = bld.Spec(ring=hring, floors=1, floor_h=3.0, height=3.0, roof="gabled",
                         roof_mat=bld.ROOF_TILES, facade=bld.STUCCO, band=None, shop=False,
                         plain=False, seed=0.15, min_h=0.0, wall=None, door=(0, 2.0),
                         windows=True, steeple=False, porch=True, cls="house", deck=False)
        items = [(hspec, 40.0, 41.0)]
        site_buildings.patch_items(items, self.frame, self.x0, self.y0)
        self.assertEqual(items[0][0].roof, "gabled")
        self.assertNotEqual(getattr(items[0][0], "house_type", None), site_buildings.TYPE_43B)

    def test_dp0205_street_house_not_stolen_by_43b_pin(self):
        """House west of the galician pin (outside its bbox) is not force-flattened by 43B."""
        la, lo = 42.82940, -8.61743
        he, hn, _ = self.frame.geodetic_to_enu(la, lo, 0.0)
        hring = np.array([
            [he - self.x0 - 5.0, hn - self.y0 - 4.0],
            [he - self.x0 + 5.0, hn - self.y0 - 4.0],
            [he - self.x0 + 5.0, hn - self.y0 + 4.0],
            [he - self.x0 - 5.0, hn - self.y0 + 4.0],
        ], np.float64)
        hspec = bld.Spec(ring=hring, floors=2, floor_h=3.0, height=6.0, roof="gabled",
                         roof_mat=bld.ROOF_TILES, facade=bld.STUCCO, band=None, shop=False,
                         plain=False, seed=0.2, min_h=0.0, wall=None, door=(0, 2.0),
                         windows=True, steeple=False, porch=False, cls="house", deck=False)
        items = [(hspec, 40.0, 41.0)]
        site_buildings.patch_items(items, self.frame, self.x0, self.y0)
        self.assertEqual(items[0][0].roof, "gabled")
        self.assertNotEqual(getattr(items[0][0], "house_type", None), site_buildings.TYPE_43B)

    def test_firmistans_31_splits_into_dwelling_and_annex(self):
        """Lugar Firmistáns 31: one huge footprint → pink pitched house + grey flat annex."""
        site = site_buildings.FIRMISTANS_31_SPLIT
        self.assertAlmostEqual(site["lat"], 42.829302, places=5)
        self.assertAlmostEqual(site["lon"], -8.617114, places=5)
        # User opposite-corner pins → axis-aligned dwelling (N) + annex (S).
        self.assertEqual(site["parts"][0]["ring"][0], (-8.617211, 42.829367))
        self.assertEqual(site["parts"][0]["ring"][2], (-8.617111, 42.829434))
        self.assertEqual(site["parts"][1]["ring"][0], (-8.617120, 42.829181))
        self.assertEqual(site["parts"][1]["ring"][2], (-8.617013, 42.829225))
        he, hn, _ = self.frame.geodetic_to_enu(site["lat"], site["lon"], 0.0)
        # Oversized footprint covering both buildings (as Overture/ML often does).
        hring = np.array([
            [he - self.x0 - 12.0, hn - self.y0 - 14.0],
            [he - self.x0 + 12.0, hn - self.y0 - 14.0],
            [he - self.x0 + 12.0, hn - self.y0 + 12.0],
            [he - self.x0 - 12.0, hn - self.y0 + 12.0],
        ], np.float64)
        hspec = bld.Spec(ring=hring, floors=2, floor_h=3.2, height=6.4, roof="flat",
                         roof_mat=f"{bld.ROOF_FLAT}|0", facade=bld.STUCCO, band=bld.BAND_PANEL,
                         shop=False, plain=False, seed=0.5, min_h=0.0, wall=None,
                         door=(0, 2.0), windows=True, steeple=False, porch=False,
                         cls="house", deck=False)
        items = [(hspec, 40.0, 41.0)]
        site_buildings.patch_items(items, self.frame, self.x0, self.y0)
        self.assertEqual(len(items), 2)
        types = {getattr(it[0], "house_type", None) for it in items}
        self.assertEqual(types, {site_buildings.TYPE_GALICIAN, "annex"})
        dwelling = next(it[0] for it in items if it[0].house_type == site_buildings.TYPE_GALICIAN)
        annex = next(it[0] for it in items if it[0].house_type == "annex")
        self.assertEqual(dwelling.roof, "gabled")
        self.assertTrue(str(dwelling.roof_mat).startswith(bld.ROOF_TILES))
        self.assertEqual(annex.roof, "flat")
        self.assertTrue(str(annex.roof_mat).startswith(bld.ROOF_FLAT))
        # Split footprints must be smaller than the merged block.
        def area(spec):
            r = np.asarray(spec.ring, np.float64)
            return abs(float(bld._area2(r[:, :2])))
        self.assertLess(area(dwelling), 0.55 * area(hspec))
        self.assertLess(area(annex), 0.40 * area(hspec))

    def test_neighbor_carport_and_house(self):
        park = site_buildings.NEIGHBOR_PARKING
        house = site_buildings.NEIGHBOR_HOUSE
        pe, pn, _ = self.frame.geodetic_to_enu(park["lat"], park["lon"], 0.0)
        he, hn, _ = self.frame.geodetic_to_enu(house["lat"], house["lon"], 0.0)
        bring = np.array([
            [pe - self.x0 - 3.0, pn - self.y0 - 2.5],
            [pe - self.x0 + 3.0, pn - self.y0 - 2.5],
            [pe - self.x0 + 3.0, pn - self.y0 + 2.5],
            [pe - self.x0 - 3.0, pn - self.y0 + 2.5],
        ], np.float64)
        hring = np.array([
            [he - self.x0 - 5.0, hn - self.y0 - 4.0],
            [he - self.x0 + 5.0, hn - self.y0 - 4.0],
            [he - self.x0 + 5.0, hn - self.y0 + 4.0],
            [he - self.x0 - 5.0, hn - self.y0 + 4.0],
        ], np.float64)
        pspec = bld.Spec(ring=bring, floors=1, floor_h=3.0, height=3.0, roof="gabled",
                         roof_mat=bld.ROOF_TILES, facade=bld.STUCCO, band=None, shop=False,
                         plain=False, seed=0.2, min_h=0.0, wall=None, door=(0, 2.0),
                         windows=True, steeple=False, porch=True, cls="house", deck=False)
        hspec = bld.Spec(ring=hring, floors=1, floor_h=3.2, height=3.2, roof="gabled",
                         roof_mat=bld.ROOF_TILES, facade=bld.STUCCO, band=None, shop=False,
                         plain=False, seed=0.25, min_h=0.0, wall=None, door=(0, 2.0),
                         windows=True, steeple=False, porch=True, cls="house", deck=False)
        items = [(pspec, 40.0, 41.0), (hspec, 40.0, 41.0)]
        site_buildings.patch_items(items, self.frame, self.x0, self.y0)
        self.assertTrue(items[0][0].pilotis)
        self.assertAlmostEqual(items[0][0].height, 0.50)
        self.assertEqual(items[1][0].roof, "flat")
        self.assertTrue(str(items[1][0].roof_mat).startswith(bld.ROOF_GRAVEL))
        self.assertEqual(len(items), 2)

    def test_far_footprint_is_left_alone(self):
        spec, gmin, gmax = self.items[0]
        far = bld._spec_copy(spec, ring=spec.ring + np.array([200.0, 0.0]))
        items = [(far, gmin, gmax)]
        site_buildings.patch_items(items, self.frame, self.x0, self.y0)
        self.assertFalse(getattr(items[0][0], "pilotis", None))
        self.assertEqual(items[0][0].min_h, 0.0)

    def test_off_switch(self):
        prev = site_buildings.ON
        try:
            site_buildings.ON = False
            site_buildings.patch_items(self.items, self.frame, self.x0, self.y0)
            self.assertFalse(getattr(self.items[0][0], "pilotis", None))
        finally:
            site_buildings.ON = prev

    def test_open_bay_posts_cover_street_and_l_corner(self):
        g = site_buildings._ring_tile(
            self.frame, site_buildings.FIRMISTANS_GARAGE_RING, self.x0, self.y0)
        lav = site_buildings.lavadero_rect(
            g, east_inset_m=site_buildings.LAVADERO_EAST_INSET_43B_M)
        posts = site_buildings.open_bay_posts(
            g, east_inset_m=site_buildings.LAVADERO_EAST_INSET_43B_M)
        self.assertEqual(len(posts), 3)
        for p in posts:
            self.assertFalse(site_buildings._point_in_ring(p, lav))
        c, depth_ax, _, depth_h, _ = self._obb_frame(g)
        for p in posts:
            self.assertLess(float((p - c) @ depth_ax), 0.05 * depth_h)
        # L-jog tip (most-east street vertex) has a nearby post.
        street_verts = [p for p in g if float((p - c) @ depth_ax) < 0]
        tip = max(street_verts, key=lambda p: float(p[0]))
        dmin = min(math.hypot(p[0] - tip[0], p[1] - tip[1]) for p in posts)
        self.assertLess(dmin, 1.2)

    def test_build_draws_slab_posts_and_lavadero_walls(self):
        site_buildings.patch_items(self.items, self.frame, self.x0, self.y0)
        mesh = bld.build_parts(self.items, with_lod=False)
        self.assertIsNotNone(mesh)
        pos = np.asarray(mesh[0][0] if isinstance(mesh, (list, tuple)) else mesh[0], np.float64)
        if isinstance(mesh, tuple) and len(mesh) >= 1:
            part = mesh[0]
            while isinstance(part, (list, tuple)) and part and not hasattr(part[0], "shape"):
                part = part[0]
            if hasattr(part, "shape"):
                pos = np.asarray(part, np.float64)
            elif isinstance(part, (list, tuple)) and len(part) > 0:
                pos = np.asarray(part[0], np.float64)
        z = pos[:, 2] if pos.ndim == 2 and pos.shape[1] >= 3 else pos.reshape(-1, 3)[:, 2]
        self.assertGreaterEqual(float(z.max() - z.min()), 2.5)
        self.assertGreater(len(pos), 80)
        col = bld.collision_mesh(self.items)
        self.assertIsNotNone(col)


if __name__ == "__main__":
    unittest.main()
