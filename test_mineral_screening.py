import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import geopandas as gpd
import numpy as np
from shapely.geometry import Point

import mineral_screening as m


class Method(unittest.TestCase):
    def setUp(self):
        self.grid = m.make_grid([-117.30, 37.60, -117.20, 37.70])
        self.shape = (self.grid["height"], self.grid["width"])

    def sites(self, pixels):
        pts = [Point(self.grid["transform"] * (c + 0.5, r + 0.5)) for r, c in pixels]
        return gpd.GeoDataFrame({"name": [""] * len(pts)}, geometry=pts, crs=self.grid["crs"])

    def test_altered_patch_gets_the_top_score(self):
        rng = np.random.default_rng(0)
        bands = {b: np.full(self.shape, v) + rng.normal(0, 0.002, self.shape) for b, v in
                 dict(blue=.12, green=.15, red=.18, nir=.22, swir16=.28, swir22=.26).items()}
        patch = (slice(100, 130), slice(100, 130))
        bands["swir22"][patch] = 0.18
        bands["blue"][patch] = 0.08
        layers = m.score_area(bands, np.zeros(self.shape, "float32"), np.full(self.shape, 60))
        for name in ("clay", "combined"):
            score = layers[name]
            self.assertGreater(np.nanmean(score[patch]), np.nanmean(score) + 0.2)
            self.assertTrue(m.find_targets(score)[115, 115])

    def test_water_and_vegetation_are_masked(self):
        bands = {b: np.full(self.shape, v) for b, v in
                 dict(blue=.12, green=.15, red=.18, nir=.22, swir16=.28, swir22=.26).items()}
        bands["nir"][:50] = 0.6
        bands["swir16"][50:60] = 0.01
        layers = m.score_area(bands, np.zeros(self.shape, "float32"), np.full(self.shape, 60))
        for score in layers.values():
            self.assertTrue(np.isnan(score[:60]).all())
            self.assertTrue(np.isfinite(score[70:]).all())

    def test_validation_separates_good_and_random_layers(self):
        ramp = np.tile(np.linspace(0, 1, self.shape[1], dtype="float32"), (self.shape[0], 1))
        right = self.sites([(r, self.shape[1] - 20) for r in range(40, 300, 40)])
        left = self.sites([(r, 20) for r in range(40, 300, 40)])
        self.assertGreater(m.validate(ramp, right, self.grid)["auc"], 0.9)
        self.assertLess(m.validate(ramp, left, self.grid)["auc"], 0.1)
        self.assertEqual(m.validate(np.ones(self.shape, "float32"), right, self.grid)["auc"], 0.5)

    def test_a_layer_that_only_follows_steepness_is_exposed(self):
        rng = np.random.default_rng(0)
        slope = np.tile(np.linspace(0, 30, self.shape[1], dtype="float32"), (self.shape[0], 1))
        sites = self.sites([(r, c + r // 40) for r in range(30, 340, 40) for c in range(160, 270, 20)])
        result = m.validate(slope + rng.normal(0, 8, self.shape).astype("float32"), sites, self.grid, slope)
        self.assertGreater(result["auc"], 0.7)
        self.assertAlmostEqual(result["auc_same_slope"], 0.5, delta=0.12)

    def test_targets_carry_their_layer_values(self):
        score = np.zeros(self.shape, "float32")
        score[10:20, 10:20], score[50:60, 50:70] = 0.9, 0.7
        layers = {name: np.where(score > 0.8, 1, 0.25).astype("float32") for name in m.WEIGHTS}
        with tempfile.TemporaryDirectory() as folder:
            m.save(Path(folder), score, score > 0, self.grid, layers)
            table = gpd.read_file(Path(folder) / "targets.gpkg")
        self.assertEqual(table.mean_score.round(1).tolist(), [0.9, 0.7])
        self.assertEqual(table.clay.tolist(), [1, 0.25])
        self.assertEqual(table.area_ha.tolist(), [9, 18])

    def test_duplicate_records_count_once(self):
        ramp = np.random.default_rng(0).random(self.shape, dtype="float32")
        self.assertEqual(m.validate(ramp, self.sites([(100, 100), (101, 100), (200, 200)]), self.grid)["sites"], 2)

    def test_clustered_sites_give_a_wider_interval(self):
        ramp = np.tile(np.linspace(0, 1, self.shape[1], dtype="float32"), (self.shape[0], 1))
        sites = self.sites([(r + dr, c + dc) for r in (50, 150, 250) for c in (50, 150, 250)
                            for dr in (0, 20) for dc in (0, 20)])
        wide, narrow = (m.validate(ramp, sites, self.grid, block_m=b) for b in (3000, 1))
        self.assertEqual(wide["auc"], narrow["auc"])
        self.assertGreater(np.ptp(wide["ci"]), np.ptp(narrow["ci"]))

    def test_sea_level_is_not_a_gap(self):
        first, second = np.array([[0, 5], [7, 9]]), np.full((2, 2), 3)
        answers = [(first, np.array([[True, True], [False, True]])), (second, np.ones((2, 2), bool))]
        with mock.patch.object(m, "read_with_mask", side_effect=answers):
            out = m.mosaic(["a", "b"], {"height": 2, "width": 2}, None, np.nan)
        np.testing.assert_array_equal(out, [[0, 5], [3, 9]])

    def test_search_includes_the_last_day_of_the_month(self):
        scene = {"geometry": {"type": "Point", "coordinates": [0, 0]}, "properties": {"eo:cloud_cover": 1}}
        with mock.patch("urllib.request.urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = json.dumps({"features": [scene]}).encode()
            m.find_scenes([0, 0, 1, 1], [2024], [6, 9], 10, 1)
        self.assertIn("2024-09-30T23:59:59Z", json.loads(urlopen.call_args.args[0].data)["datetime"])


if __name__ == "__main__":
    unittest.main()
