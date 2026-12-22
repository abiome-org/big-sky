"""Run with an installed bigsky wheel. SIERRA_LIVE=1 enables the Boulder download."""

import os
import subprocess
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rasterio
from PIL import Image
from rasterio.transform import from_bounds, from_origin
from shapely import box
from bigsky import ProjectWorkspace, TileGrid
from bigsky.analysis import _facade, _species, analyze, solar, spectral
from bigsky.analysis.roof_fit import fit_roof, roof_light, roof_units
from bigsky.analysis.spectral import tree_crowns
from bigsky.analysis.tiles import apply_observations, compile_tiles
from bigsky.procgen.contract import RegionContract
from bigsky.ingest import ingest, stac
from bigsky.ingest.street_level import VisibilityIndex
from bigsky.plugins.science import optics
from bigsky.plugins.science.grouping import adaptive_groups
from bigsky.plugins.science.residuals import compare_orbital_change, display_reflectance, metrics, residual
from bigsky.project import find_knowledge, load_json, save_json


class AnalysisTests(unittest.TestCase):
    def test_facade_priors_and_observations(self):
        fit = {"roof_type": "flat", "eave_height_m": 4.0}
        features = [{"osm_id": n, "tags": {"building": "yes"}} for n in range(80)]
        choices = [_facade(f, 180, fit) for f in features]
        self.assertGreater(len({b["wall_material"] for b in choices}), 5)
        self.assertTrue(all(b["building_use"] == "house" for b in choices))
        self.assertTrue(all(b["wall_material_source"] == "inferred" for b in choices))
        self.assertEqual(choices[::-1], [_facade(f, 180, fit) for f in reversed(features)])
        feature = features[0]
        feature["tags"]["building:material"] = "brick"
        observed = _facade(feature, 180, fit)
        self.assertEqual(observed["wall_material"], "weathered_red_brick")
        self.assertEqual(observed["wall_material_source"], "osm")
        feature["tags"]["shop"] = "bakery"
        self.assertEqual(_facade(feature, 180, fit)["building_use"], "commercial")

    def test_solar_geometry_and_shadow_registration(self):
        noon = datetime(2025, 3, 20, 12, 7, tzinfo=UTC)
        np.testing.assert_allclose(solar.solar_position(40, 0, noon), [50, -90], atol=0.25)
        # Independent equinox construction at 10 and 14 hours apparent solar
        # time. Extrude each roof outline to its ground footprint at subpixel steps.
        for sign in (-1, 1):
            elevation = np.arcsin(np.cos(np.deg2rad(40)) * np.cos(np.deg2rad(30)))
            azimuth = np.arctan2(-np.sin(np.deg2rad(40)) * np.cos(np.deg2rad(30)), sign * 0.5)
            hag = np.zeros((135, 160), dtype="float32")
            dark = np.zeros_like(hag, bool)
            for x, y, h in ((43, 41, 15), (90, 80, 26), (50, 100, 9)):
                hag[y : y + 7, x : x + 10] = h
                for distance in np.arange(0, h / np.tan(elevation), 0.15):
                    i = y + round(distance * np.sin(azimuth))
                    j = x - round(distance * np.cos(azimuth))
                    dark[i : i + 7, j : j + 10] = True
            estimate = solar.recover_sun(40, 0, noon.replace(hour=11, minute=0), hag, dark)
            self.assertGreater(estimate["shadow_correlation"], 0.9)
            self.assertLess(abs(estimate["sun_elevation_deg"] - np.rad2deg(elevation)), 5)
            self.assertLess(abs(estimate["sun_azimuth_deg"] - np.rad2deg(azimuth)), 5)

        # At 45 degrees the top casts to the north by its own height.
        # Only the second tip lands on an uninterrupted run of bright ground.
        heights = np.zeros((25, 20), dtype="float32")
        heights[18, [4, 10, 15]] = 12
        lit = np.zeros_like(heights, bool)
        lit[9:16, 3:6] = True
        lit[5:10, 9:12] = True
        lit[6, 15] = True
        limited = solar.canopy_ceiling(heights, np.zeros_like(heights), lit, 45, -90, 1)
        np.testing.assert_allclose(limited[18, [4, 10, 15]], [12, 8, 12])

    def test_ground_prior_retains_edges_and_inpaints_only_holes(self):
        dark = np.full(4, 35)
        levels = spectral.reflectance([30, 95, 145, 225], dark)
        np.testing.assert_array_less([0.01, 0.07, 0.16, 0.40], levels)
        np.testing.assert_array_less(levels, [0.03, 0.13, 0.25, 0.54])
        image = np.full((51, 93, 4), 225, dtype="float32")
        image[:, 47:] = [80, 115, 65, 205]
        building = np.zeros(image.shape[:2], bool)
        building[14:37, 15:28] = True
        building[20:32, 42:53] = True
        shade = np.zeros_like(building)
        shade[14:37, 28:34] = True
        image[building] = 255
        image[shade] = 20
        prior = spectral.ground_prior(image, dark, building, 0.30)
        valid = ~(building | shade)
        np.testing.assert_array_equal(prior[valid], spectral.reflectance(image[valid], dark))
        # Equal RGB and NIR digital numbers can encode different reflectances.
        filled = prior[14:37, 15:34]
        surrounding = spectral.reflectance([225] * 4, dark)
        np.testing.assert_allclose(filled, np.broadcast_to(surrounding, filled.shape), atol=0.001)
        self.assertTrue(np.all(np.diff(prior[26, 41:54, 0]) < 0))
        self.assertLess(prior.max(), 0.60)
        # Shaded green foliage inflates green/NIR dark percentiles; monotonic
        # atmospheric dark subtraction must preserve G > R on green lawns.
        lawn = spectral.reflectance([107, 112, 74, 167], [30, 55, 41, 55])
        self.assertGreater(lawn[1], lawn[0])
        dark = (35, 48, 35, 29)
        black, gamma = spectral.display_response(dark)
        panels = np.array([[0.04, 0.08, 0.03, 0.4], [0.18] * 4, [0.6] * 4])
        encoded = black + (255 - black) * (panels / 0.6) ** (1 / gamma)
        np.testing.assert_allclose(spectral.reflectance(encoded, dark), panels, atol=1e-6)
        self.assertAlmostEqual(encoded[1, 0], encoded[1, 1], places=4)
        # An exposed albedo step, observed through an integrated linear
        # texture and a known lens, should not receive a second full blur.
        step = np.repeat([0.08, 0.32], 32)
        kernel = np.convolve([0.15, 0.7, 0.15], [0.125, 0.75, 0.125])
        observed = np.convolve(np.pad(step, 2, mode="edge"), kernel, mode="valid")
        sensor = 255 * (observed / 0.6) ** (1 / 1.75)
        raw = np.broadcast_to(sensor[None, :, None], (5, 64, 4))
        estimate = spectral.ground_prior(
            raw, [0] * 4, np.zeros((5, 64), bool), 0.3, line_spread=[0.7, 0.15, 0, 0, 0]
        )[2, :, 0]
        self.assertGreaterEqual(estimate.min(), step.min() - 1e-6)
        self.assertLessEqual(estimate.max(), step.max() + 1e-6)
        twice = np.convolve(observed, kernel, mode="valid")
        forward = np.convolve(estimate, kernel, mode="valid")
        self.assertLess(np.linalg.norm(forward - observed[2:-2]), np.linalg.norm(twice - observed[2:-2]))

    def test_landcover(self):
        # Neutral concrete, warm soil, grass, blue water, bare slope, mapped pool,
        # and identical paving hidden by a road, building and elevated canopy.
        image = np.array(
            [
                [
                    [221, 218, 212, 213],
                    [180, 143, 101, 179],
                    [72, 104, 57, 188],
                    [40, 83, 111, 26],
                    [191, 160, 100, 190],
                    *([[220] * 4] * 4),
                ]
            ]
        )
        ix = np.arange(image.shape[1])[None, :]
        labels = spectral.landcover(
            spectral.reflectance(image, [25] * 4),
            (ix == 8) * 3,
            ix == 7,
            ix == 6,
            slope_deg=(ix == 4) * 40,
            water=ix == 5,
        )
        np.testing.assert_array_equal(labels, [[14, 1, 3, 4, 2, 4, 1, 1, 1]])

    def test_residual_crowns_and_hedge(self):
        y, x = np.mgrid[:80, :100]
        canopy = (((x - 48) / 25) ** 2 + ((y - 30) / 9) ** 2 <= 1) | (
            (x - 38) ** 2 + (y - 41) ** 2 < 100
        )
        hedge = (y >= 60) & (y < 64) & (x > 5) & (x < 40)
        hag = np.where(canopy, 14 - 0.01 * ((x - 48) ** 2 + (y - 30) ** 2), 1.5 * hedge)
        albedo = spectral.reflectance(np.broadcast_to([90, 115, 74, 136], (*hag.shape, 4)), [40] * 4)
        green = spectral.ndvi(albedo[..., 0], albedo[..., 3])
        trees = tree_crowns(hag, green, np.zeros_like(canopy), from_origin(0, 80, 1, 1), albedo)
        cover = np.zeros_like(hag, int)
        for tree in trees:
            self.assertGreaterEqual(tree["health"], 0.8)
            dx, dy = x + 0.5 - tree["x"], 79.5 - y - tree["y"]
            aspect = tree.get("crown_aspect", 1)
            a = np.deg2rad(tree.get("crown_azimuth_deg", 0))
            d2 = (dx * np.cos(a) + dy * np.sin(a)) ** 2 / aspect
            d2 += (dy * np.cos(a) - dx * np.sin(a)) ** 2 * aspect
            cover += d2 <= tree["crown_radius_m"] ** 2
        self.assertGreater((cover[canopy] > 0).mean(), 0.8)
        self.assertLess((cover[canopy] > 1).mean(), 0.2)
        self.assertGreater((cover[hedge] > 0).mean(), 0.7)
        self.assertTrue(any(t["height_m"] == 1.5 for t in trees))
        # The long canopy has one apex and many residual shoulder disks.
        self.assertGreater(sum(t["height_m"] > 3.5 for t in trees), 1)
        self.assertEqual([t["height_m"] for t in trees if "crown_profile" in t], [14])

    def test_lidar_crown_species_in_mixed_pixels(self):
        catalog = load_json(find_knowledge() / "plants/species_index.json")["species"]
        y, x = np.mgrid[:31, :31]
        distance = np.hypot(x - 15, y - 15)
        transform = from_origin(0, 31, 1, 1)
        for region, elevation, species_id, height, radius, spire in (
            ("front_range", 1650, "picea_pungens", 12, 2, True),
            ("front_range", 1650, "picea_pungens", 12, 3, True),
            ("front_range", 1650, "pinus_ponderosa", 12, 3, True),
            ("front_range", 1650, "ulmus_americana", 12, 4.5, False),
            ("california_coast", 150, "quercus_agrifolia", 10, 6, False),
        ):
            with self.subTest(species=species_id, radius=radius):
                plants = [
                    p for p in catalog
                    if p["growth_habit"] == "tree" and region in p["ecology"]["regions"]
                ]
                plant = next(p for p in plants if p["species_id"] == species_id)
                bands = spectral.spectrum_rgbnir(plant["spectra"]["foliage_live_reflectance"])
                r = distance / radius
                drop = 0.72 * r if spire else 0.30 * r**2
                hag = np.where(r <= 1, height * (1 - drop), 0)
                albedo = np.broadcast_to(bands, (*hag.shape, 4))
                (tree,) = tree_crowns(hag, np.full_like(hag, 0.6), x < 0, transform, albedo)
                profile = tree["crown_profile"]
                if spire:
                    self.assertLess(profile["crown_fill"], 0.62)
                    self.assertLess(profile["outer_height_ratio"], 0.58)
                    self.assertGreater(profile["radial_taper"], 0.25)
                else:
                    self.assertGreater(profile["crown_fill"], 0.72)
                    self.assertGreater(profile["outer_height_ratio"], 0.7)
                    self.assertLess(profile["radial_taper"], 0.2)
                # The lawn greens up even when the tree itself is evergreen.
                for spring in (0.12, 0.65):
                    match = _species(tree, plants, elevation, tree["crown_rgbnir"], spring, 0.65)
                    self.assertEqual(match["species_id"], species_id)

    def test_unreliable_crown_profiles(self):
        y, x = np.mgrid[:25, :25]
        distance = np.hypot(x - 12, y - 12)
        for height, radius, buildings in ((3.4, 2, x < 0), (12, 3, x >= 14), (12, 1, x < 0)):
            with self.subTest(height=height, radius=radius):
                hag = np.where(distance <= radius, height * (1 - 0.55 * distance / radius), 0)
                trees = tree_crowns(hag, np.full_like(hag, 0.6), buildings, from_origin(0, 25, 1, 1))
                self.assertEqual(len(trees), 1)
                self.assertNotIn("crown_profile", trees[0])

    def test_grid(self):
        grid = TileGrid((-6000, -6000, 6000, 6000))
        self.assertEqual(grid.shape, (24, 24))
        self.assertEqual(len(list(grid)), 576)
        self.assertEqual(grid.tile_bounds(0, 0), (-6000, -6000, -5488, -5488))
        self.assertEqual(grid.tile_bounds(23, 23), (5776, 5776, 6000, 6000))
        with self.assertRaises(ValueError):
            grid.tile_bounds(24, 0)
        with tempfile.TemporaryDirectory() as tmp:
            p = ProjectWorkspace.create(tmp, (-105.279, 39.996, -105.273, 40.001))
            self.assertEqual(p.crs, "EPSG:32613")
            self.assertEqual(p.grid.shape, (2, 2))
            self.assertTrue((p.root / "datasets").is_dir())
            np.testing.assert_allclose(
                ProjectWorkspace(tmp).project(-105.276, 39.9985), (0, 0), atol=1e-8
            )
            # Re-initializing an existing directory is allowed without artificial empty-dir lockouts.
            ProjectWorkspace.create(tmp, (-105.279, 39.996, -105.273, 40.001))

    def test_roofs(self):
        x, y = np.meshgrid(np.arange(-9.5, 10), np.arange(-6.5, 7))
        for kind, z in {
            "flat": np.full_like(x, 4),
            "gable": 4 + 0.6 * (7 - abs(y)),
            "hip": 4 + 0.6 * np.minimum(7 - abs(y), 10 - abs(x)),
            "shed": 4 + 0.3 * (7 + y),
        }.items():
            with self.subTest(form=kind):
                z += np.random.default_rng(32).normal(0, 0.05, z.shape)
                z.flat[::29] += 9
                fit = fit_roof(box(-10, -7, 10, 7), x, y, z)
                self.assertEqual(fit["roof_type"], kind)
                self.assertAlmostEqual(fit["eave_height_m"], 4, delta=0.1)
                self.assertAlmostEqual(fit["ridge_height_m"], 4 if kind == "flat" else 8.2, delta=0.1)
                illumination = roof_light(
                    fit,
                    box(-10, -7, 10, 7),
                    np.zeros(2),
                    np.array([-4, 4]),
                    {"sun_elevation_deg": 45, "sun_azimuth_deg": -90},
                )
                if kind in ("gable", "hip"):
                    self.assertGreater(illumination[0], 1)
                    self.assertLess(illumination[1], 1)
                else:
                    self.assertEqual(illumination[0], illumination[1])

        z = np.full_like(x, 4)
        z[5:7, 9:12] = 4.8
        z[0, :] = 4.5
        z[9, 5] = 5.2
        fit = fit_roof(box(-10, -7, 10, 7), x, y, z)
        units = roof_units(fit, x, y, z, np.ones_like(z, dtype=bool))
        self.assertEqual(len(units), 1)
        self.assertEqual((units[0]["x"], units[0]["y"]), (0.5, -1))
        self.assertEqual(units[0]["width_m"] * units[0]["depth_m"], 6.0)
        self.assertAlmostEqual(units[0]["height_m"], 0.8)

    def test_cluster_selection_and_landmark(self):
        rng = np.random.default_rng(9)
        for count in (2, 4):
            features = np.concatenate(
                [rng.normal([i * 4, i * 2, i * 5], 0.1, (20, 3)) for i in range(count)]
            )
            labels = adaptive_groups(features)
            self.assertEqual(len(set(labels)), count)
            self.assertTrue(all(len(set(row)) == 1 for row in labels.reshape(count, 20)))
            labels = adaptive_groups(np.vstack([features, [50, 75, 140]]))
            self.assertEqual(len(set(labels)), count + 1)
            self.assertNotIn(labels[-1], labels[:-1])
        self.assertEqual(len(set(adaptive_groups(np.ones((12, 3))))), 1)

    def test_visibility(self):
        buildings = [
            {"instance_id": i, "footprint_xy": list(poly.exterior.coords)}
            for i, poly in enumerate(
                [box(-3, 10, 3, 14), box(-2, 18, 2, 20), box(4, 11, 6, 18), box(-3, -10, 3, -6)], 1
            )
        ]
        index = VisibilityIndex(buildings, [{"instance_id": 5, "x": 1, "y": 5, "crown_radius_m": 1}])
        camera = {"x": 0, "y": 0, "bearing": 0, "fov": 60}
        self.assertEqual([m["instance_id"] for m in index.match(camera)], [5, 1, 3])
        self.assertEqual([m["instance_id"] for m in index.match(dict(camera, bearing=180))], [4])
        self.assertFalse(any(m["direction_known"] for m in index.match(dict(camera, bearing=None))))

    def test_tree_peaks(self):
        y, x = np.mgrid[:60, :60]
        height = np.maximum.reduce(
            [h - 0.55 * ((x - cx) ** 2 + (y - 24) ** 2) for h, cx in [(12, 10), (17, 30), (24, 50)]]
        )
        trees = tree_crowns(height, np.full_like(height, 0.6), x > 40, from_origin(0, 60, 1, 1))
        self.assertEqual(
            [(t["x"], t["y"], t["height_m"]) for t in trees], [(10.5, 35.5, 12), (30.5, 35.5, 17)]
        )
        self.assertTrue(all(2 < t["crown_radius_m"] < 5 for t in trees))

    def test_metrics(self):
        fixture = np.random.default_rng(72).random((40, 61, 4))
        exact = metrics(fixture, fixture)
        for key in ("ssim", "ncc", "ndvi_correlation"):
            self.assertAlmostEqual(exact[key], 1)
        changed = fixture.copy()
        changed[:20, :, 0] = 0
        report = metrics(fixture, changed)
        self.assertAlmostEqual(report["rgb_mae"], report["bands"]["red"]["mae"] / 3)
        self.assertAlmostEqual(report["rgb_rmse"], report["bands"]["red"]["rmse"] / np.sqrt(3))
        self.assertEqual(exact["real_gradient_rms"], exact["sim_gradient_rms"])
        self.assertGreater(exact["real_gradient_rms"], 0)
        self.assertGreater(report["bands"]["red"]["rmse"], 0.3)
        self.assertLess(report["ssim"], 1)
        self.assertLess(report["ndvi_correlation"], 1)
        self.assertEqual(report["bands"]["blue"]["mae"], 0)


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = self.project = ProjectWorkspace.create(
            tmp.name, [-105.002, 39.999, -104.998, 40.001], tile_size=180
        )
        w, s, e, n = p.grid.bounds
        rows, cols = round(n - s), round(e - w)
        y, x = np.mgrid[:rows, :cols]
        dem = 1700 - y * 0.05 + x * 0.01
        hag = np.where((abs(x - cols / 2 + 60) < 10) & (abs(y - rows / 2) < 8), 5, 0)
        naip = np.stack([x % 150 + 50, y % 170 + 50, (x + y) % 180 + 55, 180 - x % 100])
        for name, bands in {
            "dtm": dem[None],
            "dsm": (dem + hag)[None],
            "hag": hag[None],
            "naip": naip,
        }.items():
            with rasterio.open(
                p.ingested / (name + ".tif"),
                "w",
                driver="GTiff",
                dtype="float32",
                count=len(bands),
                crs=p.crs,
                width=cols,
                height=rows,
                transform=from_bounds(*p.utm_bounds(p.grid.bounds), cols, rows),
            ) as dst:
                dst.write(bands.astype("float32"))
        building = {
            "instance_id": 1,
            "osm_id": "way/1",
            "tags": {"building": "house"},
            "footprint_xy": [(-70, -8), (-50, -8), (-50, 8), (-70, 8)],
        }
        save_json(
            p.ingested / "osm.json",
            {"buildings": [building], "roads": [], "waterways": [], "landuse": []},
        )

    def test_native_naip_spacing(self):
        for native, spacing in ((0.15, 0.25), (0.30, 0.30), (0.60, 0.60), (1.2, 1)):
            scenes = [{"properties": {"gsd": native}}]
            with (
                patch.object(stac, "sources", return_value=scenes),
                patch.object(stac, "mosaic") as mosaic,
            ):
                stac.ingest(self.project, None, "naip")
                self.assertEqual(mosaic.call_args.args[4], spacing)
        # Known steps in linear light, convolved before display encoding.
        steps = (np.arange(512) // 20) % 2
        edge = np.convolve(np.pad(steps, 1, mode="edge"), [0.15, 0.70, 0.15], mode="valid")
        dn = 255 * (0.15 + 0.55 * edge) ** (1 / 1.75)
        with rasterio.io.MemoryFile() as memory, memory.open(
            driver="GTiff", count=4, width=512, height=256, dtype="float32",
            transform=from_origin(0, 100, 0.3, 0.3),
        ) as image:
            image.write(np.broadcast_to(dn, (4, 256, 512)))
            _, sensor, edges = optics.calibrate(image)
            self.assertGreaterEqual(edges, 64)
            np.testing.assert_allclose(sensor["line_spread"], [0.70, 0.15, 0, 0, 0], atol=1e-6)
            image.write(np.full((4, 256, 512), 100, "float32"))
            self.assertEqual(optics.calibrate(image), ([0.0] * 4, {}, 0))

    def test_seasonal_species_and_shrub_tint(self):
        p = self.project
        with rasterio.open(p.ingested / "hag.tif", "r+") as dst:
            y, x = np.indices(dst.shape)
            profile = dst.profile
            trees = ((x - 50) ** 2 + (y - 65) ** 2 < 16) | ((x - 100) ** 2 + (y - 65) ** 2 < 16)
            shrub = (x - 75) ** 2 + (y - 65) ** 2 < 5
            distance = np.hypot(x - 140, y - 65)
            spruce = np.where(distance <= 3, 14 * (1 - 0.25 * distance), 0)
            dst.write((16 * trees + 1.6 * shrub + spruce).astype("float32"), 1)
        with rasterio.open(p.ingested / "naip.tif", "r+") as dst:
            image = np.full((4, *dst.shape), 140, dtype="float32")
            image[:, trees | shrub] = np.array([65, 100, 62, 190])[:, None]
            image[:, spruce > 0] = np.array([80, 110, 96, 180])[:, None]
            dst.write(image)
        profile["count"] = 2
        for name in ("spring", "summer"):
            with rasterio.open(p.ingested / f"{name}.tif", "w", **profile) as dst:
                red = np.where((x > 75) & (name == "spring"), 0.32, 0.10)
                dst.write(np.stack([red, np.full_like(red, 0.50)]).astype("float32"))
        site = analyze(p)
        catalog = load_json(Path(site["knowledge_dir"]) / "plants/species_index.json")
        plants = {s["species_id"]: s for s in catalog["species"]}
        records = load_json(p.observations / "vegetation.json")
        crowns = sorted((t for t in records if t["height_m"] > 10), key=lambda t: t["x"])
        foliage = [plants[t["species_id"]]["foliage_type"] for t in crowns]
        self.assertEqual(foliage, ["needleleaf_evergreen", "broadleaf_deciduous", "needleleaf_evergreen"])
        self.assertEqual(crowns[-1]["species_id"], "picea_pungens")
        self.assertTrue(any(plants[t["species_id"]]["growth_habit"] == "shrub" for t in records))
        for tree in records:
            self.assertTrue(all(0.50 <= c <= 1.65 for c in tree["tint"]))
            self.assertGreaterEqual(tree["health"], 0.82)
        tile = load_json(compile_tiles(p, (0, 0))[0])
        self.assertIn(crowns[-1]["instance_id"], [t["instance_id"] for t in tile["vegetation"]])
        chosen = str(crowns[-1]["instance_id"])
        lean = {"form": "sapling", "lean_deg": 12, "lean_azimuth_deg": -40}
        apply_observations(p, {"vegetation": {chosen: lean}})
        tile = load_json(compile_tiles(p, (0, 0))[0])
        (tree,) = [t for t in tile["vegetation"] if str(t["instance_id"]) == chosen]
        self.assertEqual({k: tree[k] for k in lean}, lean)
        for bad in ({"form": "bush"}, {"lean_deg": 60, "lean_azimuth_deg": 0}):
            with self.assertRaises(ValueError):
                apply_observations(p, {"vegetation": {chosen: bad}})

    def test_native_texture_roads_and_roof_reassignment(self):
        p = self.project
        w, s, e, n = p.grid.bounds
        rows, cols = int(np.ceil((n - s) / 0.3)), int(np.ceil((e - w) / 0.3))
        x = w + (np.arange(cols) + 0.5) * (e - w) / cols
        y = n - (np.arange(rows) + 0.5) * (n - s) / rows
        image = np.full((rows, cols, 4), 148, dtype="float32")
        roof = (abs(y[:, None]) < 8) & (abs(x[None, :] + 60) < 10)
        image[roof] = [139, 133, 128, 143]
        image[roof & (x[None, :] < -57)] = 20
        with rasterio.open(
            p.ingested / "naip.tif",
            "w",
            driver="GTiff",
            dtype="float32",
            count=4,
            crs=p.crs,
            width=cols,
            height=rows,
            transform=from_bounds(*p.utm_bounds(p.grid.bounds), cols, rows),
        ) as dst:
            dst.write(image.transpose(2, 0, 1))
        p.config["provenance"]["naip"] = {
            "grid_spacing_m": 0.3,
            "scenes": [{"acquired": "2025-05-01T17:00:00Z"}],
        }
        osm = load_json(p.ingested / "osm.json")
        osm["roads"] = [
            {
                "instance_id": 2,
                "tags": {"highway": "residential"},
                "points_xy": [[-90, 20], [-20, 20]],
            },
            {"instance_id": 3, "tags": {"highway": "footway"}, "points_xy": [[-90, 28], [-20, 28]]},
        ]
        osm["landuse"] = [
            {
                "instance_id": 4,
                "tags": {"leisure": "swimming_pool"},
                "footprint_xy": [[-40, 1], [-30, 1], [-30, 6], [-40, 6]],
            }
        ]
        save_json(p.ingested / "osm.json", osm)
        profile = analyze(p)
        b = load_json(p.observations / "structures.json")[0]
        self.assertEqual(b["roof_rgbnir"], [139, 133, 128, 143])
        apply_observations(p, {"groups": {"1": {"roof_material": "asphalt_shingle_weathered"}}})
        path = compile_tiles(p, (0, 0))[0]
        tile = load_json(path)
        knowledge = Path(profile["knowledge_dir"])
        materials = load_json(knowledge / "materials/materials_index.json")["materials"]
        m = next(m for m in materials if m["name"] == "asphalt_shingle_weathered")
        measured = spectral.reflectance(b["roof_rgbnir"], profile["dark_rgbnir"])
        expected = np.clip(measured[:3] / spectral.spectrum_rgbnir(m["reflectance"])[:3], 0.6, 1.5)
        np.testing.assert_allclose(tile["buildings"][0]["roof_tint"], expected, atol=0.001)
        self.assertEqual(tile["roads"][1]["material"], "driveway_concrete")
        self.assertGreater(min(tile["roads"][0]["road_tint"]), 1.0)
        self.assertEqual(tile["atmosphere"], profile["atmosphere"])
        self.assertEqual(
            tile["sensor"], {"profile": "naip", "altitude_m": profile["datum_elevation_m"] + 4500}
        )
        terrain = tile["terrain"]
        self.assertEqual((terrain["rows"], terrain["cols"]), (181, 181))
        self.assertEqual((terrain["albedo_rows"], terrain["albedo_cols"]), (602, 602))
        self.assertEqual((terrain["landcover_rows"], terrain["landcover_cols"]), (602, 602))
        self.assertEqual((p.tiles / terrain["albedo_rgbnir_f32"]).stat().st_size, 602**2 * 16)
        extent = terrain["bounds_xy"]
        dx, dy = (e - w) / cols, (n - s) / rows
        self.assertAlmostEqual(extent["x_min"], w - dx / 2)
        self.assertAlmostEqual(extent["y_min"], s - dy / 2)
        self.assertAlmostEqual(extent["x_max"], w + 600.5 * dx)
        self.assertAlmostEqual(extent["y_max"], s + 600.5 * dy)
        cover = np.fromfile(p.tiles / terrain["landcover_u8"], "uint8").reshape(602, 602)
        self.assertEqual(cover[round((extent["y_max"] - 3) / dy), round((-35 - extent["x_min"]) / dx)], 4)
        explicit = [0.9, 1.1, 1.0]
        apply_observations(
            p, {"buildings": {"1": {"roof_material": "standing_seam_steel", "roof_tint": explicit}}}
        )
        self.assertEqual(load_json(compile_tiles(p, (0, 0))[0])["buildings"][0]["roof_tint"], explicit)
        apply_observations(p, {"buildings": {"1": {"roof_material": "asphalt_shingle_charcoal"}}})
        self.assertNotEqual(
            load_json(compile_tiles(p, (0, 0))[0])["buildings"][0]["roof_tint"], explicit
        )

    def test_local_fusion_and_tile_files(self):
        p = self.project
        data = load_json(p.ingested / "osm.json")
        data["poles"] = [
            {"osm_id": "node/1", "xy": [-20, 15], "tags": {"highway": "street_lamp", "height": "34 ft"}},
            {"osm_id": "node/2", "xy": [30, 15], "tags": {"power": "pole"}},
        ]
        data["power_lines"] = [{"poles": ["node/1", "node/2"], "tags": {"cables": "3"}}]
        save_json(p.ingested / "osm.json", data)
        photos = p.root / "photos"
        photos.mkdir()
        Image.new("RGB", (100, 60), (190, 98, 88)).save(photos / "facade.jpg")
        save_json(photos / "facade.json", {"lon": -105.0007, "lat": 39.9998, "bearing": 0})
        ingest(p, ["street"], photos)
        analyze(p)
        views = load_json(p.observations / "street_index.json")
        self.assertEqual(views[0]["matches"][0]["instance_id"], 1)
        self.assertTrue((p.observations / "groups/group_1_sheet.png").is_file())
        apply_observations(
            p,
            {
                "groups": {"1": {"has_chimney": True, "wall_material": "weathered_red_brick"}},
                "buildings": {"1": {"wall_material": "weathered_timber"}},
            },
        )
        paths = compile_tiles(p, detail_pass="detail")
        self.assertEqual(len(paths), 4)
        first = load_json(paths[0])
        self.assertEqual(first["tile_id"], "tile_0_0")
        self.assertEqual(first["georef"]["origin_lon"], -105)
        self.assertTrue(first["detail_passes"]["architectural_detail"])
        self.assertFalse(first["detail_passes"]["micro_detail"])
        self.assertEqual(first["buildings"][0]["wall_material"], "weathered_timber")
        self.assertTrue(first["buildings"][0]["has_chimney"])
        self.assertAlmostEqual(first["buildings"][0]["eave_height_m"], 5, delta=0.1)
        adjacent = load_json(paths[1])
        self.assertEqual(first["power_lines"], adjacent["power_lines"])
        self.assertEqual(first["poles"], adjacent["poles"])
        self.assertEqual(first["power_lines"][0]["poles"], [n["instance_id"] for n in first["poles"]])
        self.assertTrue(first["poles"][0]["street_lamp"])
        self.assertAlmostEqual(first["poles"][0]["height_m"], 34 * 0.3048)
        edges = []
        for path in paths[:2]:
            terrain = load_json(path)["terrain"]
            shape = terrain["rows"], terrain["cols"]
            dem = np.fromfile(path.parent / terrain["dem_f32"], "<f4").reshape(shape)
            self.assertGreater(dem[0, 0], dem[-1, 0])
            edges.append(dem)
            shape = terrain["albedo_rows"], terrain["albedo_cols"]
            albedo = np.fromfile(path.parent / terrain["albedo_rgbnir_f32"], "<f4").reshape(*shape, 4)
            self.assertTrue(np.all((albedo >= 0) & (albedo <= 1)))
        np.testing.assert_array_equal(edges[0][:, -1], edges[1][:, 0])
        line = {
            "points_xy": [[-25, 20], [30, 20], [60, 32]],
            "height_m": 11.8,
            "cables": 2,
            "sag_m": 0.7,
        }
        apply_observations(p, {"power_lines": [line]})
        apply_observations(p, {"buildings": {"1": {"has_chimney": False}}})
        left, right = [load_json(f) for f in compile_tiles(p)[:2]]
        self.assertFalse(left["buildings"][0]["has_chimney"])
        self.assertEqual(left["power_lines"][-1], right["power_lines"][-2])
        span = left["power_lines"][-1]
        self.assertEqual(left["power_lines"][0], first["power_lines"][0])
        self.assertEqual(span["cables"], 2)
        self.assertEqual(span["sag_m"], 0.7)
        self.assertEqual(span["poles"][-1], right["power_lines"][-1]["poles"][0])
        self.assertEqual(left["poles"][-1]["height_m"], 11.8)
        with self.assertRaises(ValueError):
            apply_observations(p, {"power_lines": [{"points_xy": [[1, 2], [1, 2]]}]})
        apply_observations(p, {"power_lines": []})
        self.assertEqual(load_json(compile_tiles(p, (0, 0))[0])["power_lines"], first["power_lines"])

    def test_country_around_tiles(self):
        p = self.project
        analyze(p)
        self.assertNotIn("region", load_json(compile_tiles(p, (0, 0))[0]))
        x, y = p.origin
        count, cell = 200, 30
        with rasterio.open(
            p.ingested / "regional_dem.tif", "w", driver="GTiff", dtype="float32", count=1, crs=p.crs, width=count, height=count,
            transform=from_origin(x - count * cell / 2, y + count * cell / 2, cell, cell),
        ) as dst:
            dst.write(np.full((1, count, count), 1650, "float32"))
        path = compile_tiles(p, (1, 0))[0]
        tile = load_json(path)
        self.assertNotIn("regional_dem", tile)
        region = RegionContract.from_json(tile["region"], "region", path.parent)
        self.assertEqual(len(region.levels), 2)
        near, far = region.levels
        self.assertLess(near.half_extent_m, far.half_extent_m)
        # The survey sits 50 m above the regional DEM, and the step between them fades out.
        middle = near.dem.shape[0] // 2
        self.assertGreater(near.dem[middle, middle], 1680)
        self.assertAlmostEqual(float(far.dem[0, 0]), 1650, delta=1)
        self.assertLess(np.abs(np.diff(near.dem, axis=0)).max(), 1.5)
        # The house of the next tile, which this one does not hold
        self.assertEqual(tile["buildings"], [])
        self.assertEqual([(s.roof, round(s.x), round(s.y)) for s in region.structures], [("flat", -60, 0)])

    def test_residual_ranking(self):
        p = self.project
        from bigsky.analysis.rasters import Rasters

        with Rasters(p) as rasters:
            image = rasters.sample("naip", p.grid.tile_bounds(0, 0), (180, 180)).round().astype("uint8")
        reference = image.copy()
        image[:100, :100, :3] = 0
        Image.fromarray(image[..., :3]).save(p.root / "renders/test.png")
        Image.fromarray(image[..., [3, 0, 1]]).save(p.root / "renders/cir.png")
        stats = residual(p, (0, 0), p.root / "renders/test.png", p.root / "renders/cir.png")
        self.assertEqual(stats["patches"][0]["pixels_xyxy"], [0, 0, 100, 100])
        self.assertTrue((p.root / "residuals/tile_0_0/worst_1.png").is_file())
        with Image.open(p.root / "residuals/tile_0_0" / stats["absolute_rgb"]) as error:
            np.testing.assert_array_equal(np.asarray(error)[..., :3], reference[..., :3] - image[..., :3])
        with Image.open(p.root / "residuals/tile_0_0" / stats["reference_rgb"]) as ref:
            np.testing.assert_array_equal(np.asarray(ref), reference[..., :3])


    def test_sentinel2_rgbn_mosaic(self):
        dates = ("2024-02-10", "2024-07-01", "2024-04-02", "2024-08-15")
        scenes = [{"properties": {"datetime": d}} for d in dates]
        with (
            patch.object(stac, "sources", return_value=scenes),
            patch.object(stac, "mosaic", side_effect=lambda *a, **k: {"scenes": [{"id": a[2]}]}) as mosaic,
        ):
            result = stac.ingest(self.project, None, "sentinel2")
        calls = {c.args[2]: c for c in mosaic.call_args_list}
        self.assertEqual(set(calls), {"summer", "spring", "sentinel2_rgbn"})
        self.assertEqual(calls["summer"].args[4:6], (10, 2))
        rgbn = calls["sentinel2_rgbn"]
        self.assertEqual(rgbn.args[4:6], (10, 4))
        # Leaf-on scenes first, each group keeping the cloud order of the catalogue.
        self.assertEqual(list(rgbn.args[3]), [scenes[1], scenes[3], scenes[0], scenes[2]])
        self.assertEqual(result["rgbn"]["path"], "sentinel2_rgbn.tif")
        self.assertEqual(result["rgbn"]["bands"], ["B04", "B03", "B02", "B08"])

        class View:
            def __init__(self, values):
                self.values = np.asarray(values, "float32")

            def read(self, band, window):
                return self.values

        bands = [(View(np.full((2, 2), dn)), {"scale": 1e-4, "offset": -0.1}) for dn in (1500, 1300, 1200, 4000)]
        pixels = stac._read([*bands, (View([[4, 9], [5, 3]]), {})], None, 4)
        np.testing.assert_allclose(pixels[:, 0, 0], [0.05, 0.03, 0.02, 0.3], atol=1e-6)
        self.assertTrue(np.isnan(pixels[:, 0, 1]).all() and np.isnan(pixels[:, 1, 1]).all())
        self.assertTrue(np.isfinite(pixels[:, 1, 0]).all())

    def _reflectance(self, path, data):
        """A 10 m RGB+NIR GeoTIFF starting two pixels north-west of tile 0,0."""
        p = self.project
        w, _, _, n = p.utm_bounds(p.grid.tile_bounds(0, 0))
        with rasterio.open(path, "w", driver="GTiff", count=4, dtype="float32", crs=p.crs, nodata=np.nan,
                           width=data.shape[2], height=data.shape[1],
                           transform=from_origin(w - 20, n + 20, 10, 10)) as dst:
            dst.write(data.astype("float32"))
        return path

    def _scene(self, burn=None):
        y, x = np.mgrid[:22, :22]
        red = 0.05 + 0.01 * (x % 5) + 0.004 * y
        refl = np.stack([red, red + 0.02, red - 0.01, 0.30 + 0.01 * (y % 4) + 0.003 * x])
        if burn is not None:
            refl[(slice(None), *burn)] = np.array([0.09, 0.08, 0.06, 0.11])[:, None, None]
        return refl

    def _render(self, name, refl, gamma=1.75):
        """A 1 m render of the tile matching the reference: raw float32 and display PNGs."""
        inner = np.moveaxis(refl[:, 2:20, 2:20], 0, -1)
        up = np.kron(inner, np.ones((10, 10, 1))).astype("<f4")
        folder = self.project.root / "renders"
        up[..., :3].tofile(folder / f"{name}_rgb.f32")
        up[..., 3].tofile(folder / f"{name}_nir.f32")
        shown = np.round(255 * display_reflectance(up, gamma)).astype("uint8")
        Image.fromarray(shown[..., :3]).save(folder / f"{name}_rgb.png")
        Image.fromarray(shown[..., [3, 0, 1]]).save(folder / f"{name}_cir.png")
        return folder / f"{name}_rgb.png", folder / f"{name}_cir.png", folder / f"{name}_rgb.f32"

    def test_sentinel2_residual(self):
        p = self.project
        refl = self._scene()
        self._reflectance(p.ingested / "sentinel2_rgbn.tif", refl)
        png, cir, raw = self._render("orbital", refl)
        out = p.root / "residuals/tile_0_0"
        exact = residual(p, (0, 0), png, source="sentinel2", sim_raw=raw)
        self.assertEqual((exact["reference"], exact["units"]), ("Sentinel-2", "linear reflectance"))
        self.assertEqual(exact["grid_spacing_m"], [10, 10])
        self.assertLess(exact["rgb_mae"], 1e-6)
        self.assertAlmostEqual(exact["ndvi_correlation"], 1)
        self.assertEqual(exact["pixels"], 18 * 18)
        with Image.open(out / exact["reference_rgb"]) as ref, Image.open(out / exact["sim_rgb"]) as sim:
            self.assertEqual(ref.size, (18, 18))
            np.testing.assert_array_equal(np.asarray(ref), np.asarray(sim))
        # Display PNGs are compared with Sentinel-2 encoded at the same gamma, with a warning.
        shown = residual(p, (0, 0), png, cir, source="sentinel2")
        self.assertEqual(shown["units"], "normalized display DN")
        self.assertIn("warning", shown)
        self.assertLess(shown["rgb_mae"], 0.003)
        self.assertGreater(shown["ndvi_correlation"], 0.99)
        # Any aligned reference file; a dark 50 m square ranks its 100 m patch first.
        broken = np.fromfile(raw, "<f4").reshape(180, 180, 3)
        broken[:50, :50] = 0
        broken.tofile(raw)
        other = self._reflectance(p.root / "s2_post_rgbn.tif", refl)
        ranked = residual(p, (0, 0), png, source="sentinel2", sim_raw=raw, ref_tif=other)
        self.assertEqual(ranked["reference_path"], str(other))
        self.assertEqual(ranked["patches"][0]["pixels_xyxy"], [0, 0, 10, 10])
        self.assertGreater(ranked["patches"][0]["bands"]["red"]["mae"], 0.01)
        with Image.open(out / "worst_1.png") as worst:
            self.assertGreaterEqual(worst.width, 400)
        with self.assertRaises(ValueError):
            residual(p, (0, 0), png, source="naip", sim_raw=raw)

    def test_orbital_change(self):
        p = self.project
        pre = self._scene()
        burn = np.s_[5:15, 10:20]
        post = self._scene(burn)
        real = [self._reflectance(p.root / f"s2_{stage}.tif", data) for stage, data in (("pre", pre), ("post", post))]
        renders = [self._render(stage, data) for stage, data in (("sim_pre", pre), ("sim_post", post))]
        exact = compare_orbital_change(p, (0, 0), renders[0][0], renders[1][0], *real,
                                       sim_pre_raw=renders[0][2], sim_post_raw=renders[1][2],
                                       pre_date="2021-12-15", post_date="2022-01-10")
        self.assertAlmostEqual(exact["delta_ndvi"]["pearson_r"], 1)
        self.assertEqual(exact["acquisition_dates"], {"pre": "2021-12-15", "post": "2022-01-10", "gap_days": 26})
        self.assertNotIn("warnings", exact)
        self.assertLess(exact["delta_ndvi"]["mae"], 1e-5)
        self.assertLess(exact["delta_ndvi"]["observed_mean"], -0.05)
        self.assertLess(exact["post_summary"]["rgb_mae"], 1e-6)
        out = p.root / "residuals/tile_0_0_change"
        with Image.open(out / exact["sheet"]) as sheet:
            self.assertGreater(sheet.width, 900)
        for name in ("real_pre", "real_post", "sim_pre", "sim_post"):
            self.assertTrue((out / f"{name}_rgb.png").is_file())
        # A scar simulated 50 m too far east still correlates, with larger change and post-fire errors.
        shifted = self._render("sim_post", self._scene(np.s_[5:15, 15:22]))
        moved = compare_orbital_change(p, (0, 0), renders[0][0], shifted[0], *real, sim_pre_cir=renders[0][1],
                                       sim_post_cir=shifted[1], pre_date="2021-07-27", post_date="2023-09-25")
        self.assertEqual(moved["units"], "normalized display DN")
        self.assertEqual(moved["acquisition_dates"]["gap_days"], 790)
        self.assertGreaterEqual(len(moved["warnings"]), 2)
        self.assertLess(moved["delta_ndvi"]["pearson_r"], 0.9)
        self.assertGreater(moved["delta_ndvi"]["pearson_r"], 0.2)
        self.assertGreater(moved["post_summary"]["rgb_mae"], 0.01)
        with self.assertRaises(ValueError):
            compare_orbital_change(p, (0, 0), renders[0][0], renders[1][0], *real)


@unittest.skipUnless(os.environ.get("SIERRA_LIVE") == "1", "Set SIERRA_LIVE=1 to use remote sources")
class BoulderLiveTest(unittest.TestCase):
    def test_live_sources(self):
        tmp = tempfile.TemporaryDirectory(prefix="bigsky_boulder_")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "boulder_smoke"
        root.mkdir()

        def sierra(command, *args):
            subprocess.run(["sierra", command, str(root), *args], cwd=tmp.name, check=True)

        sierra("init-project", "--bbox", "-105.279,39.996,-105.273,40.001")
        sierra("ingest")
        sierra("analyze")
        sierra("compile")
        p = ProjectWorkspace(root)
        sources = p.config["provenance"]
        self.assertGreater(sources["naip"]["coverage"], 0.95)
        native = sources["naip"]["scenes"][0]["source_resolution"][0]
        self.assertAlmostEqual(sources["naip"]["grid_spacing_m"], np.clip(native, 0.25, 1.0))
        self.assertGreater(sources["3dep"]["dtm"]["coverage"], 0.95)
        for season in ("summer", "spring"):
            self.assertGreater(sources["sentinel2"][season]["coverage"], 0.8)
        self.assertIn("commons", sources["street"]["sources"])
        self.assertTrue(load_json(p.observations / "street_index.json"))
        self.assertTrue(load_json(p.observations / "structures.json"))
        self.assertTrue(load_json(p.observations / "vegetation.json"))
        self.assertTrue(list((p.observations / "groups").glob("*_sheet.png")))
        self.assertTrue(p.tile_path(0, 0).is_file())
        if os.environ.get("SIERRA_NATIVE") == "1":
            dataset = root / "datasets" / "smoke"
            sierra(
                "dataset",
                "--out",
                str(dataset),
                "--views",
                "orbital,oblique",
                "--presets",
                "alpine,smoke",
                "--gsd",
                "2",
                "--spp",
                "1",
            )
            labels = load_json(dataset / "coco_annotations.json")
            self.assertEqual(len(labels["images"]), len(list(p.grid)) * 4)
            self.assertEqual(len(labels["annotations"]), len({a["id"] for a in labels["annotations"]}))
            for image in labels["images"]:
                self.assertTrue((dataset / image["file_name"]).is_file())
            first_img = dataset / labels["images"][0]["file_name"]
            first_cir = first_img.with_name(first_img.stem + "_cir.png")
            sierra(
                "residual",
                "--tile",
                "0,0",
                "--sim",
                str(first_img),
                "--sim-cir",
                str(first_cir),
            )
            self.assertTrue((root / "residuals/tile_0_0/worst_1.png").is_file())


if __name__ == "__main__":
    unittest.main()
