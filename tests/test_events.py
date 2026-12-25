"""Deterministic event validation. SIERRA_LIVE_TESTS=1 also exercises NIFC and signed COGs."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.transform import from_origin
from shapely.geometry import box, mapping
from bigsky import native
from bigsky import ProjectWorkspace
from bigsky.cli import main, parser
from bigsky.plugins.science import calibration as cal
from bigsky.plugins.science import fire_truth as fire
from bigsky.project import load_json, save_json


def test_spread_overlap_and_surfaces():
    truth = np.zeros((10, 15), bool)
    truth[1:4, 2:6] = True
    sim = np.roll(truth, 2, axis=1)
    result = cal.spread_metrics(sim, truth, 5)
    assert result["iou"] == pytest.approx(1 / 3)
    assert result["dice"] == result["precision"] == result["recall"] == 0.5
    assert result["burned_area_ratio"] == 1
    assert result["hausdorff_m"] == 10
    assert result["mean_symmetric_surface_distance_m"] == 4.5
    empty = np.zeros_like(sim)
    assert cal.spread_metrics(sim, empty)["hausdorff_m"] is None
    assert cal.spread_metrics(empty, empty)["iou"] == 1.0
    truth[:] = False
    truth[0, 1] = True
    shifted = np.roll(truth, (3, 4), axis=(0, 1))
    result = cal.spread_metrics(shifted, truth, 20)
    assert result["mean_symmetric_surface_distance_m"] == result["hausdorff_m"] == 100
    with pytest.raises(ValueError):
        cal.spread_metrics(truth, sim.T)


def test_severity_thresholds_mask_and_ranks():
    v = np.array([-0.08, 0.09, 0.10, 0.269, 0.27, 0.44, 0.66, 0.661, 1.5, np.nan])
    np.testing.assert_equal(fire.dnbr_classes(v), [0, 0, 1, 1, 2, 3, 3, 4, 4, np.nan])
    np.testing.assert_equal(
        cal.severity_classes(fire.dnbr_severity(v)), [0, 0, 1, 1, 2, 2, 2, 3, 3, -1]
    )
    truth = np.array([[0.0, 0.2, 0.4], [0.8, 0.9, np.nan]])
    sim = np.array([[0.1, 0.2, 0.4], [0.7, 0.1, 0.9]])
    mask = np.array([[1, 1, 1], [1, 0, 1]], bool)
    result = cal.severity_metrics(sim, truth, mask)
    assert result["valid_pixels"] == 4
    assert result["pearson_r"] == pytest.approx(np.corrcoef([0, 2, 4, 8], [1, 2, 4, 7])[0, 1])
    assert result["spearman_rho"] == pytest.approx(1)
    assert result["mae"] == pytest.approx(0.05)
    assert result["rmse"] == pytest.approx(np.sqrt(0.005))
    assert result["accuracy"] == 0.75
    assert result["confusion_matrix"] == [[0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    assert cal.severity_metrics(sim * 0, truth)["pearson_r"] is None
    assert cal.severity_metrics(sim, truth, mask & False)["rmse"] is None


def test_exported_grid_arrival_and_missing_pixels(tmp_path):
    arrival = np.array([[0, 11], [-1, -1]], dtype="<f4")
    severity = np.array([[0.5, 0.25], [0, 0]], dtype="<f4")
    arrival.tofile(tmp_path / "fire_arrival_s.f32")
    severity.tofile(tmp_path / "burn_severity.f32")
    truth = np.array([[0.5, np.nan], [0.75, 0]])
    scores = cal.evaluate_fire_simulation(
        tmp_path / "burn_severity.f32", tmp_path / "fire_arrival_s.f32", truth > 0, truth, 20
    )
    assert scores["iou"] == pytest.approx(1 / 3)
    assert scores["mae"] == 0.375
    assert scores["pearson_r"] == pytest.approx(-1)


def test_native_export_grid_registration(tmp_path, monkeypatch):
    tile = tmp_path / "tile.json"
    save_json(tile, {"bounds_xy": {"x_min": -20, "x_max": 20, "y_min": 50, "y_max": 70}})
    config = cal.make_wildfire_config(grid_spacing_m=5, times_s=[0, 5, 10])

    def export(args, check):
        assert check and "--tile" in args
        assert load_json(args[args.index("--event-config") + 1])["wildfire"] == config["wildfire"]
        folder = args[args.index("--event-export") + 1]
        native = np.zeros((5, 9), dtype="<f4")
        native[1, 3] = 0.75
        native.tofile(folder / "burn_severity.f32")
        np.where(native > 0, 0, -1).astype("<f4").tofile(folder / "fire_arrival_s.f32")

    monkeypatch.setattr(cal.subprocess, "run", export)
    truth = np.zeros((2, 4))
    truth[0, 1] = 0.75
    scores = cal.evaluate_native_fire(tile, config, truth > 0, truth, binary="sierra_tile")
    assert scores["iou"] == 1 and scores["mae"] == 0


def test_surface_spread_and_fit(tmp_path):
    y, x = np.mgrid[:89, :121]
    dem = 1000 + 0.8 * x + 25 * np.exp(-((x - 62) ** 2 + (y - 30) ** 2) / 500)
    ndvi = 0.33 + 0.10 * np.sin(x / 7) + 0.08 * np.cos(y / 9)
    rc = (46, 19)
    initial = cal.make_wildfire_config(
        grid_spacing_m=5,
        wind_speed_mps=7,
        wind_dir_from_deg=277,
        elapsed_time_s=2300,
        ignition_points=[[95, -230]],
    )
    reference = cal.make_wildfire_config(
        **{
            **initial["wildfire"],
            "spread_scale": 1.43,
            "severity_scale": 1.28,
            "fine_fuel_moisture": 0.045,
            "spot_probability": 0.35,
        }
    )
    severity, arrival = cal.simulate_fire(dem, ndvi, rc, reference)
    mask = arrival >= 0
    assert arrival[rc] == 0 and arrival[46, 24] < arrival[46, 14]
    assert 100 < mask.sum() < mask.size and np.std(severity[mask]) > 0.01
    severity[15:20, :] = np.nan
    out = tmp_path / "event_config.json"
    fitted, scores = cal.calibrate_wildfire_params(
        dem, ndvi, rc, mask, severity, config=initial, out=out
    )
    assert fitted == load_json(out)
    for param in ("spread_scale", "severity_scale", "fine_fuel_moisture", "spot_probability"):
        assert fitted["wildfire"][param] == pytest.approx(reference["wildfire"][param], rel=0.02)
    assert scores["iou"] > 0.85 and scores["pearson_r"] > 0.85
    assert scores["dice"] > 0.90 and scores["rmse"] < 0.02


def test_water_barrier_and_extinction():
    dem = np.zeros((15, 30))
    ndvi = np.full_like(dem, 0.3)
    ndvi[:, 12] = -0.2
    cfg = cal.make_wildfire_config(
        enable_spotting=False, elapsed_time_s=100000, wind_dir_from_deg=270
    )
    _, arrival = cal.simulate_fire(dem, ndvi, (7, 4), cfg)
    assert np.all(arrival[:, :12] >= 0) and np.all(arrival[:, 12:] == -1)
    _, arrival = cal.simulate_fire(dem, np.ones_like(dem), (7, 4), cfg)
    assert np.all(arrival == -1)
    with pytest.raises(ValueError, match="outside"):
        cal.simulate_fire(dem, ndvi, (15, 4), cfg)


def test_configs_and_schedules():
    settings = cal.make_wildfire_config(ignition_points=[(-10, 6)], times_s=[0, 60, 600])
    assert settings["wildfire"]["ignition_points"] == [[-10, 6]]
    assert settings["times_s"] == [0, 60, 600]
    flood = cal.make_flood_config(mode="debris_flow", inflow_point=[-1, 2], rainfall_mm_hr=150)
    assert flood["flood"]["inflow_point"] == [-1, 2]
    assert flood["flood"]["rainfall_mm_hr"] == 150
    assert (
        cal.make_storm_config(kind="hailstorm", hail_fraction=0.4)["storm"]["kind"] == "hailstorm"
    )
    for bad in (
        {"wind_speed_mps": -1},
        {"wind_dir_from_deg": 360},
        {"grid_spacing_m": 0},
        {"spot_probability": 1.1},
        {"seed": -1},
        {"elapsed_time_s": float("inf")},
        {"times_s": [4, 4]},
        {"times_s": []},
        {"ignition_points": [(0, float("nan"))]},
    ):
        with pytest.raises(ValueError):
            cal.make_wildfire_config(**bad)
    with pytest.raises(ValueError):
        cal.make_flood_config(mode="storm")
    with pytest.raises(ValueError):
        cal.make_storm_config(kind="fire")
    with pytest.raises(TypeError):
        cal.make_storm_config(enable_windthrow="false")


def test_cli_actions(tmp_path):
    project = ProjectWorkspace.create(tmp_path / "workspace", (-105.4, 40.14, -105.38, 40.16))
    directory = str(project.root)
    out = tmp_path / "config.json"
    args = parser().parse_args(
        ["event", "ingest-fire", directory, "--fire", "calwood_2020", "--naip"]
    )
    assert args.naip and args.fire == "calwood_2020"
    fit = parser().parse_args(
        ["event", "calibrate-fire", directory, "--truth", "truth.json", "--out", str(out)]
    )
    assert fit.truth == Path("truth.json") and fit.out == out
    for kind, options, expected in [
        (
            "wildfire",
            ["--wind-speed", "21", "--wind-dir", "230", "--ignition", "-12", "14"],
            ("wind_speed_mps", 21),
        ),
        ("flood", ["--mode", "pluvial", "--rain", "61"], ("rainfall_mm_hr", 61)),
        ("storm", ["--mode", "blizzard", "--rain", "7"], ("kind", "blizzard")),
    ]:
        main(
            [
                "event",
                "make-config",
                directory,
                "--kind",
                kind,
                "--out",
                str(out),
                "--time",
                "900",
                "--times",
                "0,120,900",
                *options,
            ]
        )
        config = load_json(out)
        assert config["kind"] == kind and config[kind][expected[0]] == expected[1]
        assert config["times_s"] == [0, 120, 900]
        assert config[kind]["elapsed_time_s" if kind == "wildfire" else "duration_s"] == 900
    with pytest.raises(SystemExit):
        main(
            [
                "event",
                "make-config",
                directory,
                "--kind",
                "storm",
                "--out",
                str(out),
                "--times",
                "0,0",
            ]
        )


def test_paired_nbr_cloud_mask_and_project_calibration(tmp_path, monkeypatch, capsys):
    p = ProjectWorkspace.create(tmp_path / "workspace", (-105.4, 40.14, -105.38, 40.16))
    west, _, _, north = p.utm_bounds(p.grid.bounds)
    transform = from_origin(west, north, 20, 20)
    shape = (16, 22)
    with rasterio.open(
        p.ingested / "dtm.tif",
        "w",
        driver="GTiff",
        height=32,
        width=44,
        count=1,
        crs=p.crs,
        transform=from_origin(west, north, 10, 10),
        dtype="float32",
    ) as dst:
        dst.write(np.arange(32 * 44, dtype="float32").reshape(32, 44), 1)

    def scenes(client, collection, bbox, datetime):
        for cloud in (80, 1):
            yield {
                "id": str(cloud),
                "properties": {"eo:cloud_cover": cloud, "datetime": datetime[:10]},
            }

    reflectance = {"B04": 0.4, "B03": 0.3, "B02": 0.2, "B08": 0.6, "B12": 0.2, "SCL": 4}

    def band(item, key, token, grid):
        data = np.full((grid["height"], grid["width"]), reflectance[key], "float32")
        if key == "B12" and item["properties"]["datetime"].startswith("2021"):
            data[:] = 0.6
        if key == "SCL":
            data[0, 0] = 11
            if item["id"] == "1":
                data[2:4, :] = 8
        return data

    monkeypatch.setattr(fire.stac, "search", scenes)
    monkeypatch.setattr(fire, "_band", band)
    monkeypatch.setattr(fire, "_token", lambda *_: None)
    polygon = mapping(box(*p.config["bbox_wgs84"]))
    perimeter = {"type": "Feature", "geometry": polygon, "properties": {"acres": 100}}
    result = fire.compute_dnbr_from_sentinel2(
        p,
        ("2020-01-01", "2020-02-01"),
        ("2021-01-01", "2021-02-01"),
        shape,
        transform,
        p.crs,
        perimeter=perimeter,
    )
    assert [s["id"] for s in result["pre_scenes"]] == ["1", "80"]
    folder = p.root / "events/fire_truth"
    with rasterio.open(folder / result["dnbr"]) as src:
        assert src.transform == transform and src.crs == p.crs
        data = src.read()
        np.testing.assert_allclose(data[:, 2, 2], [0.5, np.sqrt(0.5), 0.5, 0, 0.2, 3], atol=1e-6)
        assert np.isnan(data[:, 0, 0]).all()
    assert np.isnan(np.load(folder / result["severity"])[0, 0])
    assert np.load(folder / result["perimeter_mask"]).any()
    # RGB+NIR keep Sentinel-2's native 10 m over the same bounds, cloud-filled per pixel.
    assert result["s2_rgbn_grid_spacing_m"] == 10
    assert [s["rgbn_pixels"] for s in result["pre_scenes"]] == [32 * 44 - 1 - 2 * 44, 2 * 44]
    for stage in ("pre", "post"):
        with rasterio.open(folder / result[f"s2_{stage}_rgbn"]) as src:
            assert src.shape == (32, 44) and src.res == (10, 10) and src.crs == p.crs
            assert tuple(src.bounds) == rasterio.transform.array_bounds(16, 22, transform)
            assert src.descriptions == ("B04", "B03", "B02", "B08")
            rgbn = src.read()
        np.testing.assert_allclose(rgbn[:, 5, 5], [0.4, 0.3, 0.2, 0.6])
        np.testing.assert_allclose(rgbn[:, 2, 7], [0.4, 0.3, 0.2, 0.6])
        assert np.isnan(rgbn[:, 0, 0]).all()
    for name in ("s2_pre_rgb", "s2_post_rgb", "s2_pre_cir", "s2_post_cir", "s2_dnbr_vis"):
        with Image.open(folder / result["quicklooks"][name]) as image:
            pixels = np.asarray(image)
        assert pixels.shape[-1] == 4 and pixels[0, 0, 3] == 0 and pixels[5, 5, 3] == 255
    with Image.open(folder / "s2_pre_cir.png") as image:
        # NIR, red, green at the default display gamma of the 0.35 white point.
        expected = np.round(255 * (np.array([0.6, 0.4, 0.3]) / 0.35).clip(0, 1) ** (1 / 1.75))
        np.testing.assert_array_equal(np.asarray(image)[5, 5, :3], expected)
    with Image.open(folder / "s2_dnbr_vis.png") as image:
        # dNBR 0.5 is moderate-high severity.
        np.testing.assert_array_equal(np.asarray(image)[5, 5, :3], [224, 46, 26])
    assert load_json(folder / "fire_truth.json")["s2_post_rgbn"] == "s2_post_rgbn.tif"
    x, y = np.array(rasterio.transform.xy(transform, 6, 5)) - p.origin
    out = p.root / "events/calibrated_fire.json"
    main(
        [
            "event",
            "calibrate-fire",
            str(p.root),
            "--truth",
            str(folder / "fire_truth.json"),
            "--out",
            str(out),
            "--ignition",
            str(x),
            str(y),
        ]
    )
    assert load_json(out)["wildfire"]["grid_spacing_m"] == 20
    scores, _ = json.JSONDecoder().raw_decode(capsys.readouterr().out)
    assert scores["valid_pixels"] > 0 and 0 < scores["iou"] <= 1


@pytest.mark.skipif(
    not os.environ.get("SIERRA_LIVE_TESTS"), reason="Enable live NIFC and Planetary Computer access"
)
@pytest.mark.parametrize(
    ("name", "bounds", "acres"),
    [
        ("calwood_2020", (-105.427, 40.100, -105.255, 40.220), 10106),
        ("marshall_2021", (-105.26, 39.91, -105.115, 39.996), 6080),
    ],
)
def test_live_fire_truth(tmp_path, name, bounds, acres):
    p = ProjectWorkspace.create(tmp_path / name, bounds)
    result = fire.ingest_fire_truth(p, name)
    folder = p.root / "events/fire_truth"
    assert result["incident"]["acres"] == pytest.approx(acres, rel=0.03)
    assert result["coverage"] > 0.5
    assert load_json(folder / "fire_truth.json")["pre_scenes"] and result["post_scenes"]
    mask = np.load(folder / result["perimeter_mask"])
    severity = np.load(folder / result["severity"])
    assert mask.sum() * 400 / 4046.86 == pytest.approx(acres, rel=0.05)
    with rasterio.open(folder / result["dnbr"]) as src:
        dnbr, rdnbr, pre, post = src.read([1, 2, 3, 4])
        assert src.res == (20, 20)
        np.testing.assert_allclose(dnbr, pre - post, equal_nan=True)
        assert np.isfinite(rdnbr[mask]).any()
        assert np.nanmean(dnbr[mask]) > np.nanmean(dnbr[~mask])
        np.testing.assert_equal(severity, fire.dnbr_severity(dnbr))


# sierra_sim evaluation and calibration -------------------------------------------


def _fire_model(scenario, xs, ys):
    """A deterministic elliptical surface fire standing in for sierra_sim's exported fields.

    Arrival is distance over a wind-shaped rate from the nearest ignition sample;
    spread and severity follow the calibration keys sierra_sim reads.
    """
    duration = sum(f.get("advance", 0) for f in scenario["frames"])
    containers = [scenario, *scenario.get("frames", [])]
    sources = [(i["x"], i["y"]) for block in containers for i in block.get("ignitions", [])]
    for block in containers:
        for line in block.get("ignition_lines", []):
            for (x0, y0), (x1, y1) in zip(line["points"], line["points"][1:], strict=False):
                steps = max(1, int(np.hypot(x1 - x0, y1 - y0) / 2))
                sources += [(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t) for t in np.linspace(0, 1, steps + 1)]
    azimuth = np.radians(scenario["wind_dir_from_deg"])
    downwind = np.array([-np.sin(azimuth), -np.cos(azimuth)])
    moisture = scenario["fine_fuel_moisture"]
    rate = 0.12 * scenario["spread_scale"] * np.exp(-12 * (moisture - 0.06))
    arrival = np.full(xs.shape, np.inf)
    for x, y in sources:
        dx, dy = xs - x, ys - y
        distance = np.hypot(dx, dy)
        cosine = np.divide(dx * downwind[0] + dy * downwind[1], distance, out=np.ones_like(distance),
                           where=distance > 0)
        arrival = np.minimum(arrival, distance / (rate * (1 + 0.8 * cosine)))
    burned = arrival <= duration
    severity = np.where(burned, np.minimum(1, scenario["severity_scale"] * (0.9 - 2 * moisture)), 0)
    return severity.astype("<f4"), np.where(burned, arrival, -1).astype("<f4"), duration


class FakeSim:
    """Replaces native.run for sierra_sim with the toy model over the tile bounds."""

    def __init__(self, fixed=None):
        self.calls = []
        self.fixed = fixed

    def __call__(self, name, args, *, stdin=None, timeout=None):
        argv = [str(a) for a in args]
        assert name == "sierra_sim"
        option = {argv[i]: argv[i + 1] for i in range(0, len(argv) - 1) if argv[i].startswith("--")}
        scenario = load_json(Path(option["--scenario"]))
        tile = load_json(Path(option["--tile"]))
        self.calls.append({"argv": argv, "scenario": scenario})
        b = tile["bounds_xy"]
        spacing = scenario.get("surface_spacing", 4.0)
        cols = round((b["x_max"] - b["x_min"]) / spacing)
        rows = round((b["y_max"] - b["y_min"]) / spacing)
        xs = b["x_min"] + (np.arange(cols) + 0.5) * spacing
        ys = b["y_max"] - (np.arange(rows) + 0.5) * spacing
        grid = np.meshgrid(xs, ys)
        if self.fixed:
            severity, arrival, duration = self.fixed(*grid)
        else:
            severity, arrival, duration = _fire_model(scenario, *grid)
        fields = Path(option["--export-fields"])
        fields.mkdir(parents=True, exist_ok=True)
        severity.tofile(fields / "burn_severity.f32")
        arrival.tofile(fields / "fire_arrival_s.f32")
        save_json(fields / "event_summary.json", {"rows": rows, "cols": cols, "bounds_xy": b, "time_s": duration})
        out = Path(option["--out"])
        names = [f.get("name", f"frame_{i}") for i, f in enumerate(native.explicit_frames(scenario))]
        save_json(out / "telemetry.json", {"scenario": scenario, "frames": [
            {"frame": n, "time_s": duration} for n in names]})
        save_json(out / "sequence.json", {"schema_version": 1, "frames": [
            {"name": n, "time_s": duration, "images": {"fields": None, "dataset": None}} for n in names]})
        return native.ToolRun(name, tuple(argv), "", 0.01)


def _tile(path, bounds):
    w, s, e, n = bounds
    save_json(path, {"tile_id": path.stem, "bounds_xy": {"x_min": w, "y_min": s, "x_max": e, "y_max": n}})
    return path


def test_evaluate_sierra_sim_resamples_native_fields(tmp_path, monkeypatch):
    tile = _tile(tmp_path / "tile.json", (0, 0, 200, 200))

    def west_half(xs, ys):
        burned = xs < 100
        return (np.where(burned, 0.6, 0).astype("<f4"), np.where(burned, xs / 10, -1).astype("<f4"), 900)

    fake = FakeSim(west_half)
    monkeypatch.setattr(native, "run", fake)
    # A 20 m truth grid overhanging the tile by two pixels on every side.
    x = -40 + (np.arange(14) + 0.5) * 20
    perimeter = np.broadcast_to(x < 120, (14, 14)).copy()
    severity = np.where(perimeter, 0.6, 0.0)
    scenario = {"surface_spacing": 4, "render": True, "views": ["orbital", "oblique"],
                "frames": [{"name": "a", "advance": 900, "dataset": True, "render": True}]}
    scores = cal.evaluate_sierra_sim(tile, scenario, perimeter, severity, truth_bounds=(-40, -40, 240, 240))
    assert scores["iou"] == pytest.approx(5 / 6) and scores["precision"] == 1
    assert scores["mae"] == pytest.approx(0.1) and scores["truth_pixels"] == [10, 10]
    assert scores["truth_bounds_xy"] == [0, 0, 200, 200] and scores["sim_cells"] == [50, 50]
    assert scores["hausdorff_m"] == 20 and scores["time_s"] == 900
    argv = fake.calls[0]["argv"]
    assert argv[argv.index("--tile") + 1] == str(tile.resolve())
    assert "--export-fields" in argv and "--scenario" in argv and "--out" in argv
    sent = fake.calls[0]["scenario"]
    assert sent["render"] is False and sent["frames"] == [{"name": "a", "advance": 900, "render": False}]
    assert scenario["frames"][0]["render"] is True, "the caller's scenario must stay untouched"
    # Native cells coarser than the truth fall back to the cell at each pixel centre.
    coarse = cal.evaluate_sierra_sim(tile, {**scenario, "surface_spacing": 40}, perimeter, severity,
                                     truth_bounds=(-40, -40, 240, 240))
    # 40 m cells: the cell centred at x = 100 is unburned, so truth columns 4 and 5 are too.
    assert coarse["sim_cells"] == [5, 5] and coarse["iou"] == pytest.approx(4 / 6)


def test_ignition_lines_follow_the_entry_edge():
    mask = np.zeros((10, 12), bool)
    mask[2:7, 8:] = True
    mask[0, 9:11] = True
    bounds = (0, 0, 240, 200)
    # Wind from the east: the fire enters across the east edge, one run of rows 2..6.
    lines = cal.infer_ignition_lines(mask, bounds, 90)
    assert lines == [{"points": [[230.0, 150.0], [230.0, 70.0]], "radius": 15.0}]
    # Surrogate arrivals override the wind: the north edge burned first.
    arrival = np.where(mask, 500.0, -1)
    arrival[0, 9:11] = 20
    lines = cal.infer_ignition_lines(mask, bounds, 90, arrival_s=arrival, radius=4)
    assert lines == [{"points": [[190.0, 190.0], [210.0, 190.0]], "radius": 4.0}]
    # No upwind edge burned: the most upwind burned edge, here the north edge across the wind.
    assert cal.infer_ignition_lines(mask, bounds, 270) == [{"points": [[190.0, 190.0], [210.0, 190.0]],
                                                            "radius": 15.0}]
    assert cal.infer_ignition_lines(np.zeros_like(mask), bounds, 90) == []


def _fire_project(tmp_path, ignition_tile, wind_from, truth_params):
    """A two by three tile project with ingested DTM and fire truth generated by the toy model."""
    p = ProjectWorkspace.create(tmp_path / "workspace", (-105.4, 40.14, -105.39, 40.15))
    w, s, e, n = p.grid.bounds
    cols, rows = int((e - w) // 20), int((n - s) // 20)
    west, north = p.utm_bounds(p.grid.bounds)[0], p.utm_bounds(p.grid.bounds)[3]
    transform = from_origin(west, north, 20, 20)
    profile = dict(driver="GTiff", height=rows, width=cols, crs=p.crs, transform=transform, dtype="float32")
    with rasterio.open(p.ingested / "dtm.tif", "w", count=1, **profile) as dst:
        dst.write(np.full((1, rows, cols), 1800, "float32"))
    tw, ts, te, tn = p.grid.tile_bounds(*ignition_tile)
    ignition = ((tw + te) / 2, (ts + tn) / 2)
    xs = w + (np.arange(cols) + 0.5) * 20
    ys = n - (np.arange(rows) + 0.5) * 20
    scenario = {"ignitions": [{"x": ignition[0], "y": ignition[1]}], "wind_dir_from_deg": wind_from,
                "frames": [{"advance": 1800}], **truth_params}
    severity, arrival, _ = _fire_model(scenario, *np.meshgrid(xs, ys))
    folder = p.root / "events/fire_truth"
    folder.mkdir(parents=True)
    bands = {"dnbr": severity, "rdnbr": severity, "nbr_pre": severity, "nbr_post": severity,
             "ndvi_pre": np.full_like(severity, 0.5), "severity_class": severity}
    with rasterio.open(folder / "dnbr.tif", "w", count=len(bands), nodata=np.nan, **profile) as dst:
        for i, (name, values) in enumerate(bands.items(), 1):
            dst.write(values, i)
            dst.set_band_description(i, name)
    np.save(folder / "perimeter_mask.npy", arrival >= 0)
    np.save(folder / "severity_truth.npy", severity)
    lon, lat = p.transformer.transform(ignition[0] + p.origin[0], ignition[1] + p.origin[1],
                                       direction="INVERSE")
    save_json(folder / "fire_truth.json", {
        "dnbr": "dnbr.tif", "perimeter_mask": "perimeter_mask.npy", "severity": "severity_truth.npy",
        "ignition_lonlat": [lon, lat], "preset": {"wind_speed_mps": 10, "wind_dir_from_deg": wind_from},
        "s2_post_rgbn": "s2_post_rgbn.tif"})
    for tile in p.grid:
        _tile(p.tile_path(*tile), p.grid.tile_bounds(*tile))
    return p, folder / "fire_truth.json", ignition


def test_calibrate_sierra_sim_with_an_ignition_inside_the_tile(tmp_path, monkeypatch):
    truth = {"spread_scale": 1.6, "severity_scale": 0.9, "fine_fuel_moisture": 0.06}
    p, truth_path, ignition = _fire_project(tmp_path, (0, 1), 270, truth)
    fake = FakeSim()
    monkeypatch.setattr(native.SimBatch, "run", lambda batch, args, timeout: fake("sierra_sim", args, timeout=timeout))
    out = tmp_path / "calibrated/scenario.json"
    report = cal.calibrate_sierra_sim(p, p.tile_path(0, 1), truth_path, out, duration_s=1800)
    assert report["ignition"]["mode"] == "point"
    assert report["ignition"]["ignitions"][0]["x"] == pytest.approx(ignition[0])
    assert report["metrics"]["iou"] > 0.9 and report["metrics"]["rmse"] < 0.05
    params = report["parameters"]
    assert params["spread_scale"] * np.exp(-12 * (params["fine_fuel_moisture"] - 0.06)) == pytest.approx(1.6, rel=0.1)
    assert report["runs"] == len(report["history"]) == len(fake.calls) <= 20
    assert "error" not in report["prior"] and report["prior"]["model"].startswith("Rothermel")
    for call in fake.calls:
        sent = call["scenario"]
        assert {k: sent[k] for k in ("air", "water", "structures", "render")} == dict.fromkeys(
            ("air", "water", "structures", "render"), False)
        assert sent["surface_spacing"] == 4 and sent["dt"] == 2
    scenario = load_json(out)
    assert {k: scenario[k] for k in params} == params
    assert [f["name"] for f in scenario["frames"]] == ["pre_fire", "active_fire", "post_fire"]
    pre, active, post = scenario["frames"]
    assert pre["view"] == "orbital" and pre["advance"] == 0
    assert active["views"] == ["orbital", "oblique"] and active["thermal"]
    assert post["post_fire"] and post["raw_reflectance"] and post["view"] == "orbital"
    assert active["advance"] + post["advance"] == pytest.approx(1800)
    assert scenario["air"] is True
    assert "ignitions" not in scenario and "ignition_lines" not in scenario
    assert active["ignitions"] == report["ignition"]["ignitions"]
    assert load_json(out.parent / "calibration_metrics.json")["parameters"] == params
    with Image.open(out.parent / "sim_vs_truth_burn.png") as sheet:
        assert sheet.width > 900 and np.asarray(sheet.convert("RGB")).std() > 10


def test_calibrate_sierra_sim_enters_across_the_tile_edge(tmp_path, monkeypatch, capsys):
    truth = {"spread_scale": 1.4, "severity_scale": 1.0, "fine_fuel_moisture": 0.06}
    # Ignited in the tile to the east with wind from the east: the fire runs west into tile 0,1.
    p, truth_path, _ = _fire_project(tmp_path, (1, 1), 90, truth)
    fake = FakeSim()
    monkeypatch.setattr(native.SimBatch, "run", lambda batch, args, timeout: fake("sierra_sim", args, timeout=timeout))
    out = tmp_path / "scenario.json"
    main(["event", "calibrate-sim", str(p.root), "--tile", "0,1", "--out", str(out), "--json"])
    report = json.loads(capsys.readouterr().out)
    lines = report["ignition"]["ignition_lines"]
    assert report["ignition"]["mode"] == "edge_lines" and lines
    # Entry follows the surrogate's earliest edge arrivals: the east edge facing the
    # ignition and the north-east stretch the flank reaches; never the lee edges.
    w, s, e, n = report["metrics"]["truth_bounds_xy"]
    assert e > p.grid.tile_bounds(0, 1)[2] - 20
    on_east = [all(x == pytest.approx(e - 10) for x, _ in line["points"]) for line in lines]
    on_north = [all(y == pytest.approx(n - 10) for _, y in line["points"]) for line in lines]
    assert any(on_east) and all(a or b for a, b in zip(on_east, on_north, strict=True))
    assert all(call["scenario"]["ignition_lines"] == lines for call in fake.calls)
    # Duration comes from the surrogate's crossing time of the tile.
    assert 600 <= report["duration_s"] <= 7200
    assert report["parameters"]["wind_dir_from_deg"] == pytest.approx(90, abs=15)
    assert report["metrics"]["iou"] > 0.75
    saved = load_json(out)
    assert "ignition_lines" not in saved
    assert saved["frames"][1]["ignition_lines"] == lines


def test_evaluate_sim_cli_scores_a_scenario(tmp_path, monkeypatch, capsys):
    truth = {"spread_scale": 1.6, "severity_scale": 0.9, "fine_fuel_moisture": 0.06}
    p, truth_path, ignition = _fire_project(tmp_path, (0, 1), 270, truth)
    monkeypatch.setattr(native, "run", FakeSim())
    scenario = tmp_path / "scenario.json"
    save_json(scenario, {"surface_spacing": 4, "ignitions": [{"x": ignition[0], "y": ignition[1]}],
                         "wind_dir_from_deg": 270, "frames": [{"advance": 1800, "view": "orbital"}], **truth})
    main(["event", "evaluate-sim", str(p.root), "--tile", "0,1", "--scenario", str(scenario), "--json"])
    report = json.loads(capsys.readouterr().out)
    assert report["iou"] > 0.9 and report["confusion_matrix"]
    folder = p.root / "residuals/tile_0_1_sierra_sim"
    assert load_json(folder / "metrics.json")["iou"] == report["iou"]
    assert (folder / "sim_vs_truth_burn.png").is_file()
    with pytest.raises(SystemExit):
        main(["event", "evaluate-sim", str(p.root), "--tile", "9,9", "--scenario", str(scenario), "--json"])
    assert "tile_9_9.json" in json.loads(capsys.readouterr().out)["error"]


def test_science_plugin_toggle(monkeypatch):
    from bigsky import cli, plugins

    monkeypatch.delenv("SIERRA_NO_PLUGINS", raising=False)
    _, handlers = cli.build_parser()
    assert {"residual", "event"} <= handlers.keys()
    assert any(p.name == "science" for p in plugins.load_plugins())

    monkeypatch.setenv("SIERRA_NO_PLUGINS", "1")
    _, core_handlers = cli.build_parser()
    assert core_handlers == {}
    assert plugins.load_plugins() == []
