"""Layouts from bigsky.procgen. Compile and render tests need the native build."""

import json
import math
import re
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import combinations, pairwise
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import bigsky.procgen
import numpy as np
import pytest
import shapely
from bigsky import cli, native
from bigsky.procgen import (
    ARCHETYPES,
    BIOMES,
    CAMPS,
    CATALOG,
    DENSITY_PRESETS,
    PRESETS,
    Terrain,
    VariantPool,
    asset,
    biomes,
    catalog,
    compose_scene,
    composer,
    contract,
    dressing,
    facades,
    networks,
    resolve_density,
    synthesize,
)
from bigsky.procgen.catalog import structures
from bigsky.procgen.catalog.lines import (
    LINEARS,
    OVERHEAD,
    POLE_EQUIPMENT,
    WASHING,
    linear_style,
)
from bigsky.procgen.composer import RIPARIAN_M
from bigsky.procgen.contract import (
    Aerosol,
    AtmosphereContract,
    Cirrus,
    Clouds,
    Cumulus,
    Gap,
    Hang,
    HydroBody,
    HydroContract,
    JunctionContract,
    LinearContract,
    PoleContract,
    PowerLineContract,
    RegionContract,
    RegionLevel,
    RegionRoad,
    RegionStructure,
    RoadContract,
    RoadSpan,
    TileContract,
    TreeMix,
)  # fmt: skip
from bigsky.procgen.earthwork import Earthwork, exit_line
from bigsky.procgen.ecology import grow
from bigsky.procgen.erosion import CLIMATES, edge, pits
from bigsky.procgen.geometry import (
    Box,
    CollisionIndex,
    beyond,
    overlaps,
    polyline_nearest,
)
from bigsky.procgen.parcels import subdivide_graph
from bigsky.procgen.region import PURPOSES, Region
from bigsky.procgen.site import Site, Variant
from bigsky.procgen.sky import CLIMATES as SKY_CLIMATES
from bigsky.procgen.sky import sky_for
from bigsky.procgen.streets import MODES, StreetPlan, Streets
from bigsky.procgen.terrain import Waterway

ROOT = Path(__file__).parents[1]
LANDCOVER = {1, 2, 3, 4, 5, 14}
MASKS = ("wear", "gravel", "canopy", "burn")
LAYOUTS = [("camp", k) for k in CAMPS] + [("forest", k) for k in BIOMES] + [("hybrid", "montane_conifer")]
COUNTS = {
    "camp": lambda s: (s.summary["camp"]["structures"], len(s.site.placements)),
    "forest": lambda s: (s.summary["forest"]["trees"], len(s.site.placements)),
}


@cache
def scene(mode, kind, density="medium", seed=5, size=140.0):
    return compose_scene(mode, camp_type=kind if mode == "camp" else "forward_ops_base",
                         biome=kind if mode == "forest" else "montane_conifer", density=density, seed=seed, size=size, region=False)  # fmt: skip


def corners_inside(box: Box, bounds) -> bool:
    return all(bounds[0] <= x <= bounds[2] and bounds[1] <= y <= bounds[3] for x, y in box.corners())


def test_market_grows_around_water_and_power():
    from bigsky.procgen.settlements.informal import build_informal_settlement

    site = Site(synthesize("valley_bench", 180, 5), 5)
    build_informal_settlement(site, "dense")
    assert all(road["surface"] == "ground" for road in site.roads)
    assert {"service_drop", "clothesline", "lv"} <= {line.kind for line in site.power_lines}
    assert {"pipe", "hose", "drain"} <= {line.kind for line in site.linears}
    assert site.refuse is not None and np.max(site.refuse) > 0.5
    taps = [p for p in site.placements if p.role == "tap"]
    assert taps and all(site.terrain.sample(site.moisture, p.x, p.y) > 0.5 for p in taps)
    assert any(p.role == "queue" and math.dist((p.x, p.y), (tap.x, tap.y)) < 6 for p in site.placements for tap in taps)
    shacks = [p.variant.params for p in site.placements if p.variant.asset == "corrugated_tin_shack"]
    assert any(p.get("shopfront") and p.get("sign_text") for p in shacks)
    assert any(p["party_left"] or p["party_right"] for p in shacks)
    assets = {p.variant.asset for p in site.placements}
    assert not {"corner_brick_shopfront", "adobe_pueblo_house", "bus_transit_shelter", "compact_hatchback_car"} & assets
    assert all(p.pad and not p.align for p in site.placements if p.role == "tap" or p.variant.asset == "concrete_washing_slab")
    assert {"street_market_canopy_stall", "concrete_culvert", "flood_sandbag_levee_wall", "gabion_wire_retaining_wall",
            "utility_pole_assembly", "hand_painted_shop_sign", "scrap_metal_yard_bale_pile",
            "concrete_rebar_footing_cage", "burned_vehicle_shell_wreck", "poly_rainwater_cistern",
            "commercial_trash_compactor_corral", "soccer_goal_pitch_corner"} <= assets


@pytest.mark.parametrize("size", [100, 180])
def test_camp_reserves_family_plots_and_connects_services(size):
    from bigsky.procgen.settlements.humanitarian import build_humanitarian_camp

    site = Site(synthesize("arid_basin", size, 7), 7)
    build_humanitarian_camp(site, "dense")
    families = [p for p in site.placements if p.role == "shelter"]
    assert families and all(p.variant.params["count"] == 1 for p in families)
    assert any(line.closed and line.kind == "chain_link" and any(g.kind == "gate" for g in line.gaps) for line in site.linears)
    assert {"hose", "ground_cable", "drain"} <= {line.kind for line in site.linears}
    assert {"tap", "command", "power", "sanitation"} <= {p.role for p in site.placements}
    if size == 180:
        assert {"clinic", "school", "warehouse", "garden", "latrine"} <= {p.role for p in site.placements}
        assert any(line.kind == "clothesline" for line in site.power_lines)
        assert any(line.kind in {"mud_wall", "thorn_brush", "corrugated_sheet"} for line in site.linears)


def test_catalog_covers_every_plugin():
    plugins = list((ROOT / "assets_src").rglob("*.cpp"))
    assert len(CATALOG) == len(plugins)
    assert set(CATALOG) == {p.stem for p in plugins}
    for entry in CATALOG.values():
        assert min(entry.footprint[:2]) > 0 and entry.height > 0 and 0 < entry.max_slope_deg < 90
    species = json.loads((ROOT / "knowledge/plants/species_index.json").read_text())
    known = json.dumps(species)
    for entry in CATALOG.values():
        if entry.niche and entry.niche.species_id:
            assert f'"{entry.niche.species_id}"' in known


def _placed_plugins(options):
    scene = compose_scene(**options)
    return {prop["plugin"] for prop in scene.tile["props"]}


def test_presets_place_every_plugin():
    # Use full place widths so the flight lines, ports and field equipment fit.
    cases = [{"mode": "place", "place": name, "region": False, "density": "dense"} for name in PRESETS]
    cases.extend({"mode": "forest", "biome": name, "region": False, "density": "dense"} for name in BIOMES)
    # Crossings require a channel of the right width. Summit installations are mutually exclusive.
    cases.extend([
        {"mode": "place", "place": "rural_valley", "seed": 7},
        {"mode": "place", "place": "vineyard_orchard_valley", "seed": 2},
        {"mode": "forest", "biome": "redwood_oldgrowth"},
        {"mode": "forest", "biome": "desert_dunes_canyon", "density": 0.72},
        {"mode": "forest", "biome": "riparian_wetland", "region": False, "size": 200, "seed": 1},
        {"mode": "forest", "biome": "arid_chaparral", "terrain": "valley_bench", "density": "dense", "seed": 7},
    ])
    cases.extend({"mode": "forest", "biome": "alpine_glacier_peaks", "region": False, "seed": k} for k in (1, 4, 7, 12))
    with ProcessPoolExecutor(max_workers=6, mp_context=get_context("spawn")) as pool:
        covered = set().union(*pool.map(_placed_plugins, cases))
    assert covered == set(CATALOG), f"{len(covered)} / {len(CATALOG)} plugins placed"


@pytest.mark.parametrize("archetype", ARCHETYPES)
def test_terrain_synthesis(archetype):
    t = synthesize(archetype, 120, 9)
    rows, cols = t.dem.shape
    assert rows == cols and t.size == (120, 120)
    for field in (t.dem, t.slope, t.aspect, t.curvature, t.wetness, t.ridge, t.sun, t.height):
        assert field.shape == (rows, cols) and np.isfinite(field).all()
    assert (t.slope >= 0).all() and t.slope.max() < 80
    assert np.abs(t.aspect).max() <= math.pi
    for unit in (t.wetness, t.ridge, t.sun, t.height):
        assert unit.min() >= 0 and unit.max() <= 1
    assert np.array_equal(t.dem, synthesize(archetype, 120, 9).dem)
    assert not np.array_equal(t.dem, synthesize(archetype, 120, 10).dem)
    for creek in t.waterways:
        x, y = np.array(creek.points).T
        assert t.sample(t.water_distance, x, y).max() < 0.5
        assert t.sample(t.wetness, x, y).mean() > t.wetness.mean()


def test_slope_and_aspect_follow_a_plane():
    x = np.linspace(-20, 20, 81)
    dem = np.broadcast_to(0.25 * x, (81, 81))
    t = Terrain(dem, (-20, -20, 20, 20))
    middle = np.s_[20:-20, 20:-20]
    np.testing.assert_allclose(t.slope[middle], math.degrees(math.atan(0.25)), atol=1e-6)
    np.testing.assert_allclose(np.abs(t.aspect[middle]), math.pi, atol=1e-6)  # it falls toward -X
    assert t.elevation(4.0, 1.0) == pytest.approx(1.0)


def test_polyline_nearest_matches_every_segment():
    line = [(0, 0), (10, 0), (10, 8), (3, 12)]
    points = np.random.default_rng(1).uniform(-5, 16, (200, 2))
    distance, chainage, _side = polyline_nearest(line, points[:, 0], points[:, 1])
    dense = np.concatenate([np.linspace(a, b, 2000) for a, b in pairwise(line)])
    brute = np.hypot(points[:, None, 0] - dense[:, 0], points[:, None, 1] - dense[:, 1]).min(1)
    np.testing.assert_allclose(distance, brute, atol=0.05)
    assert chainage.max() <= 18 + math.hypot(7, 4) + 1e-6
    assert polyline_nearest(line, 5, 1)[2] == 1 and polyline_nearest(line, 5, -1)[2] == -1


def test_oriented_boxes():
    turn = math.sqrt(0.5)
    a = Box(0, 0, 2, 1, 1, 0)
    assert overlaps(a, Box(2.9, 0, 1, 1, 1, 0)) and not overlaps(a, Box(3.1, 0, 1, 1, 1, 0))
    assert not overlaps(a, Box(2.6, 1.9, 1, 1, turn, turn)) and overlaps(a, Box(2.6, 0, 1, 1, turn, turn))
    index = CollisionIndex()
    index.add(a, 0.5)
    assert index.blocked(Box(3.3, 0, 1, 1, 1, 0)) and not index.blocked(Box(3.6, 0, 1, 1, 1, 0))
    assert index.blocked(Box(3.6, 0, 1, 1, 1, 0), 0.7)
    assert not index.blocked(Box(40, 40, 1, 1, 1, 0))


def test_density_values():
    assert [resolve_density(n) for n in ("dense", "medium", "light", "sparse")] == list(DENSITY_PRESETS.values())
    assert resolve_density(0.7) == 0.7
    for bad in ("thick", -0.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            resolve_density(bad)


def test_variant_pool_is_bounded():
    def make(rng, k):
        return {"width": rng.uniform(3, 6)}, {"age": rng.uniform(0, 1)}

    pool, rng = VariantPool(3, 7), np.random.default_rng(0)
    drawn = {pool.draw("corrugated_tin_shack", rng, make).key for _ in range(300)}
    assert len(drawn) == 7
    assert VariantPool(3, 7).variants("corrugated_tin_shack", make) == pool.variants("corrugated_tin_shack")
    for v in pool.variants("corrugated_tin_shack"):
        assert v.params["site_context"] == 0
        assert v == structures.fitted(v) and v.footprint[0] >= v.params["width"] and "door" in v.anchors
    tile = scene("camp", "informal_settlement", "dense").tile
    shacks = [p for p in tile["props"] if p["plugin"] == "corrugated_tin_shack"]
    models = {json.dumps([p["seed"], p["params"], p["env"]]) for p in shacks}
    assert len(shacks) > 25 and len(models) == len(shacks)
    assert all(len({p["params"][k] for p in shacks}) > 3 for k in ("width", "depth", "facade_seed", "door_position", "condition"))


@pytest.mark.parametrize("mode, kind", [("camp", k) for k in CAMPS] + [("forest", k) for k in BIOMES])
def test_density_thins_every_layout(mode, kind):
    dense, medium, light = (COUNTS[mode](scene(mode, kind, d)) for d in ("dense", "medium", "light"))
    assert dense[0] > medium[0] > light[0] > 0
    if mode == "forest":
        assert dense[1] > medium[1] > light[1]


def test_density_is_continuous():
    trees = [scene("forest", "montane_conifer", d).summary["forest"]["trees"] for d in (0.3, 0.45, 0.6, 0.75, 0.9)]
    assert trees == sorted(trees) and len(set(trees)) == 5


@pytest.mark.parametrize("kind", CAMPS)
@pytest.mark.parametrize("density", ["dense", "light"])
def test_camp_footprints_stay_clear(kind, density):
    site = scene("camp", kind, density).site
    t = site.terrain
    solid = [p for p in site.placements if not p.over and p.asset.category not in ("tree", "shrub")]
    # Shoes, containers and shop signs can sit under the eaves, but never inside the walls.
    boxes = [dressing._walls(p) for p in solid]
    for i, a in enumerate(boxes):
        assert corners_inside(a, t.bounds)
        u, v = (g.ravel() for g in np.meshgrid(np.linspace(-a.hx, a.hx, 21), np.linspace(-a.hy, a.hy, 21)))
        assert t.sample(t.water_distance, a.x + u * a.c - v * a.s, a.y + u * a.s + v * a.c).min() > 0
        assert not any(overlaps(a, b) for b in boxes[i + 1 :])
    for road in site.roads:
        for x, y in road["points_xy"]:
            spot = Box(x, y, 0.1, 0.1, 1, 0)
            assert not any(overlaps(spot, p.box) for p in solid if p.asset.structure)


@pytest.mark.parametrize("kind", CAMPS)
def test_camp_props_carry_their_pads(kind):
    s = scene("camp", kind, "dense")
    ids = [e["instance_id"] for group in ("roads", "waterways", "vegetation", "props") for e in s.tile[group]]
    assert len(ids) == len(set(ids)) and min(ids) > 0
    assert s.tile["roads"]
    for p in s.tile["props"]:
        entry = asset(p["plugin"])
        assert p["preserve_parts"] is True
        if entry.structure and entry.category not in ("security", "fence", "crossing"):
            assert p["align_to_slope"] is False and (p.get("grade_pad") or p.get("pad_radius_m", 0) > 0), p["plugin"]
        if entry.supports_structgen:
            assert p["params"]["site_context"] == 0


def test_camp_contents():
    expected = {
        "humanitarian_camp": {"incident_command_tent_hub", "refugee_relief_tent_cluster", "portable_site_toilet_bank", "quonset_hut",
                              "intermodal_shipping_container", "solar_flashing_crosswalk_beacon",
                              "cobra_head_streetlight_pole", "bulk_liquid_iso_tank_container"},
        "informal_settlement": {"corrugated_tin_shack", "street_market_canopy_stall"},
        "forward_ops_base": {"military_checkpoint_gatehouse", "perimeter_security_watchtower", "incident_command_tent_hub",
                             "portable_helipad_mat_zone", "construction_site_trailer", "fire_engine_pumper"},
        "dispersed_outpost": {"yurt_camp_dwelling", "log_cabin", "picnic_table_shelter_pavilion", "trailhead_kiosk_signboard"},
    }  # fmt: skip
    for kind, names in expected.items():
        assert names <= set(compose_scene("camp", camp_type=kind, density="dense", seed=5, size=180, region=False).summary["assets"]), kind


@pytest.mark.parametrize("biome", BIOMES)
def test_forest_props(biome):
    s = scene("forest", biome)
    t = s.site.terrain
    for p in s.tile["props"]:
        category = asset(p["plugin"]).category
        assert category in ("tree", "shrub", "deadwood", "geology") or p["plugin"] in {
            "astronomical_observatory_dome", "fire_lookout_tower", "microwave_relay_hut_tower",
            "solar_wildfire_camera_mast", "timber_trestle_bridge_bent",
        }
        assert p["align_to_slope"] is asset(p["plugin"]).align and p["preserve_parts"] is True
        assert all(0 <= v <= 1 for v in p["env"].values())
        if category == "tree" and t.sample(t.water_distance, p["x"], p["y"]) <= 0:
            assert biome == "southern_cypress_swamp" and p["plugin"] == "bald_cypress"
    assert s.summary["totals"]["prototypes"] < 0.5 * s.summary["totals"]["props"]
    assert s.tile["vegetation"]


def positions(site, names):
    return np.array([(p.x, p.y) for p in site.placements if p.variant.asset in names]).T


def test_species_follow_the_terrain():
    site = compose_scene("forest", biome="montane_conifer", terrain="mountain_ridge", density="dense", seed=2).site
    t = site.terrain
    pine, cedar = positions(site, {"alpine_krummholz_pine"}), positions(site, {"western_redcedar", "quaking_aspen"})
    assert t.sample(t.height, *pine).mean() > t.sample(t.height, *cedar).mean() + 0.2
    assert t.sample(t.wetness, *cedar).mean() > t.sample(t.wetness, *pine).mean() + 0.1
    woods = [compose_scene("forest", biome="temperate_broadleaf", density="dense", seed=k, region=False).site for k in (1, 2, 3)]

    def wetness(names):
        return np.concatenate([s.terrain.sample(s.terrain.wetness, *positions(s, names)) for s in woods]).mean()

    assert wetness({"weeping_willow", "eastern_cottonwood", "sandbar_willow_thicket", "cattail_reed_bed"}) > wetness({"white_oak"}) + 0.15


def stand(biome, density=0.6, years=80, seed=7, size=120.0, **options):
    """A creek valley with the stand of ``ecology.grow`` on it."""
    site = Site(synthesize("valley_bench", size, seed), seed, 10)
    return site, grow(site, biomes.BIOMES[biome], years, density=density, **options)


@pytest.mark.parametrize("biome", ["montane_conifer", "temperate_broadleaf"])
def test_stands_are_clumped_and_layered(biome):
    site, s = stand(biome)
    assert s.clark_evans < 1.1 and s.clark_evans_saplings < 0.8
    assert sum(n > 0 for n in s.strata.values()) == 7
    heights = s.height_percentiles_m
    # Few emergents tower over many smaller trees, and gaps stay open between them.
    assert s.height_skewness > 0.5 and heights["p99"] > 1.5 * heights["p50"]
    assert 0.08 < s.gap_share < 0.6 and s.saplings > s.trees
    assert {"windthrow_rootwad_log", "forest_standing_snag", "fallen_nurse_log"} <= set(s.deadwood)
    thrown = [p.yaw for p in site.placements if p.variant.asset == "windthrow_rootwad_log"]
    assert abs(np.exp(1j * np.array(thrown)).mean()) > 0.7  # they fell with the wind
    logs = [p for p in site.placements if p.role == "deadwood" and p.align]
    assert logs and all(p.seat.sink_m >= 0 and not p.pad for p in logs)


@pytest.mark.parametrize("biome", [
    "redwood_oldgrowth", "southern_cypress_swamp", "bamboo_cloud_forest", "riparian_wetland",
    "desert_dunes_canyon", "alpine_glacier_peaks",
])
def test_wild_stand_structure(biome):
    spec = BIOMES[biome]
    site = Site(synthesize(spec.terrain, 140, 5), 5)
    t = site.terrain
    before = t.dem.copy()
    biomes.place_wild_landmarks(site, biome, site.rng("wild", biome))
    assert np.array_equal(t.dem[t.inland() == 0], before[t.inland() == 0])
    stand = grow(site, spec, biomes.PRESETS[biome].years)
    assert stand.clark_evans < 1.1 and stand.clark_evans_saplings < 0.8
    assert sum(n > 0 for n in stand.strata.values()) >= 5


def test_wild_landforms_match_the_site():
    peaks = "alpine_glacier_peaks"
    assets = set()
    for seed in (1, 4, 7, 12):
        t = synthesize("mountain_ridge", 160, seed)
        site = Site(t, seed)
        assets.update(biomes.place_wild_landmarks(site, peaks, site.rng("wild", peaks)))
        for p in site.placements:
            assert site.inside(p.box)
            if p.role == "summit":
                assert p.pad and t.sample(t.height, p.x, p.y) > 0.7 and t.sample(t.ridge, p.x, p.y) > 0.6
            if p.variant.asset == "talus_scree_boulder_fan":
                assert p.own_ground and p.seat.sink_m > 0
                u, v = np.meshgrid(np.linspace(-10.6, 10.6, 9), np.linspace(-8.8, 8.8, 9))
                x = p.x + p.scale * (u * p.box.c - v * p.box.s)
                y = p.y + p.scale * (u * p.box.s + v * p.box.c)
                z = t.elevation(x, y)
                plane = z.mean() + u * (u * z).mean() / (u * u).mean() + v * (v * z).mean() / (v * v).mean()
                assert np.abs(z - plane).max() < 0.03
            if p.variant.asset == "avalanche_debris_cone":
                assert math.cos(p.yaw - t.sample(t.aspect, p.x, p.y)) > 0.8
    assert {
        "astronomical_observatory_dome", "microwave_relay_hut_tower", "fire_lookout_tower", "solar_wildfire_camera_mast",
        "alpine_ice_serac_block", "wind_sculpted_snow_drift", "avalanche_debris_cone", "talus_scree_boulder_fan",
    } <= assets


def test_trestle_seats_both_approaches_without_damming_stream():
    t = synthesize("valley_bench", 200, 1)
    site = Site(t, 1)
    wet = t.water_distance < 0
    before = t.dem.copy()
    biome = "riparian_wetland"
    biomes.place_wild_landmarks(site, biome, site.rng("wild", biome))
    p = next(p for p in site.placements if p.variant.asset == "timber_trestle_bridge_bent")
    assert not p.pad and t.sample(t.water_distance, p.x, p.y) < 0
    assert np.array_equal(t.dem[wet], before[wet])
    u = np.r_[-56:-10, 10:57] * p.scale
    rail = t.elevation(p.x, p.y) + p.lift
    ground = t.elevation(p.x + u * p.box.c, p.y + u * p.box.s)
    assert np.max(np.abs(rail - ground - 0.09 * p.scale)) < 0.03


def test_cypress_stands_in_a_flooded_floor():
    t = synthesize("valley_bench", 160, 4)
    border = t.dem[t.inland() == 0].copy()
    site = Site(t, 4)
    biome = "southern_cypress_swamp"
    assets = biomes.place_wild_landmarks(site, biome, site.rng("wild", biome))
    assert assets["bald_cypress"] and assets["river_cobble_gravel_bar"] and assets["fallen_nurse_log"]
    assert np.array_equal(t.dem[t.inland() == 0], border)
    depth = np.nan_to_num(site.hydro.surface - t.dem, nan=-1)
    core = np.maximum(np.abs(t.X), np.abs(t.Y)) < 0.4 * t.size[0]
    assert 0.45 < (depth[core] > 0.01).mean() < 0.65 and depth.max() < 1.0
    for p in site.placements:
        assert t.sample(t.water_distance, p.x, p.y) < 0


def test_streams_grow_a_gallery():
    site, _ = stand("montane_conifer")
    t = site.terrain
    for name, near in (("riparian_sedge_rush_clump", 4), ("riparian_alder_thicket", 9)):
        x, y = positions(site, {name})
        assert len(x) > 8 and 0 < t.sample(t.water_distance, x, y).max() < near
    # A thicket leans over the water: +X of the model points at it.
    for p in site.placements:
        if p.variant.asset == "riparian_alder_thicket":
            ahead = t.sample(t.water_distance, p.x + math.cos(p.yaw), p.y + math.sin(p.yaw))
            assert ahead < t.sample(t.water_distance, p.x, p.y) + 0.3


def test_stands_respond_to_what_is_built():
    site = Site(synthesize("valley_bench", 120, 7), 7, 10)
    site.add_road([(-60, 15), (60, 15)], 5.0)
    grow(site, biomes.BIOMES["temperate_broadleaf"], density=0.8, buffer=2.0)
    clear = site.clearance()
    trees = [p for p in site.placements if p.asset.category == "tree"]
    assert trees and min(site.terrain.sample(clear, p.x, p.y) for p in trees) > 2
    x, y = positions(site, {"woodland_understory_shrub", "blackberry_bramble", "broadleaf_sapling_juvenile"})
    assert site.terrain.sample(clear, x, y).min() >= 0
    with pytest.raises(ValueError):
        grow(site, biomes.BIOMES["temperate_broadleaf"], density=1.5)


def test_a_stand_ages():
    young, old = stand("montane_conifer", years=20)[1], stand("montane_conifer", years=120)[1]
    assert old.height_percentiles_m["p50"] > young.height_percentiles_m["p50"]
    assert sum(old.deadwood.values()) > sum(young.deadwood.values())


def test_burn_leaves_green_refugia_in_wet_draws():
    site = scene("forest", "post_wildfire_burn", "dense").site
    t = site.terrain
    snags = positions(site, {"wildfire_burned_snag"})
    live = np.array([(p.x, p.y) for p in site.placements if p.asset.category == "tree" and "burn_severity" not in p.variant.env]).T
    assert snags.shape[1] > 50 and live.shape[1] > 25
    assert t.sample(t.wetness, *live).mean() > t.sample(t.wetness, *snags).mean() + 0.1
    severity = {p.variant.env.get("burn_severity", 0) for p in site.placements}
    assert min(severity) == 0 and max(severity) > 0.7 and len(severity) > 4


@cache
def dressed(name, seed=2):
    """An activity on dry ground 60 m across, with a shack where the activity belongs to a building."""
    site = Site(synthesize("arid_basin", 60, seed), seed, 8)
    roofed = {"Household", "Shopfront", "Workshop", "ConstructionYard", "FarmYard", "SuburbanPorch"}
    building = site.place("corrugated_tin_shack", 0, 0, 0.7, max_slope=60) if name in roofed else None
    zone = dressing.Zone.around(building, 6, 4, 4) if building else dressing.Zone.open(0, 0, 0.7, 16, 14)
    return site, zone, dressing.dress(site, zone, name)


@pytest.mark.parametrize("name", dressing.ACTIVITIES)
def test_dressing_repeats_and_keeps_clear(name):
    _site, zone, goods = dressed(name)
    again = dressed.__wrapped__(name)[2]
    assert len(goods) >= 5 and [(p.variant, p.x, p.y, p.yaw) for p in goods] == [(p.variant, p.x, p.y, p.yaw) for p in again]
    solid = [p for p in goods if not p.over]
    for i, p in enumerate(solid):
        assert all(zone.holds(*corner) for corner in p.box.corners())
        assert not any(overlaps(p.box, q.box) for q in solid[:i])
    if zone.building:
        door = zone.building.anchor("door")
        way = np.linspace((door.x, door.y), zone.way_in, 30)[4:]
        assert not any((beyond(p.box, *way.T) < 0.2).any() for p in solid)


def test_homes_leave_shoes_at_the_door_and_water_in_the_shade():
    site, zone, goods = dressed("Household")
    found = {p.variant.asset: p for p in goods}
    door = zone.building.anchor("door")
    shoes, water = found["doorstep_shoes_sandals"].box, found["jerrycan_water_cluster"].box
    assert math.dist((shoes.x, shoes.y), door[:2]) < 2.2
    assert dressing.Dresser(site, zone, site.rng("look")).shade(water.x, water.y) == 1
    x, y = np.mean([door[:2], zone.way_in], axis=0)
    assert site.terrain.sample(site.wear, x, y) > 0.6


def test_taps_make_mud_and_fires_leave_soot():
    site, _zone, goods = dressed("TapStand")
    tap = next(p.box for p in goods if p.variant.asset == "communal_tap_stand")
    near = np.hypot(site.terrain.X - tap.x, site.terrain.Y - tap.y)
    assert site.moisture[near < 1.5].mean() > 0.8 and site.moisture[near > 12].max() == 0
    site, _zone, goods = dressed("RefusePoint")
    spots = {p.variant.asset: (p.box.x, p.box.y) for p in goods}
    assert site.terrain.sample(site.burn, *spots["steel_burn_barrel_drum"]) > 0.5
    assert site.terrain.sample(site.refuse, *spots["open_rubbish_heap"]) > 0.6


def test_hybrid_carves_the_camp_out_of_the_forest():
    buffer = 6.0
    s = compose_scene("hybrid", density="medium", size=200, seed=42, buffer=buffer)
    site, t = s.site, s.site.terrain
    trees = [p for p in site.placements if p.asset.category == "tree"]
    built = [p.box for p in site.placements if p.role not in ("canopy", "sapling", "understory", "deadwood", "geology")]
    assert len(trees) > 150 and s.summary["camp"]["structures"] > 25
    assert s.summary["felling"]["weathered_tree_stump"] and s.summary["felling"]["slash_brush_pile"]
    clearance = site.clearance()
    for p in trees:
        assert t.sample(clearance, p.x, p.y) > buffer - 1
        assert not any(overlaps(Box(p.x, p.y, 1, 1, 1, 0), b) for b in built)
    road = s.tile["roads"][0]["points_xy"]
    x0, y0, x1, y1 = t.bounds
    assert min(abs(road[0][0] - x0), abs(road[0][0] - x1), abs(road[0][1] - y0), abs(road[0][1] - y1)) < 0.01


@pytest.mark.parametrize("mode, kind", [("camp", "informal_settlement"), ("camp", "forward_ops_base"),
                                        ("forest", "post_wildfire_burn"), ("hybrid", "montane_conifer")])  # fmt: skip
def test_written_tiles_are_deterministic(tmp_path, mode, kind):
    def write(name, seed):
        options = {"camp_type": kind} if mode == "camp" else {"biome": kind}
        compose_scene(mode, **options, seed=seed, size=140, density="light", region=False).write(tmp_path / name)
        return {p.name: p.read_bytes() for p in (tmp_path / name).iterdir()}

    first = write("a", 11)
    from bigsky.procgen.ground import OPTIONAL_MASKS

    block = json.loads(first["tile.json"])["ground"]
    grown = tuple(name for name in OPTIONAL_MASKS if f"{name}_f32" in block)
    rasters = {f"{name}.f32" for name in ("dem", "albedo_rgbnir", *MASKS, *grown)}
    hydro = json.loads(first["tile.json"]).get("hydro", {})
    rasters.update(v for k, v in hydro.items() if k.endswith(("_f32", "_u8")))
    assert set(first) == {"tile.json", "landcover.u8", "procgen_summary.json"} | rasters
    assert write("b", 11) == first
    other = write("c", 12)
    # A mask of something the scene lacks, such as fire, is blank for every seed.
    assert all(other[name] != first[name] for name in first if any(first[name]))

    terrain = json.loads(first["tile.json"])["terrain"]
    count = terrain["rows"] * terrain["cols"]
    dem = np.frombuffer(first["dem.f32"], "<f4")
    albedo = np.frombuffer(first["albedo_rgbnir.f32"], "<f4")
    codes = np.frombuffer(first["landcover.u8"], "u1")
    assert dem.size == count and np.isfinite(dem).all()
    assert albedo.size == 4 * count and albedo.min() >= 0 and albedo.max() <= 1
    assert codes.size == count and set(np.unique(codes)) <= LANDCOVER


@cache
def settled(mode, kind, seed=6):
    """A scene on its part of an eroded region."""
    options = {"camp_type": kind} if mode == "camp" else {"biome": kind}
    return compose_scene(mode, **options, density="medium", seed=seed, size=160)


@pytest.mark.parametrize("mode, kind", [("camp", "dispersed_outpost"), ("camp", "informal_settlement"),
                                        ("forest", "montane_conifer"), ("hybrid", "boreal_taiga")])  # fmt: skip
def test_tiles_run_on_into_their_region(tmp_path, mode, kind):
    s = settled(mode, kind)
    s.write(tmp_path / "a")
    tile, t = s.tile, s.site.terrain
    level = tile["region"]["levels"][0]
    half, shape = level["half_extent_m"], (level["rows"], level["cols"])
    assert half > 160
    around = Terrain(np.fromfile(tmp_path / "a" / level["dem_f32"], "<f4").reshape(shape), (-half, -half, half, half))
    rim = edge(t.dem.shape)
    # Whatever was graded, dug and roughened inside, the tile meets the country around it.
    assert np.abs(t.dem - around.elevation(t.X, t.Y))[rim].max() < 0.02
    assert tile["ground"]["moisture_f32"] == "moisture.f32" and tile["atmosphere"]["sun_elevation_deg"] > 5
    assert "waterways" not in tile or not tile["waterways"]
    if "hydro" in tile:
        surface = np.fromfile(tmp_path / "a" / tile["hydro"]["surface_f32"], "<f4")
        assert np.isfinite(surface).any()
    composer._country.cache_clear()
    settled.__wrapped__(mode, kind).write(tmp_path / "b")
    names = {p.name for p in (tmp_path / "a").iterdir()}
    assert names == {p.name for p in (tmp_path / "b").iterdir()}
    assert all((tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes() for name in names)


def ground(s, folder):
    """The "ground" block of a written tile and its masks."""
    block = json.loads(s.write(folder).read_text())["ground"]
    shape = block["rows"], block["cols"]
    return block, {name: np.fromfile(folder / block[f"{name}_f32"], "<f4").reshape(shape) for name in MASKS}


def ground_biomes() -> set[str]:
    """The names ground_gen.hpp accepts, from its GroundBiome enum."""
    enum = re.search(r"enum class GroundBiome[^{]*{(.*?)};", (ROOT / "include/sierra/ground_gen.hpp").read_text(), re.DOTALL)[1]
    names = re.findall(r"^\s*(\w+)", enum, re.MULTILINE)
    return {re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower() for name in names}


@pytest.mark.parametrize("mode, kind", LAYOUTS)
def test_tiles_carry_ground_masks(tmp_path, mode, kind):
    s = scene(mode, kind)
    block, masks = ground(s, tmp_path)
    terrain = s.tile["terrain"]
    assert (block["rows"], block["cols"]) == (terrain["rows"], terrain["cols"])
    assert block["biome"] in ground_biomes() and block["detail_density"] == 1
    camps = {"humanitarian_camp": {"camp_earth"}, "informal_settlement": {"informal_settlement"}, "forward_ops_base": {"camp_earth"},
             "dispersed_outpost": {"montane_conifer", "riparian_valley"},
             "civil_airfield": {"temperate_broadleaf"}, "military_airbase": {"arid_chaparral"}}  # fmt: skip
    if mode == "forest":
        assert block["biome"] == biomes.PRESETS[kind].ground_biome
    else:
        assert block["biome"] in camps.get(kind, {kind})
    for name, mask in masks.items():
        assert (tmp_path / block[f"{name}_f32"]).stat().st_size == 4 * block["rows"] * block["cols"]
        assert np.isfinite(mask).all() and mask.min() >= 0 and mask.max() <= 1, name
    assert masks["canopy"].max() > 0.9
    assert (masks["wear"].max() > 0.8) == (mode != "forest")
    if kind != "boreal_taiga":  # its mounds and hummocks are peat and ice, which shed no stone
        assert masks["gravel"].max() > 0.3
    fire = mode == "hybrid" or kind in ("forward_ops_base", "post_wildfire_burn", "humanitarian_camp", "informal_settlement", "dispersed_outpost")
    assert (masks["burn"].max() > 0.5) == fire


def test_canopy_covers_the_ground_under_every_tree(tmp_path):
    cover = {}
    for density in ("dense", "light"):
        s = scene("forest", "montane_conifer", density)
        _, masks = ground(s, tmp_path / density)
        trees = np.array([(p.x, p.y) for p in s.site.placements if p.asset.category == "tree"]).T
        assert s.site.terrain.sample(masks["canopy"], *trees).min() > 0.3
        assert not masks["wear"].any() and not masks["burn"].any()
        cover[density] = masks["canopy"].mean()
    assert cover["dense"] > 0.6 > cover["light"] + 0.2


def test_burn_mask_follows_the_fire(tmp_path):
    s = scene("forest", "post_wildfire_burn", "dense")
    _, masks = ground(s, tmp_path)
    assert 0.2 < masks["burn"].mean() < 0.9 and masks["burn"].min() == 0
    snags = positions(s.site, {"wildfire_burned_snag"})
    assert s.site.terrain.sample(masks["burn"], *snags).mean() > masks["burn"].mean() + 0.1


@pytest.mark.parametrize("kind", ["humanitarian_camp", "informal_settlement", "forward_ops_base"])
def test_camps_wear_their_ground_unevenly(tmp_path, kind):
    s = scene("camp", kind)
    t = s.site.terrain
    _, masks = ground(s, tmp_path)
    camp = s.summary["camp"]
    away = np.hypot(t.X - camp["center"][0], t.Y - camp["center"][1])
    core, country = away < 0.5 * camp["extent_m"], away > 1.35 * camp["extent_m"]
    assert masks["wear"][core].mean() > 4 * masks["wear"][country].mean()
    assert (masks["wear"][core] > 0.75).mean() > 0.1
    assert masks["gravel"][core].mean() > 2 * masks["gravel"][country].mean()
    assert masks["wear"][core].std() > 0.1 and masks["gravel"][core].std() > 2 * masks["gravel"][country].std()
    under = {role: np.concatenate([masks["gravel"][beyond(p.box, t.X, t.Y) < 0.5] for p in s.site.placements if p.role == role]).mean()
             for role in {p.role for p in s.site.placements} & {"motor_pool", "power", "billet", "supply", "shelter"}}  # fmt: skip
    if kind == "forward_ops_base":
        assert min(under["motor_pool"], under["power"]) > max(0.7, under["billet"])
        assert masks["gravel"][core].mean() > 0.5
    if kind == "humanitarian_camp":
        assert under["power"] > 0.6 and under["shelter"] < 0.3


def test_camp_in_a_forest_swaps_duff_for_bare_ground(tmp_path):
    s = scene("hybrid", "montane_conifer")
    t = s.site.terrain
    _, masks = ground(s, tmp_path)
    near = np.hypot(t.X - s.site.camp_center[0], t.Y - s.site.camp_center[1]) < 0.5 * s.summary["camp"]["extent_m"]
    woods = masks["canopy"] > 0.5
    assert masks["wear"][near].mean() > 0.5 and masks["canopy"][near].max() < 0.1
    assert masks["gravel"][near].mean() > 4 * masks["gravel"][woods].mean()
    trees = np.array([(p.x, p.y) for p in s.site.placements if p.asset.category == "tree"]).T
    assert t.sample(masks["canopy"], *trees).min() > 0.3 and t.sample(masks["wear"], *trees).mean() < 0.1


def test_outposts_beside_water_stand_on_valley_ground():
    biomes = set()
    for seed in (6, 7):
        s = compose_scene("camp", camp_type="dispersed_outpost", seed=seed, size=160, region=False)
        t = s.site.terrain
        bank = min(t.sample(t.water_distance, p.x, p.y) for p in s.site.placements if p.role == "dwelling")
        assert s.tile["ground"]["biome"] == ("riparian_valley" if bank < RIPARIAN_M else "montane_conifer")
        biomes.add(s.tile["ground"]["biome"])
    assert len(biomes) == 2


def test_ground_detail_density():
    options = {"biome": "arid_chaparral", "density": "sparse", "size": 60, "seed": 3, "region": False}
    assert compose_scene("forest", **options, ground_detail_density=0.4).tile["ground"]["detail_density"] == 0.4
    for bad in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="detail density"):
            compose_scene("forest", **options, ground_detail_density=bad)


@pytest.mark.parametrize("biome", [b for b in BIOMES if b != "southern_cypress_swamp"])  # which is reshaped to flood
def test_relief_is_subtle_and_spares_the_creek(biome):
    site = scene("forest", biome).site
    t = site.terrain
    added = t.dem - synthesize(t.archetype, 140, 5).dem
    natural = np.ones(added.shape, bool)
    for p in site.placements:  # outcrops and logs grade a patch of their own, and blend it out past its edge
        if p.asset.category != "tree" and p.sheet:
            natural &= beyond(p.sheet, t.X, t.Y) > 3 * max(1.5, 0.36 * max(p.sheet.hx, p.sheet.hy))
    for box in site.platforms:
        natural &= beyond(box, t.X, t.Y) > 15
    assert natural.mean() > 0.08
    assert 0.01 < added[natural].std() < 0.08
    # Root plates leave hollows. Away from them the relief is limited to small hummocks.
    away = natural.copy()
    for p in site.placements:
        if p.variant.asset == "windthrow_rootwad_log":
            away &= np.hypot(t.X - p.x, t.Y - p.y) > 5
    assert np.abs(added[away]).max() < 0.25
    wet = natural & (t.water_distance < 0)
    assert not added[wet].any()


@cache
def region(climate, seed=7):
    return Region.generate(climate, seed)


@pytest.mark.parametrize("climate", CLIMATES)
def test_regions_drain_and_hold_their_tiles(climate):
    r = region(climate)
    sinks = r.land.outlets | r.land.water | edge(r.land.z.shape)
    assert pits(r.land.z, sinks) == 0
    terrain, country, hydro = r.window(r.pick_window("valley_bench", 100, np.random.default_rng(1)), 100)
    wet = np.zeros(terrain.dem.shape, bool) if hydro is None else np.isfinite(hydro.surface)
    assert pits(terrain.dem, edge(terrain.dem.shape) | wet) == 0
    if hydro is not None:
        assert (hydro.surface[wet] > terrain.dem[wet]).all() and (hydro.body[wet] > 0).all()
        assert not hydro.body[~wet].any() and not hydro.flow[~wet].any() and not hydro.foam[~wet].any()
    assert terrain.moisture.min() >= 0 and terrain.moisture.max() <= 1
    # The backdrop meets the tile along its whole border, also between the samples of the coarser grid.
    near = country.levels[0]
    around = Terrain(near.dem, (-near.half_extent_m, -near.half_extent_m, near.half_extent_m, near.half_extent_m))
    t = np.linspace(-50, 50, 1001)
    for x, y in ((t, 50), (t, -50), (50, t), (-50, t)):
        assert np.abs(terrain.elevation(x, y) - around.elevation(x, y)).max() < 0.02


@pytest.mark.parametrize("name, berths", [
    ("container_port", {"panamax_container_ship", "bulk_carrier_cargo_ship"}),
    ("ferry_lock_harbour", {"oil_product_tanker_ship", "naval_frigate_warship", "roro_vehicle_ferry"}),
    ("fishing_marina_coast", {"commercial_fishing_trawler", "cruising_sailboat_moored", "center_console_motorboat"}),
])
def test_harbour_tide_and_quays(name, berths):
    from bigsky.procgen.settlements.harbour import PRESETS

    preset = PRESETS[name]
    size = preset["default_size"]
    coast = region(preset["climate"])
    center = coast.pick_window(preset["purpose"], size, np.random.default_rng(42))
    terrain, backdrop, _ = coast.window(center, size)
    border = edge(terrain.dem.shape)
    rim = terrain.dem[border].copy()
    site = Site(terrain, 42)
    site.region = backdrop
    preset["builder"](site, 0.5)
    site.roughen(preset["ground"].relief)
    assert np.allclose(terrain.dem[border], rim, atol=0.001, rtol=0)
    assert berths <= {p.variant.asset for p in site.placements if p.role == "berthed"}
    floating = {
        "aquaculture_fish_cage_ring", "channel_navigation_buoy", "coast_guard_patrol_cutter",
        "floating_marina_dock_slip", "harbor_tugboat", "river_push_tug_barge", "timber_pilings_pier_section",
    } | berths
    # Sample the full hull envelope, including the ends near the toe of the mole.
    hulls = {
        "panamax_container_ship": (140, 22, 7.6), "bulk_carrier_cargo_ship": (120, 20, 7.2),
        "oil_product_tanker_ship": (115, 19, 7.4), "roro_vehicle_ferry": (75, 16, 3.6), "harbor_tugboat": (27.2, 9.6, 3.6),
    }
    for p in site.placements:
        if p.variant.asset in floating:
            assert p.over and not (p.pad or p.align or p.own_ground)
            level = terrain.sample(site.hydro.surface, p.x, p.y)
            assert level == pytest.approx(backdrop.water_level_m)
            assert terrain.elevation(p.x, p.y) + p.prop(1)["z_offset_m"] == pytest.approx(level, abs=0.00051)
            assert p.lift > 0
            if p.variant.asset in hulls:
                length, beam, draft = hulls[p.variant.asset]
                u, v = np.meshgrid(np.linspace(-length / 2, length / 2, 51), np.linspace(-beam / 2, beam / 2, 9))
                c, s = math.cos(p.yaw), math.sin(p.yaw)
                floor = terrain.elevation(p.x + u * c - v * s, p.y + u * s + v * c)
                assert level - floor.max() > draft
    if name == "container_port":
        cranes = [p for p in site.placements if p.variant.asset == "ship_to_shore_gantry_crane"]
        assert len(cranes) == 2 and math.dist(*[(p.x, p.y) for p in cranes]) == pytest.approx(68)
        for p in cranes:
            dx, dy = -math.sin(p.yaw), math.cos(p.yaw)
            assert terrain.elevation(p.x, p.y) + p.lift == pytest.approx(backdrop.water_level_m + 3)
            assert terrain.elevation(p.x + dx * 5, p.y + dy * 5) < backdrop.water_level_m - 8
            assert terrain.elevation(p.x - dx * 30.5, p.y - dy * 30.5) > backdrop.water_level_m


def test_regions_are_deterministic_and_differ_by_seed():
    a, b = (Region.generate("temperate", 7) for _ in range(2))
    tiles = [r.window(r.pick_window("rural", 60, np.random.default_rng(2)), 60)[0].dem for r in (a, b)]
    assert np.array_equal(a.land.z, b.land.z) and np.array_equal(*tiles)
    assert np.corrcoef(a.land.z.ravel(), Region.generate("temperate", 8).land.z.ravel())[0, 1] < 0.8


@pytest.mark.parametrize("climate", ["montane", "temperate", "boreal"])
def test_forests_stand_in_woodland_and_not_on_fields(climate):
    r = region(climate)
    x, y = r.pick_window("forest", 160, np.random.default_rng(4))
    X, Y = np.meshgrid(x + np.linspace(-80, 80, 33), y + np.linspace(-80, 80, 33))
    assert r.at((r.woods > 0).astype(float), X, Y).mean() > 0.7 and r.at((r.tilled > 0).astype(float), X, Y).mean() < 0.3
    assert np.median(r.at(r.slope, X, Y)) < 0.5


def test_a_stream_may_graze_a_tile_with_a_dry_bank():
    terrain, _, _ = region("montane", 3).window((-970.3, 1097.13), 160)
    assert np.isfinite(terrain.dem).all()


@pytest.mark.parametrize("climate", ["coastal", "mediterranean"])
def test_settlements_keep_out_of_the_sea(climate):
    r = region(climate)
    for purpose in set(PURPOSES) - {"harbour", "wetland"}:
        _terrain, _, hydro = r.window(r.pick_window(purpose, 80, np.random.default_rng(3)), 80, resolution=1.0)
        assert hydro is None or np.isfinite(hydro.surface).mean() < 0.35, purpose


def test_streams_scour_the_outer_bank_and_quicken_over_riffles():
    r = region("agricultural_plain")
    reaches = [s for s in r.streams if s.wet and not s.still and len(s.xy) >= 40]
    assert np.median([s.width.std() / s.width.mean() for s in reaches]) > 0.25
    for s in reaches:
        assert (np.diff(s.level) <= 1e-9).all()
    s = max(reaches, key=lambda s: ((np.abs(s.bend) > 0.8) & (np.abs(s.xy) < 1500).all(1) & (s.width > 4)).sum())
    here = np.flatnonzero((np.abs(s.bend) > 0.8) & (np.abs(s.xy) < 1500).all(1) & (s.width > 4))
    centre = s.xy[here[len(here) // 2]]
    terrain, _, hydro = r.window(tuple(centre), 200)
    xy = s.xy - centre
    way = np.gradient(xy, axis=0)
    left = np.column_stack([-way[:, 1], way[:, 0]]) / np.hypot(*way.T)[:, None]
    speed = np.hypot(hydro.flow[..., 0], hydro.flow[..., 1])
    depth = {"outer": [], "inner": []}
    pace = {"bend": [], "riffle": []}
    for i in np.flatnonzero((np.abs(xy) < 85).all(1)):
        across = xy[i] + np.linspace(-0.4, 0.4, 33)[:, None] * s.width[i] * left[i]
        v = terrain.sample(speed, *across.T)
        if abs(s.bend[i]) > 0.8:
            inward = 0.25 * s.width[i] * np.sign(s.bend[i]) * left[i]
            depth["outer"].append(s.level[i] + r.country.datum - terrain.elevation(*(xy[i] - inward)))
            depth["inner"].append(s.level[i] + r.country.datum - terrain.elevation(*(xy[i] + inward)))
            pace["bend"].append(v[v > 0.02].mean())
        elif abs(s.bend[i]) < 0.15:
            pace["riffle"].append(v[v > 0.02].mean())
    assert np.median(depth["outer"]) > 0.5 and np.median(depth["outer"]) > np.median(depth["inner"]) + 0.4
    assert np.median(pace["riffle"]) > 1.5 * np.median(pace["bend"])


def test_relief_spares_graded_ground():
    def residual(t, box):
        u, v = np.meshgrid(np.linspace(-box.hx, box.hx, 60), np.linspace(-box.hy, box.hy, 60))
        x, y = box.x + u * box.c - v * box.s, box.y + u * box.s + v * box.c
        inland = np.minimum(np.abs(x - t.bounds[0]), np.abs(x - t.bounds[2])) > 3  # a pad blends out along the border
        inland &= np.minimum(np.abs(y - t.bounds[1]), np.abs(y - t.bounds[3])) > 3
        z = t.elevation(x, y)[inland]
        plane = np.column_stack([u[inland], v[inland], np.ones(z.size)])
        return np.abs(z - plane @ np.linalg.lstsq(plane, z, rcond=None)[0])

    site = scene("camp", "forward_ops_base").site
    assert np.percentile(residual(site.terrain, site.platforms[0]), 95) < 0.03
    site = scene("camp", "dispersed_outpost").site
    for p in site.placements:
        if p.role == "dwelling" and p.sheet:
            assert np.median(residual(site.terrain, p.box)) < 0.03
    # The bed of the track is level from edge to edge.
    track = np.array(site.roads[0]["points_xy"])
    along = np.gradient(track, axis=0)
    across = np.column_stack([-along[:, 1], along[:, 0]]) / np.hypot(*along.T)[:, None]
    left, right = (site.terrain.elevation(*(track + side * across).T) for side in (1, -1))
    assert np.median(np.abs(left - right)) < 0.03


@pytest.mark.parametrize("mode, kind", LAYOUTS)
def test_reflectance_is_a_macro_prior(tmp_path, mode, kind):
    s = scene(mode, kind)
    ground(s, tmp_path)
    terrain = s.tile["terrain"]
    assert 0.55 <= terrain["albedo_blend"] <= 0.65
    red, green, blue, _ = np.moveaxis(np.fromfile(tmp_path / "albedo_rgbnir.f32", "<f4").reshape(terrain["rows"], terrain["cols"], 4), 2, 0)
    dry = s.site.terrain.water_distance > 2
    assert (green / red)[dry].max() < 1.4 and (red / blue)[dry].max() < 3.2  # neither lawn green nor orange
    light = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    assert 0.05 < light[dry].mean() < 0.24
    assert np.ptp(np.percentile(light[dry], [5, 95])) > 0.3 * light[dry].mean()


def test_the_bed_under_mapped_water_is_painted_as_grains():
    from bigsky.procgen.ground import GroundCover, paint, surface
    from bigsky.procgen.site import Site

    x = np.linspace(-20, 20, 81)
    X, Y = np.meshgrid(x, -x)
    dem = 100 + 0.1 * np.maximum(np.abs(Y) - 3, 0) - 0.8 * np.exp(-((Y / 2) ** 2))
    level = np.where(dem < 99.8, 99.8, np.nan).astype("f4")
    wet = np.isfinite(level)
    flow = np.stack([np.where(X > 0, 1.6, 0.02), 0 * X], -1).astype("f4")
    hydro = HydroContract(level, wet.astype("u1"), [HydroBody(9, 1, "stream")], flow)
    site = Site(Terrain(dem, (-20, -20, 20, 20), hydro=hydro), 42)
    site.hydro = hydro
    albedo, code = paint(site, GroundCover(), surface(site))
    assert set(np.unique(code[wet])) <= {1, 2}
    fast, slow = (albedo[wet & side][:, :3] for side in (X > 3, X < -3))
    # Cobbles are neutral, silt and sand are warm.
    assert (fast[:, 0] / fast[:, 2]).mean() < 0.85 * (slow[:, 0] / slow[:, 2]).mean()


def test_dirt_roads_stay_ground_and_a_puddle_dries_nothing():
    from bigsky.procgen.ground import GroundCover, paint, surface

    site = Site(synthesize("valley_bench", 100, 4), 4)
    before = surface(site)["moisture"] if "moisture" in surface(site) else np.zeros(site.terrain.dem.shape)
    turf = paint(site, GroundCover(), surface(site))[1] == 3
    site.moisture = np.zeros(site.terrain.dem.shape, "f4")
    site.moisture[site.terrain.window(0, 0, 3)] = 1
    wet = surface(site)
    assert (wet["moisture"] >= before).all() and wet["moisture"].max() == 1
    kept = paint(site, GroundCover(), wet)[1] == 3
    assert (kept & turf).sum() > 0.95 * turf.sum()

    site.add_road([(-40, 0), (40, 0)], 4, "sierra_soil", "track", surface="ground", spans=[])
    site.add_road([(-40, 20), (40, 20)], 4, "asphalt_weathered", "residential")
    assert [road["surface"] for road in site.roads] == ["ground", "draped"] and "spans" not in site.roads[1]
    code = paint(site, GroundCover(), surface(site))[1]
    assert set(site.terrain.sample(code, np.linspace(-30, 30, 9), np.full(9, 20.0))) == {5}
    assert 5 not in code[np.abs(site.terrain.Y) < 2]


def test_only_a_kept_plate_is_graded_flat():
    for own in (False, True):
        site = Site(synthesize("rolling_hills", 100, 4), 4)
        before = site.terrain.dem.copy()
        p = site.place("granite_outcrop", 0, 0, max_slope=90, over=True, own_ground=own)
        assert (p.sheet is not None) is own and np.array_equal(site.terrain.dem, before) is not own
        assert p.prop("1").get("own_ground", False) is own


def test_rasters_run_north_up(tmp_path):
    s = compose_scene("camp", camp_type="dispersed_outpost", density="light", seed=4, size=140, region=False)
    s.write(tmp_path)
    terrain = s.tile["terrain"]
    codes = np.fromfile(tmp_path / "landcover.u8", "u1").reshape(terrain["rows"], terrain["cols"])
    b = s.tile["bounds_xy"]
    water = np.fromfile(tmp_path / s.tile["hydro"]["surface_f32"], "<f4").reshape(codes.shape)
    creek = s.site.terrain.waterways[0].points
    x, y = creek[len(creek) // 2]
    row = round((b["y_max"] - y) / (b["y_max"] - b["y_min"]) * (terrain["rows"] - 1))
    col = round((x - b["x_min"]) / (b["x_max"] - b["x_min"]) * (terrain["cols"] - 1))
    assert np.isfinite(water[row, col]) and codes[row, col] != 4


def test_builds_on_a_survey_tile(tmp_path):
    x, y = np.meshgrid(np.linspace(0, 1, 121), np.linspace(1, 0, 101))
    dem = 1650 + 9 * y + 1.5 * np.sin(7 * x)
    dem.astype("<f4").tofile(tmp_path / "ground.f32")
    georef = {"epsg": 32613, "datum_elevation_m": 0.0}
    survey = {
        "georef": georef,
        "bounds_xy": {"x_min": 200, "y_min": -80, "x_max": 380, "y_max": 70},
        "terrain": {"rows": 101, "cols": 121, "dem_f32": "ground.f32"},
        "waterways": [{"points_xy": [[200, -60], [380, -66]], "width_m": 2.5}],
    }
    (tmp_path / "survey.json").write_text(json.dumps(survey))
    terrain = Terrain.from_tile(tmp_path / "survey.json")
    np.testing.assert_allclose(terrain.dem, dem, atol=1e-3)
    s = compose_scene("hybrid", camp_type="humanitarian_camp", terrain=terrain, density="light", camp_extent=40)
    assert s.tile["bounds_xy"] == survey["bounds_xy"] and s.tile["georef"] == georef
    assert s.tile["terrain"]["rows"] == 101 and s.tile["terrain"]["cols"] == 121
    assert not s.tile["waterways"] and s.site.terrain.waterways[0].width == 2.5
    stream = next(body for body in s.site.hydro.bodies if body.kind == "stream")
    wet = s.site.hydro.body == stream.code
    assert wet.any() and np.all(np.abs(terrain.Y[wet] + 60 + (terrain.X[wet] - 200) / 30) < 2.51)
    assert all(200 < p["x"] < 380 and -80 < p["y"] < 70 for p in s.tile["props"])
    # Measured relief stands wherever nothing was built.
    assert (s.site.terrain.dem == np.float32(dem)).mean() > 0.1


# The contract with the tile compiler ---------------------------------------------


def furnish(site):
    """Put every block that the layouts leave out on a site."""
    t = site.terrain
    x0, y0, x1, y1 = t.bounds
    y, shape = (y0 + y1) / 2, t.dem.shape
    site.moisture, site.understory, site.refuse = np.full(shape, 0.5), np.full(shape, 0.2), np.zeros(shape)
    pond = np.hypot(t.X - x0 - 12, t.Y - y0 - 12) < 8
    level = float(t.dem[pond].mean())
    site.hydro = HydroContract(
        np.where(pond, level, np.nan), np.where(pond, 7, 0), [HydroBody(site.issue_id(), 7, "pond", 0.4)],
        flow=np.zeros((*shape, 2)), foam=np.where(pond, 0.1, 0),
    )  # fmt: skip
    ring, north = np.linspace(-1, 1, 33), np.linspace(1, -1, 33)
    hills = level + 60 * (1 + np.sin(5 * ring)[None, :] * np.cos(4 * north)[:, None])
    cover = np.where(hills > level + 60, 1, 2)
    site.region = RegionContract(
        [RegionLevel(400, hills, np.full((33, 33, 4), 0.2), cover, np.where(cover == 1, 300, 0)), RegionLevel(4000, hills)],
        tree_mix=[TreeMix("blue_spruce", 0.7, 18), TreeMix("lodgepole_pine", 0.3, 14)], water_level_m=level,
        roads=[RegionRoad(5, "gravel_road", [(100, 0), (300, 50)])],
        structures=[RegionStructure(150, 20, (8, 6, 4), "gable", (0.3, 0.2, 0.2, 0.4), 30)],
    )  # fmt: skip
    site.atmosphere_spec = AtmosphereContract(
        "cloudy", 40, -60, Aerosol(0.2), Clouds(Cumulus(0.3, base_m=1500), Cirrus(0.2), seed=4), clouds_in_orbital=True
    )
    road = next(r for r in site.roads if r["material"] in ("gravel_road", "sierra_soil"))
    road["surface"], road["spans"] = "ground", [{"s0": 1, "s1": 4, "kind": "culvert"}]
    ax, ay = road["points_xy"][0]
    site.junctions.append(JunctionContract(ax, ay, [road["instance_id"]], [(ax - 4, ay - 4), (ax + 4, ay - 4), (ax, ay + 4)]))
    site.linear("chain_link", [(x1 - 20, y0 + 5), (x1 - 5, y0 + 5), (x1 - 5, y0 + 20)], gaps=[(3, 6, "gate")], height_m=2.1, seed=3, mesh_mm=50)
    poles = [site.pole(x1 - 10, y + dy, 8, cables=3, equipment=["transformer"], lean_deg=2) for dy in (-15, 15)]
    door = site.placements[0].anchor("door")
    site.span("lv", *poles, sag_m=0.4)
    site.span("service_drop", poles[0], door)
    site.span("clothesline", door._replace(x=door.x + 3), door._replace(x=door.x + 9), hangs=[Hang(2, "shirt", (0.5, 0.1, 0.1))])
    # Keep the three test spans at the documented indices even on a fully wired site.
    site.power_lines[:] = site.power_lines[-3:] + site.power_lines[:-3]


@pytest.fixture(scope="module")
def furnished(tmp_path_factory):
    """A written tile that carries every block."""
    build = composer.build_camp

    def build_and_furnish(site, *args, **options):
        summary = build(site, *args, **options)
        furnish(site)
        return summary

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(composer, "build_camp", build_and_furnish)
        made = compose_scene("camp", camp_type="informal_settlement", density="light", seed=3, size=80)
    return made.write(tmp_path_factory.mktemp("furnished"))


def test_package_exports_resolve():
    assert all(hasattr(bigsky.procgen, name) for name in bigsky.procgen.__all__)


def test_every_block_reads_back(furnished, tmp_path):
    first = TileContract.load(furnished)
    blocks = {"junctions", "linears", "poles", "power_lines", "hydro", "region"}
    assert blocks <= set(json.loads(furnished.read_text())) and not first.waterways
    again = first.write(tmp_path)
    assert json.loads(again.read_text()) == json.loads(furnished.read_text())
    rasters = {p.name for p in tmp_path.iterdir()} - {"tile.json"}
    assert rasters == {
        "water_surface.f32", "water_body.u8", "water_flow.f32", "water_foam.f32", "region0_dem.f32", "region0_albedo.f32",
        "region0_cover.u8", "region0_trees.f32", "region1_dem.f32",
    }  # fmt: skip
    assert all((tmp_path / name).read_bytes() == (furnished.parent / name).read_bytes() for name in rasters)


def test_blocks_leave_out_their_defaults():
    pole = PoleContract(1, 0, 0, 9)
    assert pole.to_json() == {"instance_id": 1, "x": 0, "y": 0, "height_m": 9}
    assert PoleContract.from_json(pole.to_json()) == pole


GRID = np.zeros((3, 3))
LINE = [(0, 0), (10, 0)]


@pytest.mark.parametrize("make, where", [
    (lambda: AtmosphereContract("sunny", 40, 0), "atmosphere.preset"),
    (lambda: AtmosphereContract("alpine", 91, 0), "atmosphere.sun_elevation_deg"),
    (lambda: AtmosphereContract("legacy", 40, 0, Aerosol(0.1)), "atmosphere.aerosol"),
    (lambda: Aerosol(math.nan), "aerosol.aod_550"),
    (lambda: Cumulus(1.2), "cumulus.coverage"),
    (lambda: RegionContract([]), "region.levels"),
    (lambda: RegionContract([RegionLevel(500, GRID), RegionLevel(500, GRID)]), "region.levels[1].half_extent_m"),
    (lambda: RegionLevel(500, GRID, np.zeros((3, 4, 4))), "level.albedo_rgbnir_f32"),
    (lambda: RegionLevel(500, GRID, landcover=GRID + 9), "level.landcover_u8"),
    (lambda: RegionLevel(500, GRID, tree_density=GRID - 1), "level.tree_density_f32"),
    (lambda: RegionStructure(0, 0, (4, 4, 3), "dome", (0, 0, 0, 0)), "structure.roof"),
    (lambda: HydroBody(1, 1, "lake"), "body.kind"),
    (lambda: HydroContract(GRID, GRID, []), "hydro.bodies"),
    (lambda: HydroContract(GRID, GRID + 2, [HydroBody(1, 1, "pond")]), "hydro.body_u8"),
    (lambda: HydroContract(GRID + np.inf, GRID + 1, [HydroBody(1, 1, "pond")]), "hydro.surface_f32"),
    (lambda: HydroContract(GRID, GRID + 1, [HydroBody(1, 1, "pond"), HydroBody(2, 1, "pond")]), "hydro.bodies[1].code"),
    (lambda: RoadContract(1, 4, "asphalt", "service", LINE, surface="ground"), "road.surface"),
    (lambda: RoadContract(1, 4, "asphalt", "service", LINE, spans=[RoadSpan(2, 11, "bridge")]), "road.spans[0].s1"),
    (lambda: JunctionContract(0, 0, [], [(0, 0), (1, 0), (0, 1)]), "junction.roads"),
    (lambda: JunctionContract(0, 0, [1], LINE), "junction.polygon_xy"),
    (lambda: LinearContract(1, "hedge", LINE), "linear.kind"),
    (lambda: LinearContract(1, "hesco", LINE, gaps=[Gap(0, 5, "gate"), Gap(4, 6, "gate")]), "linear.gaps[1].s0"),
    (lambda: LinearContract(1, "hesco", [*LINE, (5, 5), (0, 0)], closed=True), "linear.points"),
    (lambda: LinearContract(1, "hesco", LINE, condition=2), "linear.condition"),
    (lambda: PoleContract(1, 0, 0, 9, equipment=["cutout", "radar"]), "pole.equipment[1]"),
    (lambda: PoleContract(0, 0, 0, 9), "pole.instance_id"),
    (lambda: PowerLineContract(1, "lv"), "power_line.ends"),
    (lambda: PowerLineContract(1, "lv", poles=[1, 2], hangs=[Hang(1, "shirt")]), "power_line.hangs"),
])  # fmt: skip
def test_blocks_reject(make, where):
    with pytest.raises(ValueError, match=f"^{re.escape(where)} "):
        make()


# Broken in the file, so that the reader of either language meets it.
BROKEN = [
    (lambda t: t["atmosphere"].update(haze=1), "atmosphere.haze"),
    (lambda t: t["atmosphere"]["clouds"]["cumulus"].pop("coverage"), "atmosphere.clouds.cumulus.coverage"),
    (lambda t: t["region"]["levels"][0].update(half_extent_m=20), "region.levels[0].half_extent_m"),
    (lambda t: t["region"]["levels"][1].update(rows=9), "region.levels[1].dem_f32"),
    (lambda t: t["hydro"]["bodies"][0].update(kind="lake"), "hydro.bodies[0].kind"),
    (lambda t: t["hydro"].pop("surface_f32"), "hydro.surface_f32"),
    (lambda t: t["roads"][0].update(surface="paved"), "roads[0].surface"),
    (lambda t: t["junctions"][0].update(roads=[999999]), "junctions[0].roads"),
    (lambda t: t["linears"][0]["gaps"][0].update(s1=500), "linears[0].gaps[0].s1"),
    (lambda t: t["poles"][1].update(lean_deg=60), "poles[1].lean_deg"),
    (lambda t: t["power_lines"][0]["ends"][0].update(pole=999999), "power_lines[0].ends[0].pole"),
    (lambda t: t["power_lines"][2]["hangs"][0].update(s=70), "power_lines[2].hangs[0].s"),
]


def broken_copy(tile, folder, spoil):
    """The tile with one field spoiled. Its rasters stay where they are."""
    for file in tile.parent.iterdir():
        if file != tile:
            (folder / file.name).symlink_to(file)
    data = json.loads(tile.read_text())
    spoil(data)
    (folder / "tile.json").write_text(json.dumps(data))
    return folder / "tile.json"


@pytest.mark.parametrize("spoil, where", BROKEN, ids=[where for _, where in BROKEN])
def test_tiles_reject(furnished, tmp_path, spoil, where):
    with pytest.raises(ValueError, match=f"^{re.escape(where)} "):
        TileContract.load(broken_copy(furnished, tmp_path, spoil))


def test_tile_ids_are_unique(furnished, tmp_path):
    def spoil(tile):
        tile["poles"][1]["instance_id"] = tile["linears"][0]["instance_id"]

    with pytest.raises(ValueError, match="instance_id repeats"):
        TileContract.load(broken_copy(furnished, tmp_path, spoil))


@pytest.mark.parametrize("names, table, source", [
    ("HYDRO_KINDS", "kHydroKinds", "world_internal.hpp"), ("LINEAR_KINDS", "kLinearKinds", "world_internal.hpp"),
    ("GAP_KINDS", "kGapKinds", "world_internal.hpp"), ("ROAD_SURFACES", "kRoadSurfaces", "world_internal.hpp"),
    ("SPAN_KINDS", "kSpanKinds", "world_internal.hpp"), ("POLE_EQUIPMENT", "kPoleEquipment", "world_internal.hpp"),
    ("LINE_KINDS", "kLineKinds", "world_internal.hpp"), ("REGION_ROOFS", "kRegionRoofs", "tile_region.cpp"),
])  # fmt: skip
def test_names_match_the_compiler(names, table, source):
    listed = re.search(rf"{table}\{{(.*?)\}};", (ROOT / "src/core" / source).read_text(), re.DOTALL)[1]
    assert getattr(contract, names) == tuple(re.findall(r'"(\w+)"', listed))


def test_biome_names_match_the_compiler():
    assert set(contract.GROUND_BIOMES) == ground_biomes()


def test_variant_pool_asks_for_a_preference():
    pool = VariantPool(1, 4)
    choices = pool.variants("log_cabin")
    pool.prefer = lambda found, near, rng: found[int(near[0])]
    rng = np.random.default_rng(0)
    assert [pool.draw("log_cabin", rng, near=(k, 0)) for k in range(4)] == choices
    assert pool.draw("log_cabin", rng) in choices  # no spot, no preference


def test_anchors_follow_the_placement():
    placed = scene("camp", "informal_settlement").site.placements[0]
    door, left, right = (placed.anchor(name) for name in ("door", "eave_front_left", "eave_front_right"))
    front = np.array([-math.sin(placed.yaw), math.cos(placed.yaw)])
    assert np.dot(np.subtract(door[:2], (placed.x, placed.y)), front) > 0
    # Seen from the street, looking back at the front, left is on the left.
    assert np.cross([*-front, 0], [*np.subtract(left[:2], right[:2]), 0])[2] > 0
    assert left.z > door.z
    with pytest.raises(ValueError, match="no anchor chimney"):
        placed.anchor("chimney")


@pytest.mark.parametrize("name", [*structures.HOUSES, facades.STALL])
def test_facades_follow_the_household(name):
    def draw(seed, **household):
        return facades.facade_params(name, {"width": 9, "depth": 12}, np.random.default_rng(seed), **household)

    assert draw(3, wealth=0.4) == draw(3, wealth=0.4) != draw(4, wealth=0.4)
    params, env = draw(3, wealth=0.4)
    assert 0 < params["facade_seed"] < 2**24 and all(0 <= env[k] <= 1 for k in ("age", "weathering", "moisture"))
    json.dumps([params, env])  # a tile stores plain numbers
    poor, rich = ([draw(k, wealth=w)[0]["condition"] for k in range(40)] for w in (0.05, 0.95))
    assert np.mean(poor) < np.mean(rich) - 0.4
    assert "shopfront" not in draw(3, role="shop", street_facing=False)[0]


def test_informal_houses_grow():
    def built(wealth, age):
        rng = np.random.default_rng(8)
        return [facades.facade_params("corrugated_tin_shack", {"width": 5, "depth": 8}, rng, wealth=wealth, age=age)[0] for _ in range(200)]

    block, floors = (lambda homes: sum("wall_material" in p for p in homes)), (lambda homes: sum(p["stories"] for p in homes))
    new, old, rich = built(0.15, 0), built(0.15, 1), built(0.8, 0.5)
    assert block(new) < block(old) < block(rich) and floors(new) < floors(old) < floors(rich)


@pytest.mark.parametrize("shared", [(False, False), (True, False), (False, True), (True, True)])
def test_buildings_fill_their_plots(shared):
    rng, box = np.random.default_rng(2), Box(40, -7, 2.7, 4.5, math.cos(0.6), math.sin(0.6))
    for _ in range(60):
        params, env = facades.facade_params("corrugated_tin_shack", {"width": 5.4, "depth": 9}, rng, wealth=rng.random(), party_left=shared[0], party_right=shared[1])
        variant = facades.fitted(Variant("corrugated_tin_shack", 1, params, env, (0, 0, 0, 0)))
        x, y = facades.stand_in(box, variant)
        # Back into the plot's own axes, whose +X side is on the left as seen from the street.
        u, v = (x - box.x) * box.c + (y - box.y) * box.s, (y - box.y) * box.c - (x - box.x) * box.s
        w, d, cx, cy = variant.footprint
        assert u + cx + w / 2 <= box.hx + 0.01 and u + cx - w / 2 >= -box.hx - 0.01 and v + cy - d / 2 >= -box.hy - 0.6
        if shared[0]:
            assert u + params["width"] / 2 == pytest.approx(box.hx, abs=2e-3)
        if shared[1]:
            assert u - params["width"] / 2 == pytest.approx(-box.hx, abs=2e-3)
        door, left, right = (variant.anchors[k] for k in ("door", "eave_front_left", "eave_front_right"))
        assert right[0] < door[0] < left[0] and door[1] == pytest.approx(params["depth"] / 2, abs=2e-3) and min(left[2], right[2]) > 1.9


def test_neighbours_share_nothing_striking():
    rng, standing = np.random.default_rng(6), []
    pool = VariantPool(6, 48)
    pool.prefer = facades.Neighbours(standing)
    make = lambda r, k: facades.facade_params("corrugated_tin_shack", {"width": 5, "depth": 7}, r, wealth=0.4, party_left=True, party_right=True)
    for k in range(120):  # two sides of a lane
        point = (5.0 * (k // 2), 12.0 * (k % 2))
        chosen = pool.draw("corrugated_tin_shack", rng, make, near=point)
        assert chosen.key in {v.key for v in pool.variants("corrugated_tin_shack")} and chosen.anchors
        standing.append(SimpleNamespace(x=point[0], y=point[1], variant=chosen))
    looks = [facades.Look.of(p.variant) for p in standing]
    for a, b in zip(looks, looks[2:]):
        assert a.door != b.door and not a.finish(b)
    for i, a in enumerate(standing):
        for j in range(i):
            if math.dist((a.x, a.y), (standing[j].x, standing[j].y)) <= 30:
                assert looks[i].seed != looks[j].seed
    uses = Counter(look.seed for look in looks)
    assert max(uses.values()) <= 0.04 * len(looks) + 1


def test_facade_names_match_the_compiler():
    source = (ROOT / "src/core/structure_gen.cpp").read_text()
    listed = re.search(r"SheetFinish finishes\[\]\{(.*?)\};", source, re.DOTALL)[1]
    assert {part.split(":")[0] for _, mix in facades._SHEETS for part in mix.split(",")} <= set(re.findall(r'\{"(\w+)"', listed))


def test_catalog_definitions_are_checked(monkeypatch):
    entry = catalog.define("log_cabin", "goods", 1, 1, 1)
    with pytest.raises(ValueError, match="Unknown category gadget"):
        catalog.define("x", "gadget", 1, 1, 1)
    monkeypatch.setattr(catalog.goods, "ASSETS", {"log_cabin": entry})
    with pytest.raises(ValueError, match="log_cabin twice"):
        catalog._extend(dict(CATALOG))


@pytest.mark.parametrize("options, message", [
    (["--density", "thick"], "Density"), (["--camp-type", "resort"], "camp type"), (["--biome", "jungle"], "biome"),
    (["--terrain", "moon"], "terrain"), (["--seed", "-1"], "seed"), (["--size", "10"], "size"),
])  # fmt: skip
def test_cli_rejects(tmp_path, capsys, options, message):
    with pytest.raises(SystemExit) as stop:
        cli.main(["procgen", *options, "--out", str(tmp_path / "t")])
    assert stop.value.code == 1 and message in capsys.readouterr().err
    assert not (tmp_path / "t").exists()


def test_cli_writes_a_tile(tmp_path, capsys):
    cli.main(["procgen", "--mode", "camp", "--camp-type", "humanitarian_camp", "--density", "0.7", "--size", "120", "--seed", "8",
              "--weather", "overcast", "--out", str(tmp_path), "--json"])  # fmt: skip
    report = json.loads(capsys.readouterr().out)
    assert report["camp"]["density"] == 0.7
    assert json.loads(Path(report["tile"]).read_text())["seed"] == 8
    assert json.loads((tmp_path / "procgen_summary.json").read_text())["camp"] == report["camp"]


def _built() -> bool:
    try:
        return native.tool("sierra_tile").is_file() and (ROOT / "build/assets/log_cabin.so").is_file()
    except native.NativeError:
        return False


@pytest.mark.skipif(not _built(), reason="Big Sky binaries and plugins are not built")
@pytest.mark.parametrize("options", [
    ["--mode", "camp", "--camp-type", "informal_settlement", "--density", "light"],
    ["--mode", "forest", "--biome", "arid_chaparral", "--density", "sparse"],
])  # fmt: skip
def test_tile_compiles_and_renders(tmp_path, capsys, options):
    from PIL import Image

    cli.main(["procgen", *options, "--size", "80", "--terrain", "valley_bench", "--out", str(tmp_path), "--render", "--width", "160", "--spp", "2", "--json"])
    images = json.loads(capsys.readouterr().out)["images"]
    assert {"orbital_rgb", "orbital_cir", "oblique_rgb"} <= set(images)
    for path in images.values():
        with Image.open(path) as image:
            assert image.size == (160, 160)
    pixels = np.asarray(Image.open(images["orbital_rgb"]).convert("RGB"), dtype=float)
    assert 15 < pixels.mean() < 220 and pixels.std() > 8


@pytest.mark.skipif(not _built(), reason="Big Sky binaries and plugins are not built")
def test_compiler_accepts_every_block(furnished, tmp_path):
    native.run("sierra_tile", ["--tile", furnished, "--out", tmp_path, "--views", "oblique", "--width", 96, "--height", 96, "--spp", 1])
    assert list(tmp_path.glob("*.png"))


@pytest.mark.skipif(not _built(), reason="Big Sky binaries and plugins are not built")
@pytest.mark.parametrize("spoil, where", BROKEN, ids=[where for _, where in BROKEN])
def test_compiler_rejects_the_same_field(furnished, tmp_path, spoil, where):
    tile = broken_copy(furnished, tmp_path, spoil)
    result = subprocess.run(
        [native.tool("sierra_tile"), "--tile", tile, "--out", tmp_path / "out", "--views", "oblique", "--width", "32", "--height", "32", "--spp", "1"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert result.returncode and where in result.stderr


# Streets and plots ---------------------------------------------------------------

GROUND = {"organic_informal": ("valley_bench", 160), "ribbon_village": ("valley_bench", 400), "town_grid": ("flat_plain", 420),
          "planned_camp": ("flat_plain", 300), "industrial_yard": ("flat_plain", 360)}  # fmt: skip
LIVED_IN = {"shop", "dwelling", "workshop", "courtyard_compound", "civic", "market", "warehouse", "farmstead"}
TENDED = {"field", "orchard", "pasture"}


@cache
def settlement(mode, density="dense", seed=7):
    site = Site(synthesize(*GROUND[mode], seed), seed)
    graph = Streets.grow(site, StreetPlan(mode, density))
    return site, graph, subdivide_graph(graph, None, site, site.rng("parcels"))


def grown(test):
    return pytest.mark.parametrize("mode", MODES)(pytest.mark.parametrize("density", ["light", "dense"])(test))


@grown
def test_everyone_can_walk_home_from_the_main_road(mode, density):
    _, graph, plots = settlement(mode, density)
    open_ground = [graph.corridor()] + [p.polygon for p in plots if p.common or p.use == "plaza"]
    walk = shapely.union_all([g.buffer(0.02) for g in open_ground]).buffer(-0.3)  # for someone 0.6 m wide
    main = max((e for e in graph.edges if e.tier == 0), key=lambda e: e.length_m).line.interpolate(0.5, normalized=True)
    reached = min(shapely.get_parts(walk), key=main.distance)
    for p in plots:
        if not p.common:
            assert reached.distance(shapely.Point(p.access_point)) < 0.45, (p.id, p.use)
            assert p.polygon.boundary.distance(shapely.Point(p.access_point)) < 0.12, (p.id, p.use)


@pytest.mark.parametrize("archetype, mode, seed", [("mountain_ridge", "ribbon_village", 13), ("rolling_hills", "organic_informal", 7)])
def test_a_road_through_the_hub_leads_somewhere(archetype, mode, seed):
    site = Site(synthesize(archetype, 200, seed), seed)
    work = Earthwork.build(site, Streets.grow(site, StreetPlan(mode, "medium")))
    assert all(steepest < 1.03 * limit for steepest, limit in work.grades.values())


@grown
def test_plots_tile_the_blocks_without_overlaps(mode, density):
    _, graph, plots = settlement(mode, density)
    shapes = np.array([p.polygon for p in plots])
    assert shapely.is_valid(shapes).all()
    i, j = shapely.STRtree(shapes).query(shapes, predicate="intersects")
    within = shapely.buffer(shapes, -0.003)  # plots are cut on a millimetre grid
    assert shapely.area(shapely.intersection(within[i[i < j]], shapes[j[i < j]])).max(initial=0) < 0.02
    assert shapely.area(shapely.intersection(within, graph.corridor())).max() < 0.02
    for p in plots:
        if p.build_box:
            building = shapely.Polygon(p.build_box.corners())
            assert building.difference(p.polygon).area < 0.02 * building.area


@grown
def test_streets_meet_only_in_junctions_and_stay_dry(mode, density):
    site, graph, _ = settlement(mode, density)
    for a, b in combinations(graph.edges, 2):
        ends = [shapely.Point(graph.node(n).xy) for n in {a.u, a.v} & {b.u, b.v}]
        for meet in shapely.get_parts(a.line.intersection(b.line)):
            assert meet.is_empty or (meet.length < 0.01 and any(meet.distance(e) < 0.01 for e in ends)), (a.id, b.id)
    for e in graph.edges:
        for s in np.arange(0, e.length_m, 0.5):
            if not any(a - 1 <= s <= b + 1 for a, b in e.crossings):
                at = e.line.interpolate(s)
                assert site.terrain.sample(site.terrain.water_distance, at.x, at.y) >= e.width_m / 2


@grown
def test_no_lane_is_a_ghost(mode, density):
    """Every blind lane has a door on it, and plots in use line every other street that is not a way out."""
    _, graph, plots = settlement(mode, density)
    used = [p for p in plots if p.use in LIVED_IN | TENDED or (p.use == "yard" and mode in ("planned_camp", "industrial_yard"))]
    ends = [n for e in graph.edges for n in (e.u, e.v)]
    for e in graph.edges:
        kinds = [graph.node(n).kind for n in (e.u, e.v)]
        if "exit" in kinds:
            continue
        beside = shapely.union_all([p.polygon for p in used if p.polygon.distance(e.line) < e.half_row_m + 0.6])
        if any(ends.count(n) == 1 for n in (e.u, e.v)):
            assert any(p.frontage_edge == e.id for p in used), (e.id, e.road_class)
        elif e.length_m > 25:
            assert e.line.intersection(beside.buffer(e.half_row_m + 0.6)).length > 0.25 * e.length_m, (e.id, e.road_class)


@pytest.mark.parametrize("mode", MODES)
def test_a_light_settlement_is_an_early_state_of_a_dense_one(mode):
    _, young, few = settlement(mode, "light")
    _, old, many = settlement(mode, "dense")
    streets = shapely.union_all([e.line for e in young.edges])
    later = shapely.union_all([e.line for e in old.edges]).buffer(3.5)
    assert streets.intersection(later).length > 0.9 * streets.length
    assert len(young.edges) < len(old.edges)
    homes = [[p.polygon.centroid for p in plots if p.use in LIVED_IN] for plots in (few, many)]
    assert len(homes[0]) < len(homes[1])
    spread = [np.percentile([math.dist(h.coords[0], g.center) for h in hs], 90) for hs, g in zip(homes, (young, old))]
    assert spread[0] < spread[1]  # a small place is small, not thin


@pytest.mark.parametrize("density", ["light", "medium", "dense"])
def test_houses_line_the_streets_of_an_informal_core(density):
    _, graph, plots = settlement("organic_informal", density)
    buildings = shapely.union_all([shapely.Polygon(p.build_box.corners()) for p in plots if p.build_box])
    built = total = 0
    for f in (f for b in graph.blocks if b.is_core and not b.is_plaza for f in b.frontages if f.tier <= 2):
        line = shapely.LineString(f.points)
        built += line.intersection(buildings.buffer(2.5)).length
        total += line.length
    assert built > 0.6 * total
    if density == "dense":
        widths = [e.width_m for e in graph.edges]
        assert min(widths) < 1.4
        assert max(widths) >= 6


@pytest.mark.parametrize("mode", MODES)
def test_settlements_repeat_from_their_seed(mode):
    first = settlement(mode, "light")
    settlement.cache_clear()
    again = settlement(mode, "light")
    assert [e.points for e in first[1].edges] == [e.points for e in again[1].edges]
    assert [(p.polygon.wkb, p.use, p.wealth, p.build_box) for p in first[2]] == [(p.polygon.wkb, p.use, p.wealth, p.build_box) for p in again[2]]


@pytest.mark.parametrize(("mode", "size"), [("organic_informal", 200), ("town_grid", 420)])
def test_a_road_across_a_river_takes_a_bridge_square_to_it(mode, size):
    site = Site(synthesize("valley_bench", size, 7), 7)
    graph = Streets.grow(site, StreetPlan(mode, "dense", heading=math.pi / 2))
    creeks = [shapely.LineString(c.points) for c in site.terrain.waterways]
    crossed = [e for e in graph.edges if any(e.line.intersects(c) for c in creeks)]
    assert crossed
    for e in crossed:
        for creek in (c for c in creeks if e.line.intersects(c)):
            at = e.line.project(shapely.get_parts(e.line.intersection(creek))[0])
            a, b = next((a, b) for a, b in e.crossings if a < at < b)
            (x0, y0), (x1, y1) = (e.line.interpolate(s).coords[0] for s in (a, b))
            s = creek.project(e.line.interpolate(at))
            (u0, v0), (u1, v1) = (creek.interpolate(s + d).coords[0] for d in (-3, 3))
            along = (x1 - x0) * (u1 - u0) + (y1 - y0) * (v1 - v0)
            assert abs(along) < 0.2 * math.dist((x0, y0), (x1, y1)) * math.dist((u0, v0), (u1, v1))
@pytest.mark.parametrize("climate", SKY_CLIMATES)
def test_skies(climate):
    skies = [sky_for(climate, seed) for seed in range(60)]
    assert skies == [sky_for(climate, seed) for seed in range(60)]
    elevations = np.array([s.sun_elevation_deg for s in skies])
    assert elevations.min() >= 14 and elevations.max() <= 58
    assert ((elevations >= 18) & (elevations <= 36)).mean() > 0.5
    assert len({s.sun_azimuth_deg for s in skies}) > 50
    assert not any(s.clouds_in_orbital for s in skies)
    assert contract.AtmosphereContract.from_json(skies[0].to_json()) == skies[0]
    # Fixing the weather leaves the sun where it was.
    assert sky_for(climate, 7, weather="clear").sun_azimuth_deg == sky_for(climate, 7).sun_azimuth_deg
    with pytest.raises(ValueError, match="Unknown weather"):
        sky_for(climate, 1, weather="hail")
def graded(roads, *, slope=0.0, waterways=(), size=100.0):
    """A plane that climbs to the north, before and after its roads were built."""
    n = int(size * 4) + 1
    axis = np.linspace(-size / 2, size / 2, n)
    dem = 600 + slope * np.repeat(axis[::-1, None], n, axis=1)
    site = Site(Terrain(dem, (-size / 2, -size / 2, size / 2, size / 2), list(waterways), "flat_plain"), 3)
    return dem.copy(), site, Earthwork.build(site, roads)


def test_earthworks_hold_grades_and_close_every_end():
    track = {"points_xy": [(-50, -30), (-10, -28), (10, 5), (30, 30)], "width_m": 3.4, "material": "gravel_road", "road_class": "track"}
    street = {"points_xy": [(-10, -28), (20, -30)], "width_m": 6, "material": "asphalt_weathered", "road_class": "residential"}
    before, site, work = graded([track, street], slope=0.25)
    assert all(steepest <= 1.02 * limit for steepest, limit in work.grades.values())
    assert work.cut_m > 0.5
    rim = [np.s_[0], np.s_[-1], np.s_[:, 0], np.s_[:, -1]]
    assert max(np.abs(site.terrain.dem[k] - before[k]).max() for k in rim) < 0.02
    corner, *heads = sorted(work.junctions, key=lambda j: -len(j.roads))
    assert len(corner.roads) == 2 and [len(j.roads) for j in heads] == [1, 1]
    assert {r["surface"] for r in site.roads} == {"ground", "draped"}
    again = graded([track, street], slope=0.25)[1]
    assert np.array_equal(site.terrain.dem, again.terrain.dem)


@pytest.mark.parametrize(
    "klass, width, kind", [("track", 3.4, "ford"), ("service", 4.5, "culvert"), ("collector", 8.0, "bridge")]
)
def test_roads_cross_water_in_proportion(klass, width, kind):
    stream = Waterway([(0.0, 50.0), (0.0, -50.0)], 2.4, 0.5)
    material = "asphalt_weathered" if klass == "collector" else "gravel_road"
    _before, site, work = graded([{"points_xy": [(-50, 0), (50, 0)], "width_m": width, "material": material, "road_class": klass}], waterways=[stream])
    (crossing,) = work.crossings
    assert crossing.kind == kind and site.roads[0]["spans"][0]["kind"] == kind
    middle = float(site.terrain.elevation(0.0, 0.0))
    if kind == "culvert":
        assert middle > crossing.water_m + 0.3
    else:
        assert middle < crossing.water_m < 600
    beside = float(site.terrain.elevation(0.0, 20.0))
    assert np.nanmax(site.hydro.surface) > beside


@pytest.mark.parametrize("end", [[(20, 0), (48, 5), (50, 6), (45, 12)], [(20, 0), (49, 0), (50, 20)], [(20, 0), (70, 10)]])
def test_roads_leave_a_tile_once(end):
    line = np.array(exit_line([(-20, 0), *end], (-50, -50, 50, 50)))
    assert line[-1][0] == pytest.approx(50) and (line[:-1, 0] < 50).all()
    last = line[-1] - line[-3]
    assert last[0] > 0.7 * np.hypot(*last)
# Lines ------------------------------------------------------------------------------


def hillside(fall=0.06, size=120.0):
    """A site on a plane that falls toward -Y, with one street along X and houses on both sides."""
    axis = np.linspace(-size / 2, size / 2, int(size) + 1)
    dem = 100 + fall * -np.broadcast_to(axis[:, None], (len(axis),) * 2)
    site = Site(Terrain(dem.copy(), (-size / 2, -size / 2, size / 2, size / 2)), 4)
    street = [(-55.0, 0.0), (55.0, 0.0)]
    site.add_road(street, 5, "gravel_road", "residential", verge=0.2)["surface"] = "ground"
    homes = []
    for x in range(-48, 49, 9):
        for side in (1, -1):
            homes.append(site.place("corrugated_tin_shack", x, side * 7.5, 0.0 if side < 0 else math.pi, max_slope=20))
    assert all(homes)
    return site, (street, 5.0), homes


def heights(site, line):
    path = np.array(line.points)
    return site.terrain.elevation(path[:, 0], path[:, 1])


def test_line_catalog_matches_the_contract():
    assert set(LINEARS) == set(contract.LINEAR_KINDS) and set(OVERHEAD) == set(contract.LINE_KINDS)
    assert set(POLE_EQUIPMENT) == set(contract.POLE_EQUIPMENT)
    source = (ROOT / "src/core/utilities.cpp").read_text()
    assert set(re.search(r"kWashing[^{]*\{([^}]*)\}", source)[1].replace('"', "").replace(",", " ").split()) == set(WASHING)
    rng = np.random.default_rng(0)
    for kind in LINEARS:
        for wealth in (0.0, 0.5, 1.0):
            Site(Terrain(np.zeros((3, 3)), (0, 0, 9, 9)), 1).linear(kind, [(1, 1), (5, 5)], **linear_style(kind, rng, wealth=wealth))
    with pytest.raises(ValueError, match="No linear kind moat"):
        linear_style("moat", rng)


@pytest.mark.parametrize("informal", [False, True])
def test_power_reaches_every_building(informal):
    site, street, homes = hillside()
    net = networks.route_power_network(site, [street], homes, wealth=0.3, informal=informal)
    assert not net.unserved and set(net.drops) == set(range(len(homes))) and net.transformers and net.guys
    poles = {p.instance_id: p for p in site.poles}
    lines = {line.instance_id: line for line in site.power_lines}
    for span in net.spans:
        a, b = (poles[end.pole] for end in lines[span].ends)
        assert math.dist((a.x, a.y), (b.x, b.y)) <= 48
    for p in poles.values():
        assert not any(overlaps(Box(p.x, p.y, 0.1, 0.1), h.box, 0) for h in homes) and abs(p.y) > 2.5
        assert ("cable_nest" in p.equipment) <= informal
    # Every pole hangs on one network.
    joined, group = {}, lambda i: i if joined.get(i, i) == i else group(joined[i])
    for span in net.spans:
        a, b = (group(end.pole) for end in lines[span].ends)
        joined[a] = b
    assert len({group(i) for i in net.poles}) == 1
    for index, span in net.drops.items():
        end, home = lines[span].ends[1].xyz, homes[index]
        assert not beyond(home.box, end[0], end[1]) > 0.01 and end[2] > site.terrain.elevation(home.x, home.y) + 1.8
    again, street, homes = hillside()
    networks.route_power_network(again, [street], homes, wealth=0.3, informal=informal)
    assert [p.to_json() for p in again.poles] == [p.to_json() for p in site.poles]


def test_drains_run_downhill_and_leave_doors_open():
    site, street, _ = hillside()
    side_street = ([(0.0, 5.0), (0.0, 55.0)], 4.0)
    made = networks.route_drains(site, [side_street, street], outlet_xy=(50, -40))
    drains = [line for line in site.linears if line.kind == "drain"]
    assert len(made) == len(drains) >= 2
    for line in drains:
        z = heights(site, line)
        assert z[-1] <= z[0] + 0.05
    assert any(math.dist(line.points[-1], (50, -40)) < 0.1 for line in drains)
    crossings = [g for line in drains for g in line.gaps]
    assert crossings and all(g.kind == "gate" for g in crossings)


def test_cables_and_pipes_go_round_what_stands():
    site, _, homes = hillside(fall=0.02)
    networks.build_perimeter(site, [(-20, 20), (20, 20), (20, 50), (-20, 50)], "hesco", gates=[(0, 20, 4)])
    before = len(site.linears)
    networks.route_camp_cables(site, [(-40.0, 14.0)], [(0.0, 40.0), homes[1]])
    networks.route_water_pipes(site, [(40.0, 14.0)], [(10.0, 45.0)], [homes[-1]])
    runs = site.linears[before:]
    assert {r.kind for r in runs} >= {"ground_cable", "pipe", "hose"}
    for run in runs:
        for (ax, ay), (bx, by) in zip(run.points[:-1], run.points[1:]):
            for t in np.linspace(0, 1, 60):
                x, y = ax + t * (bx - ax), ay + t * (by - ay)
                assert all(beyond(h.box, x, y) > 0 for h in homes)
                # Into the compound by its gate only.
                assert abs(y - 20) > 0.3 or abs(x) < 2 or abs(x) > 20.5
                assert min(abs(x - 20), abs(x + 20)) > 0.3 or not 20 < y < 50


def test_perimeter_closes_with_its_gates():
    site, _, _ = hillside(fall=0.02)
    networks.build_perimeter(site, Box(0, 38, 20, 12), "chain_link", gates=[(0, 26, 4), 45.0], breaches=[(80, 84)], razor_wire=True)
    line = site.linears[-1]
    assert line.closed and [g.kind for g in line.gaps] == ["gate", "gate", "collapsed"]
    corners = np.cumsum([math.dist(a, b) for a, b in zip(line.points, line.points[1:] + line.points[:1])])
    for g in line.gaps:
        assert g.s1 - g.s0 > 1 and all(not g.s0 < c < g.s1 for c in corners)
    networks.build_perimeter(site, [(-50, -4), (50, -4), (50, 4), (-50, 4)], "block_wall", open_roads=True)
    assert site.linears[-1].gaps
    with pytest.raises(ValueError, match="No linear kind moat"):
        networks.build_perimeter(site, Box(0, 0, 5, 5), "moat")


def test_neighbours_share_one_wall():
    from bigsky.procgen.parcels import Parcel
    from shapely.geometry import LineString, Polygon

    site, _, _ = hillside(fall=0.02)

    def plot(i, x):
        ring = Polygon([(x, 20), (x + 10, 20), (x + 10, 34), (x, 34)])
        return Parcel(i, 0, ring, 0, 10, 14, -math.pi / 2, (x + 5, 20), "residential", "dwelling", 0.6, 0.5, 0.0, False, False, None, None, True, "block_wall")

    networks.build_parcel_walls(site, [plot(0, 0.0), plot(1, 10.0)])
    walls = [line for line in site.linears if line.kind == "block_wall"]
    shapes = [LineString([*w.points, w.points[0]] if w.closed else w.points) for w in walls]
    assert sum(s.length for s in shapes) == pytest.approx(48 + 48 - 14, abs=0.1)
    assert all(a.intersection(b).length < 0.01 for i, a in enumerate(shapes) for b in shapes[:i])
    assert sum(g.kind == "gate" for w in walls for g in w.gaps) == 2


def test_washing_hangs_clear():
    site, _, homes = hillside()
    made = networks.add_clotheslines(site, homes, site.rng("washing"), chance=1)
    assert len(made) > len(homes) / 2
    poles = {p.instance_id: p for p in site.poles}
    for line in site.power_lines:
        ends = [(poles[e.pole].x, poles[e.pole].y) if e.pole else e.xyz[:2] for e in line.ends]
        length = math.dist(*ends)
        edge = 0.0
        for hang in line.hangs:
            width = WASHING[hang.item][0]
            assert hang.s - width / 2 >= edge - 0.01 and hang.s + width / 2 < length
            edge = hang.s + width / 2
    assert len({h.item for line in site.power_lines for h in line.hangs}) > 5


@pytest.mark.parametrize("kind", ["forward_ops_base", "civil_airfield", "military_airbase"])
def test_secure_compound(kind):
    from bigsky.procgen.settlements import airfield, fob

    preset = (airfield.PRESETS | fob.PRESETS)[kind]
    h = preset["default_size"] / 2
    site = Site(Terrain(np.zeros((401, 401)), (-h, -h, h, h)), 42)
    preset["builder"](site, 0.5)
    perimeter = max((line for line in site.linears if line.closed), key=lambda line: shapely.Polygon(line.points).area)
    assert [gap.kind for gap in perimeter.gaps] == ["gate"]
    assert perimeter.kind == ("chain_link" if kind == "civil_airfield" else "hesco")
    assets = Counter(p.variant.asset for p in site.placements)
    if kind == "forward_ops_base":
        assert site.burn.max() > 0.5
        assert perimeter.style["courses"] == 2 and perimeter.style["razor_wire"]
        assert assets["perimeter_security_watchtower"] == 4 and assets["military_checkpoint_gatehouse"]
        assert {"ground_cable", "pipe", "hose", "t_wall", "jersey"} <= {line.kind for line in site.linears}
        pads = {(p.x, p.y) for p in site.placements if p.role == "helipad" and p.own_ground}
        assert pads and all((p.x, p.y) in pads for p in site.placements if "helicopter" in p.variant.asset)
    else:
        runway = next(r for r in site.roads if r["road_class"] == "primary")
        runway_area = shapely.LineString(runway["points_xy"]).buffer(runway["width_m"] / 2, cap_style="flat")
        assert all(not runway_area.intersects(shapely.Polygon(p.box.corners())) for p in site.placements)
        assert runway["width_m"] >= 30 and runway["material"] == "asphalt_weathered"
        assert assets["runway_approach_light_bar"] >= 2
        aircraft = [p.box for p in site.placements if p.role in ("aircraft", "hangar", "shelter")]
        assert not any(overlaps(a, b) for a, b in combinations(aircraft, 2))
        if kind == "civil_airfield":
            assert assets["widebody_airliner_jet"] and assets["narrowbody_airliner_jet"]
            assert assets["passenger_jetway_boarding_bridge"] >= 2
        else:
            assert assets["hardened_aircraft_shelter"] >= 2 and assets["fighter_jet_aircraft"] >= 2


def test_outpost_valley_services():
    from bigsky.procgen.settlements.outpost import build_dispersed_outpost

    creek = Waterway([(-90, 42), (90, 42)], width=3)
    site = Site(Terrain(np.zeros((361, 361)), (-90, -90, 90, 90), waterways=[creek]), 17)
    build_dispersed_outpost(site, 0.5)
    assert any(r["road_class"] == "track" and r["surface"] == "ground" for r in site.roads)
    assert any(p.variant.asset == "park_wooden_footbridge" and not p.pad for p in site.placements)
    assert any(span.kind == "clothesline" for span in site.power_lines)
    assert any(span.kind == "service_drop" for span in site.power_lines)
    assert site.burn.max() > 0.5


@pytest.mark.parametrize("name, crop", [
    ("rural_valley", "wheat_crop_patch"),
    ("vineyard_orchard_valley", "vineyard_trellis_row"),
])
def test_rural_land_use_and_power(name, crop):
    from bigsky.procgen.settlements.rural import PRESETS

    site = Site(synthesize("flat_plain", 160, 42), 42)
    result = PRESETS[name]["builder"](site, "light")
    rows = [p for p in site.placements if p.variant.asset == crop]
    assert len(rows) == result["crops"][crop] > 10
    assert all(p.align and not p.pad for p in rows)
    assert len({p.variant.key for p in rows}) <= 2
    assert all(site.terrain.sample(site.road_distance, p.x, p.y) > 0 for p in rows)
    assert any(line.kind in {"stone_wall", "split_rail", "barbed_wire"} for line in site.linears)
    served = [p for p in site.placements if p.role in {"dwelling", "barn"}]
    drops = [line for line in site.power_lines if line.kind == "service_drop"]
    assert served and len(drops) >= len(served)
    for p in served:
        ends = [p.anchor(f"eave_{end}_{side}") for end in ("front", "rear") for side in ("left", "right")]
        assert any(math.dist(drop.ends[1].xyz, end) < 0.8 for drop in drops for end in ends)


def test_rural_bridge_crosses_a_channel():
    from bigsky.procgen.settlements.rural import build_rural_valley

    creek = Waterway([(-140, 82), (0, 87), (140, 82)], 6, 0.8)
    site = Site(Terrain(np.zeros((561, 561)), (-140, -140, 140, 140), [creek]), 17)
    result = build_rural_valley(site, 0.5)
    bridges = [p for p in site.placements if p.role == "crossing"]
    assert result["crossings"] and bridges
    for p in bridges:
        assert site.terrain.sample(site.terrain.water_distance, p.x, p.y) < 0
        assert not p.pad and not p.align
        roads = shapely.union_all([shapely.LineString(r["points_xy"]) for r in site.roads])
        for along in (-6, 0, 6):
            point = shapely.Point(p.x + along * math.cos(p.yaw), p.y + along * math.sin(p.yaw))
            assert point.distance(roads) < 0.1


@pytest.fixture(scope="module")
def town_sites():
    from bigsky.procgen.geometry import rng_for
    from bigsky.procgen.region import Region
    from bigsky.procgen.settlements.town import PRESETS
    from bigsky.procgen.site import Site

    region = Region.generate("temperate", 42)
    built = {}
    for name, spec in PRESETS.items():
        size, purpose = spec["default_size"], spec["purpose"]
        center = region.pick_window(purpose, size, rng_for(42, "window", purpose))
        ground, around, _ = region.window(center, size)
        site = Site(ground, 42, 10, 24)
        site.region = around
        built[name] = site, spec["builder"](site, 0.5)
    return built


def test_town_sites(town_sites):
    assert set(town_sites) == {"small_town", "suburban_neighborhood", "city_edge"}
    expected = {"american_elm", "backyard_garden_shed", "backyard_wooden_deck_pergola", "baseball_dugout_bleachers", "big_box_retail_store", "bike_share_dock_station", "black_cherry", "boxwood_hedge_section", "brick_townhouse_row", "cantilever_traffic_signal_mast", "cape_cod_cottage", "cellular_monopole_tower", "city_transit_bus", "colonial_two_story_house", "community_church_steeple", "concrete_bandstand_pavilion", "concrete_box_girder_span", "concrete_brutalist_office", "concrete_planter_bench_bay", "concrete_tunnel_portal", "county_courthouse", "courtyard_apartment_complex", "detached_two_car_garage", "drive_thru_restaurant", "elementary_school_wing", "ev_fast_charging_station", "fire_hydrant_curb_assembly", "garbage_refuse_truck", "gas_station_canopy", "ginkgo_biloba", "glass_curtain_office_tower", "highway_sound_barrier_wall", "highway_toll_plaza_booth", "historic_masonry_midrise", "honeylocust", "inground_swimming_pool", "japanese_machiya_house", "japanese_maple", "light_rail_tram_car", "london_plane_tree", "luxury_sedan_car", "midrise_residential_tower", "modern_flat_roof_home", "multilevel_parking_garage", "municipal_elevated_water_tower", "municipal_library", "municipal_manhole_valve_vault", "northern_red_oak", "ornamental_downtown_lamp_post", "outdoor_cafe_patio_set", "overhead_highway_sign_gantry", "pad_mounted_transformer_box", "parking_lot_solar_carport", "pedestrian_footbridge_truss", "pedestrian_plaza_fountain", "playground_structure", "police_patrol_cruiser", "privacy_wood_fence_section", "regional_hospital_wing", "residential_greenhouse", "roadside_billboard_monopole", "roadside_motel_block", "roadwork_barricade_cone_zone", "rooftop_cooling_tower_bank", "rooftop_hvac_mechanical_penthouse", "rooftop_solar_pv_array", "rooftop_water_tank_wood", "southern_magnolia", "spanish_stucco_villa", "stealth_monopine_cell_tower", "steel_bollards_curb_ramp", "storm_drain_curb_inlet", "stormwater_detention_outfall", "strip_mall_storefront", "suburban_craftsman", "suburban_duplex_house", "suburban_fire_station", "tennis_court_enclosure", "three_story_apartment_block", "utility_bucket_truck", "weathered_brick_house", "yellow_school_bus"}
    found = set()
    for site, report in town_sites.values():
        found.update(p.variant.asset for p in site.placements)
        assert report["blocks"] > 1 and report["street_trees"] > 0
        assert site.junctions and site.power_lines
        buildings = [p for p in site.placements if p.role in ("civic", "shop", "dwelling", "backyard") and p.variant.asset != "inground_swimming_pool"]
        for p in buildings:
            z = site.terrain.elevation(p.x, p.y)
            for x, y in p.box.corners():
                assert site.terrain.elevation(x, y) == pytest.approx(z, abs=0.03)
        for a, b in combinations(buildings, 2):
            assert not shapely.Polygon(a.box.corners()).intersects(shapely.Polygon(b.box.corners()))
        assert any(r.get("has_centerline") and r.get("sidewalk") == "both" and r.get("curb") == "yes" for r in site.roads)
        assert any(r.get("aprons") for r in site.roads)
        assert {p.variant.asset for p in site.placements if p.own_ground} <= {"tennis_court_enclosure", "inground_swimming_pool"}
    assert expected <= found


def test_town_yards(town_sites):
    site, report = town_sites["suburban_neighborhood"]
    assert report["turning_heads"] > 0
    assert any(line.kind == "privacy_wood" for line in site.linears)
    dwellings = [p for p in site.placements if p.role == "dwelling"]
    assert len({p.variant.params["facade_seed"] for p in dwellings}) == len(dwellings) >= 20
    pool = next(p for p in site.placements if p.variant.asset == "inground_swimming_pool")
    assert pool.own_ground and not pool.pad
    level = site.terrain.elevation(pool.x, pool.y) + pool.lift
    assert pool.lift >= 1.9 * pool.scale
    rim = (pool.x - 3.5 * pool.scale * math.sin(pool.yaw), pool.y + 3.5 * pool.scale * math.cos(pool.yaw))
    assert site.terrain.elevation(*rim) == pytest.approx(level, abs=0.03)


def test_office_roof(town_sites):
    site, _ = town_sites["city_edge"]
    building = next(p for p in site.placements if p.variant.asset == "concrete_brutalist_office")
    deck = site.terrain.elevation(building.x, building.y) + 18.225
    equipment = [p for p in site.placements if p.role == "rooftop"]
    assert len(equipment) == 4
    roof = shapely.Polygon(building.box.corners())
    for p in equipment:
        assert roof.contains(shapely.Polygon(p.box.corners()))
        assert site.terrain.elevation(p.x, p.y) + p.lift == pytest.approx(deck, abs=0.03)
    for a, b in combinations(equipment, 2):
        assert not shapely.Polygon(a.box.corners()).intersects(shapely.Polygon(b.box.corners()))


def test_town_bypass(town_sites):
    site, _ = town_sites["city_edge"]
    road = next(r for r in site.roads if r["road_class"] == "primary")
    (x, y), (end, _) = road["points_xy"]
    streams = np.arange(x, end, 0.5)
    wet = streams[site.terrain.sample(site.terrain.water_distance, streams, np.full_like(streams, y)) < 0]
    assert wet.size
    bridges = [s for s in road["spans"] if s["kind"] == "bridge"]
    assert all(any(s["s0"] <= u - x <= s["s1"] for s in bridges) for u in wet)
    for s in bridges:
        approach = site.terrain.elevation(x + s["s0"] - 0.4, y)
        departure = site.terrain.elevation(x + s["s1"] + 0.4, y)
        assert abs(approach - departure) <= 0.08 * (s["s1"] - s["s0"])
    overpass = next(p for p in site.placements if p.variant.asset == "concrete_box_girder_span")
    feeder = next(r for r in site.roads if math.isclose(r["points_xy"][-1][0], overpass.x, abs_tol=0.01))
    assert any(feeder["instance_id"] in node.roads and len(node.roads) >= 2 for node in site.junctions)
    assert math.dist(feeder["points_xy"][-1], (overpass.x, overpass.y)) < 15


def test_industry_rail_datum_and_coupling():
    from bigsky.procgen.settlements.industry import PRESETS

    grade = np.add.outer(np.linspace(0, 6, 321), np.linspace(0, 9, 321))
    terrain = Terrain(grade, (-160, -160, 160, 160))
    site = Site(terrain, 42)
    PRESETS["rail_freight_yard"]["builder"](site, 0.5)
    np.testing.assert_array_equal(terrain.dem[:, [0, -1]], grade[:, [0, -1]])
    np.testing.assert_array_equal(terrain.dem[[0, -1]], grade[[0, -1]])
    # Steel crown from each plugin's sleeper, plate and head profile.
    top = {"ballasted_rail_track_section": 0.6212, "rail_turnout_switch_section": 0.6212,
           "rail_signal_gantry_bridge": 0.5012, "rail_catenary_portal_mast": 0.5012,
           "railroad_grade_crossing_gate": 0.27}
    rails = [p for p in site.placements if p.role == "rail"]
    cars = [p for p in site.placements if p.role == "rolling_stock"]
    assert {p.variant.asset for p in rails} == set(top)
    # A zero lift lets the compiler independently embed individual track sections.
    assert all(p.prop(1)["z_offset_m"] > 0 for p in rails)
    assert all(p.variant.params["track"] == 0 and not p.pad and not p.align for p in cars)
    levels = [terrain.elevation(p.x, p.y) + p.prop(1)["z_offset_m"] + top.get(p.variant.asset, 0) for p in rails + cars]
    assert np.ptp(levels) < 0.002
    loco, = (p for p in cars if p.variant.asset == "diesel_electric_locomotive")
    freight = sorted((p.y for p in cars if p.x == loco.x), reverse=True)
    np.testing.assert_allclose(-np.diff(freight), [21.77, 18.75, 16.93, 16.73, 16.8], atol=0.001)
    # Check continuous steel through the switch, grade crossing and signal bridge.
    sections = sorted((p.y, p.variant.params.get("length", {"railroad_grade_crossing_gate": 16,
                       "rail_turnout_switch_section": 18, "rail_signal_gantry_bridge": 14}.get(p.variant.asset)))
                      for p in rails if p.x == loco.x or p.variant.asset == "rail_signal_gantry_bridge")
    for (a, la), (b, lb) in pairwise(sections):
        assert abs((b - a) - (la + lb) / 2) < 0.002


def test_industry_power_and_process_links():
    from bigsky.procgen.settlements.industry import PRESETS

    for name in ("refinery_power_complex", "water_treatment_works"):
        site = Site(Terrain(np.zeros((341, 341)), (-170, -170, 170, 170)), 42)
        PRESETS[name]["builder"](site, 0.5)
        assert any(p.kind == "chain_link" and p.closed and p.gaps for p in site.linears)
        assert any(p.kind == "pipe" for p in site.linears)
        rack = sorted(p.x for p in site.placements if p.variant.asset == "pipe_rack_bridge_segment")
        assert len(rack) >= 3
        np.testing.assert_allclose(np.diff(rack), 18)
        if name == "refinery_power_complex":
            assert len(site.power_lines) == 28
            assert all(span.kind == "hv" and min(e.xyz[2] for e in span.ends) - span.sag_m > 12 for span in site.power_lines)


def test_quarry_haul_connects_the_two_levels():
    from bigsky.procgen.settlements.extraction import PRESETS

    x = np.linspace(-130, 130, 261)
    site = Site(Terrain(np.broadcast_to(500 - x[:, None] / 4, (261, 261)), (-130, -130, 130, 130)), 42)
    PRESETS["quarry_mine_site"]["builder"](site, 0.5)
    road = max(site.roads, key=lambda r: r["width_m"])
    assert road["surface"] == "ground" and road["width_m"] >= 10
    ends = [site.terrain.elevation(*road["points_xy"][i]) for i in (0, -1)]
    assert ends[1] > ends[0]
    assert {"ground_cable", "guard_rail", "chain_link"} <= {line.kind for line in site.linears}
    assert any(p.own_ground and p.variant.asset == "quarry_benched_rock_wall" for p in site.placements)


def test_hydro_gates_cross_the_stream():
    from bigsky.procgen.settlements.extraction import PRESETS

    axis = np.linspace(-150, 150, 301)
    stream = Waterway([(72, -150), (72, 150)], width=8)
    t = Terrain(500 + 0.03 * axis[:, None] + 0.05 * abs(axis - 72), (-150, -150, 150, 150), [stream])
    site = Site(t, 7)
    PRESETS["oilfield_logging_hydro"]["builder"](site, 0.6)
    gate = next(p for p in site.placements if p.variant.asset == "concrete_spillway_gate_bay")
    assert abs(gate.x - 72) < 1 and math.cos(gate.yaw) > 0.99
    pool, tail = [t.sample(site.hydro.surface, gate.x, gate.y + dy * gate.scale) for dy in (-25, 24)]
    assert pool > tail + 5
    assert any(line.kind == "pipe" and line.style["diameter_m"] > 1 for line in site.linears)
    assert site.power_lines and site.poles
    assert {"weathered_tree_stump", "slash_brush_pile"} <= {p.variant.asset for p in site.placements}


def test_road_failure_exposes_cuts_and_breaks_the_line():
    from bigsky.procgen.settlements.extraction import PRESETS

    t = Terrain(np.full((241, 241), 500.0), (-120, -120, 120, 120))
    site = Site(t, 7)
    PRESETS["disaster_hazard_zone"]["builder"](site, 0.5)
    cuts = {p.variant.asset: p for p in site.placements if p.own_ground}
    for name in ("sinkhole_collapse_pit", "impact_blast_crater", "landslide_headscarp_slump", "construction_excavation_trench"):
        assert cuts[name].lift > 1
    crater = cuts["impact_blast_crater"]
    assert t.sample(site.burn, crater.x, crater.y) > 0.8
    assert any(g.kind == "collapsed" for line in site.linears for g in line.gaps)
    assert sum(e.xyz is not None for line in site.power_lines for e in line.ends) == 2


def test_life_needs_a_cause_and_keeps_camera_clear():
    from bigsky.procgen.life import populate_life

    site = Site(Terrain(np.zeros((121, 121)), (-60, -60, 60, 60)), 17)
    assert not populate_life(site, density=1)["placements"]
    site.add_road([(-50, -25), (50, 25)], 1.4, road_class="path", surface="ground")
    assert not populate_life(site, density=0)["placements"]
    summary = populate_life(site, density=1, camera_clear_xy=[(0, 0), (40, 20)])
    assert summary["people"] == len(site.placements) >= 3
    for p in site.placements:
        assert p.variant.asset == "life_pedestrian_walker"
        assert abs(math.sin(p.yaw - math.atan2(1, 2))) < 1e-6
        assert abs(p.y - .5 * p.x) < .2
        assert min(beyond(p.box, *eye) for eye in [(0, 0), (40, 20)]) >= 12


def test_life_uses_real_furniture_and_stall_positions():
    from bigsky.procgen.life import populate_life

    site = Site(Terrain(np.zeros((121, 121)), (-60, -60, 60, 60)), 23)
    name = "monobloc_chair_table_set"
    chair = Variant(name, 1, {"table": 1}, {}, asset(name).footprint)
    site.place(name, 20, 0, math.pi / 2, variant=chair)
    site.place("street_market_canopy_stall", -20, 0)
    summary = populate_life(site, density=1)
    assert summary["assets"]["life_market_vendor"] == summary["assets"]["life_conversing_group"] == 1
    sitter = next(p for p in site.placements if p.variant.asset == "life_seated_person")
    # First chair transform measured from the native set at seed 1, rotated with the table.
    assert (sitter.x, sitter.y) == pytest.approx((20 - .820634, .440711), abs=.001)
    assert (math.cos(sitter.yaw), math.sin(sitter.yaw)) == pytest.approx((.720693, -.693255), abs=.001)
    assert sitter.variant.params["seat_height"] == .409
    assert "life_seated_person" not in populate_life(site, density=1)["assets"]


def test_life_pasture_is_repeatable_and_respects_its_boundary():
    from bigsky.procgen.life import populate_life

    def draw():
        site = Site(Terrain(np.zeros((121, 121)), (-60, -60, 60, 60)), 54)
        pasture = dressing.Zone.open(14, 5, .6, 31, 28)
        summary = populate_life(site, density=1, zones=[("pasture", pasture)])
        assert summary["animals"] >= 3 and summary["people"] == 1
        for p in site.placements:
            assert all(pasture.holds(*pt) for pt in p.box.corners())
            assert not (p.asset.structure or p.asset.align or p.asset.ground)
        assert not any(overlaps(p.box, q.box) for p, q in combinations(site.placements, 2))
        return [p.prop(i + 1) for i, p in enumerate(site.placements)]

    assert draw() == draw()


def test_life_perched_birds_follow_the_wire_sag():
    from bigsky.procgen.life import populate_life

    site = Site(Terrain(np.zeros((121, 121)), (-60, -60, 60, 60)), 14)
    for y in range(-45, 46, 5):
        a, b = (site.pole(x, y, 9, cables=3) for x in (-18, 18))
        site.span("hv", a, b, cables=3, sag_m=.42)
    assert populate_life(site, density=1)["animals"] > 0
    for p in site.placements:
        assert p.variant.params["mode"] == "perched"
        assert p.x == 0 and p.lift == pytest.approx(8.58)
        assert math.cos(p.yaw) == pytest.approx(0, abs=1e-9)



def test_life_uses_the_built_sidewalk_and_clears_obstructions():
    from bigsky.procgen.life import populate_life

    site = Site(Terrain(np.zeros((121, 121)), (-60, -60, 60, 60)), 23)
    road = site.add_road([(-52, 0), (52, 0)], 6, material="asphalt_weathered", road_class="residential")
    road.update(sidewalk="inferred", walk_ranges=[[-1, 0, 52], [1, 52, 104]])
    site.linear("stone_wall", [(-53, -5.1), (-28, -5.1)])
    assert populate_life(site, density=1)["people"] >= 4
    for p in site.placements:
        if p.x < -28:
            assert p.y > 3
        else:
            assert p.y == pytest.approx(math.copysign(5.1, p.x))
            assert p.lift == pytest.approx(.076)
