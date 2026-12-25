"""Turn a settlement, wild landscape or forest clearing into a compiled Big Sky tile."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import math
import os
import pickle
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy

from .. import native
from . import biomes
from .contract import (
    AtmosphereContract,
    Bounds,
    GroundContract,
    RoadContract,
    TileContract,
)
from .facades import Neighbours
from .forests import BIOMES, grow_forest
from .geometry import resolve_density, rng_for
from .ground import OPTIONAL_MASKS, GroundCover, paint, surface
from .life import populate_life
from .region import Region
from .settlements import CAMPS, PRESETS, build_camp
from .site import Site
from .sky import sky_for
from .terrain import Terrain, synthesize

MODES = ("camp", "forest", "hybrid", "place")
ALBEDO_BLEND = 0.6  # share of the macro reflectance prior over the spectral ground materials
MODELS, HOMES = 10, 24  # variants of an asset, and of a building
RIPARIAN_M = 8.0  # an outpost with a home this close to the bank stands on the valley floor
_LOCAL_TERRAIN = {
    "harbour": "coastal_terrace", "airfield": "flat_plain", "quarry": "rolling_hills", "camp": "arid_basin",
}


def _felling(site: Site, buffer: float) -> dict[str, int]:
    """Leave stumps in the cut strip, with slash along the treeline and logs nearer access."""
    t, rng = site.terrain, site.rng("felling")
    clear = site.clearance()
    band = (clear > 1.0) & (clear < buffer + 3) & (t.water_distance > 2) & (site.road_distance > 2)
    rows, cols = np.nonzero(band)
    count = round(len(rows) * t.dx * t.dy / 85)
    felled = Counter()
    for i in rng.permutation(len(rows))[:count * 12]:
        r, c = rows[i], cols[i]
        if sum(felled.values()) >= count:
            break
        if clear[r, c] > buffer:
            name = "slash_brush_pile"
        elif site.road_distance[r, c] < 14 and rng.random() < 0.45:
            name = "stacked_cordwood_pile"
        else:
            name = "weathered_tree_stump"
        if site.place(name, t.x[c], t.y[r], rng.uniform(-math.pi, math.pi), role="deadwood",
                      scale=rng.uniform(0.65, 1.1), rng=rng):
            felled[name] += 1
    return dict(felled)


@dataclass
class Scene:
    site: Site
    tile: dict
    summary: dict
    ground: GroundCover
    rasters: dict[str, np.ndarray] = field(default_factory=dict)  # of the hydro and region blocks, by file name

    def write(self, out: Path) -> Path:
        """Write the tile directory and return the path of its ``tile.json``."""
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        state = surface(self.site)
        for name, mask in state.items():
            mask.tofile(out / f"{name}.f32")
        for file, plane in self.rasters.items():
            plane.tofile(out / file)
        albedo, landcover = paint(self.site, self.ground, state)
        self.site.terrain.dem.astype("<f4").tofile(out / "dem.f32")
        albedo.tofile(out / "albedo_rgbnir.f32")
        landcover.tofile(out / "landcover.u8")
        (out / "procgen_summary.json").write_text(json.dumps(self.summary, indent=2) + "\n", encoding="utf8")
        path = out / "tile.json"
        path.write_text(json.dumps(self.tile, indent=1, allow_nan=False) + "\n", encoding="utf8")
        return path


KEPT_REGIONS = 8  # on the disk, at about 160 MB each
# The modules that Region.generate runs, read when this process imports them, so that a region is never taken for the
# work of code that has changed since.
_REGION_CODE = hashlib.sha256(f"{np.__version__} {scipy.__version__}".encode())
for _name in ("contract", "earthwork", "erosion", "geometry", "hydrology", "region", "terrain"):
    _REGION_CODE.update(Path(__file__).with_name(f"{_name}.py").read_bytes())


@lru_cache(maxsize=2)
def _country(climate: str, seed: int) -> Region:
    """The region of a climate and seed, from the user's cache folder if any process has generated it before.

    A region takes seconds to erode and serves any number of tiles.
    """
    folder = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "bigsky/regions"
    path = folder / f"{climate}_{seed}_{_REGION_CODE.hexdigest()[:16]}.pickle"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        file = path.open("a+b")
    except OSError:  # a sandbox without a writable home
        return Region.generate(climate, seed)
    with file:
        fcntl.flock(file, fcntl.LOCK_EX)  # processes that want the same region wait for the first to make it
        file.seek(0)
        try:
            land = pickle.load(file)
        except (EOFError, pickle.UnpicklingError):  # new, or cut short by a crash or a full disk
            land = Region.generate(climate, seed)
            # A full disk may only show when the last bytes are flushed, so that has to happen inside suppress() too.
            with contextlib.suppress(OSError), open(file.fileno(), "wb", closefd=False) as out:
                out.truncate(0)
                pickle.dump(land, out, pickle.HIGHEST_PROTOCOL)
    with contextlib.suppress(FileNotFoundError):  # other processes clear the folder too
        os.utime(path)
        for old in sorted(folder.glob("*.pickle"), key=lambda p: p.stat().st_mtime)[:-KEPT_REGIONS]:
            old.unlink()
    return land


def compose_scene(
    mode: str | None = None,
    *,
    camp_type: str = "forward_ops_base",
    place: str | None = None,
    biome: str = "montane_conifer",
    density: float | str = "medium",
    camp_density: float | str | None = None,
    forest_density: float | str | None = None,
    size: float | None = None,
    seed: int = 42,
    terrain: Terrain | str | None = None,
    camp_extent: float | None = None,
    buffer: float = 6.0,
    variants: int | None = None,
    native_share: float = 0.2,
    ground_detail_density: float = 1.0,
    region: bool | Region = True,
    region_center: tuple[float, float] | None = None,
    include_life: bool = True,
    camera_clear_xy: tuple[tuple[float, float], ...] = (),
    atmosphere: AtmosphereContract | None = None,
    time_of_day: str | None = None,
    weather: str | None = None,
) -> Scene:
    """Compose a scene on a tile of an eroded region that runs on to the horizon.

    Pass the same ``Region`` to several scenes to share a watershed, roads and distant towns.
    Supply ``region_center`` in regional metres to select an exact window.
    Place presets choose their own tile width when size is omitted. ``camera_clear_xy`` reserves
    additional local camera positions beyond the central street and settlement focus.

    ``terrain`` takes the place of the region: a ``Terrain`` such as one read from a survey DEM, or the name of an archetype.
    Without either and with ``region`` off, the tile is the archetype that suits the scene, and ends at its border.

    ``density`` applies to camp and forest alike unless one of them has its own. A hybrid
    clears the camp and its road first, then grows the forest ``buffer`` metres back from both.
    ``ground_detail_density`` scales the 3D ground cover, and 0 leaves the ground bare. ``variants`` caps the models of
    any one asset. The sky suits the climate and the seed, unless ``atmosphere`` gives it or ``time_of_day`` and
    ``weather`` narrow it, as in ``sky_for``.
    """
    if mode is None:
        mode = "place" if place is not None or camp_type not in CAMPS else "hybrid"
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode}; choose from {', '.join(MODES)}")
    kind = place if place is not None else camp_type
    if mode != "forest" and kind not in PRESETS:
        raise ValueError(f"Unknown place or camp type {kind}; choose from {', '.join(PRESETS)}")
    if mode in ("forest", "hybrid") and biome not in BIOMES:
        raise ValueError(f"Unknown biome {biome}; choose from {', '.join(BIOMES)}")
    if not 0 <= seed < 2**53:
        raise ValueError("The seed must be a non-negative integer below 2^53")
    if not (math.isfinite(ground_detail_density) and ground_detail_density >= 0):
        raise ValueError("The ground detail density must be a finite number, 0 or more")
    if atmosphere and (time_of_day or weather):
        raise ValueError("Give either an atmosphere or a time of day and weather")
    camp_density = resolve_density(density if camp_density is None else camp_density)
    forest_density = resolve_density(density if forest_density is None else forest_density)
    settled = mode in ("camp", "place")
    if size is None:
        size = PRESETS[kind]["default_size"] if settled else 160.0
    if settled:
        preset = PRESETS[kind]
        climate, purpose = preset["climate"], preset["purpose"]
        ground, ground_biome = preset["ground"], preset["ground_biome"]
        archetype = _LOCAL_TERRAIN.get(purpose, "valley_bench")
    else:
        wild = biomes.PRESETS[biome]
        archetype, ground = wild.spec.terrain, wild.spec.ground
        ground_biome, climate, purpose = wild.ground_biome, wild.climate, wild.purpose
        if mode == "hybrid":
            purpose = "camp"
            if archetype == "mountain_ridge":
                archetype = "valley_bench"
    around = None
    if region_center is not None and (terrain is not None or not region):
        raise ValueError("A region center requires regional terrain")
    if terrain is None and region:
        if not 40 <= size <= 4000:
            raise ValueError("Tile size must lie between 40 and 4000 m")
        land = region if isinstance(region, Region) else _country(climate, seed)
        climate = land.climate
        center = region_center if region_center is not None else land.pick_window(purpose, size, rng_for(seed, "window", purpose))
        terrain, around, _ = land.window(center, size)
    elif not isinstance(terrain, Terrain):
        terrain = synthesize(terrain or archetype, size, seed)
    site = Site(terrain, seed, variants or MODELS, variants or HOMES)
    site.region = around
    site.atmosphere_spec = atmosphere or sky_for(climate, seed, time_of_day=time_of_day, weather=weather)
    site.pool.prefer = Neighbours(site.placements)

    summary = {"mode": mode, "seed": seed, "size_m": [round(v, 2) for v in terrain.size], "terrain": terrain.archetype}
    if around:
        summary["region_center_m"] = list(terrain.region_origin)
    if mode != "forest":
        extent = camp_extent
        if mode == "hybrid" and extent is None:
            extent = min(0.45 * min(terrain.size), max(40.0, 0.31 * min(terrain.size)))
        if kind in CAMPS:
            built = build_camp(site, kind, camp_density, extent=extent)
        else:
            built = PRESETS[kind]["builder"](site, camp_density, extent=extent)
        summary["place" if mode == "place" else "camp"] = built
        site.bank = None
        terrain.analyze()
        if mode == "hybrid":
            summary["felling"] = _felling(site, buffer)
    if settled:
        # Farm woodlots and town parks already supplied the stand and canopy masks.
        if "woodlots" not in built and "park" not in built:
            summary["surroundings"] = grow_forest(site, preset["surround_biome"], 0.05, native=native_share, buffer=2.0)
    else:
        summary["landmarks"] = biomes.place_wild_landmarks(site, biome, site.rng("wild", biome))
        summary["forest"] = grow_forest(site, biome, forest_density, native=native_share, buffer=buffer if mode == "hybrid" else 0.0)
    if mode != "forest" and include_life:
        cameras = [terrain.center, site.camp_center or terrain.center, *camera_clear_xy]
        cameras.append((terrain.center[0], terrain.center[1] - 0.22 * terrain.size[1]))
        if site.roads:
            street = max(site.roads, key=lambda road: road["width_m"])["points_xy"]
            cameras.append(street[len(street) // 2])
        summary["life"] = populate_life(site, place_kind=kind, density=camp_density, camera_clear_xy=cameras,
                                        min_person_dist=15.0, min_animal_dist=8.0)
    if settled and kind == "dispersed_outpost":
        homes = [terrain.sample(terrain.water_distance, p.x, p.y) for p in site.placements if p.role == "dwelling"]
        if min(homes, default=math.inf) < RIPARIAN_M:
            ground_biome = "riparian_valley"
    if terrain.archetype != "survey":  # a survey DEM already holds the relief that was measured
        site.roughen(ground.relief)
    terrain.analyze()

    waterways = [
        {"instance_id": site.issue_id(), "width_m": w.width, "depth_m": w.depth, "points_xy": [[round(float(c), 3) for c in p] for p in w.points]}
        for w in (terrain.waterways if site.hydro is None else ())
    ]
    vegetation = [{"instance_id": site.issue_id(), **v} for v in site.vegetation]
    props = [p.prop(site.issue_id()) for p in site.placements]
    rows, cols = terrain.dem.shape
    name = "_".join(filter(None, (mode, kind if mode != "forest" else "", biome if not settled else "", str(seed))))
    contract = TileContract(
        tile_id=name,
        seed=seed,
        georef=terrain.georef,
        bounds_xy=Bounds(*terrain.bounds),
        terrain={
            "rows": rows, "cols": cols, "dem_f32": "dem.f32", "albedo_rgbnir_f32": "albedo_rgbnir.f32", "landcover_u8": "landcover.u8",
            "albedo_blend": ALBEDO_BLEND, "default_ground_material": "sierra_soil", "cliff_rock_material": "sierra_granite",
            # Rock is painted in the landcover. Steep banks cut for pads and roads stay earth.
            "cliff_slope_deg": 60,
        },
        ground=GroundContract(
            ground_biome, float(ground_detail_density), "wear.f32", "gravel.f32", "canopy.f32", "burn.f32", rows=rows, cols=cols,
            **{f"{mask}_f32": f"{mask}.f32" for mask in OPTIONAL_MASKS if getattr(site, mask) is not None},
        ),
        atmosphere=site.atmosphere_spec,
        roads=[RoadContract.from_json(road, f"roads[{i}]") for i, road in enumerate(site.roads)],
        waterways=waterways,
        vegetation=vegetation,
        props=props,
        junctions=site.junctions,
        linears=site.linears,
        poles=site.poles,
        power_lines=site.power_lines,
        hydro=site.hydro,
        region=site.region,
    )  # fmt: skip
    summary["totals"] = {
        "props": len(props), "prototypes": len({p.variant.key for p in site.placements}), "roads": len(site.roads), "vegetation": len(vegetation),
    }  # fmt: skip
    summary["assets"] = dict(sorted(Counter(p.variant.asset for p in site.placements).items()))
    return Scene(site, contract.to_json(), summary, ground, contract.files())


def render_scene(
    tile: Path, out: Path, *, width: int = 768, spp: int = 16, views=("orbital", "oblique"), exposure: float | None = None, extra=()
) -> dict[str, Path]:
    """Render a tile with ``sierra_tile``. Orbital views add CIR and NDVI images.

    ``exposure`` fixes the EV of the ground and oblique views, which are metered without it.
    """
    fixed = [] if exposure is None else ["--exposure", exposure]
    native.run("sierra_tile", ["--tile", tile, "--out", out, "--views", ",".join(views), "--width", width, "--height", width,
                               "--spp", spp, *fixed, *extra])  # fmt: skip
    return {p.stem: p for p in sorted(Path(out).glob("*.png"))}
