---
name: bigsky-architecture
description: Technical architecture of Big Sky's C++20 coupled physics engine, procedural asset system, spectral materials, path tracer, and standard plugin interface.
---

# Big Sky Architecture

Big Sky is built around a lean C++20 geometry/material core (`libsierra_core.so`), a first-class coupled multi-physics engine (`libsierra_physics.so` + `sierra_sim`), a native Embree 4 + OIDN path tracer (`libsierra_render.a`), and standalone `.so` plugins.

## Core primitives (`include/sierra/geometry.hpp`)

- `TubeGraph` — Connected branch/root/beam skeletons meshed via `geom_ops::mesh_tube_graph`.
- `Mesh` — Indexed triangles with normals, UVs, tangents, per-vertex weathering `SurfaceAttrs`, `MaterialId`, and `PartId`.
- `CurveSet` — Native Embree curves (`FlatLinear` / `RoundBSpline`) for needles, grass, twigs, and wires.
- `CutoutVolume` — Negative/grading volumes for foundation pads, channels, and culvert barrels.
- `InstanceGroup` — Two-level Embree instancing with compact per-instance `InstanceState`.

## Houses, shacks and tents (`include/sierra/structure_gen.hpp`)

`sierra::structgen` holds the shared parameters, materials, walls, openings, roofs, roof clutter and site work. The header opens with a complete plugin. Build new small structures on it rather than on private copies of these helpers.

- Read parameters with `StructureParams::from_asset_params(params, defaults, limits)`, so every plugin answers to the same names (including façade grammar knobs: `door_position`, `window_bay_count`, `sheet_mix`, `awning`, `shopfront`, `sign_text`, `exterior_stair`, `party_left`/`party_right`, `condition`, `wealth`, and ≥0.45 m buried foundations).
- `wall_r/g/b`, `roof_r/g/b` and `trim_r/g/b` multiply the preset colour and leave 850 nm reflectance alone. They are not absolute colours.
- `roof_*` clutter knobs run from 0 to 1. At 0 nothing is emitted.
- `site_context` scales the surrounding yard. Tiles that supply their own ground should pass 0.

## Tile props (`props` in tile JSON, `src/core/tile_props.cpp`)

`instance_id`, `plugin`, `x` and `y` are required. Props with the same plugin, seed, `params`, `env` and `preserve_parts` share one model, so a large camp should draw from a small set of variants.

| Field | Default | Effect |
| --- | --- | --- |
| `yaw_deg`, `scale`, `z_offset_m` | 0, 1, 0 | Placement. Vehicles default to a 0.024 m lift |
| `variant` | 0 | Picks a repeatable seed, and the preset of a `suburban_vehicle` |
| `seed` | from `plugin` and `variant` | Explicit uint64 seed |
| `params` | none | Numbers, booleans (as 0 or 1) and strings passed to the plugin. They override vehicle presets |
| `env` | `EnvState` defaults | `age`, `moisture`, `weathering`, `burn_severity`, `wind_damage`, `snow_depth`, `season`, each 0 to 1 |
| `align_to_slope` | true | False stands the prop plumb, turned by yaw only |
| `grade_pad` | false | Levels the DEM under the model's bounds at the height of (`x`, `y`) and blends it into natural cut/fill banks |
| `pad_radius_m` | none | Levels a disc instead, and implies `grade_pad` |
| `own_ground` | false | Keeps an asset's carried ground/paving plates; default `false` strips carried ground so props seat directly on the tile terrain |
| `seat` | auto | Slope-seating depth (`none` / `auto` / metres) sinking trunks, rocks, and footings cleanly into sloped ground |
| `preserve_parts` | false | Labels faces with the plugin's own semantic classes, mapped to the tile classes, instead of one class for the whole prop |

## World tile blocks (`src/core/tile_*.cpp`)

Tile compilation is split across `tile_terrain.cpp`, `tile_props.cpp`, `tile_roads.cpp`, `tile_water.cpp`, `tile_ground.cpp`, `tile_linears.cpp`, and `tile_region.cpp`:

- **`region`** (`tile_region.cpp`): Multi-level 4–8 km horizon backdrop stitched to the tile border (`0 open edges`), with regional water, through-roads, hamlets, and 4-LOD distant forests.
- **`hydro`** (`tile_water.cpp`): Continuous 0.25 m refractive water sheets with flow vectors, translucent lacy foam, depth turbidity, submerged cobble beds, and capillary bank moisture.
- **`roads` & `junctions`** (`tile_roads.cpp`): Paved (`asphalt_weathered`) and unsealed (`surface: "ground"`) roadways with flared junctions, bridges, culverts, and fords.
- **`linears` & `power_lines`** (`tile_linears.cpp`, `utilities.cpp`): 20 continuous ground linear kinds (walls, fences, 3D HESCO bastions, monotonic drains, pipes, barriers) plus 8 overhead kinds (power/telecom spans, service drops, cloth-simulated clotheslines) and detailed pole fittings.
- **`ground`** (`tile_ground.cpp`, `ground_gen.cpp`): Procedural 3D geometric ground substrate & 7-stratum understory (grasses, ferns, shrubs, saplings, twigs, leaf drifts, embedded stones) driven by biome and cover/wear/moisture/gravel masks.

## Coupled Multi-Physics Engine (`include/sierra/physics.hpp`, `src/physics/`, `src/cli/sierra_sim.cpp`)

- `PhysicsWorld` couples five solvers on a shared DEM/scene domain:
  - `EulerianFluid3D`: 3D incompressible buoyancy/wind solver with terrain/building solids and volumetric canopy drag.
  - `HydroErosionSolver`: Parallel 2D hydrostatic-reconstruction shallow-water solver with open outflow boundaries, sustained channel `inflows`, Herschel-Bulkley debris-flow rheology, Exner erosion/deposition coupled to burn severity, orographic precipitation, and wind-driven snow drift.
  - `ThermalFireSolver`: Rothermel surface/crown spread, slope and fine/live fuel moisture response, ballistic firebrand spotting, radiative building-to-building ignition, timber charring, and `SmokeFire` release recording (both with 3D air and fast surface-only sweeps).
  - `StructuralSolver` & `RigidBodySolver`: Cantilever beam trees, catenary conductors, MOR fracture, building collapse debris, and Embree-backed rigid-body collisions.
  - Terrain-coupled storms (`StormConfig`): 3D airflow over topography/buildings/canopy, gust cycles, orographic rain/snow/hail, windthrow, puddles, and elevation/structure-biased branched `LightningBolt` generation.
- `sierra_sim` drives `PhysicsWorld` end-to-end for multi-frame multi-sensor capture (`orbital`, `oblique`, `street`, `perspective`, thermal, CIR, optical flow, COCO/YOLO datasets, and `.f32` physical fields). To sweep scenarios over one tile, pass a `native.SimBatch` to each `native.simulate` call (or use `sierra_sim --batch`): runs that render nothing then share one compiled tile.

## Materials & rendering (`src/core/`, `src/render/`)

- Materials store 12-band reflectance/transmittance projected into linear sRGB + 850 nm NIR for path tracing.
- `sierra_render` / `sierra_tile` / `sierra_sim` trace unidirectional RGB + NIR + optional thermal paths with NEE, MIS, GGX microfacet + translucent foliage BSDFs, clear-sky Rayleigh/aerosol/fog atmosphere (with altitude-split cloud compositing), OIDN CPU denoising, AgX tone mapping, and `natural`/`maxar`/`maxar-pan` orbital color profiles.
- `sierra_sculpt_lib` adds non-destructive `.sierra_sculpt.json` layers, GLB/OBJ/PLY I/O, and PBR textures.

## Smoke & Clouds (`include/sierra/smoke.hpp`, `plugins/science/`)

- **Clouds (`science_plugin.cpp`):** Pre-baked periodic 3D cumulus density + solar transmittance + exact convex-hull macro-grid majorant, plus 2D ice cirrus. Uses unbiased DDA ratio tracking for continuous transmittance and Woodcock delta tracking multi-scattering walks (up to 128 bounces with NEE, exact Mie dual-HG / ice-crystal phase importance sampling, clear-sky top escape, Lambertian ground-bounce bottom escape, directional `cloud_direct`, and density-gradient `cloud_guide` normals).
- **Smoke (`plugins/science/smoke/`):** `ThermalFireSolver::record` produces `SmokeFire`. `Solver` (`plume.cpp`) runs a low-Mach GPU Vulkan 1.3 LES on nested grids, and `Plume` (`light.cpp`) path traces RGB + 850 nm smoke composited via `SmokeLayer` (`src/render/smoke.hpp`). `smoke_available()` probes Vulkan 1.3 cleanly for CPU-only CI environments.

## Standard plugin system (`include/sierra/plugin.hpp`)

- **Asset plugins (`assets_src/`):** Export `SIERRA_DEFINE_ASSET(...)` and compile to `build/assets/<name>.so` via `scripts/build_asset.sh`.
- **Runtime extension plugins (`plugins/science/`):** Export `SIERRA_DEFINE_PLUGIN(...)` returning a `PluginVTable` with hooks for volumetric clouds, GPU smoke (`smoke_available`, `create_smoke`), and `PhysicsWorld`-backed tile hazard events (`wildfire`, `flood`, `storm`, `sequence`) with strict JSON key validation. Auto-discovered from `build/plugins/science.so` or loaded via `--plugin`.
- **Python plugins (`python/bigsky/plugins/`):** Plain objects with `register_cli(commands)`, `pre_analyze(...)`, and `post_analyze(...)`. Set `SIERRA_NO_PLUGINS=1` to run core-only.
