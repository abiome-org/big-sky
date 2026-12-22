# Big Sky

Coupled C++20 multi-physics simulation engine (`sierra_sim` / `sierra_physics`), procedural 3D geospatial asset system, and Embree 4 + OpenImageDenoise 2 multispectral path tracer.

## Installation

**Requirements:** Linux x86\_64, C++20 compiler (Clang or GCC), CMake >= 3.20, Ninja, Python >= 3.11. A Vulkan 1.3 compute driver (NVIDIA or AMD) is required for GPU wildfire smoke simulation; all other physics, rendering, and tests run on CPU as well.

```sh
# 1. Configure & build C++ engine, plugins, and tests
#    (CMake automatically downloads Embree 4.4.0, OIDN 2.3.3, stb, and pinned
#     Vulkan/glslang/codec headers on first run, or run ./scripts/fetch_deps.sh first.)
cmake -S . -B build -G Ninja
cmake --build build

# 2. Install the Python CLI & Real2Sim tools (editable)
pip install -e ".[dev]"        # or: uv pip install -e ".[dev]"

# 3. Optional: install the native SDK to a prefix
cmake --install build --prefix ~/.local
export SIERRA_PREFIX=~/.local
```

### Running tests

```sh
# C++ test suite (runs on GCC & Clang, NVIDIA, AMD, and headless CPU-only CI;
# set SIERRA_REQUIRE_GPU=1 to fail instead of skipping GPU smoke checks without Vulkan)
ctest --test-dir build --output-on-failure

# Python test suite
uv run --with pytest --with-editable . pytest
```

## Coupled Simulation Engine (`sierra_sim`)

`sierra_sim` (wrapped by `sierra simulate`) is the core simulation and multi-sensor rendering engine, built on `libsierra_physics`:

- **Wildfire:** Rothermel surface/crown spread, slope and fuel moisture response, ballistic firebrand spotting, radiative structure-to-structure ignition, structural timber charring/collapse, and GPU large-eddy smoke and flame simulation.
- **Floods & post-fire debris flows:** 2D shallow-water hydrostatic reconstruction (Lax-Friedrichs flux), sustained channel inflows, open outflow boundaries, building flow obstruction, Herschel-Bulkley debris rheology, and Exner erosion/deposition coupled to prior burn severity.
- **Terrain-coupled storms:** 3D Eulerian airflow over DEM/buildings/canopy (ridge speedup, leeward wakes), orographic rain/snow/hail and drifting snow, structural windthrow, rain puddles, and topography-aware branched lightning.
- **Multi-sensor capture:** Synchronized `orbital`, `oblique`, `street`, and `perspective` frames with RGB, 850 nm CIR/NDVI, LWIR thermal, forward optical/scene flow, raw `.f32` physical fields, and COCO/YOLO datasets.

```sh
# Run a coupled wildfire + orbital/oblique capture on a compiled tile
sierra simulate scenario.json --source ./workspace/tiles/tile_0_0.json --out renders/sim

# Or invoke sierra_sim directly (supports --tile, --asset, or procedural terrain)
./build/sierra_sim --tile ./workspace/tiles/tile_0_0.json --scenario scenario.json --out renders/sim
```

### Smoke, atmosphere, and sensor options

- **GPU smoke (`Vulkan 1.3`):** The finest smoke grid is 1 m, or the finest that fits free GPU memory. Set `smoke_spacing` (in `sierra_sim`) or `smoke_spacing_m` (in tile event configs) for coarser/faster runs, `mixing_height_m` to cap plume rise, and `"smoke": false` / `"generate_plume": false` to disable smoke. `SIERRA_GPU` selects a device by substring (default: GPU with most free memory).
- **Atmosphere & clouds:** Clear-sky Rayleigh/aerosol/ozone/PWV transfer + unbiased Monte Carlo multi-scattering volumetric clouds (cumulus & cirrus). Presets: `alpine`, `rural`, `inversion`, `smoke`, `fog`, `marine`, `cloudy`, `golden`, `legacy`.
- **Haze & color profiles:** `atcor` / `--atcor` sets modelled clear-sky haze removal (default `1` for satellite, or a deterministic range like `0.6..1.0` / `[0.6, 1.0]`). `color_profile` / `--color-profile` selects `natural`, `maxar`, or `maxar-pan`.
- **Dataset labels:** `--dataset` / `"dataset": true` exports COCO/YOLO/semantic/instance masks plus `smoke_optical_depth.png` and per-object mean smoke optical depth (`raw_reflectance` also exports `.f32` reflectance and optical depth).

## Real2Sim Tiles & Event Runners

```sh
sierra init-project ./workspace --bbox -105.279,39.996,-105.273,40.001
sierra ingest ./workspace --sources 3dep,naip,sentinel2,osm
sierra analyze ./workspace
sierra compile ./workspace --tile 0,0

# Render a tile directly or run physics-backed hazard events via sierra_tile
echo '{"kind":"wildfire","ignition_points":[[-280,-140]],"wind_speed_mps":12,"wind_dir_from_deg":250,"elapsed_time_s":240}' > fire.json
./build/sierra_tile --tile ./workspace/tiles/tile_0_0.json --out renders/fire \
  --views orbital --gsd 0.5 --spp 24 --sensor-profile satellite --atcor 1 --event-config fire.json --dataset
```

## Procedural scenes

```sh
sierra procgen --list-presets
sierra procgen --place small_town --seed 42 --out renders/town --weather scattered_cumulus \
  --time-of-day afternoon --render --views street,oblique,orbital --width 720 --spp 24
sierra procgen --mode hybrid --camp-type forward_ops_base --biome montane_conifer --out renders/base
sierra procgen --mode forest --biome redwood_oldgrowth --out renders/redwoods
```

Each invocation with `--out` writes a tile, its rasters and a placement summary. Use `--no-life` to omit people and animals,
`--no-region` for local terrain, or `--ground-detail-density` to scale ground cover. In Python, pass the same
`Region.generate("temperate", 42)` object to `compose_scene` via `region=` and set `region_center=(x, y)` in metres
to place several tiles in one 8 km watershed.

## Procedural Assets, Sculpting, Blender Bridge & Viewer

```sh
# Render a standalone procedural 3D asset (hero/oblique/orbital multispectral)
./build/sierra_render --asset build/assets/ponderosa_pine.so --out renders/pine --spp 32
./build/sierra_render --asset build/assets/ponderosa_pine.so --out renders/orbital \
  --width 144 --height 128 --gsd 0.30 --altitude 617000 --sat-profile \
  --sun-elev 50 --sun-azim 135 --atmo-preset rural --spp 32
```

- **Sparse sculpt layers:** `sierra sculpt SOURCE --layer edit.sierra_sculpt.json --render out.png`
- **Headless Blender round-trip:** `sierra blender roundtrip ponderosa_pine --out work/edit --op '{"op":"stroke","center":[0,0,5],"radius":2.5,"strength":0.9}'`
- **Web viewer:** `sierra view PATH`

## Unified `science` Plugin

Unbiased multi-scattering volumetric clouds, GPU smoke and flames, physics-backed tile hazard events (`wildfire`, `flood`, `storm`, and chained `sequence` runs), wildfire calibration, survey optics, grouping, and residual comparisons are packaged as one standard runtime plugin:

- **C++ plugin:** `plugins/science/science_plugin.cpp` -> `build/plugins/science.so` (auto-discovered, or passed via `--plugin PATH`).
- **Python plugin:** `python/bigsky/plugins/science/` (registers `sierra residual` and `sierra event` commands and optional `analyze` hooks).
- Set `SIERRA_NO_PLUGINS=1` to run core-only with zero plugins loaded.

## License

MIT License — see [LICENSE](LICENSE).
