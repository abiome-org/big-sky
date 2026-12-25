<p align="center">
  <img src="brand/lockup-hero.jpg" alt="Big Sky" width="100%">
</p>

Coupled multi-physics geospatial simulation engine (`sierra_sim` / `sierra_physics`), 475 standalone procedural 3D asset plugins, and a deterministic Blood 0.0.19 simulation kernel with Embree 4 / OIDN 2 and CUDA / OptiX multispectral path tracing.

## Installation

**Requirements:** Linux x86\_64, C++20 compiler (Clang or GCC), CMake >= 3.20, Ninja, Python >= 3.11. A Vulkan 1.3 compute driver (NVIDIA or AMD) is required for GPU wildfire smoke simulation; all other physics, rendering, and tests run on CPU as well.

```sh
# 1. Configure & build C++ engine, plugins, and tests
#    (CMake automatically downloads Embree 4.4.0, OIDN 2.3.3, stb, and pinned
#     miniz/Vulkan/glslang/codec sources on first run, or run ./scripts/fetch_deps.sh first. It compiles through ccache,
#     fetching one if none is installed; -DSIERRA_CCACHE=OFF turns that off.)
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
ctest --test-dir build -j 6 --output-on-failure

# Python test suite
uv run --extra dev pytest -n 8
```

## Coupled Simulation Engine (`sierra_sim`)

<p align="center">
  <img src="brand/banner-simulation.jpg" alt="Wildfire with GPU smoke and flames, LWIR thermal, riverine flood, and winter blizzard simulations" width="100%">
</p>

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
- **GPU denoising:** `--gpu-denoise` (`"gpu_denoise": true` in a `sierra_sim` scenario) denoises on an NVIDIA GPU instead of the CPU. It pays off for large frames at few samples or on few CPU cores, and takes about 3 GB of GPU memory at 4096×4096. The pixels differ slightly from the CPU's, by a level or two in RGB, so use one or the other throughout a dataset. Without a suitable GPU the render stops with an error.
- **Dataset labels:** `--dataset` / `"dataset": true` exports COCO/YOLO/semantic/instance masks plus `smoke_optical_depth.png` and per-object mean smoke optical depth (`raw_reflectance` also exports `.f32` reflectance and optical depth).

## Real2Sim Tiles & Event Runners

<p align="center">
  <img src="brand/banner-multispectral.jpg" alt="Synchronized orbital RGB, 850 nm color-infrared, NDVI, and LWIR thermal capture of an active wildfire" width="100%">
</p>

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

<p align="center">
  <img src="brand/banner-procgen.jpg" alt="Procedural coastal fishing marina, old-growth redwood forest, and harbour quay scenes" width="100%">
</p>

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

<p align="center">
  <img src="brand/banner-assets.jpg" alt="Standalone procedural 3D assets: A-frame cabin, diesel-electric locomotive, stone lighthouse, and moored sailboat" width="100%">
</p>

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

## Blood Simulation Kernel & CUDA / OptiX Backend

The Blood 0.0.19 workspace (`workspace.blood`, packages under `pkg/`) implements a memory-safe, deterministic simulation kernel with C11 interoperability bridges (`c_bridge/`) and an optional CUDA / OptiX hardware ray-tracing backend (`cuda/`):

- **Core, World & Physics (`pkg/core`, `pkg/world`, `pkg/physics`):** Double-precision WGS84/ECEF-ENU geodesy with floating-origin rebasing, 16-band multispectral & Planck thermal radiometry, 12-band material engine, causal surface weathering and DEM earthworks, orbital/flight/racing dynamics, Eulerian air, shallow-water hydro-erosion, wildfire, wind sway, and ray-time motion blur.
- **Atmosphere & Optics (`pkg/atmo`, `pkg/optics`):** Spherical-shell radiative transfer, multi-scattering Perlin-Worley clouds, cascaded drifting cloud shadow maps, valley mist, wildfire smoke plumes, 80 km curved mountain horizons, wave-optics camera & orbital pushbroom TDI simulation, LiDAR, DVS, and SAR.
- **Kernel Runtime & Targets (`pkg/kernel`, `python/bigsky/kernel.py`):** Native `bigsky` CLI (`render-sierra`, `render-tile`, `--gpu`, `--ultra`), zero-copy C-ABI shared library (`libbigsky.so` + `bigsky.h`), zero-import WebAssembly build (`bigsky.wasm`), and Python ctypes bindings. See [docs/ARCHITECTURE_KERNEL.md](docs/ARCHITECTURE_KERNEL.md) for the full architecture specification.

```sh
# Typecheck, test, and build the Blood CLI
blood check && blood test --all-reaching --release
blood build --release -o build/bigsky pkg/kernel

# Build C11 bridges and optional CUDA / OptiX backend
bash c_bridge/build_bridge.sh
bash c_bridge/build_scene_bridge.sh
bash cuda/build_cuda.sh

# Render a compiled tile on GPU with extended realism & wave-optics camera
./build/bigsky render-tile --tile ./workspace/tiles/tile_0_0.json \
  --views orbital,oblique,street --width 1280 --height 720 --spp 64 --ultra --out renders/tile
```

## Brand

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="brand/logo-white.svg">
    <source media="(prefers-color-scheme: light)" srcset="brand/logo.svg">
    <img src="brand/logo.svg" alt="Big Sky stacked logo" width="220">
  </picture>
</p>

| Asset | Light | Dark / Photo | Usage |
| --- | --- | --- | --- |
| Horizontal lockup | [`brand/lockup-horizontal.svg`](brand/lockup-horizontal.svg) | [`brand/lockup-horizontal-dark.svg`](brand/lockup-horizontal-dark.svg) | Headers, navigation bars, docs |
| Stacked logo | [`brand/logo.svg`](brand/logo.svg) | [`brand/logo-white.svg`](brand/logo-white.svg) | Covers, posters, photography overlays |
| Wordmark | [`brand/wordmark.svg`](brand/wordmark.svg) | [`brand/wordmark-white.svg`](brand/wordmark-white.svg) | Footers, compact typography |
| Hero banner | — | [`brand/lockup-hero.jpg`](brand/lockup-hero.jpg) | Repository hero / social preview |
| App icon | [`brand/icon.svg`](brand/icon.svg) | [`brand/icon-16.svg`](brand/icon-16.svg) / [`brand/icon-16.png`](brand/icon-16.png) | 32 px+ icons and 16 px favicons |

## License

MIT License — see [LICENSE](LICENSE).
