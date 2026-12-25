# Big Sky

Big Sky is a C++20 coupled multi-physics simulation (`sierra_sim` / `sierra_physics`), procedural 3D geospatial asset, Embree 4 + OpenImageDenoise 2 multispectral path tracing engine, and deterministic Blood 0.0.19 simulation kernel with optional CUDA / OptiX hardware ray tracing (MIT licensed).

## Repository layout

- `include/sierra/` — Public C++20 API (`math.hpp`, `rng.hpp`, `material.hpp`, `texture.hpp`, `geometry.hpp`, `geom_ops.hpp`, `ground_gen.hpp`, `structure_gen.hpp`, `contour.hpp`, `mesh_io.hpp`, `sculpt.hpp`, `physics.hpp`, `atmosphere.hpp`, `events.hpp`, `smoke.hpp`, `world.hpp`, `dataset.hpp`, `knowledge.hpp`, `plugin.hpp`, `renderer.hpp`).
- `src/core/` — Spectral material & texture library, geometry ops, terrain/tile compilation, sculpting & mesh I/O, and plugin loader (`LoadedAssetPlugin` + `LoadedPlugin`).
- `src/physics/` — Core coupled multi-physics library (`libsierra_physics.so`): 3D Eulerian air/buoyancy, beams/cables, rigid bodies, shallow-water hydro-erosion/debris-flow, wildfire, and terrain-coupled storms.
- `src/render/` — Lean Embree 4.4.0 + OIDN 2.3.3 path tracer (RGB + 850 nm NIR + thermal, clear-sky atmosphere, AgX tone mapping, `natural`/`maxar`/`maxar-pan` color profiles).
- `src/cli/` — `sierra_sim` (central simulation & multi-sensor capture engine), `sierra_render`, `sierra_sat`, `sierra_tile`, and `sierra_sculpt`.
- `assets_src/` — 475 standalone procedural 3D asset plugins (`build/assets/*.so`) covering structures, vehicles, maritime, rail, aviation, industry, ecology, belongings, and living presence.
- `plugins/science/` — Unified runtime extension plugin (`build/plugins/science.so`) providing unbiased Monte Carlo multi-scattering clouds, GPU Vulkan compute smoke and flames (`smoke/`), and `sierra_physics`-backed tile hazard events (`wildfire`, `flood`, `storm`, `sequence`), via `SIERRA_DEFINE_PLUGIN`.
- `knowledge/` — Plant species (`plants/species_index.json`) and surface materials (`materials/materials_index.json`).
- `python/bigsky/` — Python CLI (`sierra`, including `sierra procgen`), causal 10× procedural world generator (`procgen/` — eroded 8 km regions, fluvial hydrology, street graphs, earthworks, parcels, facade grammar, connected linear/overhead networks, causal dressing, living presence, 20 place presets, 12 wild biomes), Real2Sim ingestion/tile compiler, headless Blender bridge, web viewer (`studio/`), Blood kernel ctypes bindings (`kernel.py`), and unified Python `science` plugin (`plugins/science/`).
- `pkg/` — Blood 0.0.19 kernel workspace (`workspace.blood`): `core`, `world`, `atmo`, `physics`, `optics`, `kernel`, and `verify_suite`.
- `c_bridge/` — C11 ABI bridges (`build_bridge.sh`, `build_scene_bridge.sh`) exposing compiled C++ assets, `knowledge/`, and Embree/OIDN to the Blood kernel.
- `cuda/` — Optional CUDA / OptiX hardware ray-tracing backend (`build_cuda.sh`).
- `docs/ARCHITECTURE_KERNEL.md` — Full Blood simulation kernel architecture specification.
- `brand/` — Logos, lockups, wordmarks, icons, and README hero/section banners (see Brand assets below).

## Core conventions

- **Coordinates:** Right-handed, Z-up, local meters, anchored at `z = 0` with embedded skirts/roots extending below ground. World placement uses `double` and rebases to camera-local `float` before raytracing.
- **Deterministic seeding:** Derive child seeds hierarchically via `Seed::child(tag, index)` and sequence multi-call RNG expressions into explicit statements so GCC and Clang produce identical results.
- **Plugins:** Asset plugins implement `SIERRA_DEFINE_ASSET(...)` (`build/assets/*.so`). Tiles run them on several threads at once, so generate functions must not write to globals or statics. Runtime environment/science extensions implement `SIERRA_DEFINE_PLUGIN(...)` (`build/plugins/science.so`); auto-discovered or passed via `--plugin PATH`. Disable all plugins with `SIERRA_NO_PLUGINS=1`.
- **Python `science` plugin:** `python/bigsky/plugins/science/` registers `sierra residual` and `sierra event` commands plus optional `analyze` hooks (wildfire calibration, survey optics, grouping, residual comparisons).

## Build & test

- **Requirements:** Linux x86_64, C++20 compiler (Clang or GCC), CMake >= 3.20, Ninja, Python >= 3.11. A Vulkan 1.3 compute driver (NVIDIA or AMD) is required for GPU wildfire smoke; all other physics, rendering, and tests run on CPU.
- **Dependencies:** CMake auto-downloads Embree 4.4.0, OIDN 2.3.3, stb, and pinned miniz/Vulkan/glslang/codec sources when missing (`SIERRA_FETCH_DEPS` defaults to `ON`, and worktrees reuse the main checkout's `third_party/`). Run manually with `./scripts/fetch_deps.sh` or override via `-DSIERRA_THIRD_PARTY_DIR=...`.
- **Build everything (Clang or GCC):** `cmake -S . -B build -G Ninja && cmake --build build`
- **Shared compile cache:** Compiles go through a ccache shared by all checkouts on the machine (`scripts/ccache_path.sh`), fetching one if none is installed. Turn it off with `-DSIERRA_CCACHE=OFF`.
- **Build one asset plugin:** `./scripts/build_asset.sh assets_src/<name>/<name>.cpp`
- **Install Python CLI & Real2Sim tools (editable):** `pip install -e ".[dev]"` (or `uv pip install -e ".[dev]"`)
- **Install native SDK to a prefix:** `cmake --install build --prefix ~/.local && export SIERRA_PREFIX=~/.local`
- **C++ test suite:** `ctest --test-dir build -j 6 --output-on-failure` (GCC & Clang, NVIDIA, AMD, headless CPU-only CI; set `SIERRA_REQUIRE_GPU=1` to fail instead of skipping GPU smoke checks without Vulkan).
- **Python test suite:** `uv run --extra dev pytest -n 8 --dist worksteal`

## Coupled simulation & rendering (`sierra_sim` / `sierra_tile`)

- **Wildfire:** Rothermel surface/crown spread, slope and fuel moisture response, ballistic firebrand spotting, radiative structure-to-structure ignition, structural timber charring/collapse, and GPU large-eddy smoke and flame simulation.
- **Floods & post-fire debris flows:** 2D shallow-water hydrostatic reconstruction (Lax-Friedrichs flux), sustained channel inflows, open outflow boundaries, building flow obstruction, Herschel-Bulkley debris rheology, and Exner erosion/deposition coupled to prior burn severity.
- **Terrain-coupled storms:** 3D Eulerian airflow over DEM/buildings/canopy (ridge speedup, leeward wakes), orographic rain/snow/hail and drifting snow, structural windthrow, rain puddles, and topography-aware branched lightning.
- **Multi-sensor capture:** Synchronized `orbital`, `oblique`, `street`, and `perspective` frames with RGB, 850 nm CIR/NDVI, LWIR thermal, forward optical/scene flow, raw `.f32` physical fields, and COCO/YOLO datasets.
- **Direct invocation:** `./build/sierra_sim --tile ./workspace/tiles/tile_0_0.json --scenario scenario.json --out renders/sim` (also supports `--asset` or procedural terrain); Python wrapper is `sierra simulate scenario.json --source ./workspace/tiles/tile_0_0.json --out renders/sim`.
- **GPU smoke (`Vulkan 1.3`):** Finest smoke grid is 1 m, or the finest fitting free GPU memory. Configure via `smoke_spacing` (`sierra_sim`) or `smoke_spacing_m` (tile event configs), `mixing_height_m` to cap plume rise, and `"smoke": false` / `"generate_plume": false` to disable. Set `SIERRA_GPU` to select a device by substring (default: GPU with most free memory).
- **Atmosphere & clouds:** Clear-sky Rayleigh/aerosol/ozone/PWV transfer + unbiased Monte Carlo multi-scattering volumetric clouds (cumulus & cirrus). Presets: `alpine`, `rural`, `inversion`, `smoke`, `fog`, `marine`, `cloudy`, `golden`, `legacy`.
- **Haze & color profiles:** `atcor` / `--atcor` sets modelled clear-sky haze removal (default `1` for satellite, or a deterministic range like `0.6..1.0` / `[0.6, 1.0]`). `color_profile` / `--color-profile` selects `natural`, `maxar`, or `maxar-pan`.
- **GPU denoising:** `--gpu-denoise` (`"gpu_denoise": true` in a `sierra_sim` scenario) denoises on an NVIDIA GPU instead of the CPU. It pays off for large frames at few samples or on few CPU cores, and takes about 3 GB of GPU memory at 4096×4096. The pixels differ slightly from the CPU's, by a level or two in RGB, so use one or the other throughout a dataset. Without a suitable GPU the render stops with an error.
- **Dataset labels & reflectance:** `--dataset` / `"dataset": true` exports COCO/YOLO/semantic/instance masks plus `smoke_optical_depth.png` and per-object mean smoke optical depth. `raw_reflectance` also exports `.f32` reflectance and optical depth.

## CLI workflows

- **Real2Sim tiles:** `sierra init-project ./workspace --bbox -105.279,39.996,-105.273,40.001`, `sierra ingest ./workspace --sources 3dep,naip,sentinel2,osm`, `sierra analyze ./workspace`, `sierra compile ./workspace --tile 0,0`.
- **Tile hazard events:** `./build/sierra_tile --tile ./workspace/tiles/tile_0_0.json --out renders/fire --views orbital --gsd 0.5 --spp 24 --sensor-profile satellite --atcor 1 --event-config fire.json --dataset` (example config: `{"kind":"wildfire","ignition_points":[[-280,-140]],"wind_speed_mps":12,"wind_dir_from_deg":250,"elapsed_time_s":240}`).
- **Procedural scenes:** `sierra procgen --list-presets`; `--place <preset>`, `--mode hybrid --camp-type <name> --biome <name>`, `--mode forest --biome <name>`. Each run with `--out` writes a tile, rasters, and a placement summary.
- **Procgen options & Python API:** `--no-life` omits people and animals, `--no-region` uses local terrain, `--ground-detail-density` scales ground cover. In Python, pass a shared `Region.generate("temperate", 42)` via `region=` to `compose_scene` with `region_center=(x, y)` in metres to place multiple tiles in one 8 km watershed.
- **Standalone asset render:** `./build/sierra_render --asset build/assets/ponderosa_pine.so --out renders/pine --spp 32` (orbital example: `--width 144 --height 128 --gsd 0.30 --altitude 617000 --sat-profile --sun-elev 50 --sun-azim 135 --atmo-preset rural --spp 32`).
- **Sculpting, Blender & viewer:** `sierra sculpt SOURCE --layer edit.sierra_sculpt.json --render out.png`; `sierra blender roundtrip ponderosa_pine --out work/edit --op '{"op":"stroke","center":[0,0,5],"radius":2.5,"strength":0.9}'`; `sierra view PATH`.

## Blood kernel & CUDA / OptiX backend

- **Core, world & physics (`pkg/core`, `pkg/world`, `pkg/physics`):** Double-precision WGS84/ECEF-ENU geodesy with floating-origin rebasing, 16-band multispectral & Planck thermal radiometry, 12-band material engine, causal surface weathering and DEM earthworks, orbital/flight/racing dynamics, Eulerian air, shallow-water hydro-erosion, wildfire, wind sway, and ray-time motion blur.
- **Atmosphere & optics (`pkg/atmo`, `pkg/optics`):** Spherical-shell radiative transfer, multi-scattering Perlin-Worley clouds, cascaded drifting cloud shadow maps, valley mist, wildfire smoke plumes, 80 km curved mountain horizons, wave-optics camera & orbital pushbroom TDI simulation, LiDAR, DVS, and SAR.
- **Runtime & targets (`pkg/kernel`, `python/bigsky/kernel.py`):** Native `bigsky` CLI (`render-sierra`, `render-tile`, `--gpu`, `--ultra`), zero-copy C-ABI shared library (`libbigsky.so` + `bigsky.h`), zero-import WebAssembly build (`bigsky.wasm`), and Python ctypes bindings.
- **Build & test:** `blood check && blood test --all-reaching --release`; `blood build --release -o build/bigsky pkg/kernel`; `bash c_bridge/build_bridge.sh`; `bash c_bridge/build_scene_bridge.sh`; `bash cuda/build_cuda.sh`.
- **Example GPU tile render:** `./build/bigsky render-tile --tile ./workspace/tiles/tile_0_0.json --views orbital,oblique,street --width 1280 --height 720 --spp 64 --ultra --out renders/tile`.

## Brand assets

- **Horizontal lockup:** `brand/lockup-horizontal.svg` (light), `brand/lockup-horizontal-dark.svg` (dark/photo) — headers, navigation bars, docs.
- **Stacked logo:** `brand/logo.svg` (light), `brand/logo-white.svg` (dark/photo) — covers, posters, photography overlays.
- **Wordmark:** `brand/wordmark.svg` (light), `brand/wordmark-white.svg` (dark/photo) — footers, compact typography.
- **Hero & section banners:** `brand/lockup-hero.jpg` (hero / social preview), `brand/banner-simulation.jpg`, `brand/banner-multispectral.jpg`, `brand/banner-procgen.jpg`, `brand/banner-assets.jpg`.
- **App icon:** `brand/icon.svg` (32 px+), `brand/icon-16.svg` / `brand/icon-16.png` (16 px favicons).

## Skills

- Asset realism: [.agents/skills/photoreal-asset-craft/SKILL.md](.agents/skills/photoreal-asset-craft/SKILL.md)
- Engine architecture & plugins: [.agents/skills/bigsky-architecture/SKILL.md](.agents/skills/bigsky-architecture/SKILL.md)
- Real2Sim tiles: [.agents/skills/real2sim-ingestion/SKILL.md](.agents/skills/real2sim-ingestion/SKILL.md)
- Sculpting & Blender: [.agents/skills/sculpt-and-blender/SKILL.md](.agents/skills/sculpt-and-blender/SKILL.md)
