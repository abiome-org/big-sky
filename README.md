<p align="center">
  <img src="brand/lockup-hero.jpg" alt="Big Sky" width="100%">
</p>

Big Sky is an extremely extendable geospatial kernel for modeling real places, generating synthetic ones, and rendering physically grounded images of both. One open-source core ties together terrain ingestion, procedural world generation, coupled physics, and multispectral path tracing around shared double-precision coordinates, spectral materials, and small plugin interfaces. Everything from individual trees and buildings to clouds, GPU wildfire smoke, and hazard events plugs in separately, so you can build on, swap out, or turn off pieces without touching the engine underneath.

Fires, floods, post-fire debris flows, and storms all run in the same physics engine, on the same terrain, buildings, and air. A wildfire leaves a burn scar that changes how a later storm floods and erodes the slope. Buildings block water and wind, ignite from nearby heat, and char or collapse under load, while smoke and flames rise through the same moving air you render.

<p align="center">
  <img src="brand/banner-simulation.jpg" alt="Wildfire with GPU smoke and flames, LWIR thermal, riverine flood, and winter blizzard simulations" width="100%">
</p>

You can capture any scene from space, from an oblique angle in the air, or from ground level in the same run. On CPU, Embree 4 and OpenImageDenoise 2 render RGB alongside 850 nm color-infrared, NDVI, and thermal channels, plus optical flow, raw physical fields, and COCO/YOLO labels. Clear-sky radiative transfer is built in, with optional volumetric clouds.

<p align="center">
  <img src="brand/banner-multispectral.jpg" alt="Synchronized orbital RGB, 850 nm color-infrared, NDVI, and LWIR thermal capture of an active wildfire" width="100%">
</p>

Big Sky can start with an actual place on Earth or generate one from a seed. Give it a bounding box and it pulls in public elevation, aerial photos, Sentinel-2 imagery, and OpenStreetMap data to compile a tile. Or generate an eroded 8 km watershed with rivers, roads, parcels, buildings, utilities, vegetation, and optional people and animals.

<p align="center">
  <img src="brand/banner-procgen.jpg" alt="Procedural coastal fishing marina, old-growth redwood forest, and harbour quay scenes" width="100%">
</p>

There are 475 standalone procedural 3D assets to populate those worlds: ponderosa pines, A-frame cabins, diesel-electric locomotives, lighthouses, sailboats moored at docks, and plenty more. Each one compiles as its own plugin, so you can render it by itself, scatter copies across a tile, edit it with non-destructive sculpt layers, round-trip it through headless Blender, or open it in the built-in browser viewer.

<p align="center">
  <img src="brand/banner-assets.jpg" alt="Standalone procedural 3D assets: A-frame cabin, diesel-electric locomotive, stone lighthouse, and moored sailboat" width="100%">
</p>

Clouds, GPU wildfire smoke, and tile hazard events all live in a single runtime `science` plugin, which you can replace with your own code or turn off via an environment variable. Alongside the C++ engine, the repo includes a deterministic simulation kernel written in Blood. It reuses all 475 assets through C11 bridges, adds 16-band multispectral radiometry and wave-optics cameras, and can offload ray tracing to CUDA and OptiX. Details on the codebase layout, flags, plugin APIs, and build options live in [AGENTS.md](AGENTS.md), and the Blood kernel spec is in [docs/ARCHITECTURE_KERNEL.md](docs/ARCHITECTURE_KERNEL.md).

## Setup

Big Sky builds on Linux x86_64 with a C++20 compiler (Clang or GCC), CMake 3.20+, Ninja, and Python 3.11+. Everything runs on CPU; if you want GPU wildfire smoke, you will also need a Vulkan 1.3 compute driver (NVIDIA or AMD). CMake automatically downloads Embree, OpenImageDenoise, stb, and the pinned miniz/Vulkan/glslang/codec sources on the first configure.

```sh
cmake -S . -B build -G Ninja
cmake --build build
pip install -e ".[dev]"   # or: uv pip install -e ".[dev]"
```

Once built, the fastest way to see something render is a single asset or a procedural town:

```sh
# Render a standalone procedural asset
./build/sierra_render --asset build/assets/ponderosa_pine.so --out renders/pine --spp 32

# Generate and render a small procedural town across three views
sierra procgen --place small_town --seed 42 --out renders/town \
  --weather scattered_cumulus --time-of-day afternoon \
  --render --views street,oblique,orbital --width 720 --spp 24

# Open outputs in the local web viewer
sierra view renders/town
```

To work from real-world data instead, initialize a project, ingest public layers, compile a tile, and run a scenario against it:

```sh
sierra init-project ./workspace --bbox -105.279,39.996,-105.273,40.001
sierra ingest ./workspace --sources 3dep,naip,sentinel2,osm
sierra analyze ./workspace
sierra compile ./workspace --tile 0,0
sierra simulate scenario.json --source ./workspace/tiles/tile_0_0.json --out renders/sim
```

To query SoilGrids 2.0 soil traits at native 250 m support for a location in a workspace, ingest them (pass `--soil-dir DIR` for offline upstream GeoTIFFs/VRTs) and ask for the profile:

```sh
sierra ingest ./workspace --sources soilgrids
sierra soil ./workspace --lon -105.1024 --lat 39.1006
```

The profile reports depth-resolved water retention at 33 and 1500 kPa and clay with units, raw values, cell centre and attribution; it is a static soil prediction, not current soil water or live fuel moisture.

You can run the test suites with `ctest --test-dir build -j 6 --output-on-failure` and `uv run --extra dev pytest -n 8 --dist worksteal`. Optional SDK installation, Blood kernel builds, CUDA/OptiX setup, CLI flags, environment variables, and plugin conventions are all documented in [AGENTS.md](AGENTS.md).

## License

MIT License — see [LICENSE](LICENSE).
