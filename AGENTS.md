# Big Sky

Big Sky is a C++20 coupled multi-physics simulation (`sierra_sim` / `sierra_physics`), procedural 3D geospatial asset, and Embree 4 + OpenImageDenoise 2 multispectral path tracing engine (MIT licensed).

## Repository layout

- `include/sierra/` — Public C++20 API (`math.hpp`, `rng.hpp`, `material.hpp`, `texture.hpp`, `geometry.hpp`, `geom_ops.hpp`, `ground_gen.hpp`, `structure_gen.hpp`, `contour.hpp`, `mesh_io.hpp`, `sculpt.hpp`, `physics.hpp`, `atmosphere.hpp`, `events.hpp`, `smoke.hpp`, `world.hpp`, `dataset.hpp`, `knowledge.hpp`, `plugin.hpp`, `renderer.hpp`).
- `src/core/` — Spectral material & texture library, geometry ops, terrain/tile compilation, sculpting & mesh I/O, and plugin loader (`LoadedAssetPlugin` + `LoadedPlugin`).
- `src/physics/` — Core coupled multi-physics library (`libsierra_physics.so`): 3D Eulerian air/buoyancy, beams/cables, rigid bodies, shallow-water hydro-erosion/debris-flow, wildfire, and terrain-coupled storms.
- `src/render/` — Lean Embree 4.4.0 + OIDN 2.3.3 path tracer (RGB + 850 nm NIR + thermal, clear-sky atmosphere, AgX tone mapping, `natural`/`maxar`/`maxar-pan` color profiles).
- `src/cli/` — `sierra_sim` (central simulation & multi-sensor capture engine), `sierra_render`, `sierra_sat`, `sierra_tile`, and `sierra_sculpt`.
- `assets_src/` — 475 standalone procedural 3D asset plugins (`build/assets/*.so`) covering structures, vehicles, maritime, rail, aviation, industry, ecology, belongings, and living presence.
- `plugins/science/` — Unified runtime extension plugin (`build/plugins/science.so`) providing unbiased Monte Carlo multi-scattering clouds, GPU Vulkan compute smoke and flames (`smoke/`), and `sierra_physics`-backed tile hazard events (`wildfire`, `flood`, `storm`, `sequence`), via `SIERRA_DEFINE_PLUGIN`.
- `knowledge/` — Plant species (`plants/species_index.json`) and surface materials (`materials/materials_index.json`).
- `python/bigsky/` — Python CLI (`sierra`, including `sierra procgen`), causal 10× procedural world generator (`procgen/` — eroded 8 km regions, fluvial hydrology, street graphs, earthworks, parcels, facade grammar, connected linear/overhead networks, causal dressing, living presence, 20 place presets, 12 wild biomes), Real2Sim ingestion/tile compiler, headless Blender bridge, web viewer (`studio/`), and unified Python `science` plugin (`python/bigsky/plugins/science/`).
- `brand/` — Logo (`logo.svg`, `logo-white.svg` for dark backgrounds and photos) and icon (`icon.svg` from 32 px up, `icon-16.*` below that).

## Core conventions

- **Coordinates:** Right-handed, Z-up, local meters, anchored at `z = 0` with embedded skirts/roots extending below ground. World placement uses `double` and rebases to camera-local `float` before raytracing.
- **Deterministic seeding:** Derive child seeds hierarchically via `Seed::child(tag, index)` and sequence multi-call RNG expressions into explicit statements so GCC and Clang produce identical results.
- **Plugins:** Asset plugins implement `SIERRA_DEFINE_ASSET(...)` (`build/assets/*.so`). Tiles run them on several threads at once, so generate functions must not write to globals or statics. Runtime environment/science extensions implement `SIERRA_DEFINE_PLUGIN(...)` (`build/plugins/science.so`); disable all plugins with `SIERRA_NO_PLUGINS=1`.

## Build & test

- Fetch dependencies (or let CMake auto-fetch with `-DSIERRA_FETCH_DEPS=ON`): `./scripts/fetch_deps.sh`
- Build everything (Clang or GCC): `cmake -S . -B build -G Ninja && cmake --build build`
- Compiles go through a ccache shared by all checkouts on the machine (`scripts/ccache_path.sh`), so a fresh worktree builds from cache. Turn it off with `-DSIERRA_CCACHE=OFF`.
- Build one asset plugin: `./scripts/build_asset.sh assets_src/<name>/<name>.cpp`
- Run C++ tests (supports GPU and CPU-only CI; set `SIERRA_REQUIRE_GPU=1` to require Vulkan): `ctest --test-dir build -j 6 --output-on-failure`
- Run Python tests: `uv run --extra dev pytest -n 8 --dist worksteal`

## Skills

- Asset realism: [.agents/skills/photoreal-asset-craft/SKILL.md](.agents/skills/photoreal-asset-craft/SKILL.md)
- Engine architecture & plugins: [.agents/skills/bigsky-architecture/SKILL.md](.agents/skills/bigsky-architecture/SKILL.md)
- Real2Sim tiles: [.agents/skills/real2sim-ingestion/SKILL.md](.agents/skills/real2sim-ingestion/SKILL.md)
- Sculpting & Blender: [.agents/skills/sculpt-and-blender/SKILL.md](.agents/skills/sculpt-and-blender/SKILL.md)
