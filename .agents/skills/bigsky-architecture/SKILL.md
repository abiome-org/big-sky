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

## Coupled Multi-Physics Engine (`include/sierra/physics.hpp`, `src/physics/`, `src/cli/sierra_sim.cpp`)

- `PhysicsWorld` couples five solvers on a shared DEM/scene domain:
  - `EulerianFluid3D`: 3D incompressible buoyancy/wind solver with terrain/building solids and volumetric canopy drag.
  - `HydroErosionSolver`: Parallel 2D hydrostatic-reconstruction shallow-water solver with open outflow boundaries, sustained channel `inflows`, Herschel-Bulkley debris-flow rheology, Exner erosion/deposition coupled to burn severity, orographic precipitation, and wind-driven snow drift.
  - `ThermalFireSolver`: Rothermel surface/crown spread, slope and fine/live fuel moisture response, ballistic firebrand spotting, radiative building-to-building ignition, timber charring, and `SmokeFire` release recording (both with 3D air and fast surface-only sweeps).
  - `StructuralSolver` & `RigidBodySolver`: Cantilever beam trees, catenary conductors, MOR fracture, building collapse debris, and Embree-backed rigid-body collisions.
  - Terrain-coupled storms (`StormConfig`): 3D airflow over topography/buildings/canopy, gust cycles, orographic rain/snow/hail, windthrow, puddles, and elevation/structure-biased branched `LightningBolt` generation.
- `sierra_sim` drives `PhysicsWorld` end-to-end for multi-frame multi-sensor capture (`orbital`, `oblique`, `street`, `perspective`, thermal, CIR, optical flow, COCO/YOLO datasets, and `.f32` physical fields).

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
