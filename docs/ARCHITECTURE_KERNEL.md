# BigSky Blood Simulation Kernel — Architecture Specification

> **Status:** Architecture specification for the BigSky Simulation Kernel (`Blood 0.0.19` + optional NVIDIA CUDA / OptiX RT backend + C11 Sierra asset & scene bridges).

---

## 1. Executive Summary & Design Goals

The **BigSky Blood Simulation Kernel** unifies planetary-to-millimeter procedural world synthesis, coupled multi-domain physics (orbital astrodynamics, 6-DoF flight, multibody racing, and granular environmental multi-physics), curved-Earth 16-band radiative transfer, and physically accurate multispectral optics & detector simulation inside a single deterministic, memory-safe Blood `0.0.19` workspace.

Key architectural principles:

1. **Continuous Planetary-to-Millimeter Precision:** All world/orbital state lives in double-precision (`f64`) WGS84 ECEF / ENU frames and rebases to camera-local `f32` (`core.FloatingOrigin`) before raytracing, preserving sub-millimeter surface geometry continuously from 0 m AGL to 600 km LEO and 35,786 km GEO.
2. **True 16-Band Multispectral & Thermal Radiometry:** Every surface material, atmospheric gas/aerosol species, volumetric cloud deck, and active thermal source (wildfires, brakes, engines) is modeled natively across 16 spectral bands spanning VIS (400–720 nm), NIR (780–950 nm), SWIR-1/2 (1.61 / 2.20 µm), MWIR (4.0 µm), and LWIR (10.5 µm) with exact Planck/inverse-Planck emission.
3. **Compile-Time Contracts via Blood `@deriver`:** Untyped runtime dictionaries and manual Blood/C/Python/CUDA schema duplication are eliminated via four compile-time `@deriver` traits (`core.AssetSchema`, `core.SimSpace`, `core.SensorModel`, `core.DynamicsKernel`) alongside `@repr(C)` + `abi.C` + `std.SoA`.
4. **Zero-Allocation Hot Paths & Multi-Threaded CPU + GPU Parity:** Ray traversal, atmospheric evaluation, and granular entity/fluid stepping are engineered for zero heap allocations (verified via `@budget(max_heap_allocs: 0)`), vectorized with `std.simd.f32x8`/`f64x4` and `std.tasks.PoolTasks` on CPU, and seamlessly offloadable via lazy `dlopen` to an optional NVIDIA CUDA / OptiX RT backend (`build/libbigsky_cuda.so`).
5. **100% Preservation of BigSky's 475 Procedural 3D Assets:** A pure-C11 ABI bridge (`c_bridge/libsierra_asset_bridge.so`) exposes all 475 compiled C++20 Sierra procedural asset plugins (`build/assets/*.so`) and `knowledge/` material/botanical indices directly into Blood's `world.Blas` and CUDA VRAM with zero C++ ABI leakage.

---

## 2. Blood Workspace Package DAG & External Bridges

The Blood workspace (`workspace.blood`) enforces a strict acyclic package DAG so `world`, `atmo`, and `physics` compile, test, and evolve in parallel as independent siblings coupled exclusively through Layer-A `@repr(C)` contracts in `pkg/core`:

```mermaid
flowchart TD
    CORE["pkg/core (Layer A)\nMath, WGS84 Geodesy, RNG, Spectrum16,\nMaterialLibrary, Ontology, Fields, @derivers"]

    WORLD["pkg/world (Layer B)\nTwo-Level SAH BVH, ArticulationTree,\nSplineCorridor, Procedural Worlds"]
    ATMO["pkg/atmo (Layer D1)\nAtmosphere Sim v2: US76, 16-Band RT,\nSpherical Limb LUTs, 3D CloudField"]
    PHYS["pkg/physics (Layer C)\nOrbital RK4, 6-DoF Flight, Pacejka Racing,\nWind/Hydro/Wildfire/100k MicroEntities"]

    OPTICS["pkg/optics (Layer D2)\nOptics & Detector Sim v2: 16-Band PT,\nLens/Shutter/TDI/MTF/Noise, LiDAR"]
    KERNEL["pkg/kernel (Layer E)\nCLI Runner, Coupled Loop, Arrow Export,\nReplay Tokens & Scenario Orchestration"]
    VERIFY["pkg/verify_suite (Layer E)\nCross-Layer Conservation, Parity,\nZero-Alloc @budget & Determinism Suite"]

    CBRIDGE["c_bridge/libsierra_asset_bridge.so\nLazy dlopen C11 ABI -> 475 assets/*.so\n& knowledge/ (libsierra_core.so)"]
    CUDA["build/libbigsky_cuda.so\nOptional Lazy dlopen CUDA / OptiX RT\nWavefront PT, ReSTIR, Spectral16, Wave-Optics"]

    CORE --> WORLD
    CORE --> ATMO
    CORE --> PHYS

    WORLD --> OPTICS
    ATMO --> OPTICS
    PHYS --> OPTICS

    WORLD --> KERNEL
    ATMO --> KERNEL
    PHYS --> KERNEL
    OPTICS --> KERNEL

    CORE --> VERIFY
    WORLD --> VERIFY
    ATMO --> VERIFY
    PHYS --> VERIFY
    OPTICS --> VERIFY
    KERNEL --> VERIFY

    CBRIDGE -. "104-B BigskyTriPrim\nextern service" .-> WORLD
    CBRIDGE -. "Catalog & Knowledge JSON" .-> KERNEL
    CUDA -. "Shared @repr(C) BVH & SoA\nextern service" .-> OPTICS
    CUDA -. "GPU Hydro/Fire/Entities" .-> KERNEL
```

### Package Dependency Matrix

| Package | Layer | Internal Workspace Deps | Blood Ecosystem Deps | Native Shared Libraries (Lazy `dlopen`) |
| --- | --- | --- | --- | --- |
| `pkg/core` | Layer A | *(none)* | `abi`, `verify` (test) | *(none — pure Blood)* |
| `pkg/world` | Layer B | `core` | `abi`, `verify` (test) | Optional `libsierra_asset_bridge.so` |
| `pkg/atmo` | Layer D (Atmo) | `core` | `abi`, `verify` (test) | *(none — exports f32 LUTs for CUDA)* |
| `pkg/physics` | Layer C | `core` | `abi`, `verify` (test) | *(none — pure SIMD + `PoolTasks`)* |
| `pkg/optics` | Layer D (Optics) | `core`, `world`, `atmo`, `physics` | `abi`, `verify` (test) | Optional `libbigsky_cuda.so` |
| `pkg/kernel` | Layer E | `core`, `world`, `atmo`, `physics`, `optics` | `abi`, `arrow`, `verify` (test) | Optional `libsierra_asset_bridge.so`, `libbigsky_cuda.so` |
| `pkg/verify_suite` | Layer E | `core`, `world`, `atmo`, `physics`, `optics`, `kernel` | `verify` | Exercises CPU & optional native bridges |

---

## 3. Five-Layer Kernel Architecture (Layers A–E)

### Layer A — Core Foundation (`pkg/core/`)

Layer A defines all immutable physical constants, coordinate frames, deterministic PRNG/noise streams, 16-band radiometry, material & semantic registries, cross-package ABI structs, and compile-time `@deriver` contracts.

| Module | Responsibilities & Key Types |
| --- | --- |
| `math.blood` | Physical/WGS84 constants (`WGS84_A`, `EARTH_MU`, `EARTH_J2..J4`, `PLANCK_H`, `BOLTZMANN_K`); `@repr(C) @derive(Copy, std.SoA, abi.C)` vectors (`Vec2f..Vec4d`), quaternions (`Quatf`/`Quatd`), matrices (`Mat3f..Mat4d`), `Aabbf`/`Aabbd`, `Rayf`, Duff 2017 `orthonormal_basis_f32`, `mat4d_rebase_to_f32`, and `std.simd` `f32x8`/`f64x4` helpers (`simd_dot_f32`, `simd_dot_f64`, `simd_saxpy_f32`). |
| `geodesy.blood` | `Geodetic`, `Ecef`, `TangentFrame`, `FloatingOrigin`; Bowring + 3-iteration Newton `ecef_to_geodetic` (`< 1e-9 m` error from `-11 km` to GEO); `geodetic_to_ecef`, `tangent_frame_at`, `ecef_to_enu`, `enu_to_ecef`, `rebase_ecef_to_camera_f32`, `horizon_distance_m`, `earth_curvature_drop_m`. |
| `rng.blood` | Hierarchical `Seed` (`splitmix64` + `fnv1a_bytes`, `Seed.child(tag, index)`) guaranteeing sibling stream isolation; deterministic `bt1_<16-hex>` replay tokens (`Seed.replay_token` / `from_replay_token`); explicitly sequenced `Rng` (Box-Muller Gaussian, unit disk, cosine hemisphere); 2D/3D smooth value noise, FBM, ridged multifractal FBM, and periodic 3D Worley cellular noise (`worley3_periodic_f32`). |
| `spectrum.blood` | `Spectrum16` covering 16 calibrated band centers (`400, 440, 480, 520, 560, 600, 640, 680, 720, 780, 850, 950, 1610, 2200, 4000, 10500 nm`), ASTM E-490 `SOLAR_IRRADIANCE_TOA`, CIE D65 `to_linear_srgb`, exact `planck_radiance_nm` / `inverse_planck_temp_k` / `blackbody_spectrum`; `PhysicalMaterial` (196 B), `SurfaceAttrs`, `InstanceState`, calibrated 26-material `MaterialLibrary` (`MAT_DEFAULT=0 .. MAT_KERB_RED_WHITE=25`), and extensible 22-base-class `OntologyRegistry` (`SEM_BACKGROUND=0 .. SEM_LIFE=21`) with JSON export. |
| `fields.blood` | Zero-overhead `@repr(C)` cross-package sample structs: `SurfaceQuery` (40 B — terrain/track height, normal, roughness, grip, wetness, fuel, mat/sem), `AirSample` (32 B — 3D wind, density, pressure, temperature, cloud LWC, visibility), `RayHit` (88 B), `CorridorSample` (spline contact + banking/kerb), and cache-line-aligned `MicroEntity` (64 B, `std.SoA`) for 100k–1M+ dynamic entities. |
| `derivers.blood` | Compile-time reflection `@deriver` macros powered by `std.meta`: `AssetSchema` (generates JSON Schema + GPU ABI verification), `SimSpace` (RL/control observation & action space dimensions + continuity descriptor), `SensorModel` (sensor parameter count + GPU layout validation), and `DynamicsKernel` (state manifest + `f64` precision audit). |

#### Compile-Time `@deriver` Contracts

Blood's `std.meta` compile-time derivers replace fragile runtime string-keyed parameter bags and hand-maintained GPU/Python mirrors:

- **`@derive(core.AssetSchema)`**: Inspects struct fields at compile time, refuses linear structs, validates `@repr(C)` GPU-safe scalar/array/nested layouts (`is_gpu_abi_compatible()`), counts float parameters, and emits static JSON Schema (`schema_json()`).
- **`@derive(core.SimSpace)`**: Recursively flattens struct/array/SIMD fields to compute exact continuous/discrete RL state & action vector dimensionality (`dim_count()`, `is_continuous()`, `space_descriptor()`).
- **`@derive(core.SensorModel)`**: Audits sensor configuration structs for GPU upload safety (`is_gpu_ready()`) and produces canonical telemetry descriptors.
- **`@derive(core.DynamicsKernel)`**: Verifies double-precision (`f64`) presence (`uses_f64()`) and generates deterministic state manifests for checkpointing and replay verification.

---

### Layer B — Polymorphic World, Articulation & Two-Level Instanced BVH (`pkg/world/`)

Layer B manages scene geometry, articulated hierarchies, spline corridors, procedural multi-scale worlds, and CPU/GPU-shared two-level ray acceleration structures.

1. **Two-Level Instanced SAH BVH (`bvh.blood`)**:
   - **BLAS (`Blas`):** Each unique procedural prototype (pure-Blood or imported from `c_bridge/`) compiles its `Vec<TriPrim>` into a flat 8-bin Surface Area Heuristic (SAH) binary `Vec<BvhNode>` with a local `Aabbf`.
   - **TLAS (`WorldScene`):** Stores `blases`, per-instance `f64` world transforms (`inst_world_pos: Vec<Vec3d>`, `inst_rot: Vec<Quatd>`, `inst_scale: Vec<Vec3f>`), camera-rebased `f32` `InstanceDesc` entries, and flat `tlas_nodes`/`tlas_inst_indices`.
   - **Fast Dynamic Updates:** `WorldScene.refit_tlas` recomputes parent bounds bottom-up in O(instances) without touching BLASes; `WorldScene.rebase_for_camera(cam_enu)` refreshes `local_to_world`/`world_to_local` for sub-mm orbital accuracy.
   - **Zero-Alloc Ray Queries:** Iterative fixed-stack `[u32; 64]` traversal testing both children of a node in one SIMD slab test (`trace_ray` with Möller-Trumbore barycentric normal/UV interpolation and instance material/scorch/temperature overrides; `trace_occluded` for early-exit shadow rays) verified under `@budget(max_heap_allocs: 0)`.
   - **Flat Buffer Export:** `flatten_blas_tris`, `flatten_blas_nodes`, and `blas_offsets` pack the entire scene contiguously for single-copy upload to `cuda/libbigsky_cuda.so`.
2. **Polymorphic Entity & Articulation Contract (`entity.blood`)**:
   - Typed `@derive(Copy, core.AssetSchema, abi.C)` parameter structs (`ConiferParams`, `BuildingParams`, `VehicleParams`, `AircraftParams`, `SpacecraftParams`, `TerrainPatchParams`, `TrackSegmentParams`).
   - **`ArticulationTree` & `Joint`:** Forward kinematics (`solve_fk`) updates child `WorldScene` instance slots in O(joints) without re-meshing (aircraft ailerons/flaps/propellers/landing gear, race-car steering/suspension/spinning wheels, spacecraft solar arrays/camera gimbals).
   - **`MountPort`:** Named hardpoints attached to articulation joints (sensor payloads, wheel contact patches, aerodynamic surfaces, thruster nozzles) supporting live world-pose queries.
   - **`SplineCorridor`:** Open or closed Catmull-Rom 3D centerlines with elevation, banking angle, variable grip/wetness/roughness, and alternating kerb zones — serving both `CorridorSample` queries for racing/runway physics and high-resolution triangulated `Blas` generation.
3. **Multi-Scale Procedural Worlds (`procgen.blood`)**:
   - Pure-Blood procedural `Blas` builders (conifers, buildings, vehicles, multi-part articulated aircraft & spacecraft, boulders, curved-Earth `TerrainHeightfield`) plus direct ingestion of any of the 475 C++ `.so` assets via `c_bridge/`.
   - Three flagship ready-to-simulate worlds:
     - `build_orbital_basin_world`: 4 km × 4 km Sierra alpine basin + curved regional skirt, alpine lake/river, 2,000–10,000+ instanced conifers, lakeside town, highway traffic, and active wildfire ridge.
     - `build_flight_corridor_world`: 20+ km mountain valley, paved runway with markings, control tower/hangars, and articulated aircraft.
     - `build_racing_circuit_world`: 2.4 km banked closed racing circuit with apex kerbs, wet patches, barriers/grandstands, and articulated race car.

---

### Layer C — Coupled Multi-Physics & Domain Solvers (`pkg/physics/`)

Layer C provides stateful, deterministic, zero-allocation (`@budget(max_heap_allocs: 0)`) dynamics solvers consuming only Layer-A field contracts (`SurfaceQuery`, `AirSample`, `CorridorSample`, `MicroEntity`):

1. **High-Precision `f64` Orbital Astrodynamics (`orbital.blood`)**:
   - `OrbitalState` (`@derive(core.DynamicsKernel, core.SimSpace, abi.C)`): ECI position/velocity, attitude quaternion, body angular rate, epoch, GMST, mass, drag area, $C_d$, SRP $C_r$, and propellant mass.
   - `KeplerElements` $\leftrightarrow$ Cartesian ECI conversion and `sun_synchronous_elements(alt_m, ltdn_hours)` (automatically solving the J2 inclination $\approx 97.4^\circ$ at 500 km).
   - 4th-order Runge-Kutta (`orbital_step_rk4`) integrating central gravity, exact J2 + J3 + J4 zonal harmonics, co-rotating upper-atmosphere drag, conical/cylindrical Earth-shadow-modulated Solar Radiation Pressure (SRP), and body-frame thrust with $I_{sp}$ fuel burn.
   - Attitude modes (`NadirTrack`, `TargetPoint`, `SunPoint`, `RateCommand`) with reaction-wheel slew-rate limits and realistic micro-jitter PSD (`micro_jitter_rad`) for orbital pushbroom/TDI imaging.
2. **6-DoF Aerodynamic Flight Dynamics (`flight.blood`)**:
   - `FlightState` & `FlightControl` (`aileron`, `elevator`, `rudder`, `throttle`, `flaps`, `brake`) driven by live `AirSample` (3D wind velocity, altitude-dependent density, cloud LWC icing lift/drag penalties) and `SurfaceQuery` (runway/terrain spring-damper landing gear contact), nonlinear post-stall aerodynamics, stability/control derivatives, and `flight_trim_level` initialization.
3. **Multibody Racing & Pacejka Tire Dynamics (`racing.blood`)**:
   - `RacingState` & `RacingControl` (`steer`, `throttle`, `brake`) with longitudinal/lateral load transfer, banked gravity projection from `CorridorSample`, 4-wheel combined-slip Pacejka Magic Formula tires modulated by `grip`/`wetness`, kerb rumble impulses, and physically coupled brake/tire thermal heating (`tire_temp_k`) visible in LWIR sensors.
4. **Coupled Granular Multi-Physics (`granular.blood`)**:
   - **`WindField3D`:** SoA `(u, v, w, temp_k, canopy_drag)` semi-Lagrangian advection, thermal buoyancy, and Jacobi divergence-free projection.
   - **`HydroGrid2D` & `WaveSpectrum`:** Hydrostatic-reconstruction finite-volume shallow-water solver with Manning drag, Exner sediment erosion/deposition, exact volume conservation, SIMD `f32x8` flux kernels, and multi-component JONSWAP/Gerstner directional wave normals for orbital ocean/lake sun glint.
   - **`WildfireGrid2D`:** Rothermel wind-and-slope fire spread, radiative heat transfer, fuel moisture extinction, ballistic ember spotting, and thermal hotspot export.
   - **`MicroEntitySystem`:** SIMD `f32x8` + `std.tasks.PoolTasks` parallel stepping of 100,000+ swaying canopies, IDM road vehicles, firebrands, and ocean vessels in `< 1 ms` on multi-core CPUs (scaling to 1,000,000+ entities on CUDA GPUs).

---

### Layer D — Atmosphere Sim v2 (`pkg/atmo/`) & Optics & Detector Sim v2 (`pkg/optics/`)

#### Atmosphere Sim v2 (`pkg/atmo/`)

Atmosphere Sim v2 eliminates v1's flat-slab horizon approximation in favor of a continuous curved spherical-shell 16-band radiative transfer model valid from `-500 m` to `600 km` LEO:

- **Hydrostatic Profile & 16-Band Optical Cross-Sections (`profile.blood`)**:
  - U.S. Standard Atmosphere 1976 (`temperature_k`, `pressure_pa`, `density_kg_m3`, `speed_of_sound_mps`) through 86 km with smooth upper-atmosphere exponential extension to 600 km LEO.
  - Bodhaine et al. (1999) Rayleigh scattering ($\propto \lambda^{-4}$), SCIAMACHY ozone Chappuis + 9.6 µm LWIR wing, $\text{H}_2\text{O}$ precipitable water vapor (`pwv_g_cm2`) + well-mixed $\text{CO}_2/\text{CH}_4$ absorption across NIR/SWIR-1/SWIR-2/MWIR/LWIR, dual-Henyey-Greenstein Mie aerosol phase function, and Rayleigh polarization.
  - 9 calibrated presets: `AlpineClear`, `SierraRural`, `ValleyInversion`, `WildfireSmoke`, `PartlyCloudyCirrus`, `MorningValleyFog`, `MarineHaze`, `GoldenCumulus`, and `OrbitalLimb`.
- **Curved Spherical-Shell Multiple-Scattering LUTs (`radiative.blood`)**:
  - Precomputes stretched altitude-shell 16-band LUTs: 2D solar transmittance $T_{\text{sun}}(h, \mu_s)$, Hillaire/Bruneton-style geometric-series multiple-scattering source $\Psi_{\text{ms}}(h, \mu_s)$ coupled to ground albedo, and **MWIR/LWIR thermal atmospheric path emission** $\int B(\lambda, T(z))\,\sigma_{\text{abs}}(z)\,e^{-\tau}\,ds$.
  - Handles ground-up sky domes, in-flight views, below-horizon orbital nadir/oblique rays, twilight solar depression ($\theta_s > 90^\circ$), Earth shadow umbra/penumbra, and curved blue atmospheric limb glow against deep space.
  - Zero-allocation `@budget(max_heap_allocs: 0)` evaluation (`sky_radiance`, `aerial_perspective`, `sample_air`) plus `export_lut_f32` for 1:1 CUDA sampling.
- **Unified 3D Multi-Scale Cloudscape (`clouds.blood`)**:
  - Pre-baked periodic `64×64×32` Worley+FBM cumulus density + solar transmittance + coarse `8×8×4` macro-grid max-density majorant, layered beneath a 2D wispy ice cirrus deck, advected by `(cloud_wind_x, cloud_wind_y) * time_s`.
  - Unified across all observers: casts 3D cloud shadows on terrain/ocean (`sun_transmittance`), couples liquid water content & visibility directly to `FlightState` when flying *through* clouds (`density_at` / `sample_air`), renders silver-lining Mie scattering via DDA ratio/delta tracking (`march_segment`), and emits cold cloud-top LWIR radiance ($B(10.5\,\mu\text{m}, T(z_{\text{cloud}}))$) for orbital thermal imagery.

#### Optics & Detector Sim v2 (`pkg/optics/`)

Optics & Detector Sim v2 bridges physical radiance in the scene to calibrated digital sensor counts and ground-truth ML/vision products:

```mermaid
flowchart LR
    CAM["Camera & Lens Model\nPinhole / Ortho GSD /\nBrown-Conrady / Fisheye"]
    SHUT["Shutter & Platform Motion\nGlobal / Rolling /\nPushbroom TDI + Micro-Jitter"]
    PT["16-Band Spectral Path Tracer\nTwo-Level BVH + NEE + MIS +\nGGX/Foliage/Water + Planck Thermal\n(CPU PoolTasks or CUDA sm_86)"]
    ATMO_COMP["Atmosphere & Cloud Compositing\nSpherical Limb + Aerial Perspective +\n3D Cumulus/Cirrus + Thermal Path"]
    DET["Detector Chain v2\nOptical MTF/PSF + Adjacency Scatter +\nGuided Pansharpen + Philox Shot/Read/PRNU\n+ 11-14 bit ADC + AgX/Maxar Tone Map"]
    OUT["Multi-Channel Products\nRGB, NIR, SWIR-1/2, MWIR, LWIR (K),\nAlbedo, Normal, Depth, Sem/Inst Masks,\nLiDAR Point Clouds"]

    CAM --> SHUT --> PT --> ATMO_COMP --> DET --> OUT
```

- **Spectral Path Tracing:** Traces 16-band radiance (`Spectrum16`) over the two-level BVH with Next Event Estimation (NEE), Multiple Importance Sampling (MIS), GGX microfacet conductors/dielectrics, backlit `ThinFoliage`, Fresnel `ThinGlass`, directional wave-perturbed `Water` sun glint, procedural micro-detail bump/albedo perturbation, and active Planck MWIR/LWIR thermal emission (`blackbody_spectrum`).
- **Camera, Lens & Shutter Physics:** Supports perspective pinhole, orbital orthographic GSD, Brown-Conrady radial/tangential distortion ($k_1, k_2, k_3, p_1, p_2$), fisheye optics, and three shutter modes: Global, Rolling Shutter (row-time velocity skew), and Orbital Pushbroom TDI (integrating spacecraft velocity + reaction-wheel micro-jitter PSD).
- **Detector & Radiometric Post-Processing:** Separable Gaussian optical MTF/PSF blur, atmospheric adjacency scatter, guided pansharpening (simulating 0.30 m panchromatic + 1.2 m multispectral orbital fusion), deterministic Philox Poisson photon-shot + dark-current + read + PRNU fixed-pattern noise, 11–14 bit ADC quantization, and `natural` / `maxar` / `maxar-pan` AgX tone mapping.
- **Active Sensing (LiDAR):** High-throughput spinning and solid-state LiDAR ray-bundle tracing returning exact range, material-modulated return intensity, semantic ID, and instance ID.

---

### Layer E — Kernel Runtime, Verification, CUDA Backend & 475-Asset C11 Bridge

#### Kernel Orchestration & Verification (`pkg/kernel/`, `pkg/verify_suite/`)

- **`pkg/kernel`:** Entry-point binary (`kernel.main`) coordinating deterministic fixed-timestep coupled simulation loops (updating physics, articulation FK, TLAS refit, camera floating-origin rebasing, optics rendering, and dataset/Apache Arrow columnar telemetry export) with reproducible `bt1_` replay tokens.
- **`pkg/verify_suite`:** End-to-end cross-layer validation suite asserting conservation laws (two-body energy/angular momentum `< 1e-7`, shallow-water volume `< 1e-5`), SAH BVH vs brute-force ray exactness, spherical limb vs deep-space radiance monotonicity, zero-allocation `@budget(max_heap_allocs: 0)` proofs, CPU vs CUDA parity, and deterministic multi-thread invariance.

#### Optional CUDA & OptiX Hardware RT Backend (`build/libbigsky_cuda.so`)

Compiled with `nvcc` (`BIGSKY_CUDA_ARCH`, default `sm_86`) and `-lcudart_static -lpthread -ldl -lrt` for self-contained runtime linkage. Blood binds it via `extern service` + lazy `dlopen`; if no CUDA GPU is present, `bigsky_cuda_available()` returns `0` and the kernel runs transparently on Blood's multi-threaded CPU SIMD + `PoolTasks` path. Hardware OptiX RT-core traversal is probed dynamically via `libnvoptix.so.1` with automatic fallback to GPU BVH traversal.

- **Persistent Scene Cache:** `bigsky_cuda_scene_upload` and `bigsky_cuda_sierra_upload_tile` pin unflattened mesh/curve prototypes, acceleration structures, terrain rasters, event fields, baked textures, and material tables in VRAM; per-frame motion streams compact instance updates.
- **GPU Kernels & Subsystems:**
  1. `bigsky_cuda_sierra_render_ex` / `bigsky_cuda_sierra_render_spectral16`: Wavefront path tracer (OptiX RT + BVH fallback), ReSTIR DI/GI spatiotemporal reservoir resampling, 16-band hero-wavelength spectral transport, causal surface weathering, cascaded 3D drifting cloud shadows, valley mist crepuscular scattering, clearcoat/foliage micro-materials, and refractive streambed caustics.
  2. `bigsky_cuda_apply_wave_optics`: Wave-optics camera & orbital pushbroom detector (veiling glare, sky-gap halation, N-blade diffraction starbursts, lateral CA, distortion, TDI micro-jitter, atmospheric adjacency scatter, Bayer/Poisson/PRNU noise, and AgX/Maxar color profiles).
  3. `bigsky_cuda_trace_spectral` & `bigsky_cuda_lidar_trace`: Multispectral 16-band + Planck thermal tracing and spinning/solid-state LiDAR ray bundles.
  4. `bigsky_cuda_hydro_fire_step` & `bigsky_cuda_micro_entities_step`: Coupled 2D shallow-water hydro-erosion + Rothermel wildfire solver and 1,000,000+ entity SoA stepping.
  5. `bigsky_cuda_sensor_post`: GPU MTF/PSF, guided pansharpening, adjacency scatter, Philox shot/read/PRNU noise, ADC quantization, and AgX/Maxar tone mapping.

#### 475-Asset C++20-to-C11 ABI Bridge (`c_bridge/libsierra_asset_bridge.so`)

The Sierra bridge unlocks all **475 existing compiled C++20 procedural 3D asset plugins** (`build/assets/*.so`) plus BigSky's `knowledge/` indices (50 calibrated surface materials, 60 botanical species profiles) without exposing a single C++ type across the FFI boundary:

- **Pure C11 Header (`c_bridge/sierra_asset_bridge.h`):** Direct binding target for Blood `extern service` + lazy `dlopen`, with `SIERRA_MAT_*` (0..25) and `SIERRA_SEM_*` (0..21) constants matching `pkg/core/spectrum.blood` 1:1.
- **Runtime Discovery & Thread-Safe Plugin Cache:** Auto-discovers assets via `$BIGSKY_ASSETS_DIR` $\to$ `$BIGSKY_BUILD_DIR/assets` $\to$ `./build/assets` $\to$ `<bridge_dir>/assets`; caches `sierra::LoadedAssetPlugin` handles in a mutex-protected canonical-path map for O(1) repeated instantiation while keeping generation lock-free across concurrent worker threads.
- **Complete Geometry Flattening & Curve Budget Control:**
  - Recursively expands all top-level `Mesh`es, two-level `Prototype`/`InstanceGroup`/`sub_instances` hierarchies (honoring per-instance `material_override` and `part_override`), negative-determinant mirrored winding swaps, and inverse-transpose normal transforms.
  - Synthesizes smooth area-weighted vertex normals whenever a source mesh omits normals, filters non-finite or zero-area degenerate triangles, and guarantees unit-length normals (`|n| = 1`) and finite UVs on every output vertex.
  - Tessellates Embree `CurveSet` strands (`FlatLinear` needles/grass blades as thin ribbons; `RoundBSpline` twigs/wires as 3-sided prisms or ribbons) with deterministic stride decimation + width compensation under a configurable `bridge_max_curve_tris` budget, and deterministically strides massive botanical/scatter `InstanceGroup`s (`count >= 16`) under `bridge_max_tris` (default `650,000`; `0` = uncapped) while preserving 100% of root structural meshes and small sub-assemblies.
  - Maps all `BuiltinMaterial` and custom `PhysicalMaterial` spectra/classes/names into Blood's `MAT_0..25` and `PartInfo::semantic_class` + `AssetGeometry::category` into `SEM_0..21`.
- **Zero-Conversion Output:** `sierra_bridge_copy_interleaved_tris` and zero-copy `sierra_bridge_view_flat_mesh` emit exact **104-byte `BigskyTriPrim`** arrays ready to `memcpy` directly into `world.Blas.build` or CUDA VRAM; `sierra_bridge_copy_tris` also provides optional per-channel SoA extraction.
- **Exception-Safe C Boundary:** Every entry point catches all C++ exceptions and records diagnostics in a `thread_local` error buffer queried via `sierra_bridge_last_error()`.

---

## 4. Shared Cross-Boundary Binary ABI Specification

All structures crossing Blood (`@repr(C)` + `abi.C`), `c_bridge/`, and `cuda/` adhere to strict 4-byte-aligned zero-padding layouts verified by compile-time `_Static_assert` / `static_assert`:

| Struct (Blood / C / CUDA) | Size (Bytes) | Exact Field Layout | Shared Across |
| --- | ---: | --- | --- |
| `world.BvhNode` / `BigskyBvhNode` | **40** | `float min[3], max[3]; uint32_t left_first, right_child, prim_count, pad;` | `world`, `optics`, `cuda` |
| `world.TriPrim` / `BigskyTriPrim` | **104** | `float v0[3], v1[3], v2[3], n0[3], n1[3], n2[3], uv0[2], uv1[2], uv2[2]; uint32_t mat_id, sem_id;` | `c_bridge`, `world`, `optics`, `cuda` |
| `world.InstanceDesc` / `BigskyInstanceDesc` | **176** | `uint32_t blas_id, instance_id, mat_override, sem_override; float local_to_world[16], world_to_local[16]; float tint_r, tint_g, tint_b, scorch, temp_k, moisture; uint32_t flags, pad;` | `world`, `optics`, `cuda` |
| `core.PhysicalMaterial` / `BigskyMaterial` | **196** | `uint32_t id, mat_class, micro_detail, flags; float reflectance[16], transmittance[16]; float roughness, metallic, ior, coat_weight, coat_roughness, bump_strength, bump_scale, moisture_darkening, subsurface, thermal_emissivity, thermal_inertia, combustibility, base_temp_k;` | `core`, `optics`, `cuda` |
| `core.SurfaceQuery` | **40** | `float height_m, normal_x, normal_y, normal_z, roughness, grip, wetness, fuel_load_kg_m2; uint32_t material_id, semantic_id;` | `core`, `world`, `physics` |
| `core.AirSample` | **32** | `float wind_x, wind_y, wind_z, density_kg_m3, pressure_pa, temperature_k, cloud_lwc_g_m3, visibility_m;` | `core`, `atmo`, `physics` |
| `core.RayHit` | **88** | `float t, u, v; uint32_t hit; float pos[3], geom_normal[3], shade_normal[3]; uint32_t material_id, semantic_id, instance_id, prim_id; float uv[2], temperature_k, moisture, scorch;` | `core`, `world`, `optics` |
| `core.MicroEntity` | **64** | `float x, y, z, vx, vy, vz, yaw, sway_x, sway_y, scale, temp_k, scorch; uint32_t kind, proto_id, instance_id; float phase;` (`std.SoA`) | `core`, `world`, `physics`, `cuda` |

---

## 5. Build, Discovery & Verification Workflow

```sh
# 1. Blood workspace typecheck, unit tests, and lint (Blood 0.0.19)
export PATH="$HOME/.blood/bin:$PATH"
blood check && blood test --all-reaching --release && blood lint

# 2. Build & verify the 475-asset Sierra C11 Bridge
bash c_bridge/build_bridge.sh
# -> builds build/libsierra_asset_bridge.so and runs build/test_sierra_bridge

# 3. Build & verify the scene bridge (Embree 4.4 + Intel OIDN 2.3 + CompiledTile export)
bash c_bridge/build_scene_bridge.sh

# 4. Build & verify the optional CUDA / OptiX backend (set BIGSKY_CUDA_ARCH as needed)
bash cuda/build_cuda.sh
# -> builds build/libbigsky_cuda.so and runs CUDA verification suites
```

### Runtime Discovery Precedence

| Resource | Search Order |
| --- | --- |
| Prebuilt `libsierra_core.so` | `$BIGSKY_BUILD_DIR` $\to$ `./build` |
| 475 Asset `.so` Plugins | `$BIGSKY_ASSETS_DIR` $\to$ `$BIGSKY_BUILD_DIR/assets` $\to$ `./build/assets` $\to$ `<bridge_dir>/assets` |
| `knowledge/` Indices | `$SIERRA_KNOWLEDGE_DIR` $\to$ `./knowledge` $\to$ `<bridge_dir>/../knowledge` $\to$ `KnowledgeLibrary::discover()` |
| Optional CUDA Library | `$BIGSKY_CUDA_LIB` $\to$ `<binary_dir>/libbigsky_cuda.so` $\to$ `./build/libbigsky_cuda.so` $\to$ standard linker path (graceful CPU fallback when absent) |

---

## 6. Implemented Subsystems Summary

- **Core (`pkg/core`):** WGS84 geodesy, `FloatingOrigin`, `Spectrum16` + Planck thermal, 12-band Sierra material engine (30 builtins, 24 micro-detail shaders), micro-materials (dual-lobe metallic clearcoat, road dust, active emissives, biological leaf optics), ontology registry, cross-package ABI structs, and 4 compile-time `@deriver` traits.
- **World (`pkg/world`):** Two-level 8-bin SAH BLAS + refittable TLAS, `ArticulationTree` FK, `SplineCorridor`, procedural terrain/water/road/7-stratum ground generation, causal DEM earthworks (retaining walls, riprap, culverts), and refractive streambed caustics, riffle foam, and road puddles.
- **Physics (`pkg/physics`):** `f64` RK4 orbital astrodynamics (J2–J4, drag, eclipse SRP), 6-DoF aerodynamic flight, Pacejka racing dynamics, coupled 3D Eulerian air, shallow-water hydro-erosion, Rothermel wildfire, structural/rigid bodies, causal surface weathering bakers, living wind sway + ray-time motion blur, and 100k+ SIMD `MicroEntitySystem`.
- **Atmosphere (`pkg/atmo`):** U.S. Standard Atmosphere 1976 (`-500 m .. 600 km`), 16-band spherical-shell radiative transfer, Perlin-Worley multi-scattering clouds, cascaded drifting cloud shadow maps, valley mist & crepuscular scattering, advected wildfire smoke/flame plumes, and 80 km exact-WGS84 forested mountain horizons.
- **Optics (`pkg/optics`):** Multi-threaded CPU + CUDA/OptiX multispectral path tracers, wave-optics camera & orbital pushbroom TDI detector (glare, halation, aperture starbursts, CA, distortion, adjacency scatter, Bayer/Poisson/PRNU noise, AgX/Maxar/CIR/NDVI), LiDAR, DVS, SAR, optical/scene flow, and pure-Blood PNG/PPM/F32 encoders.
- **Kernel & Bridges (`pkg/kernel`, `c_bridge/`, `cuda/`, `python/bigsky/kernel.py`):** Native CLI (`bigsky`), zero-copy C-ABI shared library (`libbigsky.so` + `bigsky.h`), zero-import `wasm32-unknown-unknown` build (`bigsky.wasm`), hot-reload domain library, Python ctypes bindings, C11 Embree/OIDN/Sierra bridges, and optional CUDA/OptiX backend (`libbigsky_cuda.so`).
