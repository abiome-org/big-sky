---
name: real2sim-ingestion
description: Ingest georeferenced survey data, compile Big Sky world tiles, and export synthetic datasets.
---

# Real2Sim Workflow

## Ingest, analyze, compile, render

```sh
sierra init-project ./workspace --bbox -105.279,39.996,-105.273,40.001 --name Boulder
sierra ingest ./workspace --sources 3dep,naip,sentinel2,osm
sierra analyze ./workspace
sierra compile ./workspace --tile 0,0
./build/sierra_tile --tile ./workspace/tiles/tile_0_0.json --out ./workspace/renders/tile_0_0 \
  --views orbital,oblique --gsd 0.30 --spp 32 --atmo-preset alpine
```

- Project XY coordinates are local metres relative to `project.json`'s UTM origin; DEM Z is absolute metres.
- Optional sources: `street` (or `--street-dir DIR` for local geotagged photos/GeoJSON), `lidar` (`--lidar-dir DIR`, requires `bigsky[lidar]`), `soilgrids` (or `--soil-dir DIR` for local upstream files), `regional_dem`.
- Inspect installed plant and material catalogs with `python -m bigsky.knowledge list` and `materials`.

## SoilGrids soil profiles

Load SoilGrids 2.0 soil traits at native 250 m support and query them at a WGS84 location in the project:

```sh
sierra ingest ./workspace --sources soilgrids --soil-dir ./soilgrids-upstream   # offline upstream GeoTIFFs/VRTs
sierra ingest ./workspace --sources soilgrids                                  # fetch the verified 19 layers from ISRIC
sierra soil ./workspace --lon -105.1024 --lat 39.1006
sierra soil ./workspace --lon -105.1024 --lat 39.1006 --json
```

`--soil-dir` reads ordinary upstream per-layer files named `<property>_<depth>cm_<stat>.tif` (or `.vrt`): `clay_0-5cm_mean`, `wv0033` and `wv1500` means at `0-5`, `5-15`, `15-30`, `30-60`, `60-100`, `100-200` cm, and `Q0.05`, `Q0.5`, `Q0.95` at `0-5` cm. Ingestion stores the native 250 m stack in `soil/soilgrids.tif` with no spatial resampling; it requires Interrupted Goode Homolosine (WGS84), int16 values, and the `-32768` no-data mask. Reports give water retention in m3/m3 (raw 10-3 cm3/cm3) and clay in g/kg fine earth, with raw integers, per-cell centre and project coordinates, and ISRIC / CC BY 4.0 attribution. In Python, `ProjectWorkspace(root).soil(lon, lat)` returns the same report. These are static soil predictions, not current soil water, field capacity or live fuel moisture.

## Overrides & dataset export

Override building, group, vegetation, or power-line attributes with a JSON file:

```sh
sierra apply-observations ./workspace overrides.json
sierra compile ./workspace --tile all
sierra dataset ./workspace --out ./workspace/datasets/out --views orbital,oblique --presets alpine,cloudy --gsd 0.30 --spp 32
```

`sierra dataset` writes `images/`, `masks/`, `yolo/`, and `coco_annotations.json`.

## Procedural World Generation (`sierra procgen`)

Generate full causal, region-backed procedural tiles directly across **20 place presets** (informal settlement, humanitarian camp, forward ops base, small town, rural valley, container port, rail freight yard, quarry/mine, military airbase, etc.) and **12 wild biomes** (montane conifer, old-growth redwoods, southern cypress swamp, desert canyon, alpine peaks, etc.) using all **475** procedural asset plugins:

```sh
sierra procgen --kind small_town --seed 42 --out ./workspace/small_town
sierra procgen --kind forest --biome southern_cypress_swamp --seed 42 --out ./workspace/swamp
./build/sierra_tile --tile ./workspace/small_town/tile.json --out ./workspace/small_town/renders \
  --views orbital,oblique --gsd 0.35 --spp 32 --color-profile maxar
```

`sierra_tile` automatically meters perspective exposure (`lens.hpp`), loads `build/plugins/science.so` volumetric clouds (unless `SIERRA_NO_PLUGINS=1`), and composites the stitched 8 km `region` backdrop.

Most of a render's cost is compiling the tile. Put several cameras, suns or presets of one tile into one run, with `--next` between their options:

```sh
./build/sierra_tile --tile tile.json --out renders/noon --sun-elev 60 --next --tile tile.json --out renders/dusk --sun-elev 8
```

## Optional `science` plugin commands

When the unified `science` plugin is enabled (default; disable with `SIERRA_NO_PLUGINS=1`), additional analysis and hazard tools are available:

- `sierra residual DIR --tile 0,0 --sim orbital_rgb.png [--source naip|sentinel2]`
- `sierra event ingest-fire|calibrate-sim|evaluate-sim|compare-change|make-config ...`
- `sierra_tile --tile FILE --event wildfire|flood|storm --out DIR`
