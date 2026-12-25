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
- Optional sources: `street` (or `--street-dir DIR` for local geotagged photos/GeoJSON), `lidar` (`--lidar-dir DIR`, requires `bigsky[lidar]`), `regional_dem`.
- Inspect installed plant and material catalogs with `python -m bigsky.knowledge list` and `materials`.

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
