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

## Optional `science` plugin commands

When the unified `science` plugin is enabled (default; disable with `SIERRA_NO_PLUGINS=1`), additional analysis and hazard tools are available:

- `sierra residual DIR --tile 0,0 --sim orbital_rgb.png [--source naip|sentinel2]`
- `sierra event ingest-fire|calibrate-sim|evaluate-sim|compare-change|make-config ...`
- `sierra_tile --tile FILE --event wildfire|flood|storm --out DIR`
