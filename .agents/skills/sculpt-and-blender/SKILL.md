---
name: sculpt-and-blender
description: Author non-destructive .sierra_sculpt.json layers, import/export GLB/OBJ/PLY with PBR textures, and run headless Blender 5.2 round-trips on Big Sky assets, terrains, and Real2Sim tiles.
---

# Sculpting, Mesh I/O, and Headless Blender 5.2

Big Sky keeps every hand or Blender edit non-destructive: the procedural asset or Real2Sim tile remains untouched on disk, and edits replay deterministically from sparse `.sierra_sculpt.json` layers across `sierra_sculpt` (`--layer`), `sierra_tile --sculpt`, `sierra_sim --layer`, and `sierra view`.

## Sparse sculpt layers (`.sierra_sculpt.json`)

A layer is `{"version": 1, "seed": 42, ...}` with any of five arrays. Operation names are case-sensitive; fields and units live in `include/sierra/sculpt.hpp`, and unknown fields are rejected.
- `patches` — Sparse north-up DEM height deltas `{row, col, rows, cols, heights, mask}` on tile grid sites, usually captured with `sierra sculpt "$TILE" --capture-terrain edited.glb --save-layer edit.sierra_sculpt.json` (add `--binary` to store the arrays as float32).
- `terrain` — DEM brush strokes: `Raise`, `Lower`, `Flatten`, `Smooth`, `Pinch`, `Terrace`, `NoiseDisplace`, `CarveChannel` (along `path`), `GradePad`, `HydraulicErosion`, `ThermalErosion`, `Paint`.
- `meshes` — Mesh strokes on an `--asset`: `Grab`, `Inflate`, `Crease`, `Flatten`, `Smooth`, `ClayBuild`, `ChiselCrack`, `BendTwist`.
- `tubes` — `TubeGraph` skeleton edits: `Pose`, `Bend`, `Twist`, `Radius`, `Flare`, `Prune`, `Graft`.
- `instances` — Scene edits by instance `id`: `Add`, `Move`, `Rotate`, `Scale`, `Delete`, `Replace`, `Prune`. `source` names a `.glb`/`.gltf`/`.obj`/`.ply` mesh or `.so` plugin relative to the layer. `seat` (default true) drops the object onto the sculpted ground and `grade` blends a pad under it. `Replace` with `"preserve_structure": true` swaps in the meshes from `source` but keeps the original asset's strands, instancing, skeletons, cutouts and terrain hint.

Replaying and rendering directly:
```sh
sierra sculpt "$TILE" --layer edit.sierra_sculpt.json --render out/view.png --nir out/nir.png --spp 24 --json
./build/sierra_tile --tile "$TILE" --sculpt edit.sierra_sculpt.json --views orbital,oblique,street --atmo-preset cloudy --out out/tile
```

## Headless Blender 5.2 round-trip (`sierra blender`)

Agents sculpt in Blender without a GUI using `sierra blender export|edit|import|roundtrip` (or `bigsky.blender_bridge` in Python). Blender 4.2 or later must be on `PATH` or in `SIERRA_BLENDER`; the bridge is tested with 5.2.
```sh
sierra blender roundtrip ponderosa_pine --out work/pine_edit \
  --op '{"op":"stroke","center":[0,0,5],"radius":2.5,"strength":0.9,"along":"normal"}' \
  --render work/pine_edit/after.png --json

sierra blender export "$TILE" --out work/monument --crop 120,140,220,240 --json
sierra blender edit work/monument --script scripts/carve_monument.py --json
sierra blender import work/monument --out work/monument/edit.sierra_sculpt.json --json
```

`roundtrip` writes `before.png` in `--out` and the edit to `--render` (default `OUT/after.png`) from one camera, and reports `changed_fraction`. It also takes `--nir`, `--width`, `--height`, `--spp`, `--cam-pos`/`--cam-look`/`--vfov`, and the sky options `--atmo-preset`, `--clouds`, `--cirrus`, `--cloud-od` and `--cloud-base`.

Operations, given in order with `--op` JSON or `--script FILE.py` (both repeatable, at least one required): `subdivide` (`levels`, `simple`), `displace` (`strength`, `scale`, `along`), `smooth` (`factor`, `iterations`), `decimate` (`ratio`), `uv_unwrap` (`angle_limit_deg`), `stroke` (`center` as X,Y for a vertical column or X,Y,Z for a sphere, `radius`, `strength` in metres, `hardness` 0–1, `along` `z` or `normal`), and `script` (`path`). A script runs with `bpy`, `np` and `objects`, the meshes of the edited collection.

Key practical conventions:
- **Collections:** `Terrain` holds the editable DEM, `SculptTarget` holds an editable hero asset or new objects to place, and `Context` holds read-only surrounding placements for visual alignment.
- **What comes back:** Terrain edits become height `patches`. An edited asset becomes a `Replace` of instance 1. Objects added to `SculptTarget` in a tile or terrain scene become seated `Add` edits.
- **Strands stay procedural:** Needles, grass and other strands tessellate to tens of millions of triangles, so export leaves them out unless you pass `--curves`. The `Replace` then carries `"preserve_structure": true`, so the edited asset keeps its full crown, instancing and `TubeGraph` skeleton and only its meshes change. With `--curves` the strands go to Blender as meshes and the `Replace` takes the edited GLB as the whole asset.
- **PBR textures & NIR:** Imported glTF/GLB and OBJ+MTL PBR maps (albedo, normal, metallic-roughness, occlusion, emissive) are sampled before Big Sky's procedural weathering/snow/fire pass. Supply 850 nm reflectance as glTF material extras `sierra_nir` (scalar) or `sierra_nir_texture` (texture index), or as `map_NIR` in an MTL; otherwise it is estimated from RGB.
- **Verification:** Always look at the replayed Big Sky PNG (plus `--nir` when testing Real2Sim tiles) rather than trusting Blender viewport previews. This catches ground-seating gaps, scale or handedness mistakes, lost foliage and material reflectance drift. Use `sierra inspect` for a fast multi-angle contact sheet or `sierra view DIR` when a human wants to wipe before/after.
- **Errors:** With `--json`, every failure, including a bad argument, prints `{"error": "..."}` on stdout and exits non-zero.
