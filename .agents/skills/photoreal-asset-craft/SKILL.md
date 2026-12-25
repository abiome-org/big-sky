---
name: photoreal-asset-craft
description: Craft guidance for creating procedural 3D geospatial assets in Big Sky that hold up as real photographs across close-up, oblique, and overhead views. Use when authoring or refining any procedural asset plugin or material appearance.
---

# Photoreal Asset Craft

The finish line for a Big Sky asset is simple: if a photographer, forester, civil engineer, or computer-vision model looks at the rendered images—close up, at 45° oblique, and from straight overhead—nothing gives it away as procedural CG.

The reason programmatic 3D assets usually fail that test is rarely polygon count; it is missing physical causality. Real objects look the way they do because of how they grow, how they were built, how gravity and water act on them, and how they meet the ground.

## Start from real measurements and anatomy

Before writing geometry code, ground proportions in reality rather than intuition.
- For a tree: real height-to-DBH ratios, where live crown starts vs. lower self-pruned dead snags, how primary limbs sweep downward with age and upturn at tips, how needles cluster in fascicles at branch tips rather than uniformly along bare interior wood, and how bark plates widen and fissure deeply near the base while staying thinner and scaly high in the crown.
- For a structure: real construction logic—foundations extending below grade, brick dimensions and mortar joint widths, header/lintel support over openings, roof overhangs protecting the upper wall, fascia, flashing, recessed window frames with glass set behind mullions, and dark interior depth behind windows rather than flat painted quads.
- For infrastructure and geology: formwork seams and chamfered edges on cast concrete, flared wingwalls and riprap rock armor where water exits a culvert, stratified fracture planes and angular facets on granite rather than smooth blobby noise spheres.

## Build detail across three scales

An asset reads as real when all three scales work together:
1. **Silhouette & primary form:** Natural asymmetry, subtle lean or settling, broken rooflines or organic crown irregularity, real negative space (sky showing through gaps in a pine crown; deep shadow inside a culvert tunnel or beneath eaves).
2. **Secondary structure:** Individual bricks or wall courses, rafters and gutters, tiered whorls of primary and secondary branches, angular boulder faces, root flares, and real thickness on every panel or frame.
3. **Micro-detail & population density:** Native curve primitives for pine needles and grass blades (hundreds of thousands via two-level instancing so foliage has genuine feathery edges and self-shadowing rather than solid green blobs), bark ridges, gravel scatter, and fallen duff or leaf litter.

## Weathering follows physics, not uniform noise

Generic layered noise on a clean mesh screams CG. Big Sky computes per-vertex geometric attributes—`curvature`, `ao` (ambient occlusion), `height_above_ground`, `sky_exposure`, and `drip_factor`—and passes them alongside world/local coordinates into shading and procedural displacement. Use them to drive physically meaningful variation:
- **Height above ground:** Moisture wicking, mud splash, moss, and dark organic staining near `z = 0`, fading cleanly upward.
- **Gravity and water flow:** Rain-streaking below window sills, concrete headwalls, and rusted fasteners; cleaner sheltered surfaces under deep eaves; damp algae/darkening along a culvert waterline.
- **Curvature and exposure:** Worn/chipped lighter edges on exposed concrete, granite, and brick corners; dark accumulated grime, lichen, or mortar shadow in recessed crevices (`ao`); sun-bleaching on upper sky-facing timber and needles.
- **Per-element variation:** Slight individual tint, roughness, tilt, and depth jitter across bricks, planks, rocks, and needle clusters so no two adjacent elements look stamped from the same mold.

A plugin fills these attributes with `geom_ops::populate_surface_attrs(out)` once its meshes, curves, and instances are final. Exports leave that bake out, so a plugin that goes on to change geometry or vertex colours, whether or not from the baked values, calls `geom_ops::bake_surface_attrs(out)` instead. Generation fails with an error where the first is called and the second is needed.

## Ground contact makes or breaks geospatial realism

A razor-sharp crease where a wall, trunk, or rock passes through a flat ground plane is the fastest visual tell in synthetic data. Give every asset an intentional transition into terrain:
- Embed foundations, root flares, boulders, and culvert walls below `z = 0` so sloped terrain never exposes floating bottom edges.
- Use `CutoutVolume` whenever an asset physically displaces earth (culvert tunnels and channels, foundation pads, graded embankments).
- Surround the footprint with natural local transition elements: fallen pine needles and cones under a conifer, gravel apron and stray grass tufts along a brick foundation, wet cobbles and bank sedge at a culvert outfall.

## Light, material calibration, and visual iteration

Real outdoor materials are much darker in linear RGB than artists guess (conifer needles ~0.04–0.08, weathered asphalt ~0.05, damp earth ~0.06–0.10, old red brick ~0.12–0.22). Anchor materials in Big Sky's physically calibrated spectral catalog so exposure, bounce light, and near-infrared (850 nm) contrast behave naturally without artistic hacks. Foliage relies on two-sided waxy reflection plus backlit transmission so sunlit crowns glow softly at the edges while staying deep and shaded inside.

Treat rendering as an iterative photography loop:
1. Build the plugin (`./scripts/build_asset.sh ...`) and render multiple angles—hero 3/4 golden-hour, tight close-up on material and contact detail, 45° oblique, and overhead nadir.
2. Actually open and examine every rendered image with a critical eye. Look specifically for CG tells: overly uniform patterns, sparse or blobby foliage, flat lighting in crevices, hard terrain seams, wrong scale cues, or plastic-looking specular highlights.
3. Refine the geometry, instancing density, weathering masks, and ground integration until every view looks genuinely photographed.
