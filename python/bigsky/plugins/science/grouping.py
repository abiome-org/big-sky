"""Adaptive Ward clustering and representative visual observations."""

import math
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from shapely import Polygon

from ...project import save_json


def _silhouette(distances, labels):
    groups = np.unique(labels)
    counts = np.bincount(labels)
    own = counts[labels]
    means = np.column_stack([distances[:, labels == g].mean(axis=1) for g in groups])
    rows = np.arange(len(labels))
    cols = np.searchsorted(groups, labels)
    within = means[rows, cols] * own / np.maximum(own - 1, 1)
    means[rows, cols] = np.inf
    other = means.min(axis=1)
    return np.where(own > 1, (other - within) / np.maximum(np.maximum(other, within), 1e-10), 0).mean()


def adaptive_groups(features, preserve=()):
    """Return contiguous 1-based labels. Preserve explicitly unique uses and distant neighbors."""
    x = np.asarray(features, dtype=float)
    if not len(x):
        return np.array([], int)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Expected a finite feature matrix")
    x = (x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-8)
    fixed = np.zeros(len(x), bool)
    fixed[list(preserve)] = True
    if len(x) > 3:
        nearest = cKDTree(x).query(x, k=2)[0][:, 1]
        center = np.median(nearest)
        mad = np.median(np.abs(nearest - center))
        fixed |= nearest > max(3 * center, center + 8 * mad, 1.5)
    labels = np.ones(len(x), int)
    core = x[~fixed]
    if len(core) >= 3:
        # Bound quadratic working memory on metropolitan extents. The sample
        # selects the cut. All observations participate in the final assignment.
        sample = core
        if len(core) > 1536:
            sample = core[np.random.default_rng(42).choice(len(core), 1536, replace=False)]
        tree = linkage(sample, method="ward")
        distances = cdist(sample, sample)
        best = 0.32
        chosen = None
        for k in range(2, min(len(sample) - 1, math.ceil(math.sqrt(2 * len(sample)))) + 1):
            cut = fcluster(tree, k, criterion="maxclust")
            if len(np.unique(cut)) < 2:
                continue
            score = _silhouette(distances, cut)
            if score > best:
                best, chosen = score, cut
        if chosen is not None:
            if len(core) > len(sample):
                centers = [sample[chosen == k].mean(axis=0) for k in np.unique(chosen)]
                chosen = cKDTree(centers).query(core)[1] + 1
            labels[~fixed] = chosen
    labels[fixed] = np.arange(fixed.sum()) + labels[~fixed].max(initial=0) + 1
    return labels


def group_buildings(buildings, photos, root):
    if not buildings:
        return []
    colors = defaultdict(list)
    for photo in photos:
        matched = [m for m in photo["matches"] if m["kind"] == "building" and m["direction_known"]]
        if matched:
            with Image.open(root / photo["thumbnail"]) as im:
                middle = im.crop((im.width // 4, im.height // 3, im.width * 3 // 4, im.height * 2 // 3))
                color = np.asarray(middle.resize((1, 1)))[0, 0]
            for match in matched:
                colors[match["instance_id"]].append(color)
    features = []
    preserve = []
    uses = Counter(b["tags"]["building"] for b in buildings)
    for i, b in enumerate(buildings):
        use = b["tags"]["building"]
        if use not in ("house", "residential", "yes", "detached", "garage", "shed") and uses[use] == 1:
            preserve.append(i)
        poly = Polygon(b["footprint_xy"])
        compactness = poly.area / poly.length**2
        rgb = colors[b["instance_id"]]
        features.append(
            [
                math.log(poly.area),
                compactness,
                b["eave_height_m"],
                b["ridge_height_m"] - b["eave_height_m"],
                b["yard"]["grass_fraction"],
                *(b["roof_rgbnir"] or [np.nan] * 4),
                *(np.median(rgb, axis=0) if rgb else [np.nan] * 3),
            ]
        )
    x = np.array(features)
    for col in x.T:
        valid = np.isfinite(col)
        col[~valid] = np.median(col[valid]) if valid.any() else 0
    labels = adaptive_groups(x, preserve)
    groups = []
    scaled = (x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-8)
    for group in np.unique(labels):
        members = np.flatnonzero(labels == group)
        center = scaled[members].mean(axis=0)
        members = members[np.argsort(np.linalg.norm(scaled[members] - center, axis=1))]
        items = [buildings[i] for i in members]
        for item in items:
            item["group_id"] = int(group)
        groups.append(
            {
                "group_id": int(group),
                "instance_ids": [b["instance_id"] for b in items],
                "median_area_m2": round(math.exp(float(np.median(x[members, 0]))), 1),
                "median_eave_m": round(float(np.median(x[members, 2])), 1),
                "roofs": dict(Counter(b["roof_type"] for b in items)),
                "yards": dict(Counter(b["yard"]["cover"] for b in items)),
            }
        )
    return groups


def _aerial(rasters, b, size, context=False):
    polygon = Polygon(b["footprint_xy"])
    x, y = polygon.centroid.coords[0]
    w, s, e, n = polygon.bounds
    d = max(10, 1.22 * max(e - x, x - w, n - y, y - s))
    width, height = size
    if context:
        d *= 1.9
    dx = d * width / height
    pixels = rasters.sample("naip", (x - dx, y - d, x + dx, y + d), (height, width))
    im = Image.fromarray(np.nan_to_num(pixels[..., :3]).astype("uint8"))
    draw = ImageDraw.Draw(im)
    draw.line(
        [
            ((px - x + dx) * width / (2 * dx), (y + d - py) * height / (2 * d))
            for px, py in polygon.exterior.coords
        ],
        fill="#f7d35a",
        width=2,
    )
    return im


def contact_sheets(rasters, buildings, groups, photos):
    project = rasters.project
    folder = project.observations / "groups"
    folder.mkdir(exist_ok=True)
    by_id = {b["instance_id"]: b for b in buildings}
    matches = defaultdict(list)
    for photo in photos:
        for match in photo["matches"]:
            if match["kind"] == "building":
                matches[match["instance_id"]].append((match, photo))
    title = ImageFont.load_default(size=25)
    body = ImageFont.load_default(size=18)
    small = ImageFont.load_default(size=15)
    for g in groups:
        ids = g["instance_ids"]
        group_id = g["group_id"]
        pairs = sorted(
            (pair for i in ids for pair in matches[i]),
            key=lambda pair: (not pair[0]["direction_known"], pair[0]["distance_m"]),
        )
        street = {}
        used = set()
        for match, photo in pairs:
            i = match["instance_id"]
            if i not in street and photo["id"] not in used:
                street[i] = (match, photo)
                used.add(photo["id"])
        selected = list(dict.fromkeys([ids[0], *list(street)[:3], *ids[:6]]))[:6]
        g["representatives"] = selected
        canvas = Image.new("RGB", (904, 92 + len(selected) * 252), "#f1f2ed")
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (18, 12), f"Group {group_id}    /    {len(ids)} structures", font=title, fill="#142f34"
        )
        draw.text(
            (18, 51),
            f"Median area (m2) {g['median_area_m2']}    |    Eave {g['median_eave_m']} m    |    "
            + "    ".join(f"{k} {n}" for k, n in g["roofs"].items()),
            font=body,
            fill="#295557",
        )
        for j, i in enumerate(selected):
            b = by_id[i]
            y = 85 + j * 252
            draw.rectangle((12, y, 892, y + 244), fill="white")
            canvas.paste(_aerial(rasters, b, (226, 226)), (21, y + 9))
            draw.text((264, y + 19), f"Building {i}", font=body, fill="#142f34")
            bands = b["roof_rgbnir"]
            info = [
                b["osm_id"],
                f"{b['roof_type'].title()}   {b['roof_azimuth_deg']:.0f}°",
                f"Eave {b['eave_height_m']:.1f} m    Ridge {b['ridge_height_m']:.1f} m",
                "Roof RGB + NIR (DN)",
                " / ".join(str(round(v)) for v in bands) if bands else "No valid pixels",
                b["yard"]["cover"].replace("_", " ").title(),
            ]
            draw.multiline_text((264, y + 53), "\n".join(info), spacing=10, font=small, fill="#37565a")
            if i in street:
                match, photo = street[i]
                with Image.open(project.root / photo["thumbnail"]) as im:
                    image = ImageOps.contain(im, (369, 198))
                    canvas.paste(image, (701 - image.width // 2, y + 10))
                label = "In view" if match["direction_known"] else "Candidate | unknown bearing"
                draw.text(
                    (517, y + 215),
                    f"{label}   {match['distance_m']:.0f} m   {photo['source']}",
                    font=small,
                    fill="#37565a",
                )
            else:
                canvas.paste(_aerial(rasters, b, (369, 198), context=True), (517, y + 10))
                draw.text((517, y + 215), "NAIP   |   Surrounding lots", font=small, fill="#37565a")
        canvas.save(folder / f"group_{group_id}_sheet.png")
    for path in folder.glob("group_*_sheet.png"):
        if path.stem.split("_")[1].isdigit() and int(path.stem.split("_")[1]) > len(groups):
            path.unlink()
    save_json(project.observations / "groups.json", groups)
