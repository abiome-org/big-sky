"""North-up orbital comparison of simulated images with NAIP, Sentinel-2 or any aligned GeoTIFF.

NAIP is sampled onto the simulation grid and compared in normalized display DN.
Coarser references, such as 10 m Sentinel-2, keep their native pixels: the
simulation is area-averaged onto them, then compared either in display DN or,
with raw simulated reflectance, in linear reflectance.
"""

import math
from datetime import date
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject

from ...analysis.rasters import Rasters
from ...analysis.spectral import ndvi
from ...project import load_json, save_json

SOURCES = {"naip": "NAIP", "sentinel2": "Sentinel-2"}
# Surface reflectance shown as full display white, matching bright dry soil and roofs.
REFLECTANCE_WHITE = 0.35
# SatelliteSensorSpec's default display gamma, used when the tile records none.
DISPLAY_GAMMA = 1.75


def _correlation(a, b):
    x = a - a.mean()
    y = b - b.mean()
    denom = math.sqrt(float(np.mean(x * x)) * float(np.mean(y * y)))
    if denom < 1e-12:
        return None
    return float(np.clip(np.mean(x * y) / denom, -1, 1))


def metrics(real, sim):
    """Compare aligned HWC arrays with RGB or RGB+NIR channels in [0,1]."""
    if real.shape != sim.shape or real.ndim != 3 or real.shape[-1] not in (3, 4):
        raise ValueError("Expected aligned RGB or RGB+NIR arrays")
    valid = np.isfinite(real).all(axis=2) & np.isfinite(sim).all(axis=2)
    if not valid.any():
        raise ValueError("No pixels with paired observations")
    a, b = real[valid], sim[valid]
    delta = b - a
    bands = {
        name: {
            "mae": float(np.mean(np.abs(d))),
            "rmse": float(np.sqrt(np.mean(d * d))),
            "bias": float(np.mean(d)),
        }
        for name, d in zip(("red", "green", "blue", "nir"), delta.T, strict=False)
    }
    weights = np.array([0.2126, 0.7152, 0.0722])
    x = a[:, :3] @ weights
    y = b[:, :3] @ weights
    # One SSIM window per physical patch, with unit-range stabilization.
    mx, my = x.mean(), y.mean()
    cov = np.mean((x - mx) * (y - my))
    ssim = (
        (2 * mx * my + 0.01**2)
        * (2 * cov + 0.03**2)
        / ((mx**2 + my**2 + 0.01**2) * (x.var() + y.var() + 0.03**2))
    )
    rgb = delta[:, :3]
    result = {
        "pixels": len(a),
        "rgb_mae": float(np.mean(np.abs(rgb), dtype=np.float64)),
        "rgb_rmse": float(np.sqrt(np.mean(rgb * rgb, dtype=np.float64))),
        "bands": bands,
        "ssim": float(ssim),
        "ncc": _correlation(x, y),
    }
    # Report real and simulated edge energy on exactly the same valid
    # neighbours. A lower pixel error can otherwise hide lost fine detail.
    for name, data in (("real", real), ("sim", sim)):
        light = data[..., :3] @ weights
        total, count = 0.0, 0
        for axis, pairs in enumerate((valid[1:] & valid[:-1], valid[:, 1:] & valid[:, :-1])):
            differences = np.diff(light, axis=axis)[pairs]
            total += np.sum(np.square(differences))
            count += differences.size
        result[f"{name}_gradient_rms"] = math.sqrt(total / count) if count else None
    if a.shape[1] == 4:
        v = ndvi(a[:, 0], a[:, 3])
        u = ndvi(b[:, 0], b[:, 3])
        result.update(ndvi_correlation=_correlation(v, u), ndvi_mae=float(np.mean(np.abs(v - u))))
    return result




def display_reflectance(reflectance, gamma=DISPLAY_GAMMA):
    """Normalized display values for linear reflectance in the last axis (one gamma per band)."""
    scaled = np.clip(np.asarray(reflectance, dtype="float32") / REFLECTANCE_WHITE, 0, 1)
    return scaled ** (1 / np.asarray(gamma, dtype="float32"))


def block_labels(src_shape, src_bounds, dst_bounds, dst_shape):
    """For each source pixel, 1 + the flat index of the destination pixel holding its centre, else 0.

    Bounds are (west, south, east, north) of north-up grids in the same metric frame.
    """
    rows, cols = src_shape
    w, s, e, n = src_bounds
    dw, ds, de, dn = dst_bounds
    out_rows, out_cols = dst_shape
    x = w + (np.arange(cols) + 0.5) * (e - w) / cols
    y = n - (np.arange(rows) + 0.5) * (n - s) / rows
    col = np.floor((x - dw) * out_cols / (de - dw)).astype(np.int64)
    row = np.floor((dn - y) * out_rows / (dn - ds)).astype(np.int64)
    col = np.where((col >= 0) & (col < out_cols), col, -1)
    row = np.where((row >= 0) & (row < out_rows), row, -1)
    labels = row[:, None] * out_cols + col[None, :] + 1
    labels[(row[:, None] < 0) | (col[None, :] < 0)] = 0
    return labels


def block_mean(data, labels, count):
    """NaN-aware mean of each label 1..count. Shape (count,) or (count, bands); NaN where empty."""
    data = np.asarray(data, dtype="float64")
    flat = labels.ravel()
    values = data.reshape(flat.size, -1)
    out = np.full((count, values.shape[1]), np.nan)
    for band in range(values.shape[1]):
        v = values[:, band]
        keep = (flat > 0) & np.isfinite(v)
        total = np.bincount(flat[keep], weights=v[keep], minlength=count + 1)[1:]
        n = np.bincount(flat[keep], minlength=count + 1)[1:]
        out[n > 0, band] = total[n > 0] / n[n > 0]
    return out[:, 0] if data.ndim == labels.ndim else out


def _tile_gamma(project, tile):
    """Per-band display gamma of the tile's sensor, so Sentinel-2 is encoded like the render."""
    path = project.tile_path(*tile)
    gamma = load_json(path).get("sensor", {}).get("display_gamma") if path.is_file() else None
    return np.asarray(gamma if gamma else [DISPLAY_GAMMA] * 4, dtype="float32")


def _load_sim(sim_path, cir_path=None, raw_path=None):
    """Simulated RGB(+NIR) in display DN from PNGs, or linear reflectance from raw float32."""
    with Image.open(sim_path) as image:
        sim = np.array(image.convert("RGB"), dtype="float32") / 255
    if raw_path:
        raw_path = Path(raw_path)
        rgb = np.fromfile(raw_path, dtype="<f4")
        if rgb.size != sim.shape[0] * sim.shape[1] * 3:
            raise ValueError(f"{raw_path} does not hold interleaved RGB matching {sim_path}")
        sim = rgb.reshape(*sim.shape[:2], 3)
        nir_path = raw_path.with_name(raw_path.name.replace("_rgb.f32", "_nir.f32"))
        if nir_path != raw_path and nir_path.is_file():
            nir = np.fromfile(nir_path, dtype="<f4")
            if nir.size != sim.shape[0] * sim.shape[1]:
                raise ValueError(f"{nir_path} does not match {raw_path}")
            sim = np.dstack([sim, nir.reshape(sim.shape[:2])])
        return sim, "reflectance"
    if cir_path:
        with Image.open(cir_path) as image:
            nir = np.array(image.convert("RGB"), dtype="float32")[..., 0] / 255
        if nir.shape != sim.shape[:2]:
            raise ValueError("CIR and RGB dimensions must match")
        sim = np.dstack([sim, nir])
    return sim, "display"


def _native_window(src, project, bounds):
    """Whole reference pixels inside project-XY bounds, and those pixels' own bounds."""
    t = src.transform
    if t.b or t.d or t.e >= 0:
        raise ValueError("Expected a north-up reference GeoTIFF")
    if src.crs != project.crs:
        raise ValueError(f"Reference CRS {src.crs} differs from the project CRS {project.crs}")
    west, south, east, north = project.utm_bounds(bounds)
    height = -t.e
    col0 = max(0, math.ceil((west - t.c) / t.a - 1e-6))
    col1 = min(src.width, math.floor((east - t.c) / t.a + 1e-6))
    row0 = max(0, math.ceil((t.f - north) / height - 1e-6))
    row1 = min(src.height, math.floor((t.f - south) / height + 1e-6))
    if col1 <= col0 or row1 <= row0:
        raise ValueError("The reference has no whole pixel inside the tile")
    ox, oy = project.origin
    grid = (t.c + col0 * t.a - ox, t.f - row1 * height - oy, t.c + col1 * t.a - ox, t.f - row0 * height - oy)
    window = rasterio.windows.Window(col0, row0, col1 - col0, row1 - row0)
    return window, grid


def _pair(project, tile, sim, units, source="naip", ref_tif=None):
    """Reference and simulation on one comparison grid with the bounds of that grid.

    NAIP DN become display values in [0, 1]. Sentinel-2 reflectance is display
    encoded with the tile's sensor gamma unless the simulation is raw reflectance.
    """
    if source not in SOURCES:
        raise ValueError(f"Unknown reference source {source}; choose from {', '.join(SOURCES)}")
    bounds = project.grid.tile_bounds(*tile)
    bands = sim.shape[-1]
    if source == "naip":
        if units == "reflectance":
            raise ValueError("Raw reflectance needs a Sentinel-2 reference; NAIP records display DN")
        with Rasters(project) as rasters:
            name = "naip"
            if ref_tif:
                name = "reference"
                rasters.files[name] = rasters.enter_context(rasterio.open(ref_tif))
            elif name not in rasters.files:
                raise ValueError(f"Missing {project.ingested / 'naip.tif'}. Run sierra ingest --sources naip")
            if rasters.files[name].count < bands:
                raise ValueError(f"The reference has fewer than {bands} bands")
            real = rasters.sample(name, bounds, sim.shape[:2])[..., :bands] / 255
        return real, sim, bounds
    path = Path(ref_tif or project.ingested / "sentinel2_rgbn.tif")
    if not path.is_file():
        raise ValueError(f"Missing {path}. Run sierra ingest --sources sentinel2")
    with rasterio.open(path) as src:
        if src.count < 4:
            raise ValueError(f"{path} is not a four-band RGB+NIR reflectance mosaic")
        window, grid = _native_window(src, project, bounds)
        real = np.moveaxis(src.read([1, 2, 3, 4], window=window, out_dtype="float32"), 0, -1)
        if src.nodata is not None and np.isfinite(src.nodata):
            real[real == src.nodata] = np.nan
    real = real[..., :bands]
    src_t = from_bounds(*bounds, sim.shape[1], sim.shape[0])
    dst_t = from_bounds(*grid, real.shape[1], real.shape[0])
    src_bands = np.ascontiguousarray(np.moveaxis(sim, -1, 0), dtype="float32")
    dst_bands = np.full((bands, *real.shape[:2]), np.nan, dtype="float32")
    sim_gsd = max((bounds[2] - bounds[0]) / sim.shape[1], (bounds[3] - bounds[1]) / sim.shape[0])
    ref_gsd = min((grid[2] - grid[0]) / real.shape[1], (grid[3] - grid[1]) / real.shape[0])
    method = Resampling.average if sim_gsd <= ref_gsd * 1.05 else Resampling.bilinear
    reproject(
        source=src_bands,
        destination=dst_bands,
        src_transform=src_t,
        src_crs=project.crs,
        dst_transform=dst_t,
        dst_crs=project.crs,
        resampling=method,
        src_nodata=np.nan,
        dst_nodata=np.nan,
    )
    averaged = np.moveaxis(dst_bands, 0, -1)
    if units == "display":
        real = display_reflectance(real, _tile_gamma(project, tile)[:bands])
    return real, averaged.astype("float32"), grid


def _display(data, units):
    """Values in [0, 1] for PNG output."""
    return display_reflectance(data) if units == "reflectance" else data


def _upscaled(pixels, minimum=200):
    factor = max(1, math.ceil(minimum / max(1, pixels.shape[1])))
    return np.repeat(np.repeat(pixels, factor, axis=0), factor, axis=1)


def _to_image(data):
    return Image.fromarray(np.clip(np.nan_to_num(data) * 255, 0, 255).round().astype("uint8"))


def _compare(path, real, sim, label="NAIP"):
    pair = _upscaled(np.concatenate([real[..., :3], sim[..., :3]], axis=1), 400)
    im = _to_image(pair)
    canvas = Image.new("RGB", (im.width, im.height + 25), "#142f34")
    canvas.paste(im, (0, 25))
    draw = ImageDraw.Draw(canvas)
    draw.text((5, 5), label, fill="white")
    draw.text((5 + im.width // 2, 5), "Simulation", fill="white")
    canvas.save(path)


def residual(
    project,
    tile,
    sim_path,
    cir_path=None,
    top_k=5,
    *,
    source="naip",
    ref_tif=None,
    sim_raw=None,
    out=None,
    patch_m=100,
):
    """Score a north-up orbital render of a tile and rank its worst ``patch_m`` patches.

    ``source`` names the reference sensor: ingested NAIP or the Sentinel-2 RGB+NIR
    mosaic, or ``ref_tif`` holding that sensor's bands (``naip_post.tif``,
    ``s2_post_rgbn.tif``). ``sim_raw`` is the render's ``<name>_rgb.f32``; its
    ``_nir.f32`` sibling is read when present, comparing linear reflectance.
    """
    sim, units = _load_sim(sim_path, cir_path, sim_raw)
    real, sim, grid = _pair(project, tile, sim, units, source, ref_tif)
    label = SOURCES[source]
    w, s, e, n = grid
    rows, cols = real.shape[:2]
    output = Path(out) if out else project.root / "residuals" / project.tile_path(*tile).stem
    output.mkdir(parents=True, exist_ok=True)
    report = metrics(real, sim)
    # Preserve error magnitude across acquisitions. Transparent pixels have
    # no paired reference, while black pixels are observations with zero error.
    paired = np.isfinite(real).all(axis=2) & np.isfinite(sim).all(axis=2)
    shown_real, shown_sim = _display(real, units), _display(sim, units)
    _to_image(np.where(paired[..., None], shown_real[..., :3], 0)).save(output / "reference_rgb.png")
    _to_image(np.where(paired[..., None], shown_sim[..., :3], 0)).save(output / "sim_rgb.png")
    scale = 1 / REFLECTANCE_WHITE if units == "reflectance" else 1
    error_rgb = np.abs(real[..., :3] - sim[..., :3]) * scale
    diff = np.dstack([np.where(paired[..., None], error_rgb, 0), paired])
    Image.fromarray(np.clip(np.nan_to_num(diff) * 255, 0, 255).round().astype("uint8")).save(
        output / "abs_rgb.png"
    )
    report.update(
        sim=str(sim_path),
        sim_cir=str(cir_path) if cir_path else None,
        sim_raw=str(sim_raw) if sim_raw else None,
        reference=label,
        reference_path=str(ref_tif) if ref_tif else None,
        units="linear reflectance" if units == "reflectance" else "normalized display DN",
        grid_spacing_m=[(n - s) / rows, (e - w) / cols],
        grid_bounds_xy=list(grid),
        absolute_rgb="abs_rgb.png",
        absolute_rgb_scale=scale,
        reference_rgb="reference_rgb.png",
        sim_rgb="sim_rgb.png",
        patch_size_m=patch_m,
    )
    if source == "sentinel2" and units == "display":
        report["warning"] = (
            "Sentinel-2 display DN mode compares display-encoded render PNGs against gamma-encoded L2A "
            "surface reflectance; pass --sim-raw for linear surface-reflectance comparison."
        )
    patches = []
    for y in range(math.ceil((n - s) / patch_m)):
        for x in range(math.ceil((e - w) / patch_m)):
            left, right = [min(cols, round(i * patch_m * cols / (e - w))) for i in (x, x + 1)]
            top, bottom = [min(rows, round(i * patch_m * rows / (n - s))) for i in (y, y + 1)]
            sl = np.s_[top:bottom, left:right]
            if right <= left or bottom <= top or not paired[sl].any():
                continue
            patch = metrics(real[sl], sim[sl])
            error = np.mean([band["mae"] for band in patch["bands"].values()])
            patch.update(
                score=float(error + 0.5 * (1 - patch["ssim"])),
                bounds_xy=[
                    w + x * patch_m,
                    max(s, n - (y + 1) * patch_m),
                    min(e, w + (x + 1) * patch_m),
                    n - y * patch_m,
                ],
                pixels_xyxy=[left, top, right, bottom],
            )
            patches.append(patch)
    patches.sort(key=lambda p: -p["score"])
    for rank, patch in enumerate(patches[:top_k], 1):
        left, top, right, bottom = patch["pixels_xyxy"]
        sl = np.s_[top:bottom, left:right]
        patch["comparison"] = f"worst_{rank}.png"
        _compare(output / patch["comparison"], shown_real[sl], shown_sim[sl], label)
    report["patches"] = patches
    save_json(output / "metrics.json", report)
    return report


# Event change -----------------------------------------------------------------


def colorize_diverging(values, limit):
    """Loss red, no change white, gain green. NaN is black."""
    t = np.clip(np.asarray(values, dtype="float32") / limit, -1, 1)
    loss, gain = np.clip(-t, 0, 1), np.clip(t, 0, 1)
    rgb = np.stack([1 - 0.25 * gain, 1 - 0.85 * loss - 0.3 * gain, 1 - 0.85 * loss - 0.75 * gain], -1)
    return np.where(np.isfinite(t)[..., None], rgb, 0)


def colorize_heat(values):
    """Values in [0, 1] from black through red and orange to pale yellow. NaN is dark blue-grey."""
    t = np.clip(np.asarray(values, dtype="float32"), 0, 1)
    rgb = np.stack([np.clip(2.2 * t, 0, 1), np.clip(2 * t - 0.6, 0, 1), np.clip(3 * t - 2.2, 0, 1)], -1)
    return np.where(np.isfinite(values)[..., None], rgb, np.array([0.12, 0.14, 0.18]))


def panel_sheet(panels, path, *, columns=3, cell=320, title=""):
    """Label ``(text, HxWx3 array in [0, 1])`` panels on one PNG, nearest-neighbour scaled."""
    images = []
    for _, data in panels:
        image = _to_image(np.asarray(data)[..., :3])
        height = max(1, round(image.height * cell / image.width))
        method = Image.NEAREST if image.width < cell else Image.BOX
        images.append(image.resize((cell, height), method))
    columns = min(columns, len(images))
    rows = math.ceil(len(images) / columns)
    gap, label_h, title_h = 10, 22, 30 if title else 0
    cell_h = max(i.height for i in images)
    sheet = Image.new("RGB", (gap + columns * (cell + gap), title_h + gap + rows * (cell_h + label_h + gap)),
                      (14, 15, 17))
    draw = ImageDraw.Draw(sheet)
    if title:
        draw.text((gap, 10), title, fill=(236, 237, 239))
    for i, ((label, _), image) in enumerate(zip(panels, images, strict=True)):
        x = gap + (i % columns) * (cell + gap)
        y = title_h + gap + (i // columns) * (cell_h + label_h + gap)
        sheet.paste(image, (x, y))
        draw.text((x, y + image.height + 5), label, fill=(190, 193, 200))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return Path(path)


def _ndvi(data):
    return ndvi(data[..., 0], data[..., 3])


def _pearson(a, b):
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 2:
        return None
    return _correlation(a[valid].astype("float64"), b[valid].astype("float64"))


def _iso_date(value):
    if not value:
        return None
    text = str(value).strip()[:10]
    try:
        date.fromisoformat(text)
    except ValueError:
        return None
    return text


def compare_orbital_change(
    project,
    tile,
    sim_pre,
    sim_post,
    real_pre,
    real_post,
    *,
    source="sentinel2",
    sim_pre_cir=None,
    sim_post_cir=None,
    sim_pre_raw=None,
    sim_post_raw=None,
    pre_date=None,
    post_date=None,
    out=None,
):
    """Compare simulated with observed change between pre- and post-event orbital images.

    ``sim_*`` are north-up RGB renders of the tile, with CIR PNGs or raw
    ``_rgb.f32`` (plus ``_nir.f32``) for the near infrared. ``real_*`` are aligned
    GeoTIFFs of ``source``: ``naip_pre/post.tif`` or ``s2_pre/post_rgbn.tif``.
    Reports the post-event RGB and NIR error and SSIM, and the Pearson r and MAE
    between observed and simulated NDVI change, and writes ``orbital_change_sheet.png``.
    """
    pairs = {}
    for stage, image, cir, raw, reference in (
        ("pre", sim_pre, sim_pre_cir, sim_pre_raw, real_pre),
        ("post", sim_post, sim_post_cir, sim_post_raw, real_post),
    ):
        sim, units = _load_sim(image, cir, raw)
        if sim.shape[-1] < 4:
            raise ValueError(f"The {stage}-event simulation needs CIR or raw NIR for NDVI")
        pairs[stage] = (*_pair(project, tile, sim, units, source, reference), units)
    (real_a, sim_a, grid_a, units_a), (real_b, sim_b, grid_b, units_b) = pairs["pre"], pairs["post"]
    if real_a.shape != real_b.shape or not np.allclose(grid_a, grid_b) or units_a != units_b:
        raise ValueError("Pre- and post-event comparisons must share one grid and one unit")
    observed = _ndvi(real_b) - _ndvi(real_a)
    simulated = _ndvi(sim_b) - _ndvi(sim_a)
    valid = np.isfinite(observed) & np.isfinite(simulated)
    if not valid.any():
        raise ValueError("No pixels observed in all four images")
    output = Path(out) if out else project.root / "residuals" / f"{project.tile_path(*tile).stem}_change"
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "reference": SOURCES[source],
        "units": "linear reflectance" if units_a == "reflectance" else "normalized display DN",
        "grid_bounds_xy": list(grid_a),
        "pixels": int(valid.sum()),
        "delta_ndvi": {
            "pearson_r": _pearson(observed, simulated),
            "mae": float(np.mean(np.abs(observed - simulated)[valid])),
            "observed_mean": float(observed[valid].mean()),
            "simulated_mean": float(simulated[valid].mean()),
        },
        "pre": metrics(real_a, sim_a),
        "post": metrics(real_b, sim_b),
        "sheet": "orbital_change_sheet.png",
    }
    post = report["post"]
    report["post_summary"] = {"rgb_mae": post["rgb_mae"], "nir_mae": post["bands"]["nir"]["mae"],
                              "ssim": post["ssim"], "ndvi_mae": post["ndvi_mae"]}
    pre_iso, post_iso = _iso_date(pre_date), _iso_date(post_date)
    warnings = []
    if source == "sentinel2" and units_a == "display":
        warnings.append(
            "Sentinel-2 display DN mode compares display-encoded PNGs against gamma-encoded L2A "
            "surface reflectance; pass --sim-pre-raw and --sim-post-raw for linear reflectance."
        )
    if pre_iso or post_iso:
        gap_days = (date.fromisoformat(post_iso) - date.fromisoformat(pre_iso)).days if pre_iso and post_iso else None
        report["acquisition_dates"] = {"pre": pre_iso, "post": post_iso, "gap_days": gap_days}
        if gap_days is not None and gap_days > 180:
            warnings.append(
                f"{SOURCES[source]} acquisitions span {gap_days} days ({pre_iso} to {post_iso}); "
                "seasonal vegetation or post-event regrowth dominates change metrics."
            )
    if warnings:
        report["warnings"] = warnings
    label = SOURCES[source]
    pre_tag = f"{label} pre ({pre_iso})" if pre_iso else f"{label} pre"
    post_tag = f"{label} post ({post_iso})" if post_iso else f"{label} post"
    shown = {name: _display(data, units_a) for name, data in
             (("real_pre", real_a), ("real_post", real_b), ("sim_pre", sim_a), ("sim_post", sim_b))}
    for name, data in shown.items():
        _to_image(data[..., :3]).save(output / f"{name}_rgb.png")
    limit = max(0.2, float(np.nanpercentile(np.abs(observed[valid]), 98)))
    panel_sheet(
        [(pre_tag, shown["real_pre"]), (post_tag, shown["real_post"]),
         (f"{label} NDVI change (±{limit:.2f})", colorize_diverging(observed, limit)),
         ("Simulation pre", shown["sim_pre"]), ("Simulation post", shown["sim_post"]),
         (f"Simulated NDVI change, r={report['delta_ndvi']['pearson_r'] or 0:.2f}",
          colorize_diverging(simulated, limit))],
        output / report["sheet"],
        title=f"{project.tile_path(*tile).stem}: observed vs simulated change",
    )
    save_json(output / "change_metrics.json", report)
    return report
