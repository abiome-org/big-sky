"""Estimate a survey-wide display response and effective spatial resolution."""

import numpy as np
from rasterio.windows import Window
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

from ...analysis.rasters import Patch
from ...analysis.spectral import display_response, luminance, ndvi


def _edge_response(image):
    """Measure signed optical transfer on isolated steps in linear light."""
    if min(image.shape) < 10:
        return np.empty((0, 4))
    gradient = np.abs(np.diff(image, axis=1))
    y, x = np.nonzero((gradient > 20) & (gradient == ndi.maximum_filter1d(gradient, 7)))
    # Disjoint five-row strips prevent counting every overlapping sample on
    # one short roof edge as independent evidence for the whole flight.
    keep = (x >= 4) & (x + 5 < image.shape[1]) & (y % 5 == 2) & (y + 2 < image.shape[0])
    y, x = y[keep], x[keep]
    strip = image[
        y[:, None, None] + np.arange(-2, 3)[None, :, None], x[:, None, None] + np.arange(-4, 6)
    ]
    left, right = strip[:, :, :3], strip[:, :, -3:]
    a, b = left.mean((1, 2)), right.mean((1, 2))
    # Require two uniform plateaus with enough contrast above compression
    # and sensor noise. Saturated edges bias the spread towards zero.
    step = np.abs(b - a)
    good = (step > 55) & (np.maximum(a, b) < 246)
    good &= (left.std((1, 2)) < 0.07 * step) & (right.std((1, 2)) < 0.07 * step)
    profiles = (strip[good] - a[good, None, None]) / (b - a)[good, None, None]
    # The difference of the two integrals measures displacement in pixels.
    shift = (profiles[:, 0] - profiles[:, -1]).sum(axis=1)
    step = profiles[np.abs(shift) < 1.2, 2, 1:-1]
    # A normalized, symmetric kernel conserves the area under a step.
    # Its excess area gives the subpixel offset from the nearest boundary.
    # Reject phases near a pixel centre where Nyquist is unobservable.
    phase = step.sum(axis=1) - 4
    keep = np.abs(phase) < 1 / 3
    phase = phase[keep, None]
    omega = np.pi * np.arange(1, 5) / 4
    measured = np.diff(step[keep], axis=1) @ np.exp(1j * np.outer(np.arange(-3, 4), omega))
    # The ideal pixel-integrated edge already has a two-sample derivative.
    # Remove just that aperture, leaving the optics and survey processing.
    ideal = 1 + np.abs(phase) * (np.exp(-1j * np.sign(phase) * omega) - 1)
    return (measured / ideal).real


def calibrate(naip):
    """Use native samples across the survey, independent of tile and render size."""

    def starts(size):
        n = min(4, max(1, size // 256))
        width = min(size // n, 384)
        return [(round(x), width) for x in np.linspace(0, size - width, n)]

    patches = []
    for y, h in starts(naip.height):
        for x, w in starts(naip.width):
            data = naip.read(window=Window(x, y, w, h)).transpose(1, 2, 0)
            patches.append(data)
    pixels = np.concatenate([data.reshape(-1, 4) for data in patches])
    pixels = pixels[np.isfinite(pixels).all(axis=1)]
    if len(pixels) == 0:
        raise ValueError("No valid four-band survey sample for camera calibration")
    light = luminance(pixels)
    low, high, bright = np.percentile(light, [0.25, 1, 99.75])
    if len(light) < 128 or bright - low < 55:
        return [0.0] * 4, {}, 0
    observed = np.percentile(pixels, 0.5, axis=0)
    # Atmospheric path radiance decreases monotonically with wavelength
    # (B >= G >= R >= NIR). Never treat shaded green vegetation as an
    # additive green display pedestal.
    b = float(observed[2])
    g = min(float(observed[1]), b)
    r = min(float(observed[0]), g)
    nir = min(float(observed[3]), r)
    dark = np.array([r, g, b, nir], dtype="float64")
    sensor = {}
    # The delivered display curve can have a colored shadow floor even
    # when the path-radiance prior used to infer physical albedos cannot.
    # Fit the display separately, regularizing the exponent toward a
    # neutral mid-grey response for surveys with a strong vegetation cast.
    black, gamma = display_response(tuple(observed))
    _, neutral = display_response(tuple(dark))
    gamma = (gamma + neutral) / 2
    if np.any(black):
        sensor["display_black_dn"] = black.tolist()
    if not np.allclose(gamma, 1.75):
        sensor["display_gamma"] = gamma.tolist()
    edges = []
    for patch in patches:
        linear = np.clip((patch - black) / (255 - black), 0, 1) ** gamma
        light = 255 * luminance(linear)
        edges.extend((_edge_response(light), _edge_response(light.T)))
    response = np.concatenate(edges)
    response = response[np.isfinite(response).all(axis=1)]
    if len(response) >= 64:
        # Shadows and mixed vegetation can have uniform plateaus but a
        # physically soft transition. Rank complete edges by their central
        # line-spread tap and take the median of the sharper half. Keeping
        # bands together avoids constructing a peak from unrelated edges.
        sharpness = response[:, :-1].sum(axis=1) + 0.5 * response[:, -1]
        edges = response[sharpness >= np.median(sharpness)]
        transfer = np.r_[1, np.median(edges, axis=0)]
        if np.all(transfer <= 1.5) and np.all(transfer[:-1] > 0):
            transfer[-1] = max(0, transfer[-1])
            taps = np.fft.irfft(transfer)[:5]
            taps[-1] *= 0.5  # +4 and -4 share the periodic endpoint
            sensor["line_spread"] = taps.tolist()
    return dark.tolist(), sensor, len(response)


def _offset(patch, spacing):
    """Correlate map outlines with visible and vegetation-index edges."""
    margin = int(np.ceil(5 / spacing))
    if min(patch.shape) < 4 * margin:
        return None
    outline = patch.rasters.mask(patch.bounds, patch.shape).astype("float32")
    edge = ndi.gaussian_gradient_magnitude(outline, 0.8)[margin:-margin, margin:-margin]
    if edge.sum() * spacing < 100:
        return None
    naip = patch.read("naip")
    green = ndvi(naip[..., 0], naip[..., 3])
    contrast = ndi.gaussian_gradient_magnitude(luminance(naip) / 255, 0.8)
    contrast += ndi.gaussian_gradient_magnitude(green, 0.8)
    edge -= edge.mean()
    contrast = np.nan_to_num(contrast - np.nanmean(contrast))
    norm = edge.size * edge.std() * contrast.std()
    if norm <= 0:
        return None
    scores = fftconvolve(contrast, edge[::-1, ::-1], mode="valid") / norm
    i, j = np.unravel_index(scores.argmax(), scores.shape)
    peak = scores[i, j]
    if peak < 0.04 or min(i, j) == 0 or max(i, j) == 2 * margin:
        return None

    def vertex(a, b, c):
        return (c - a) / (2 * (2 * b - a - c)) if b > min(a, c) else 0

    x = j - margin + vertex(*scores[i, j - 1 : j + 2])
    y = i - margin + vertex(*scores[i - 1 : i + 2, j])
    return np.array([x, -y]) * spacing


def register_buildings(rasters, buildings):
    """Register contiguous groups of map footprints before sampling materials."""
    w, s, e, n = rasters.project.grid.bounds
    spacing = rasters.naip_gsd
    # Adjacent flight strips can have different residual displacements. Each
    # block votes once. Individual houses never fit their own translations.
    nx, ny = np.ceil(np.array([e - w, n - s]) / 160).astype(int)
    dx, dy = (e - w) / nx, (n - s) / ny
    cols, rows = round(dx / spacing), round(dy / spacing)
    if not buildings or not cols or not rows or nx * ny < 3:
        return None
    groups = {}
    for index, polygon in enumerate(rasters.polygons):
        center = polygon.centroid
        key = (
            int(np.clip((center.x - w) / dx, 0, nx - 1)),
            int(np.clip((center.y - s) / dy, 0, ny - 1)),
        )
        groups.setdefault(key, []).append(index)
    offsets = {}
    for i, j in groups:
        x, y = w + i * dx, s + j * dy
        patch = Patch(rasters, (x, y, x + dx, y + dy), shape=(rows, cols))
        offset = _offset(patch, spacing)
        if offset is not None:
            offsets[i, j] = offset

    regions = []
    tolerance = max(0.75, 1.5 * spacing)
    remaining = set(offsets)
    while remaining:
        seed = remaining.pop()
        cells = [seed]
        for i, j in cells:
            for key in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if key in remaining and np.linalg.norm(offsets[key] - offsets[i, j]) < tolerance:
                    cells.append(key)
                    remaining.remove(key)
        if len(cells) < 3:
            continue
        shift = np.median([offsets[k] for k in cells], axis=0).round(3)
        cells = [k for k in cells if np.linalg.norm(offsets[k] - shift) < tolerance]
        if len(cells) < 3 or np.linalg.norm(shift) < spacing:
            continue
        for key in cells:
            for index in groups[key]:
                b = buildings[index]
                b["footprint_xy"] = (np.asarray(b["footprint_xy"]) + shift).tolist()
                b["holes_xy"] = [
                    (np.asarray(ring) + shift).tolist() for ring in b.get("holes_xy", [])
                ]
        regions.append(
            {"east_m": float(shift[0]), "north_m": float(shift[1]), "blocks": sorted(cells)}
        )
    if not regions:
        return None
    rasters.set_buildings(buildings)
    return {"cols": int(nx), "rows": int(ny), "regions": regions}
