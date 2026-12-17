"""Spectral measurements and crown delineation. NAIP is a DN-based prior."""

import math
from functools import lru_cache

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import brentq


def ndvi(red, nir):
    return np.clip((nir - red) / np.maximum(red + nir, 1e-6), -1, 1)


def median(values):
    values = values[np.isfinite(values)]
    if not values.size:
        return None
    return round(float(np.median(values)), 4)


# CIE 1931 2-deg D65 linear sRGB projection matching src/core/material.cpp.
CIE_RGB_WEIGHTS = np.array(
    [
        [0.012472708, -0.011259867, 0.083036423],
        [0.048370738, -0.057334767, 0.599642301],
        [-0.128685397, 0.100532764, 0.402114240],
        [-0.286279231, 0.458833811, 0.002912323],
        [0.170124721, 0.452236842, -0.056764304],
        [0.719679735, 0.090383275, -0.025718451],
        [0.401119378, -0.026883815, -0.004756043],
        [0.059897253, -0.006151320, -0.000444277],
        [0.003300092, -0.000356922, -0.000022213],
    ],
    dtype="float32",
)


def spectrum_rgbnir(spectrum):
    """Project a 12-band Knowledge Layer spectrum to linear sRGB + 850 nm NIR."""
    bands = np.asarray(spectrum, dtype="float32")
    rgb = np.clip(bands[:9] @ CIE_RGB_WEIGHTS, 0, 1)
    return np.array([rgb[0], rgb[1], rgb[2], bands[10]], dtype="float32")


def crown_response(species, health, elevation):
    """Estimate the return of the illuminated part of an isolated crown."""
    bands = species["spectra"]
    # Use the same health bins and leaf mixtures as the native prototypes.
    h = math.floor(10 * health + 0.5) * 0.1
    r = h * spectrum_rgbnir(bands["foliage_live_reflectance"])
    r += (1 - h) * spectrum_rgbnir(bands["foliage_dry_reflectance"])
    t = (0.35 + 0.65 * h) * spectrum_rgbnir(bands["foliage_live_transmittance"])
    # Coefficients from isolated, untinted crowns of all 47 tree species at
    # 35, 55 and 75 degrees elevation, health 0.8/0.9/1, 30 cm pixels. Fit
    # the sunlit median against reflected and transmitted light plus a
    # neutral specular term. NIR has much stronger multiple scattering.
    path = 1 / math.sin(math.radians(np.clip(elevation, 35, 75))) - 1
    response = 0.452 * r + 0.195 * t + 0.010 + 0.007 * path
    response[3] = r[3] * (0.822 * (r[3] + t[3]) + 0.169 * path)
    return response


@lru_cache(maxsize=32)
def display_response(dark):
    """Fit a monotone survey display curve through shade, grey and white."""
    black = np.zeros(4, dtype="float32")
    gamma = np.full(4, 1.75, dtype="float32")
    # Anchor the visible channels at the same 18% reference grey. A colored
    # shadow floor should not tint midtones or change their white balance.
    grey = 0.18 / 0.60
    ref = (0.01 / 0.60) ** (1 / 1.75)
    # The lower visible tail in daylight usually comes from occluded
    # surfaces. Model a 1% dark object under one fifth of open irradiance.
    # Keep NIR independent since even deeply shaded vegetation returns NIR.
    low = 0.01 * 0.2 / 0.60

    def pedestal(dn):
        return max(0, (dn - 255 * ref) / (1 - ref))

    level = luminance(np.asarray(dark))
    if 0 < level <= 55 and max(dark[:3]) < 100:
        base = pedestal(level)
        mid = base + (255 - base) * grey ** (1 / 1.75)

        def exponent(b):
            return math.log((mid - b) / (255 - b)) / math.log(grey)

        def shade(b):
            return b + (255 - b) * low ** exponent(b)

        for i, dn in enumerate(dark[:3]):
            if dn > shade(0):
                black[i] = brentq(lambda b, target=dn: shade(b) - target, 0, dn)
            gamma[i] = 1 / exponent(black[i])
    if dark[3] <= 55:
        tail = low ** (1 / gamma[3])
        black[3] = max(0, (dark[3] - 255 * tail) / (1 - tail))
    return black, gamma


def reflectance(naip, dark):
    """Invert the survey display response for an illuminated surface prior."""
    black, gamma = display_response(tuple(dark))
    signal = np.clip((np.asarray(naip, dtype="float32") - black) / (255 - black), 0, 1)
    albedo = 0.60 * signal**gamma
    # Soft floor for unresolved deep shade. Above twice the dark-object
    # reflectance the prior is exactly the inverse of the display curve.
    return albedo + 0.01 * np.maximum(1 - albedo / 0.02, 0) ** 2


def luminance(rgb):
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def sunlit(samples):
    """Select the illuminated population within one material or crown."""
    light = luminance(samples)
    return light >= max(0.035, 0.65 * np.percentile(light, 85))


def tint(measured, reference, low, high, strength=1):
    """Return visible multipliers and a separately observed infrared gain."""
    ratio = np.asarray(measured, dtype="float64") / np.maximum(
        np.asarray(reference, dtype="float64"), 0.01
    )
    scale = np.clip(ratio**strength, low, high).round(3).tolist()
    return scale[:3], scale[3]


def _inpaint(values, valid):
    """Push known samples down a pyramid, then diffuse back into holes only."""
    if valid.all():
        return values
    rows, cols = valid.shape
    pad = ((0, rows % 2), (0, cols % 2))
    shape = ((rows + 1) // 2, 2, (cols + 1) // 2, 2)
    weight = np.pad(valid, pad).reshape(shape).sum(axis=(1, 3), dtype="float32")
    weighted = np.where(valid[..., None], values, 0)
    sums = np.pad(weighted, (*pad, (0, 0))).reshape(*shape, 4).sum(axis=(1, 3))
    coarse = _inpaint(sums / np.maximum(weight[..., None], 1), weight > 0)
    filled = ndi.zoom(coarse, (2, 2, 1), order=1, mode="nearest", grid_mode=True)[:rows, :cols]
    np.copyto(filled, values, where=valid[..., None])
    for _ in range(3):
        neighbors = ndi.uniform_filter(filled, (3, 3, 1))
        np.copyto(filled, neighbors, where=~valid[..., None])
    return filled


def ground_prior(naip, dark, exclude, spacing, water=False, background=None, line_spread=None):
    albedo = reflectance(naip, dark)
    # A low return alone may be open water or a dark road. Only remove
    # shadow candidates close to an elevated caster.
    near = ndi.maximum_filter(exclude, size=2 * math.ceil(12 / spacing) + 1)
    shade = near & (luminance(albedo) < 0.045) & np.logical_not(water)
    valid = np.isfinite(albedo).all(axis=2) & ~exclude & ~shade
    if not valid.any():
        # A narrow boundary tile can be completely under canopy, even in
        # the surrounding rim. Never copy obscuring objects onto the ground.
        if background is None:
            raise ValueError("No unobscured NAIP ground samples")
        albedo[:] = background
        return albedo
    filled = _inpaint(albedo, valid)
    if line_spread is not None:
        # The observation already passed through the survey optics once.
        # Integrating a bilinear texel over its own pixel adds (1,6,1)/8.
        # Take one bounded inverse step on *exposed diffuse ground* before
        # relighting. This avoids division by small/zero transfer values.
        taps = np.asarray(line_spread)
        kernel = np.convolve(np.r_[taps[:0:-1], taps], [0.125, 0.75, 0.125])
        exposed = valid & np.logical_not(water)
        for band in np.moveaxis(filled, -1, 0):
            blurred = ndi.convolve1d(ndi.convolve1d(band, kernel, axis=1), kernel, axis=0)
            # Never invent a new local maximum or negative halo at a border.
            restored = np.clip(2 * band - blurred, ndi.minimum_filter(band, 3), ndi.maximum_filter(band, 3))
            np.copyto(band, restored, where=exposed)
    return filled


def landcover(albedo, hag, buildings, roads, slope_deg=0, water=False, paving=False):
    """Native terrain PartIds. Road surfaces have their own mesh and labels."""
    r, g, b, nir = albedo.transpose(2, 0, 1)
    green = ndvi(r, nir)
    light = luminance(albedo)
    exposed = (~np.isfinite(hag) | (hag < 0.8)) & ~(buildings | roads)
    bare = green < 0.14
    neutral = (b >= 0.76 * r) & (g >= 0.82 * r) & (g <= 1.17 * r)
    concrete = bare & ((neutral & (light > 0.22)) | paving)
    rock = (green <= 0.22) & ((slope_deg >= 34) | ((slope_deg > 15) & (light > 0.24)))
    wet = (nir < 0.08) & (((b > 1.15 * r) & (b > nir)) | ((light < 0.05) & bare))
    labels = np.ones(hag.shape, dtype="uint8")
    labels[exposed & concrete] = 14
    labels[exposed & (green > 0.22)] = 3
    labels[exposed & rock] = 2
    labels[exposed & (water | wet)] = 4
    return labels


def solar_panels(image, roof, azimuth, gsd):
    r, g, b, nir = image.transpose(2, 0, 1)
    mask = roof & (r < 90) & (b > r + 5) & (b >= g - 6) & (b - r < 45) & (nir < 95)
    components, _ = ndi.label(mask)
    for i, sl in enumerate(ndi.find_objects(components), 1):
        y, x = np.nonzero(components[sl] == i)
        area = len(x) * gsd**2
        if area < 2 or area > min(160, 0.65 * roof.sum() * gsd**2) or len(x) < 5:
            continue
        eigenvalues, vectors = np.linalg.eigh(np.cov([x, -y]))
        axis = math.degrees(math.atan2(*vectors[:, 1][::-1]))
        if eigenvalues[1] > 1.4 * eigenvalues[0] and abs((axis - azimuth + 45) % 90 - 45) < 15:
            return True
    return False


def yard_metrics(albedo, mask, summer, spring):
    green = ndvi(albedo[..., 0], albedo[..., 3])
    lawn = mask & (green > 0.22)
    a = median(ndvi(*summer.transpose(2, 0, 1))[lawn]) if summer.ndim == 3 else None
    b = median(ndvi(*spring.transpose(2, 0, 1))[lawn]) if spring.ndim == 3 else None
    fraction = float(lawn.sum() / max(1, mask.sum()))
    cover = "unknown"
    if mask.sum() >= 10:
        if fraction < 0.12:
            cover = "sparse_or_paved"
        elif a is not None and b is not None:
            if a >= 0.45 and a >= b - 0.08:
                cover = "likely_irrigated"
            elif a < 0.32 or a < b - 0.15:
                cover = "dry_grass"
            else:
                cover = "mixed"
    return {
        "cover": cover,
        "grass_fraction": round(fraction, 3),
        "naip_ndvi": median(green[mask]),
        "summer_ndvi": a,
        "spring_ndvi": b,
    }


def _crown_profile(hag, samples, r, height):
    """Measure the canopy surface at normalized radii around an intact apex."""
    if samples.sum() < 6 or not samples[r == 0].any():
        return None
    core = samples & (r <= 0.35)
    ring = (r >= 0.50) & (r <= 0.95)
    outer = samples & ring
    # A missing side or a neighboring peak can mimic a steep falloff.
    if outer.sum() < max(4, 0.8 * ring.sum()):
        return None
    h = hag / height
    if h[samples].max() > 1.1 or np.count_nonzero(samples & (h >= 0.5)) < 3:
        return None
    skirt = float(np.median(h[outer]))
    return {
        "crown_fill": float(np.mean(h[samples])),
        "outer_height_ratio": skirt,
        "radial_taper": float(np.median(h[core])) - skirt,
    }


def tree_crowns(hag, vegetation_index, buildings, transform, albedo=None):
    """Fit organic crowns around peaks, then fill residual canopy and low hedges."""
    gsd = math.sqrt(abs(transform.a * transform.e))
    foliage = np.isfinite(hag) & ~buildings
    canopy = foliage & (hag >= 1.8) & (vegetation_index > 0.18)
    # Trunks must be outside the walls. Connected foliage can extend across a
    # roof where there is independent spectral evidence for an overhang.
    support = canopy | (buildings & (hag >= 2.2) & (vegetation_index > 0.27))
    shrubs = foliage & (hag >= 0.8) & (hag < 2.2) & (vegetation_index > 0.22)
    covered = np.zeros_like(canopy)
    result = []

    def place(row, col, radius, mask, min_area, *, peak=None):
        height = hag[row, col]
        radius = round(float(radius), 2)
        reach = math.ceil(radius / gsd)
        y0, x0 = max(0, row - reach), max(0, col - reach)
        y1, x1 = min(hag.shape[0], row + reach + 1), min(hag.shape[1], col + reach + 1)
        sl = np.s_[y0:y1, x0:x1]
        y, x = np.ogrid[y0:y1, x0:x1]
        distance2 = (y - row) ** 2 + (x - col) ** 2
        disk = distance2 <= (radius / gsd) ** 2
        fresh = disk & mask[sl] & ~covered[sl]
        area = fresh.sum()
        if area * gsd**2 < min_area or area < 0.5 * disk.sum():
            return
        covered[sl] |= disk
        x = transform.c + (float(col) + 0.5) * transform.a
        y = transform.f + (float(row) + 0.5) * transform.e
        vigor = np.median(vegetation_index[sl][fresh])
        health = np.clip(0.82 + 0.36 * (vigor - 0.22), 0.82, 1)
        tree = {
            "x": round(x, 3),
            "y": round(y, 3),
            "height_m": round(float(height), 2),
            "crown_radius_m": radius,
        }
        # Residual disks describe shoulders, not independent apices. Roof
        # overhangs can support placement but distort the vertical profile.
        if (
            peak is not None
            and height >= 3.5
            and disk.shape == (2 * reach + 1, 2 * reach + 1)
            and not (disk & buildings[sl]).any()
        ):
            r = np.sqrt(distance2) * gsd / max(radius, gsd)
            profile = _crown_profile(hag[sl], fresh & (regions[sl] == peak), r, height)
            if profile:
                tree["crown_profile"] = profile
        if albedo is not None:
            samples = albedo[sl][fresh]
            samples = samples[np.isfinite(samples).all(axis=1)]
            if samples.size:
                samples = samples[sunlit(samples)]
            if samples.size:
                crown = tree["crown_rgbnir"] = np.median(samples, axis=0)
                # Reserve poor health for a visible red excess. Weak NIR
                # alone can also indicate a shaded or sparse green crown.
                red, green = crown[:2]
                health -= np.clip(2 * (red - green) / (red + green), 0, 0.65)
        tree["health"] = round(float(health), 3)
        result.append(tree)

    smoothed = ndi.gaussian_filter(np.where(canopy, hag, 0.0), 0.9 / gsd)
    local = ndi.maximum_filter(smoothed, size=2 * max(1, round(2.5 / gsd)) + 1)
    peaks, n = ndi.label(canopy & (smoothed == local) & (hag >= 2.2))
    if n:
        centers = np.array(ndi.maximum_position(hag, labels=peaks, index=np.arange(1, n + 1)))
        markers = np.zeros(hag.shape, dtype=np.int32)
        markers[tuple(centers.T)] = np.arange(1, n + 1)
        iy, ix = ndi.distance_transform_edt(markers == 0, return_distances=False, return_indices=True)
        regions = markers[iy, ix]
        regions[(~support) | (hag < hag[iy, ix] * 0.2)] = 0
        for k, sl in enumerate(ndi.find_objects(regions), 1):
            row, col = centers[k - 1]
            labels, components = ndi.label(regions[sl] == k)
            crown = labels == labels[row - sl[0].start, col - sl[1].start]
            if components > 1:
                regions[sl][(labels != 0) & ~crown] = 0
            yy, xx = np.nonzero(crown)
            if len(xx) * gsd**2 < 3:
                continue
            height = hag[row, col]
            radius = min(math.sqrt(len(xx) / math.pi) * gsd, 0.6 * height)
            if len(xx) >= 8:
                # Elongated connected canopy strips represent multiple touching crowns,
                # not one stretched elliptical tree. Cap the primary crown to the minor
                # semi-axis so the residual pass populates adjacent overlapping crowns.
                u, v = xx - xx.mean(), yy.mean() - yy
                a, b, d = u @ u, u @ v, v @ v
                trace = a + d + len(xx) / 6
                delta = math.hypot(a - d, 2 * b)
                aspect = math.sqrt((trace + delta) / max(trace - delta, 1e-6))
                if aspect > 1.25:
                    radius = min(radius, max(1.6, radius / math.sqrt(aspect) * 1.15))
            place(row, col, radius, support, 3, peak=k)

    # Distance to a gap boundary limits excess overlap. Recompute after each
    # pass so a spreading, asymmetric crown can receive several smaller lobes.
    for mask, low in ((canopy & (hag >= 2.2), False), (shrubs, True)):
        for _ in range(4):
            remaining = mask & ~covered
            if not remaining.any():
                break
            depth = ndi.distance_transform_edt(np.pad(remaining, 1))[1:-1, 1:-1] * gsd
            maxima = (depth == ndi.maximum_filter(depth, 3)) & (depth >= (0.5 if low else 1.2))
            rows, cols = np.nonzero(maxima)
            before = len(result)
            for i in np.argsort(-depth[rows, cols], kind="stable"):
                row, col = rows[i], cols[i]
                if covered[row, col]:
                    continue
                height = hag[row, col]
                radius = min(depth[row, col] + 0.25 * gsd, max(1, height * (0.9 if low else 0.6)))
                place(row, col, radius, mask, 2 if low else 5)
            if len(result) == before:
                break
    return result
