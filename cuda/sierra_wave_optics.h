#ifndef SIERRA_WAVE_OPTICS_H
#define SIERRA_WAVE_OPTICS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Wave-Optics Camera & Orbital Pushbroom Detector v3
 *
 * GPU twin of `apply_wave_optics_blood` in `pkg/optics/wave_optics.blood`, which
 * documents the model. Runs on linear HDR radiance after denoising, in place of
 * the bare exposure + tone map step.
 * ============================================================================ */

/* Detector layouts */
#define BIGSKY_WAVE_SENSOR_BAYER          0u  /* RGGB mosaic, Malvar-He-Cutler demosaic */
#define BIGSKY_WAVE_SENSOR_COREGISTERED   1u  /* every band at every pixel */
#define BIGSKY_WAVE_SENSOR_PAN_MS         2u  /* pan + 1/4-resolution MS, pansharpened */

/* Display profiles (same values as COLOR_* in pkg/optics, not BIGSKY_TONEMAP_*) */
#define BIGSKY_WAVE_COLOR_NATURAL         0u
#define BIGSKY_WAVE_COLOR_MAXAR           1u
#define BIGSKY_WAVE_COLOR_MAXAR_PAN       2u
#define BIGSKY_WAVE_COLOR_AGX             3u
#define BIGSKY_WAVE_COLOR_CIR             4u
#define BIGSKY_WAVE_COLOR_NDVI            5u

/* Presets, in the order of `WaveOpticsPreset` */
#define BIGSKY_WAVE_PRESET_STREET_DSLR            0u
#define BIGSKY_WAVE_PRESET_OBLIQUE_AERIAL         1u
#define BIGSKY_WAVE_PRESET_ORBITAL_WORLDVIEW3     2u
#define BIGSKY_WAVE_PRESET_DRONE_ROLLING_SHUTTER  3u

/* 240 bytes, identical to `optics.WaveOpticsParams`. Bands are R, G, B, NIR. */
typedef struct BigskyWaveOpticsParams {
    uint32_t width;
    uint32_t height;
    uint32_t sensor_mode;          /* BIGSKY_WAVE_SENSOR_* */
    uint32_t color_profile;        /* BIGSKY_WAVE_COLOR_* */
    uint32_t bit_depth;            /* 0 = no quantization or full-scale clipping */
    uint32_t blade_count;          /* < 3 = circular aperture, no spikes */
    uint32_t tdi_lines;            /* lines integrated per output line; 1 = framing camera */
    uint32_t frame_index;
    float    exposure_ev;
    float    vfov_deg;
    float    pixel_pitch_um;
    float    f_number;
    float    blade_rotation_deg;
    float    veil_strength;        /* fraction of all light in the wide Lorentzian veil */
    float    veil_halfwidth_um;
    float    halation_radius_um;
    float    halation_rgb[3];
    float    starburst_strength;   /* fraction of radiance above the threshold sent to spikes */
    float    starburst_threshold;  /* exposed luminance, 1 = diffuse white */
    float    k1;                   /* forward Brown-Conrady, tan(theta) units */
    float    k2;
    float    k3;
    float    focus_breathing;
    float    ca_red_px;            /* outward red displacement at the frame corner */
    float    ca_blue_px;
    float    natural_vignette;     /* 1 = full cos^4(theta) */
    float    mech_vignette;
    float    lens_mtf[4];          /* at pixel Nyquist, before the diffraction limit */
    float    line_rate_hz;
    float    wheel_hz;
    float    jitter_cross_px;      /* RMS */
    float    jitter_along_px;      /* RMS */
    float    thermal_fraction;     /* share of jitter variance in the 1/f^2 band */
    float    rolling_shear_px;     /* skew between first and last row */
    float    gsd_m;
    float    tau_aerosol;          /* aerosol optical depth at 550 nm */
    float    adjacency_radius_m;
    float    aerosol_ref_dist_m;   /* range that crosses tau_aerosol; 0 = ignore depth */
    float    ms_mtf[4];            /* at MS Nyquist */
    float    path_rgb[3];          /* scene-linear path radiance */
    float    path_nir;
    float    atcor_strength;
    float    full_scale;           /* exposed radiance at ADC full scale */
    float    full_well_e;          /* electrons at full scale; 0 = no noise */
    float    read_noise_e;
    float    dark_current_e;
    float    prnu_sigma;
    float    highlight_warmth;     /* golden tint of the AgX shoulder */
    uint64_t seed;
} BigskyWaveOpticsParams;

#if defined(__cplusplus)
static_assert(sizeof(BigskyWaveOpticsParams) == 240, "BigskyWaveOpticsParams must be 240 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(BigskyWaveOpticsParams) == 240, "BigskyWaveOpticsParams must be 240 bytes");
#endif

/* Fills `out` with every effect off (exposure and AgX only). */
void bigsky_wave_optics_neutral(uint32_t width, uint32_t height, BigskyWaveOpticsParams* out);

/* Fills `out` with a calibrated preset. Returns 0, or -1 for an unknown preset. */
int32_t bigsky_wave_optics_preset(
    uint32_t preset, uint32_t width, uint32_t height, BigskyWaveOpticsParams* out);

/* Runs the camera on host buffers.
 *   in_rgb        [w*h*3] linear radiance
 *   in_nir        [w*h] or NULL (luminance is used)
 *   in_depth      [w*h] metres, <= 0 for sky, or NULL (every pixel gets tau_aerosol)
 *   out_rgb_lin   [w*h*3] or NULL; detected radiance in input units
 *   out_nir_lin   [w*h] or NULL
 *   out_srgb_u8   [w*h*3] or NULL
 *   out_kernel_ms GPU time without host transfers, or NULL
 * Returns 0; -1 bad arguments, -2 out of memory, -3 upload, -4 kernel, -5 download. */
int32_t bigsky_cuda_apply_wave_optics(
    const BigskyWaveOpticsParams* params,
    const float*                  in_rgb,
    const float*                  in_nir,
    const float*                  in_depth,
    float*                        out_rgb_lin,
    float*                        out_nir_lin,
    uint8_t*                      out_srgb_u8,
    float*                        out_kernel_ms);

/* Same, on CUDA device pointers, for frames that are already in VRAM. Outputs may
 * alias inputs. Work is complete on return when `out_kernel_ms` is given, and is
 * otherwise only queued on the current device's default stream. */
int32_t bigsky_cuda_apply_wave_optics_device(
    const BigskyWaveOpticsParams* params,
    const float*                  d_rgb,
    const float*                  d_nir,
    const float*                  d_depth,
    float*                        d_out_rgb_lin,
    float*                        d_out_nir_lin,
    uint8_t*                      d_out_srgb_u8,
    float*                        out_kernel_ms);

#ifdef __cplusplus
}
#endif

#endif /* SIERRA_WAVE_OPTICS_H */
