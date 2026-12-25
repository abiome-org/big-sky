#include "bigsky_cuda.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <atomic>
#include <mutex>
#include <unordered_map>

namespace {

/* ============================================================================
 * Kernel 3: Strictly Conservative Hydrostatic-Reconstruction Shallow-Water
 *           + Exner Sediment Erosion + Coupled Rothermel Wildfire Solver
 * ============================================================================ */

struct HydroFireScratch {
    uint64_t cap = 0;
    float* d_h[2]      = {nullptr, nullptr};
    float* d_qx[2]     = {nullptr, nullptr};
    float* d_qy[2]     = {nullptr, nullptr};
    float* d_z[2]      = {nullptr, nullptr};
    float* d_sed[2]    = {nullptr, nullptr};
    float* d_foam[2]   = {nullptr, nullptr};
    float* d_fuel[2]   = {nullptr, nullptr};
    float* d_moist[2]  = {nullptr, nullptr};
    float* d_temp[2]   = {nullptr, nullptr};
    float* d_burn[2]   = {nullptr, nullptr};
    float* d_flame[2]  = {nullptr, nullptr};
    /* Face fluxes & positivity-preserving outflow limiter */
    float* d_fx_h      = nullptr;
    float* d_fx_qx     = nullptr;
    float* d_fx_qy     = nullptr;
    float* d_gy_h      = nullptr;
    float* d_gy_qx     = nullptr;
    float* d_gy_qy     = nullptr;
    float* d_theta     = nullptr;

    void release() {
        for (int b = 0; b < 2; ++b) {
            cudaFree(d_h[b]);     d_h[b] = nullptr;
            cudaFree(d_qx[b]);    d_qx[b] = nullptr;
            cudaFree(d_qy[b]);    d_qy[b] = nullptr;
            cudaFree(d_z[b]);     d_z[b] = nullptr;
            cudaFree(d_sed[b]);   d_sed[b] = nullptr;
            cudaFree(d_foam[b]);  d_foam[b] = nullptr;
            cudaFree(d_fuel[b]);  d_fuel[b] = nullptr;
            cudaFree(d_moist[b]); d_moist[b] = nullptr;
            cudaFree(d_temp[b]);  d_temp[b] = nullptr;
            cudaFree(d_burn[b]);  d_burn[b] = nullptr;
            cudaFree(d_flame[b]); d_flame[b] = nullptr;
        }
        cudaFree(d_fx_h);   d_fx_h = nullptr;
        cudaFree(d_fx_qx);  d_fx_qx = nullptr;
        cudaFree(d_fx_qy);  d_fx_qy = nullptr;
        cudaFree(d_gy_h);   d_gy_h = nullptr;
        cudaFree(d_gy_qx);  d_gy_qx = nullptr;
        cudaFree(d_gy_qy);  d_gy_qy = nullptr;
        cudaFree(d_theta);  d_theta = nullptr;
        cap = 0;
    }

    bool ensure(uint64_t n) {
        if (n <= cap) return true;
        release();
        size_t bytes = (size_t)n * sizeof(float);
        for (int b = 0; b < 2; ++b) {
            if (cudaMalloc(&d_h[b], bytes) != cudaSuccess) { release(); return false; }
            if (cudaMalloc(&d_qx[b], bytes) != cudaSuccess) { release(); return false; }
            if (cudaMalloc(&d_qy[b], bytes) != cudaSuccess) { release(); return false; }
            if (cudaMalloc(&d_z[b], bytes) != cudaSuccess) { release(); return false; }
            if (cudaMalloc(&d_sed[b], bytes) != cudaSuccess) { release(); return false; }
            if (cudaMalloc(&d_foam[b], bytes) != cudaSuccess) { release(); return false; }
            if (cudaMalloc(&d_fuel[b], bytes) != cudaSuccess) { release(); return false; }
            if (cudaMalloc(&d_moist[b], bytes) != cudaSuccess) { release(); return false; }
            if (cudaMalloc(&d_temp[b], bytes) != cudaSuccess) { release(); return false; }
            if (cudaMalloc(&d_burn[b], bytes) != cudaSuccess) { release(); return false; }
            if (cudaMalloc(&d_flame[b], bytes) != cudaSuccess) { release(); return false; }
        }
        if (cudaMalloc(&d_fx_h, bytes) != cudaSuccess) { release(); return false; }
        if (cudaMalloc(&d_fx_qx, bytes) != cudaSuccess) { release(); return false; }
        if (cudaMalloc(&d_fx_qy, bytes) != cudaSuccess) { release(); return false; }
        if (cudaMalloc(&d_gy_h, bytes) != cudaSuccess) { release(); return false; }
        if (cudaMalloc(&d_gy_qx, bytes) != cudaSuccess) { release(); return false; }
        if (cudaMalloc(&d_gy_qy, bytes) != cudaSuccess) { release(); return false; }
        if (cudaMalloc(&d_theta, bytes) != cudaSuccess) { release(); return false; }
        cap = n;
        return true;
    }
};

std::mutex g_hydro_mutex;
HydroFireScratch g_hydro_scratch;

__device__ __forceinline__ float safe_vel(float h, float q) {
    /* Desingularized velocity (Kurganov-Petrova) prevents blowup at wet/dry fronts */
    const float eps = 1e-4f;
    float h2 = h * h;
    float denom = h2 + fmaxf(h2, eps * eps);
    float v = (denom > 0.0f) ? (2.0f * h * q / denom) : 0.0f;
    return fmaxf(-30.0f, fminf(30.0f, v));
}

/* Pass 1: Compute Audusse (2004) hydrostatic-reconstruction Rusanov face fluxes.
 * Face (x, y) stores right face between (x, y) and (x+1, y) for fx,
 * and top face between (x, y) and (x, y+1) for gy. */
__global__ void hydro_face_fluxes_kernel(
    uint32_t nx, uint32_t ny, uint32_t boundary_mode, float g,
    const float* __restrict__ h,
    const float* __restrict__ qx,
    const float* __restrict__ qy,
    const float* __restrict__ z,
    float* __restrict__ fx_h,
    float* __restrict__ fx_qx,
    float* __restrict__ fx_qy,
    float* __restrict__ gy_h,
    float* __restrict__ gy_qx,
    float* __restrict__ gy_qy)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= nx || y >= ny) return;
    uint32_t idx = y * nx + x;

    float hL = fmaxf(0.0f, h[idx]);
    float qxL = qx[idx];
    float qyL = qy[idx];
    float zL = z[idx];
    float uL = safe_vel(hL, qxL);
    float vL = safe_vel(hL, qyL);

    /* X-face between (x, y) and (x+1, y) */
    if (x + 1u < nx) {
        uint32_t idxR = idx + 1u;
        float hR = fmaxf(0.0f, h[idxR]);
        float qxR = qx[idxR];
        float qyR = qy[idxR];
        float zR = z[idxR];
        float uR = safe_vel(hR, qxR);
        float vR = safe_vel(hR, qyR);

        float z_star = fmaxf(zL, zR);
        float hsL = fmaxf(0.0f, hL + zL - z_star);
        float hsR = fmaxf(0.0f, hR + zR - z_star);

        float cL = sqrtf(g * hsL);
        float cR = sqrtf(g * hsR);
        float smax = fmaxf(fabsf(uL) + cL, fabsf(uR) + cR);

        float fL_h  = hsL * uL;
        float fR_h  = hsR * uR;
        float fL_qx = hsL * uL * uL + 0.5f * g * hsL * hsL;
        float fR_qx = hsR * uR * uR + 0.5f * g * hsR * hsR;
        float fL_qy = hsL * uL * vL;
        float fR_qy = hsR * uR * vR;

        fx_h[idx]  = 0.5f * (fL_h + fR_h)   - 0.5f * smax * (hsR - hsL);
        fx_qx[idx] = 0.5f * (fL_qx + fR_qx) - 0.5f * smax * (hsR * uR - hsL * uL);
        fx_qy[idx] = 0.5f * (fL_qy + fR_qy) - 0.5f * smax * (hsR * vR - hsL * vL);
    } else if (boundary_mode == 1u) {
        /* Open outflow at right boundary */
        float f_h  = hL * fmaxf(0.0f, uL);
        fx_h[idx]  = f_h;
        fx_qx[idx] = f_h * uL + 0.5f * g * hL * hL;
        fx_qy[idx] = f_h * vL;
    } else {
        /* Reflective closed wall: zero mass flux, wall hydrostatic pressure */
        fx_h[idx]  = 0.0f;
        fx_qx[idx] = 0.5f * g * hL * hL;
        fx_qy[idx] = 0.0f;
    }

    /* Y-face between (x, y) and (x, y+1) */
    if (y + 1u < ny) {
        uint32_t idxT = idx + nx;
        float hT = fmaxf(0.0f, h[idxT]);
        float qxT = qx[idxT];
        float qyT = qy[idxT];
        float zT = z[idxT];
        float uT = safe_vel(hT, qxT);
        float vT = safe_vel(hT, qyT);

        float z_star = fmaxf(zL, zT);
        float hsL = fmaxf(0.0f, hL + zL - z_star);
        float hsT = fmaxf(0.0f, hT + zT - z_star);

        float cL = sqrtf(g * hsL);
        float cT = sqrtf(g * hsT);
        float smax = fmaxf(fabsf(vL) + cL, fabsf(vT) + cT);

        float gL_h  = hsL * vL;
        float gT_h  = hsT * vT;
        float gL_qx = hsL * uL * vL;
        float gT_qx = hsT * uT * vT;
        float gL_qy = hsL * vL * vL + 0.5f * g * hsL * hsL;
        float gT_qy = hsT * vT * vT + 0.5f * g * hsT * hsT;

        gy_h[idx]  = 0.5f * (gL_h + gT_h)   - 0.5f * smax * (hsT - hsL);
        gy_qx[idx] = 0.5f * (gL_qx + gT_qx) - 0.5f * smax * (hsT * uT - hsL * uL);
        gy_qy[idx] = 0.5f * (gL_qy + gT_qy) - 0.5f * smax * (hsT * vT - hsL * vL);
    } else if (boundary_mode == 1u) {
        float g_h  = hL * fmaxf(0.0f, vL);
        gy_h[idx]  = g_h;
        gy_qx[idx] = g_h * uL;
        gy_qy[idx] = g_h * vL + 0.5f * g * hL * hL;
    } else {
        gy_h[idx]  = 0.0f;
        gy_qx[idx] = 0.0f;
        gy_qy[idx] = 0.5f * g * hL * hL;
    }
}

/* Pass 2: Compute strictly conservative positivity-preserving outflow limiter theta in [0, 1].
 * Scaling each face flux by the donor cell's theta preserves exact discrete conservation
 * while guaranteeing h^{n+1} >= 0 everywhere! */
__global__ void hydro_limiter_kernel(
    uint32_t nx, uint32_t ny, uint32_t boundary_mode, float inv_dx_dt,
    const float* __restrict__ h,
    const float* __restrict__ fx_h,
    const float* __restrict__ gy_h,
    float* __restrict__ theta)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= nx || y >= ny) return;
    uint32_t idx = y * nx + x;

    float fR = fx_h[idx];
    float fL = (x > 0u) ? fx_h[idx - 1u] : (boundary_mode == 1u ? -fmaxf(0.0f, -fR) : 0.0f);
    float gT = gy_h[idx];
    float gB = (y > 0u) ? gy_h[idx - nx] : (boundary_mode == 1u ? -fmaxf(0.0f, -gT) : 0.0f);

    float out_mass = inv_dx_dt * (fmaxf(0.0f, fR) + fmaxf(0.0f, -fL) +
                                  fmaxf(0.0f, gT) + fmaxf(0.0f, -gB));
    float hi = fmaxf(0.0f, h[idx]);
    float th = 1.0f;
    if (out_mass > hi && out_mass > 1e-20f) {
        th = fmaxf(0.0f, fminf(1.0f, (hi * 0.9999f) / out_mass));
    }
    theta[idx] = th;
}

/* Pass 3: Conservative shallow-water update + hydrostatic bed-slope source +
 * Manning friction + Exner erosion/deposition + foam + coupled Rothermel wildfire. */
__global__ void hydro_fire_update_kernel(
    BigskyHydroFireParams p,
    int has_hydro, int has_fire,
    const float* __restrict__ h_in,
    const float* __restrict__ qx_in,
    const float* __restrict__ qy_in,
    const float* __restrict__ z_in,
    const float* __restrict__ sed_in,
    const float* __restrict__ foam_in,
    const float* __restrict__ fx_h,
    const float* __restrict__ fx_qx,
    const float* __restrict__ fx_qy,
    const float* __restrict__ gy_h,
    const float* __restrict__ gy_qx,
    const float* __restrict__ gy_qy,
    const float* __restrict__ theta,
    const float* __restrict__ fuel_in,
    const float* __restrict__ moist_in,
    const float* __restrict__ temp_in,
    const float* __restrict__ burn_in,
    const float* __restrict__ flame_in,
    float* __restrict__ h_out,
    float* __restrict__ qx_out,
    float* __restrict__ qy_out,
    float* __restrict__ z_out,
    float* __restrict__ sed_out,
    float* __restrict__ foam_out,
    float* __restrict__ fuel_out,
    float* __restrict__ moist_out,
    float* __restrict__ temp_out,
    float* __restrict__ burn_out,
    float* __restrict__ flame_out)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= p.nx || y >= p.ny) return;
    uint32_t idx = y * p.nx + x;

    float dt = p.dt_s;
    float dx = fmaxf(1e-4f, p.dx_m);
    float lam = dt / dx;
    float g = (p.gravity > 0.0f) ? p.gravity : 9.80665f;

    float h_new = 0.0f;
    float z_cur = has_hydro ? z_in[idx] : 0.0f;

    if (has_hydro) {
        float hC  = fmaxf(0.0f, h_in[idx]);
        float qxC = qx_in[idx];
        float qyC = qy_in[idx];
        float zC  = z_in[idx];
        float thC = theta[idx];

        /* Donor-limited face fluxes (strictly symmetric across shared interior faces) */
        float fR_raw = fx_h[idx];
        float thR = (x + 1u < p.nx) ? theta[idx + 1u] : thC;
        float sR = (fR_raw >= 0.0f) ? thC : thR;
        float fR_h  = fR_raw * sR;
        float fR_qx = fx_qx[idx];
        float fR_qy = fx_qy[idx] * sR;

        float fL_h = 0.0f, fL_qx = 0.5f * g * hC * hC, fL_qy = 0.0f;
        if (x > 0u) {
            float fL_raw = fx_h[idx - 1u];
            float thL = theta[idx - 1u];
            float sL = (fL_raw >= 0.0f) ? thL : thC;
            fL_h  = fL_raw * sL;
            fL_qx = fx_qx[idx - 1u];
            fL_qy = fx_qy[idx - 1u] * sL;
        } else if (p.boundary_mode == 1u) {
            float uC = safe_vel(hC, qxC);
            float vC = safe_vel(hC, qyC);
            fL_h  = hC * fminf(0.0f, uC) * thC;
            fL_qx = fL_h * uC + 0.5f * g * hC * hC;
            fL_qy = fL_h * vC;
        }

        float gT_raw = gy_h[idx];
        float thT = (y + 1u < p.ny) ? theta[idx + p.nx] : thC;
        float sT = (gT_raw >= 0.0f) ? thC : thT;
        float gT_h  = gT_raw * sT;
        float gT_qx = gy_qx[idx] * sT;
        float gT_qy = gy_qy[idx];

        float gB_h = 0.0f, gB_qx = 0.0f, gB_qy = 0.5f * g * hC * hC;
        if (y > 0u) {
            float gB_raw = gy_h[idx - p.nx];
            float thB = theta[idx - p.nx];
            float sB = (gB_raw >= 0.0f) ? thB : thC;
            gB_h  = gB_raw * sB;
            gB_qx = gy_qx[idx - p.nx] * sB;
            gB_qy = gy_qy[idx - p.nx];
        } else if (p.boundary_mode == 1u) {
            float uC = safe_vel(hC, qxC);
            float vC = safe_vel(hC, qyC);
            gB_h  = hC * fminf(0.0f, vC) * thC;
            gB_qx = gB_h * uC;
            gB_qy = gB_h * vC + 0.5f * g * hC * hC;
        }

        /* Audusse well-balanced hydrostatic bed-slope source terms */
        float zR = (x + 1u < p.nx) ? z_in[idx + 1u] : zC;
        float zL = (x > 0u)        ? z_in[idx - 1u] : zC;
        float zT = (y + 1u < p.ny) ? z_in[idx + p.nx] : zC;
        float zB = (y > 0u)        ? z_in[idx - p.nx] : zC;

        float hs_xR = fmaxf(0.0f, hC + zC - fmaxf(zC, zR));
        float hs_xL = fmaxf(0.0f, hC + zC - fmaxf(zC, zL));
        float hs_yT = fmaxf(0.0f, hC + zC - fmaxf(zC, zT));
        float hs_yB = fmaxf(0.0f, hC + zC - fmaxf(zC, zB));

        float src_x = 0.5f * g * (hs_xR * hs_xR - hs_xL * hs_xL);
        float src_y = 0.5f * g * (hs_yT * hs_yT - hs_yB * hs_yB);

        h_new = hC - lam * ((fR_h - fL_h) + (gT_h - gB_h));
        if (p.rainfall_mps != 0.0f) {
            h_new += dt * p.rainfall_mps;
        }
        if (p.infil_mps > 0.0f && h_new > 0.0f) {
            h_new = fmaxf(0.0f, h_new - dt * p.infil_mps);
        }
        /* Positivity guarantee (exact zero clip only for floating-point rounding -1e-9) */
        if (h_new < 0.0f) h_new = 0.0f;

        float qx_new = qxC - lam * ((fR_qx - fL_qx) + (gT_qx - gB_qx) - src_x);
        float qy_new = qyC - lam * ((fR_qy - fL_qy) + (gT_qy - gB_qy) - src_y);

        /* Implicit Manning bottom friction (unconditionally stable for any dt) */
        if (h_new > 1e-5f) {
            float u = qx_new / h_new;
            float v = qy_new / h_new;
            float spd = hypotf(u, v);
            float n_man = (p.manning_n > 0.0f) ? p.manning_n : 0.0f;
            if (n_man > 0.0f && spd > 1e-7f) {
                float h43 = powf(fmaxf(h_new, 1e-3f), 1.3333333f);
                float drag = dt * g * n_man * n_man * spd / h43;
                float damp = 1.0f / (1.0f + drag);
                qx_new *= damp;
                qy_new *= damp;
            }
        } else {
            qx_new = 0.0f;
            qy_new = 0.0f;
        }

        /* Exner sediment erosion/deposition + turbulent whitewater foam */
        float sed = sed_in[idx];
        float foam = foam_in[idx];
        float z_new = zC;
        float spd_new = (h_new > 1e-4f) ? hypotf(qx_new / h_new, qy_new / h_new) : 0.0f;
        if (p.erosion_rate > 0.0f || p.deposition_rate > 0.0f) {
            float cap_sed = p.erosion_rate * spd_new * spd_new * fminf(h_new, 2.0f);
            float dz = dt * (p.deposition_rate * sed - p.erosion_rate * fmaxf(0.0f, cap_sed - sed));
            dz = fmaxf(-0.05f, fminf(0.05f, dz));
            z_new = zC + dz;
            sed = fmaxf(0.0f, sed - dz);
        }
        float foam_gen = fmaxf(0.0f, spd_new - 1.2f) * 0.25f * dt;
        foam = fminf(1.0f, foam * expf(-0.45f * dt) + foam_gen);

        h_out[idx]    = h_new;
        qx_out[idx]   = qx_new;
        qy_out[idx]   = qy_new;
        z_out[idx]    = z_new;
        sed_out[idx]  = sed;
        foam_out[idx] = foam;
        z_cur = z_new;
    }

    if (has_fire) {
        float fuel  = fmaxf(0.0f, fuel_in[idx]);
        float moist = fmaxf(0.0f, fminf(1.0f, moist_in[idx]));
        float temp  = temp_in[idx];
        float burn  = fmaxf(0.0f, fminf(1.0f, burn_in[idx]));
        float flame = fmaxf(0.0f, flame_in[idx]);

        float amb_T = (p.ambient_temp_k > 100.0f) ? p.ambient_temp_k : 295.0f;
        float ign_T = (p.ignition_temp_k > amb_T) ? p.ignition_temp_k : 560.0f;
        float base_ros = (p.rothermel_base_ros > 0.0f) ? p.rothermel_base_ros : 0.25f;
        float k_heat = (p.heat_transfer_k > 0.0f) ? p.heat_transfer_k : 0.45f;
        float cool = (p.cooling_rate > 0.0f) ? p.cooling_rate : 0.04f;
        float ext_d = (p.extinguish_depth_m > 0.0f) ? p.extinguish_depth_m : 0.02f;

        /* Coupled hydro suppression: standing water rapidly extinguishes fire & wets fuel */
        if (has_hydro && h_new > ext_d) {
            moist = fminf(1.0f, moist + 2.0f * dt);
            flame *= expf(-6.0f * dt);
            temp = amb_T + (temp - amb_T) * expf(-4.0f * dt);
        } else {
            /* Rothermel directional heat transfer from 4-connected neighbors */
            const int dx_off[4] = {-1, 1, 0, 0};
            const int dy_off[4] = {0, 0, -1, 1};
            float q_in = 0.0f;
            float zC_ref = has_hydro ? z_cur : 0.0f;
            for (int n = 0; n < 4; ++n) {
                int nx_i = (int)x + dx_off[n];
                int ny_i = (int)y + dy_off[n];
                if (nx_i < 0 || nx_i >= (int)p.nx || ny_i < 0 || ny_i >= (int)p.ny) continue;
                uint32_t nidx = (uint32_t)ny_i * p.nx + (uint32_t)nx_i;
                float n_flame = flame_in[nidx];
                float n_temp  = temp_in[nidx];
                if (n_flame <= 1e-4f && n_temp <= temp) continue;

                /* Direction from neighbor -> current cell */
                float dir_x = (float)(-dx_off[n]);
                float dir_y = (float)(-dy_off[n]);

                /* Rothermel wind factor phi_w: downwind spread strongly boosted */
                float w_proj = p.wind_x * dir_x + p.wind_y * dir_y;
                float phi_w = (w_proj > 0.0f)
                    ? (1.0f + 0.65f * powf(w_proj, 1.25f))
                    : (1.0f / (1.0f + 0.25f * fabsf(w_proj)));

                /* Rothermel slope factor phi_s: upslope spread accelerated */
                float phi_s = 1.0f;
                if (has_hydro) {
                    float slope = (zC_ref - z_in[nidx]) / dx;
                    if (slope > 0.0f) phi_s += 5.275f * slope * slope;
                }

                float ros_weight = base_ros * phi_w * phi_s / dx;
                float dT = fmaxf(0.0f, n_temp - temp);
                q_in += k_heat * ros_weight * (dT + 380.0f * n_flame);
            }

            /* Moisture evaporation before ignition */
            if (temp > 345.0f && moist > 0.0f) {
                float dry_rate = 0.004f * (temp - 345.0f) * dt;
                moist = fmaxf(0.0f, moist - dry_rate);
            }

            /* Combustion heat release when temperature >= ignition_temp and fuel remains */
            float moist_damp = fmaxf(0.05f, 1.0f - 1.15f * moist);
            float heat_gen = 0.0f;
            if (fuel > 1e-4f && (temp >= ign_T || flame > 0.05f)) {
                float burn_rate = fminf(fuel, (0.045f + 0.12f * flame) * moist_damp * dt);
                fuel -= burn_rate;
                burn = fminf(1.0f, burn + burn_rate * 0.35f);
                float target_flame = fminf(1.0f, (burn_rate / fmaxf(dt, 1e-5f)) * 5.0f + 0.25f * moist_damp);
                flame = flame + (target_flame - flame) * fminf(1.0f, 2.5f * dt);
                heat_gen = 920.0f * flame * moist_damp;
            } else {
                flame *= expf(-1.6f * dt);
            }

            /* Thermal balance: neighbor advection/radiation + combustion - convective/radiative cooling */
            temp += dt * (q_in + heat_gen - cool * (temp - amb_T));
            temp = fmaxf(amb_T * 0.8f, fminf(1350.0f, temp));
        }

        fuel_out[idx]  = fuel;
        moist_out[idx] = moist;
        temp_out[idx]  = temp;
        burn_out[idx]  = burn;
        flame_out[idx] = flame;
    }
}

/* ============================================================================
 * Kernel 4: 1M+ Granular Micro-Entity SoA Swarm Solver
 * ============================================================================ */

struct MicroSwarmGpu {
    uint64_t n = 0;
    float*    d_x      = nullptr;
    float*    d_y      = nullptr;
    float*    d_z      = nullptr;
    float*    d_vx     = nullptr;
    float*    d_vy     = nullptr;
    float*    d_vz     = nullptr;
    float*    d_yaw    = nullptr;
    float*    d_sway_x = nullptr;
    float*    d_sway_y = nullptr;
    float*    d_temp_k = nullptr;
    float*    d_scorch = nullptr;
    uint32_t* d_kind   = nullptr;
    float*    d_phase  = nullptr;

    void release() {
        cudaFree(d_x);      d_x = nullptr;
        cudaFree(d_y);      d_y = nullptr;
        cudaFree(d_z);      d_z = nullptr;
        cudaFree(d_vx);     d_vx = nullptr;
        cudaFree(d_vy);     d_vy = nullptr;
        cudaFree(d_vz);     d_vz = nullptr;
        cudaFree(d_yaw);    d_yaw = nullptr;
        cudaFree(d_sway_x); d_sway_x = nullptr;
        cudaFree(d_sway_y); d_sway_y = nullptr;
        cudaFree(d_temp_k); d_temp_k = nullptr;
        cudaFree(d_scorch); d_scorch = nullptr;
        cudaFree(d_kind);   d_kind = nullptr;
        cudaFree(d_phase);  d_phase = nullptr;
        n = 0;
    }

    bool alloc(uint64_t count) {
        if (count <= n && d_x != nullptr) return true;
        release();
        size_t fb = (size_t)count * sizeof(float);
        size_t ub = (size_t)count * sizeof(uint32_t);
        if (cudaMalloc(&d_x, fb) != cudaSuccess ||
            cudaMalloc(&d_y, fb) != cudaSuccess ||
            cudaMalloc(&d_z, fb) != cudaSuccess ||
            cudaMalloc(&d_vx, fb) != cudaSuccess ||
            cudaMalloc(&d_vy, fb) != cudaSuccess ||
            cudaMalloc(&d_vz, fb) != cudaSuccess ||
            cudaMalloc(&d_yaw, fb) != cudaSuccess ||
            cudaMalloc(&d_sway_x, fb) != cudaSuccess ||
            cudaMalloc(&d_sway_y, fb) != cudaSuccess ||
            cudaMalloc(&d_temp_k, fb) != cudaSuccess ||
            cudaMalloc(&d_scorch, fb) != cudaSuccess ||
            cudaMalloc(&d_kind, ub) != cudaSuccess ||
            cudaMalloc(&d_phase, fb) != cudaSuccess) {
            release();
            return false;
        }
        n = count;
        return true;
    }
};

std::mutex g_micro_mutex;
std::unordered_map<uint64_t, MicroSwarmGpu*> g_micro_swarms;
std::atomic<uint64_t> g_micro_next_handle{1};
MicroSwarmGpu g_micro_scratch;

__device__ __forceinline__ float hash_u32_f32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return (float)(x >> 8) * (1.0f / 16777216.0f);
}

__global__ void micro_entities_step_kernel(
    uint64_t n,
    BigskyMicroEntityParams p,
    float* __restrict__ x_arr,
    float* __restrict__ y_arr,
    float* __restrict__ z_arr,
    float* __restrict__ vx_arr,
    float* __restrict__ vy_arr,
    float* __restrict__ vz_arr,
    float* __restrict__ yaw_arr,
    float* __restrict__ sway_x_arr,
    float* __restrict__ sway_y_arr,
    float* __restrict__ temp_arr,
    float* __restrict__ scorch_arr,
    const uint32_t* __restrict__ kind_arr,
    float* __restrict__ phase_arr)
{
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    uint32_t kind = kind_arr[i];
    float x = x_arr[i];
    float y = y_arr[i];
    float z = z_arr[i];
    float vx = vx_arr[i];
    float vy = vy_arr[i];
    float vz = vz_arr[i];
    float yaw = yaw_arr[i];
    float sx = sway_x_arr[i];
    float sy = sway_y_arr[i];
    float temp = temp_arr[i];
    float scorch = scorch_arr[i];
    float ph = phase_arr[i];

    float dt = p.dt_s;
    float t = p.time_s;
    float omega = 6.2831853f * fmaxf(0.05f, p.gust_freq_hz);
    float amb_T = (p.ambient_temp_k > 100.0f) ? p.ambient_temp_k : 293.0f;
    float half_dom = (p.domain_half_extent_m > 1.0f) ? p.domain_half_extent_m : 4000.0f;
    float fire_r2 = p.fire_radius_m * p.fire_radius_m;

    uint32_t substeps = (p.n_substeps > 0u) ? p.n_substeps : 1u;
    for (uint32_t s = 0; s < substeps; ++s) {
        float ts = t + (float)s * dt;
        float spatial = 0.015f * (x * 0.8f + y * 0.6f) + ph;
        float gust_wave = __sinf(omega * ts + spatial) * 0.65f +
                          __cosf(omega * 1.73f * ts - spatial * 1.4f) * 0.35f;
        float wx = p.wind_x + p.gust_amp * gust_wave;
        float wy = p.wind_y + p.gust_amp * (0.7f * __cosf(omega * ts * 1.17f + spatial));

        if (kind == BIGSKY_MICRO_ENTITY_TREE) {
            /* Damped harmonic canopy oscillator coupled to turbulent wind */
            const float k_spring = 5.5f;
            const float c_damp   = 1.8f;
            const float w_gain   = 0.014f;
            float ax = w_gain * wx * fabsf(wx) - k_spring * sx - c_damp * vx;
            float ay = w_gain * wy * fabsf(wy) - k_spring * sy - c_damp * vy;
            vx += ax * dt;
            vy += ay * dt;
            sx = fmaxf(-0.45f, fminf(0.45f, sx + vx * dt));
            sy = fmaxf(-0.45f, fminf(0.45f, sy + vy * dt));
            ph += 0.25f * dt;

            /* Proximity wildfire heating & scorching */
            if (fire_r2 > 0.0f) {
                float dx = x - p.fire_x;
                float dy = y - p.fire_y;
                float d2 = dx * dx + dy * dy;
                if (d2 < fire_r2 * 4.0f) {
                    float prox = __expf(-d2 / (fire_r2 + 1.0f));
                    temp += (540.0f * prox - 0.15f * (temp - amb_T)) * dt;
                    if (temp > 420.0f) {
                        scorch = fminf(1.0f, scorch + 0.08f * prox * dt);
                    }
                } else {
                    temp += -0.05f * (temp - amb_T) * dt;
                }
            }
        } else if (kind == BIGSKY_MICRO_ENTITY_VEHICLE) {
            /* Road/circuit vehicle kinematics with thermal engine signature */
            float speed = hypotf(vx, vy);
            if (speed < 2.0f) speed = 18.0f;
            yaw += 0.06f * __sinf(0.15f * ts + ph) * dt;
            float cy = __cosf(yaw);
            float sy_a = __sinf(yaw);
            vx = speed * cy;
            vy = speed * sy_a;
            x += vx * dt;
            y += vy * dt;
            if (x > half_dom) x -= 2.0f * half_dom;
            if (x < -half_dom) x += 2.0f * half_dom;
            if (y > half_dom) y -= 2.0f * half_dom;
            if (y < -half_dom) y += 2.0f * half_dom;
            /* Suspension road chatter */
            sx = 0.015f * __sinf(14.0f * ts + ph);
            sy = 0.010f * __cosf(11.0f * ts + ph);
            temp += 0.2f * ((amb_T + 42.0f) - temp) * dt;
        } else if (kind == BIGSKY_MICRO_ENTITY_EMBER) {
            /* Ballistic lofted firebrand with thermal buoyancy & cooling */
            float buoy = fmaxf(0.0f, (temp - amb_T) * 0.0085f);
            float drag = 1.6f;
            vx += drag * (wx - vx) * dt;
            vy += drag * (wy - vy) * dt;
            vz += (buoy - 2.4f - 0.8f * vz + 0.6f * p.wind_z) * dt;
            x += vx * dt;
            y += vy * dt;
            z += vz * dt;
            temp = amb_T + (temp - amb_T) * __expf(-0.18f * dt);
            ph += 3.5f * dt;
            if (z < 0.0f || temp < amb_T + 45.0f) {
                /* Re-loft new ember from wildfire core */
                uint32_t h = (uint32_t)(i ^ (p.seed + (uint64_t)s * 2654435761u));
                float r1 = hash_u32_f32(h) * 2.0f - 1.0f;
                float r2 = hash_u32_f32(h ^ 0x9e3779b9u) * 2.0f - 1.0f;
                float rad = fmaxf(5.0f, p.fire_radius_m);
                x = p.fire_x + r1 * rad;
                y = p.fire_y + r2 * rad;
                z = 1.5f + 4.0f * hash_u32_f32(h ^ 0x85ebca6bu);
                vx = wx * 0.5f;
                vy = wy * 0.5f;
                vz = 4.0f + 5.0f * hash_u32_f32(h ^ 0xc2b2ae35u);
                temp = 1020.0f;
                scorch = 1.0f;
            }
        } else if (kind == BIGSKY_MICRO_ENTITY_VESSEL) {
            /* Ocean/lake vessel cruising + wave heave/pitch/roll */
            float spd = fmaxf(3.0f, hypotf(vx, vy));
            vx = spd * __cosf(yaw);
            vy = spd * __sinf(yaw);
            x += vx * dt;
            y += vy * dt;
            if (x > half_dom) x -= 2.0f * half_dom;
            if (x < -half_dom) x += 2.0f * half_dom;
            if (y > half_dom) y -= 2.0f * half_dom;
            if (y < -half_dom) y += 2.0f * half_dom;
            sx = 0.06f * __sinf(1.3f * ts + ph);
            sy = 0.09f * __cosf(1.7f * ts + ph * 1.3f);
            vz = 0.35f * __cosf(1.3f * ts + ph);
            z += vz * dt;
            z *= 0.98f;
            temp += 0.1f * ((amb_T + 18.0f) - temp) * dt;
        } else if (kind == BIGSKY_MICRO_ENTITY_AIRCRAFT) {
            /* Banking cruise orbit */
            float spd = fmaxf(45.0f, hypotf(vx, vy));
            yaw += 0.04f * dt;
            vx = spd * __cosf(yaw);
            vy = spd * __sinf(yaw);
            x += vx * dt;
            y += vy * dt;
            sx = 0.18f;
            temp += 0.15f * ((amb_T + 125.0f) - temp) * dt;
        } else {
            /* Pedestrian / wildlife gentle stride */
            float spd = 1.35f;
            yaw += 0.25f * __sinf(0.4f * ts + ph) * dt;
            vx = spd * __cosf(yaw);
            vy = spd * __sinf(yaw);
            x += vx * dt;
            y += vy * dt;
            sx = 0.03f * __sinf(6.0f * ts + ph);
            temp += 0.2f * (309.5f - temp) * dt;
        }
    }

    x_arr[i]      = x;
    y_arr[i]      = y;
    z_arr[i]      = z;
    vx_arr[i]     = vx;
    vy_arr[i]     = vy;
    vz_arr[i]     = vz;
    yaw_arr[i]    = yaw;
    sway_x_arr[i] = sx;
    sway_y_arr[i] = sy;
    temp_arr[i]   = temp;
    scorch_arr[i] = scorch;
    phase_arr[i]  = ph;
}

} /* anonymous namespace */

/* ============================================================================
 * Public C ABI Entrypoints (Kernel 3 & Kernel 4)
 * ============================================================================ */

extern "C" {

int32_t bigsky_cuda_hydro_fire_step(
    const BigskyHydroFireParams* params,
    float* depth,
    float* mom_x,
    float* mom_y,
    float* bed_z,
    float* sediment,
    float* foam,
    float* fuel_kg_m2,
    float* moisture,
    float* temp_k,
    float* burn_frac,
    float* flame_intensity)
{
    if (!params || params->nx == 0u || params->ny == 0u || params->n_substeps == 0u) {
        return -1;
    }
    int has_hydro = (depth && mom_x && mom_y && bed_z && sediment && foam) ? 1 : 0;
    int has_fire  = (fuel_kg_m2 && moisture && temp_k && burn_frac && flame_intensity) ? 1 : 0;
    if (!has_hydro && !has_fire) return -2;

    uint64_t n = (uint64_t)params->nx * (uint64_t)params->ny;
    size_t bytes = (size_t)n * sizeof(float);

    std::lock_guard<std::mutex> lock(g_hydro_mutex);
    if (!g_hydro_scratch.ensure(n)) return -3;

    auto& sc = g_hydro_scratch;
    if (has_hydro) {
        if (cudaMemcpy(sc.d_h[0], depth, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -4;
        if (cudaMemcpy(sc.d_qx[0], mom_x, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -4;
        if (cudaMemcpy(sc.d_qy[0], mom_y, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -4;
        if (cudaMemcpy(sc.d_z[0], bed_z, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -4;
        if (cudaMemcpy(sc.d_sed[0], sediment, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -4;
        if (cudaMemcpy(sc.d_foam[0], foam, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -4;
    }
    if (has_fire) {
        if (cudaMemcpy(sc.d_fuel[0], fuel_kg_m2, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -4;
        if (cudaMemcpy(sc.d_moist[0], moisture, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -4;
        if (cudaMemcpy(sc.d_temp[0], temp_k, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -4;
        if (cudaMemcpy(sc.d_burn[0], burn_frac, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -4;
        if (cudaMemcpy(sc.d_flame[0], flame_intensity, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -4;
    }

    dim3 block(16, 16);
    dim3 grid((params->nx + 15u) / 16u, (params->ny + 15u) / 16u);
    float g = (params->gravity > 0.0f) ? params->gravity : 9.80665f;
    float inv_dx_dt = params->dt_s / fmaxf(1e-4f, params->dx_m);

    int cur = 0;
    for (uint32_t s = 0; s < params->n_substeps; ++s) {
        int nxt = 1 - cur;
        if (has_hydro) {
            hydro_face_fluxes_kernel<<<grid, block>>>(
                params->nx, params->ny, params->boundary_mode, g,
                sc.d_h[cur], sc.d_qx[cur], sc.d_qy[cur], sc.d_z[cur],
                sc.d_fx_h, sc.d_fx_qx, sc.d_fx_qy,
                sc.d_gy_h, sc.d_gy_qx, sc.d_gy_qy);
            hydro_limiter_kernel<<<grid, block>>>(
                params->nx, params->ny, params->boundary_mode, inv_dx_dt,
                sc.d_h[cur], sc.d_fx_h, sc.d_gy_h, sc.d_theta);
        }
        hydro_fire_update_kernel<<<grid, block>>>(
            *params, has_hydro, has_fire,
            sc.d_h[cur], sc.d_qx[cur], sc.d_qy[cur], sc.d_z[cur], sc.d_sed[cur], sc.d_foam[cur],
            sc.d_fx_h, sc.d_fx_qx, sc.d_fx_qy, sc.d_gy_h, sc.d_gy_qx, sc.d_gy_qy, sc.d_theta,
            sc.d_fuel[cur], sc.d_moist[cur], sc.d_temp[cur], sc.d_burn[cur], sc.d_flame[cur],
            sc.d_h[nxt], sc.d_qx[nxt], sc.d_qy[nxt], sc.d_z[nxt], sc.d_sed[nxt], sc.d_foam[nxt],
            sc.d_fuel[nxt], sc.d_moist[nxt], sc.d_temp[nxt], sc.d_burn[nxt], sc.d_flame[nxt]);
        cur = nxt;
    }

    if (cudaGetLastError() != cudaSuccess) return -5;
    if (cudaDeviceSynchronize() != cudaSuccess) return -6;

    if (has_hydro) {
        if (cudaMemcpy(depth, sc.d_h[cur], bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return -7;
        if (cudaMemcpy(mom_x, sc.d_qx[cur], bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return -7;
        if (cudaMemcpy(mom_y, sc.d_qy[cur], bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return -7;
        if (cudaMemcpy(bed_z, sc.d_z[cur], bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return -7;
        if (cudaMemcpy(sediment, sc.d_sed[cur], bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return -7;
        if (cudaMemcpy(foam, sc.d_foam[cur], bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return -7;
    }
    if (has_fire) {
        if (cudaMemcpy(fuel_kg_m2, sc.d_fuel[cur], bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return -7;
        if (cudaMemcpy(moisture, sc.d_moist[cur], bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return -7;
        if (cudaMemcpy(temp_k, sc.d_temp[cur], bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return -7;
        if (cudaMemcpy(burn_frac, sc.d_burn[cur], bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return -7;
        if (cudaMemcpy(flame_intensity, sc.d_flame[cur], bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return -7;
    }
    return 0;
}

uint64_t bigsky_cuda_micro_upload(
    uint64_t        n_entities,
    const float*    x,
    const float*    y,
    const float*    z,
    const float*    vx,
    const float*    vy,
    const float*    vz,
    const float*    yaw,
    const float*    sway_x,
    const float*    sway_y,
    const float*    temp_k,
    const float*    scorch,
    const uint32_t* kind,
    const float*    phase)
{
    if (n_entities == 0u || !x || !y || !z || !vx || !vy || !vz ||
        !yaw || !sway_x || !sway_y || !temp_k || !scorch || !kind || !phase) {
        return 0u;
    }
    MicroSwarmGpu* sw = new (std::nothrow) MicroSwarmGpu();
    if (!sw) return 0u;
    if (!sw->alloc(n_entities)) {
        delete sw;
        return 0u;
    }
    size_t fb = (size_t)n_entities * sizeof(float);
    size_t ub = (size_t)n_entities * sizeof(uint32_t);
    if (cudaMemcpy(sw->d_x, x, fb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(sw->d_y, y, fb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(sw->d_z, z, fb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(sw->d_vx, vx, fb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(sw->d_vy, vy, fb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(sw->d_vz, vz, fb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(sw->d_yaw, yaw, fb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(sw->d_sway_x, sway_x, fb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(sw->d_sway_y, sway_y, fb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(sw->d_temp_k, temp_k, fb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(sw->d_scorch, scorch, fb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(sw->d_kind, kind, ub, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(sw->d_phase, phase, fb, cudaMemcpyHostToDevice) != cudaSuccess) {
        sw->release();
        delete sw;
        return 0u;
    }
    uint64_t handle = g_micro_next_handle.fetch_add(1u);
    std::lock_guard<std::mutex> lock(g_micro_mutex);
    g_micro_swarms[handle] = sw;
    return handle;
}

int32_t bigsky_cuda_micro_step_resident(
    uint64_t                       micro_handle,
    const BigskyMicroEntityParams* params)
{
    if (micro_handle == 0u || !params) return -1;
    MicroSwarmGpu* sw = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_micro_mutex);
        auto it = g_micro_swarms.find(micro_handle);
        if (it == g_micro_swarms.end()) return -2;
        sw = it->second;
    }
    uint32_t threads = 256u;
    uint32_t blocks = (uint32_t)((sw->n + threads - 1u) / threads);
    micro_entities_step_kernel<<<blocks, threads>>>(
        sw->n, *params,
        sw->d_x, sw->d_y, sw->d_z,
        sw->d_vx, sw->d_vy, sw->d_vz,
        sw->d_yaw, sw->d_sway_x, sw->d_sway_y,
        sw->d_temp_k, sw->d_scorch, sw->d_kind, sw->d_phase);
    if (cudaGetLastError() != cudaSuccess) return -3;
    if (cudaDeviceSynchronize() != cudaSuccess) return -4;
    return 0;
}

int32_t bigsky_cuda_micro_download(
    uint64_t micro_handle,
    float*   x,
    float*   y,
    float*   z,
    float*   vx,
    float*   vy,
    float*   vz,
    float*   yaw,
    float*   sway_x,
    float*   sway_y,
    float*   temp_k,
    float*   scorch,
    float*   phase)
{
    if (micro_handle == 0u) return -1;
    MicroSwarmGpu* sw = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_micro_mutex);
        auto it = g_micro_swarms.find(micro_handle);
        if (it == g_micro_swarms.end()) return -2;
        sw = it->second;
    }
    size_t fb = (size_t)sw->n * sizeof(float);
    if (x && cudaMemcpy(x, sw->d_x, fb, cudaMemcpyDeviceToHost) != cudaSuccess) return -3;
    if (y && cudaMemcpy(y, sw->d_y, fb, cudaMemcpyDeviceToHost) != cudaSuccess) return -3;
    if (z && cudaMemcpy(z, sw->d_z, fb, cudaMemcpyDeviceToHost) != cudaSuccess) return -3;
    if (vx && cudaMemcpy(vx, sw->d_vx, fb, cudaMemcpyDeviceToHost) != cudaSuccess) return -3;
    if (vy && cudaMemcpy(vy, sw->d_vy, fb, cudaMemcpyDeviceToHost) != cudaSuccess) return -3;
    if (vz && cudaMemcpy(vz, sw->d_vz, fb, cudaMemcpyDeviceToHost) != cudaSuccess) return -3;
    if (yaw && cudaMemcpy(yaw, sw->d_yaw, fb, cudaMemcpyDeviceToHost) != cudaSuccess) return -3;
    if (sway_x && cudaMemcpy(sway_x, sw->d_sway_x, fb, cudaMemcpyDeviceToHost) != cudaSuccess) return -3;
    if (sway_y && cudaMemcpy(sway_y, sw->d_sway_y, fb, cudaMemcpyDeviceToHost) != cudaSuccess) return -3;
    if (temp_k && cudaMemcpy(temp_k, sw->d_temp_k, fb, cudaMemcpyDeviceToHost) != cudaSuccess) return -3;
    if (scorch && cudaMemcpy(scorch, sw->d_scorch, fb, cudaMemcpyDeviceToHost) != cudaSuccess) return -3;
    if (phase && cudaMemcpy(phase, sw->d_phase, fb, cudaMemcpyDeviceToHost) != cudaSuccess) return -3;
    return 0;
}

void bigsky_cuda_micro_free(uint64_t micro_handle) {
    if (micro_handle == 0u) return;
    MicroSwarmGpu* sw = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_micro_mutex);
        auto it = g_micro_swarms.find(micro_handle);
        if (it != g_micro_swarms.end()) {
            sw = it->second;
            g_micro_swarms.erase(it);
        }
    }
    if (sw) {
        sw->release();
        delete sw;
    }
}

int32_t bigsky_cuda_micro_entities_step(
    uint64_t                       n_entities,
    const BigskyMicroEntityParams* params,
    float*                         x,
    float*                         y,
    float*                         z,
    float*                         vx,
    float*                         vy,
    float*                         vz,
    float*                         yaw,
    float*                         sway_x,
    float*                         sway_y,
    float*                         temp_k,
    float*                         scorch,
    const uint32_t*                kind,
    float*                         phase)
{
    if (n_entities == 0u || !params || !x || !y || !z || !vx || !vy || !vz ||
        !yaw || !sway_x || !sway_y || !temp_k || !scorch || !kind || !phase) {
        return -1;
    }
    std::lock_guard<std::mutex> lock(g_micro_mutex);
    if (!g_micro_scratch.alloc(n_entities)) return -2;

    auto& sw = g_micro_scratch;
    size_t fb = (size_t)n_entities * sizeof(float);
    size_t ub = (size_t)n_entities * sizeof(uint32_t);
    if (cudaMemcpy(sw.d_x, x, fb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(sw.d_y, y, fb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(sw.d_z, z, fb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(sw.d_vx, vx, fb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(sw.d_vy, vy, fb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(sw.d_vz, vz, fb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(sw.d_yaw, yaw, fb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(sw.d_sway_x, sway_x, fb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(sw.d_sway_y, sway_y, fb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(sw.d_temp_k, temp_k, fb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(sw.d_scorch, scorch, fb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(sw.d_kind, kind, ub, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(sw.d_phase, phase, fb, cudaMemcpyHostToDevice) != cudaSuccess) {
        return -3;
    }

    uint32_t threads = 256u;
    uint32_t blocks = (uint32_t)((n_entities + threads - 1u) / threads);
    micro_entities_step_kernel<<<blocks, threads>>>(
        n_entities, *params,
        sw.d_x, sw.d_y, sw.d_z,
        sw.d_vx, sw.d_vy, sw.d_vz,
        sw.d_yaw, sw.d_sway_x, sw.d_sway_y,
        sw.d_temp_k, sw.d_scorch, sw.d_kind, sw.d_phase);
    if (cudaGetLastError() != cudaSuccess) return -4;
    if (cudaDeviceSynchronize() != cudaSuccess) return -5;

    if (cudaMemcpy(x, sw.d_x, fb, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(y, sw.d_y, fb, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(z, sw.d_z, fb, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(vx, sw.d_vx, fb, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(vy, sw.d_vy, fb, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(vz, sw.d_vz, fb, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(yaw, sw.d_yaw, fb, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(sway_x, sw.d_sway_x, fb, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(sway_y, sw.d_sway_y, fb, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(temp_k, sw.d_temp_k, fb, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(scorch, sw.d_scorch, fb, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(phase, sw.d_phase, fb, cudaMemcpyDeviceToHost) != cudaSuccess) {
        return -6;
    }
    return 0;
}

} /* extern "C" */
