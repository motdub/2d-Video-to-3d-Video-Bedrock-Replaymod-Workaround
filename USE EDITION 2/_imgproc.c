/*
 * _imgproc.c  —  DISPLACE USE EDITION 2
 * ======================================
 * Fast image preprocessing / postprocessing for depth-map generation.
 * Compiled as a shared library and called via Python ctypes.
 *
 * Build:
 *   gcc  -O3 -march=native -ffast-math -shared -fPIC -o _imgproc.so _imgproc.c
 *   cl   /O2 /arch:AVX2 /GL /LD /Fe_imgproc.dll _imgproc.c   (MSVC)
 *
 * Exported functions:
 *   normalize_hwc_to_chw  — uint8 HWC (H×W×3) → float32 CHW (3×H×W), /255
 *   normalize_depth_u8    — float32 depth map  → uint8 [0..255] (min-max norm)
 */

#include <stdint.h>
#include <float.h>

/* ── Cross-platform DLL export ─────────────────────────────────────────────── */
#if defined(_WIN32) || defined(_WIN64)
#  define EXPORT __declspec(dllexport)
#else
#  define EXPORT __attribute__((visibility("default")))
#endif


/*
 * normalize_hwc_to_chw
 * --------------------
 * Converts a PIL-decoded uint8 RGB image in HWC layout to a float32 CHW
 * tensor normalized to [0, 1].  One single pass; no temporary allocations.
 *
 * Parameters:
 *   src      — input uint8 array, shape (h, w, 3), R/G/B interleaved
 *   dst      — output float32 array, shape (3, h, w)  ← caller-allocated
 *   h, w     — image height and width (after resize to MODEL_SIZE×MODEL_SIZE)
 */
EXPORT void normalize_hwc_to_chw(
    const uint8_t * __restrict src,
    float         * __restrict dst,
    int h, int w)
{
    const int plane = h * w;
    float *ch_r = dst;
    float *ch_g = dst + plane;
    float *ch_b = dst + 2 * plane;

    const float inv255 = 1.0f / 255.0f;
    int n = h * w;
    int i;

    /*
     * Unroll by 4 to allow auto-vectorisation.  With -march=native the
     * compiler will emit SSE/AVX shuffle + VCVTDQ2PS instructions.
     */
    for (i = 0; i <= n - 4; i += 4) {
        const uint8_t *p0 = src + i * 3;
        const uint8_t *p1 = p0 + 3;
        const uint8_t *p2 = p1 + 3;
        const uint8_t *p3 = p2 + 3;

        ch_r[i]     = (float)p0[0] * inv255;
        ch_g[i]     = (float)p0[1] * inv255;
        ch_b[i]     = (float)p0[2] * inv255;

        ch_r[i + 1] = (float)p1[0] * inv255;
        ch_g[i + 1] = (float)p1[1] * inv255;
        ch_b[i + 1] = (float)p1[2] * inv255;

        ch_r[i + 2] = (float)p2[0] * inv255;
        ch_g[i + 2] = (float)p2[1] * inv255;
        ch_b[i + 2] = (float)p2[2] * inv255;

        ch_r[i + 3] = (float)p3[0] * inv255;
        ch_g[i + 3] = (float)p3[1] * inv255;
        ch_b[i + 3] = (float)p3[2] * inv255;
    }
    /* Scalar tail */
    for (; i < n; i++) {
        const uint8_t *p = src + i * 3;
        ch_r[i] = (float)p[0] * inv255;
        ch_g[i] = (float)p[1] * inv255;
        ch_b[i] = (float)p[2] * inv255;
    }
}


/*
 * normalize_depth_u8
 * ------------------
 * Min-max normalises a float32 depth map and writes it as uint8 [0..255].
 * Two passes:
 *   Pass 1: find global min + max simultaneously (SIMD-friendly).
 *   Pass 2: apply (x - min) / (max - min + eps) * 255 and clamp.
 *
 * Parameters:
 *   src      — input float32 array, shape (n,)  — flattened depth map
 *   dst      — output uint8 array, shape (n,)   — caller-allocated
 *   n        — number of elements (h * w)
 */
EXPORT void normalize_depth_u8(
    const float   * __restrict src,
    uint8_t       * __restrict dst,
    int n)
{
    /* ── Pass 1: min + max ── */
    float vmin = src[0], vmax = src[0];
    int i;

    /* Unroll × 4 for vectoriser */
    float mn0 = src[0], mx0 = src[0];
    float mn1 = src[0], mx1 = src[0];
    float mn2 = src[0], mx2 = src[0];
    float mn3 = src[0], mx3 = src[0];

    for (i = 0; i <= n - 4; i += 4) {
        float v0 = src[i], v1 = src[i+1], v2 = src[i+2], v3 = src[i+3];
        if (v0 < mn0) mn0 = v0; if (v0 > mx0) mx0 = v0;
        if (v1 < mn1) mn1 = v1; if (v1 > mx1) mx1 = v1;
        if (v2 < mn2) mn2 = v2; if (v2 > mx2) mx2 = v2;
        if (v3 < mn3) mn3 = v3; if (v3 > mx3) mx3 = v3;
    }
    vmin = mn0; if (mn1 < vmin) vmin = mn1;
                if (mn2 < vmin) vmin = mn2;
                if (mn3 < vmin) vmin = mn3;
    vmax = mx0; if (mx1 > vmax) vmax = mx1;
                if (mx2 > vmax) vmax = mx2;
                if (mx3 > vmax) vmax = mx3;
    for (; i < n; i++) {
        if (src[i] < vmin) vmin = src[i];
        if (src[i] > vmax) vmax = src[i];
    }

    /* ── Pass 2: normalize + clamp + cast ── */
    const float range = vmax - vmin;
    const float eps   = 1e-8f;
    const float scale = 255.0f / (range + eps);

    for (i = 0; i <= n - 4; i += 4) {
        float v0 = (src[i]   - vmin) * scale;
        float v1 = (src[i+1] - vmin) * scale;
        float v2 = (src[i+2] - vmin) * scale;
        float v3 = (src[i+3] - vmin) * scale;

        /* clamp to [0, 255] */
        if (v0 < 0.f) v0 = 0.f; if (v0 > 255.f) v0 = 255.f;
        if (v1 < 0.f) v1 = 0.f; if (v1 > 255.f) v1 = 255.f;
        if (v2 < 0.f) v2 = 0.f; if (v2 > 255.f) v2 = 255.f;
        if (v3 < 0.f) v3 = 0.f; if (v3 > 255.f) v3 = 255.f;

        dst[i]   = (uint8_t)v0;
        dst[i+1] = (uint8_t)v1;
        dst[i+2] = (uint8_t)v2;
        dst[i+3] = (uint8_t)v3;
    }
    for (; i < n; i++) {
        float v = (src[i] - vmin) * scale;
        if (v < 0.f) v = 0.f; if (v > 255.f) v = 255.f;
        dst[i] = (uint8_t)v;
    }
}
