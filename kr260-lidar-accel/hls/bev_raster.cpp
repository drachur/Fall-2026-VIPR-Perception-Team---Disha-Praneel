// Configurable LiDAR -> BEV histogram kernel. Implements golden/bev_raster.py "hw_fp32" mode.
//
// Correctness argument (see docs/adapter_contract.md):
//   * bin index: an arithmetic float32 estimate, then ONE +/-1 correction against edges rounded up
//     to float32. Only the edge compares decide the result, so the estimate may be off by one
//     (e.g. if HLS fuses the multiply-add into an FMA) without changing the output.
//   * height split: below = z <= thr (or < thr), above = z > thr (or >= thr); NaN z is in neither.
//   * counts saturate at `clip`, so 3 bits per cell would suffice (uint8 used here for clarity).
//   * the rot90 transform is pure output addressing: out[c,i,j] = hist[c, nx-1-j, i].
//   * out_mode 1 writes the DPU input tensor directly (int8 NHWC). Every BEV value is count/clip,
//     so float2fix(value) is a 16-entry table indexed by the count: no arithmetic, exact by
//     construction (the table is computed offline from upstream float semantics, golden/hw_config.py).
#include "bev_raster.h"

#include <cstring>

using namespace bev;

static inline float as_f32(uint32_t w) {
    float f;
    std::memcpy(&f, &w, sizeof f);
    return f;
}

// Returns bin index in [0, n) or -1 if out of range / non-finite. Matches numpy.histogramdd.
static int bin_axis(float v, const float e[MAX_BINS + 1], float origin, float inv_w, int n, bool last_incl) {
#pragma HLS INLINE
    const bool in_lo = v >= e[0];
    const bool in_hi = (v < e[n]) || (last_incl && v == e[n]);
    const float t = (v - origin) * inv_w;
    int est;
    if (!(t >= 0.0f)) est = 0;                         // negative or NaN
    else if (t >= float(n - 1)) est = n - 1;
    else est = int(t);                                 // t >= 0: truncation == floor
    if (est > 0 && v < e[est]) est -= 1;
    else if (est + 1 <= n - 1 && v >= e[est + 1]) est += 1;
    return (in_lo && in_hi) ? est : -1;
}

// m_axi depth only sizes the co-simulation buffers (not the hardware): pts must cover the largest test
// case, 69600 points x stride 4 = 278400 floats.
extern "C" uint32_t bev_raster(const float* pts, uint32_t n_points, const uint32_t* cfg, uint8_t* out) {
#pragma HLS INTERFACE m_axi port = pts offset = slave bundle = gmem0 max_read_burst_length = 64 depth = 280000
#pragma HLS INTERFACE m_axi port = cfg offset = slave bundle = gmem1 depth = 540
#pragma HLS INTERFACE m_axi port = out offset = slave bundle = gmem2 max_write_burst_length = 64 depth = 262144
#pragma HLS INTERFACE s_axilite port = n_points
#pragma HLS INTERFACE s_axilite port = return

    // ---------------------------------------------------------------- load configuration
    uint32_t hdr[HEADER_WORDS];
    for (int i = 0; i < HEADER_WORDS; ++i) {
#pragma HLS PIPELINE II = 1
        hdr[i] = cfg[i];
    }
    if (hdr[W_MAGIC] != MAGIC) return ST_BAD_MAGIC;
    if (hdr[W_VERSION] != VERSION) return ST_BAD_VERSION;
    const uint32_t mode = hdr[W_OUT_MODE];
    if (mode != OUT_U8_COUNTS_CHW && mode != OUT_I8_NHWC_LUT) return ST_BAD_MODE;
    const int nx = int(hdr[W_NX]), ny = int(hdr[W_NY]);
    const int n_ch = int(hdr[W_N_OUT_CH]);
    const int stride = int(hdr[W_POINT_STRIDE]);
    if (nx < 1 || nx > MAX_BINS || ny < 1 || ny > MAX_BINS || n_ch < 1 || n_ch > MAX_CH || stride < 3)
        return ST_BAD_SHAPE;
    const bool x_last = hdr[W_X_LAST_INCL] != 0, y_last = hdr[W_Y_LAST_INCL] != 0;
    const float x_org = as_f32(hdr[W_X_ORIGIN]), x_inv = as_f32(hdr[W_X_INV_W]);
    const float y_org = as_f32(hdr[W_Y_ORIGIN]), y_inv = as_f32(hdr[W_Y_INV_W]);
    const float thr = as_f32(hdr[W_THR]);
    const bool strict = hdr[W_THR_STRICT] != 0;
    const uint8_t clip = uint8_t(hdr[W_CLIP]);
    const bool rot = hdr[W_ROT90_CW] != 0;
    if (clip > (LUT_SIZE - 1) / 2) return ST_BAD_SHAPE;
    uint8_t lut[LUT_SIZE];
#pragma HLS ARRAY_PARTITION variable = lut complete
    for (int k = 0; k < LUT_SIZE; ++k) {
#pragma HLS UNROLL
        lut[k] = uint8_t(hdr[W_LUT0 + k / 4] >> (8 * (k % 4)));
    }

    float xe[MAX_BINS + 1], ye[MAX_BINS + 1];
    for (int i = 0; i <= MAX_BINS; ++i) {
#pragma HLS PIPELINE II = 1
        xe[i] = as_f32(cfg[W_X_EDGES + i]);
        ye[i] = as_f32(cfg[W_Y_EDGES + i]);
    }

    // ---------------------------------------------------------------- clear histograms
    // [0] = below, [1] = above; address = ix * MAX_BINS + iy.
    static uint8_t hist[2][MAX_BINS * MAX_BINS];
#pragma HLS ARRAY_PARTITION variable = hist complete dim = 1
    for (int a = 0; a < MAX_BINS * MAX_BINS; ++a) {
#pragma HLS PIPELINE II = 1
        hist[0][a] = 0;
        hist[1][a] = 0;
    }

    // ---------------------------------------------------------------- accumulate
    // Read-modify-write on BRAM: forward the last two updates so the loop can run at II=1.
    int f1_addr = -1, f2_addr = -1;
    int f1_sel = 0, f2_sel = 0;
    uint8_t f1_val = 0, f2_val = 0;
    for (uint32_t p = 0; p < n_points; ++p) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = hist inter false
        const float x = pts[p * stride + 0];
        const float y = -pts[p * stride + 1];            // adapter: negate_y
        const float z = pts[p * stride + 2];
        const int ix = bin_axis(x, xe, x_org, x_inv, nx, x_last);
        const int iy = bin_axis(y, ye, y_org, y_inv, ny, y_last);
        const bool below = strict ? (z < thr) : (z <= thr);
        const bool above = strict ? (z >= thr) : (z > thr);
        if (ix >= 0 && iy >= 0 && (below || above)) {
            const int sel = below ? 0 : 1;
            const int addr = ix * MAX_BINS + iy;
            uint8_t old = hist[sel][addr];
            if (addr == f1_addr && sel == f1_sel) old = f1_val;
            else if (addr == f2_addr && sel == f2_sel) old = f2_val;
            const uint8_t nv = old < clip ? uint8_t(old + 1) : clip;
            hist[sel][addr] = nv;
            f2_addr = f1_addr; f2_sel = f1_sel; f2_val = f1_val;
            f1_addr = addr;    f1_sel = sel;    f1_val = nv;
        }
    }

    // ---------------------------------------------------------------- write out
    // Pixel-major loop: (i, j) visits each output pixel once, c walks the channels. CHW and NHWC
    // differ only in the output address, so both modes share one pipeline (H*W*n_ch cycles).
    const int H = rot ? ny : nx, W = rot ? nx : ny;
    const bool nhwc = mode == OUT_I8_NHWC_LUT;
    for (int i = 0; i < H; ++i) {
        for (int j = 0; j < W; ++j) {
            for (int c = 0; c < n_ch; ++c) {
#pragma HLS PIPELINE II = 1
                const int ix = rot ? (nx - 1 - j) : i;
                const int iy = rot ? i : j;
                const int a = ix * MAX_BINS + iy;
                const uint8_t b = hist[0][a], u = hist[1][a];
                const uint32_t code = hdr[W_CH_MAP0 + c];
                const uint8_t cnt = code == CH_BELOW ? b : code == CH_ABOVE ? u : uint8_t(b + u);
                const int o = nhwc ? (i * W + j) * n_ch + c : (c * H + i) * W + j;
                out[o] = nhwc ? lut[cnt] : cnt;
            }
        }
    }
    return ST_OK;
}
