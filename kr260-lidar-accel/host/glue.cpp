#include "glue.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

inline int8_t float2fix(float x, int fix_point) {
    // DPU_ROUND: half toward +inf. Scale by an exact power of two in double, as XIR does.
    double v = std::floor(static_cast<double>(x) * std::ldexp(1.0, fix_point) + 0.5);
    v = std::min(127.0, std::max(-128.0, v));
    return static_cast<int8_t>(v);
}

inline int start_index(int a, int b, int c) { return (a * c) / b; }                // floor(a*c/b)
inline int end_index(int a, int b, int c) { return ((a + 1) * c + b - 1) / b; }    // ceil((a+1)*c/b)

}  // namespace

extern "C" {

void glue_dequant_nhwc_to_nchw(const int8_t* q, int H, int W, int C, int fix_point, float* out) {
    const float s = std::ldexp(1.0f, -fix_point);
    for (int h = 0; h < H; ++h)
        for (int w = 0; w < W; ++w)
            for (int c = 0; c < C; ++c)
                out[(static_cast<size_t>(c) * H + h) * W + w] = q[(static_cast<size_t>(h) * W + w) * C + c] * s;
}

void glue_quant_nchw_to_nhwc(const float* x, int C, int H, int W, int fix_point, int8_t* q) {
    for (int c = 0; c < C; ++c)
        for (int h = 0; h < H; ++h)
            for (int w = 0; w < W; ++w)
                q[(static_cast<size_t>(h) * W + w) * C + c] =
                    float2fix(x[(static_cast<size_t>(c) * H + h) * W + w], fix_point);
}

void glue_make_bev_lut(int fix_point, int clip, int max_count, int8_t* lut) {
    for (int k = 0; k <= max_count; ++k)
        lut[k] = float2fix(static_cast<float>(static_cast<double>(k) / clip), fix_point);
}

int glue_bev_counts_to_int8_nhwc(const uint8_t* counts, int C, int H, int W,
                                 const int8_t* lut, int max_count, int8_t* out) {
    int bad = 0;
    for (int c = 0; c < C; ++c)
        for (int h = 0; h < H; ++h)
            for (int w = 0; w < W; ++w) {
                int k = counts[(static_cast<size_t>(c) * H + h) * W + w];
                if (k > max_count) { bad = 1; k = max_count; }
                out[(static_cast<size_t>(h) * W + w) * C + c] = lut[k];
            }
    return bad;
}

void glue_adaptive_avg_pool_nchw(const float* x, int C, int H, int W, int oh, int ow, float* out) {
    for (int c = 0; c < C; ++c) {
        const float* xc = x + static_cast<size_t>(c) * H * W;
        for (int i = 0; i < oh; ++i) {
            const int h0 = start_index(i, oh, H), h1 = end_index(i, oh, H);
            for (int j = 0; j < ow; ++j) {
                const int w0 = start_index(j, ow, W), w1 = end_index(j, ow, W);
                float sum = 0.f;
                for (int h = h0; h < h1; ++h)
                    for (int w = w0; w < w1; ++w) sum += xc[h * W + w];
                out[(static_cast<size_t>(c) * oh + i) * ow + j] = sum / static_cast<float>((h1 - h0) * (w1 - w0));
            }
        }
    }
}

void glue_upsample_bilinear_nchw(const float* x, int C, int h, int w, int H, int W, float* out) {
    // PyTorch area_pixel_compute_source_index (align_corners=False, size given => scale = in/out).
    const float sh = static_cast<float>(h) / H, sw = static_cast<float>(w) / W;
    for (int oy = 0; oy < H; ++oy) {
        float sy = std::max(sh * (oy + 0.5f) - 0.5f, 0.f);
        const int y0 = static_cast<int>(sy), y1 = y0 + (y0 < h - 1 ? 1 : 0);
        const float ly1 = sy - y0, ly0 = 1.f - ly1;
        for (int ox = 0; ox < W; ++ox) {
            float sx = std::max(sw * (ox + 0.5f) - 0.5f, 0.f);
            const int x0 = static_cast<int>(sx), x1 = x0 + (x0 < w - 1 ? 1 : 0);
            const float lx1 = sx - x0, lx0 = 1.f - lx1;
            for (int c = 0; c < C; ++c) {
                const float* p = x + static_cast<size_t>(c) * h * w;
                out[(static_cast<size_t>(c) * H + oy) * W + ox] =
                    ly0 * (lx0 * p[y0 * w + x0] + lx1 * p[y0 * w + x1]) +
                    ly1 * (lx0 * p[y1 * w + x0] + lx1 * p[y1 * w + x1]);
            }
        }
    }
}

void glue_add_inplace(float* x, const float* y, size_t n) {
    for (size_t i = 0; i < n; ++i) x[i] += y[i];
}

void glue_pool_anchors_nhwc(const int8_t* q, int H, int W, int C, int fix_point,
                            int oh, int ow, float* anchors_nchw) {
    const float s = std::ldexp(1.0f, -fix_point);
    std::vector<int32_t> acc(static_cast<size_t>(C));
    for (int i = 0; i < oh; ++i) {
        const int h0 = start_index(i, oh, H), h1 = end_index(i, oh, H);
        for (int j = 0; j < ow; ++j) {
            const int w0 = start_index(j, ow, W), w1 = end_index(j, ow, W);
            std::fill(acc.begin(), acc.end(), 0);
            for (int h = h0; h < h1; ++h)
                for (int w = w0; w < w1; ++w) {
                    const int8_t* p = q + (static_cast<size_t>(h) * W + w) * C;
                    for (int c = 0; c < C; ++c) acc[c] += p[c];          // vectorizes over C
                }
            const float n = static_cast<float>((h1 - h0) * (w1 - w0));
            for (int c = 0; c < C; ++c)
                anchors_nchw[(static_cast<size_t>(c) * oh + i) * ow + j] = (static_cast<float>(acc[c]) * s) / n;
        }
    }
}

void glue_fuse_residual_nhwc(const int8_t* q, int H, int W, int C, int fp_in,
                             const float* gpt_nchw, int h, int w, int fp_out, int8_t* out) {
    const float s_in = std::ldexp(1.0f, -fp_in), s_out = std::ldexp(1.0f, fp_out);
    // GPT output to (h, w, C) once so the channel loop below reads contiguous memory.
    std::vector<float> g(static_cast<size_t>(h) * w * C);
    for (int c = 0; c < C; ++c)
        for (int k = 0; k < h * w; ++k) g[static_cast<size_t>(k) * C + c] = gpt_nchw[static_cast<size_t>(c) * h * w + k];
    // Same source-index / weight arithmetic as glue_upsample_bilinear_nchw (bit-identical).
    const float sh = static_cast<float>(h) / H, sw = static_cast<float>(w) / W;
    std::vector<int> X0(W), X1(W);
    std::vector<float> LX0(W), LX1(W);
    for (int ox = 0; ox < W; ++ox) {
        float sx = std::max(sw * (ox + 0.5f) - 0.5f, 0.f);
        X0[ox] = static_cast<int>(sx);
        X1[ox] = X0[ox] + (X0[ox] < w - 1 ? 1 : 0);
        LX1[ox] = sx - X0[ox];
        LX0[ox] = 1.f - LX1[ox];
    }
    for (int oy = 0; oy < H; ++oy) {
        float sy = std::max(sh * (oy + 0.5f) - 0.5f, 0.f);
        const int y0 = static_cast<int>(sy), y1 = y0 + (y0 < h - 1 ? 1 : 0);
        const float ly1 = sy - y0, ly0 = 1.f - ly1;
        for (int ox = 0; ox < W; ++ox) {
            const float lx0 = LX0[ox], lx1 = LX1[ox];
            const float* g00 = &g[(static_cast<size_t>(y0) * w + X0[ox]) * C];
            const float* g01 = &g[(static_cast<size_t>(y0) * w + X1[ox]) * C];
            const float* g10 = &g[(static_cast<size_t>(y1) * w + X0[ox]) * C];
            const float* g11 = &g[(static_cast<size_t>(y1) * w + X1[ox]) * C];
            const size_t base = (static_cast<size_t>(oy) * W + ox) * C;
            const int8_t* qi = q + base;
            int8_t* qo = out + base;
            for (int c = 0; c < C; ++c) {                                  // vectorizes over C
                const float up = ly0 * (lx0 * g00[c] + lx1 * g01[c]) + ly1 * (lx0 * g10[c] + lx1 * g11[c]);
                float t = (static_cast<float>(static_cast<int32_t>(qi[c])) * s_in + up) * s_out;  // *2^fp exact
                // Round half toward +inf, exactly: clamp first (the result saturates anyway), floor via
                // truncation, then compare with i + 0.5 (exactly representable for |i| <= 200).
                t = std::min(200.f, std::max(-200.f, t));
                int32_t i = static_cast<int32_t>(t);
                i -= (static_cast<float>(i) > t) ? 1 : 0;
                i += (t >= static_cast<float>(i) + 0.5f) ? 1 : 0;
                i = std::min(127, std::max(-128, i));
                qo[c] = static_cast<int8_t>(i);
            }
        }
    }
}

void glue_spatial_mean_nchw(const float* x, int C, int H, int W, float* out) {
    const size_t n = static_cast<size_t>(H) * W;
    for (int c = 0; c < C; ++c) {
        double s = 0.0;                              // double accumulate: order-insensitive enough
        const float* p = x + c * n;
        for (size_t i = 0; i < n; ++i) s += p[i];
        out[c] = static_cast<float>(s / static_cast<double>(n));
    }
}

void glue_sigmoid_inplace(float* x, size_t n) {
    for (size_t i = 0; i < n; ++i) x[i] = 1.f / (1.f + std::exp(-x[i]));
}

}  // extern "C"
