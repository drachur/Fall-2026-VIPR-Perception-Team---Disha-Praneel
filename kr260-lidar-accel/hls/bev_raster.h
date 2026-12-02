// Configurable LiDAR point cloud -> BEV histogram kernel (Vitis HLS, also builds with plain g++).
// Config blob layout is defined in golden/hw_config.py and must stay in sync with CfgWord below.
#pragma once
#include <cstdint>

namespace bev {

constexpr int MAX_BINS = 256;                 // per axis
constexpr int MAX_CH = 4;
constexpr int HEADER_WORDS = 26;
constexpr uint32_t VERSION = 2;
constexpr int LUT_SIZE = 16;                  // int8 entries for counts 0 .. 2*clip
constexpr int CFG_WORDS = HEADER_WORDS + 2 * (MAX_BINS + 1);
constexpr uint32_t MAGIC = 0x31564542u;       // "BEV1" little-endian

enum CfgWord : int {
    W_MAGIC = 0, W_VERSION, W_NX, W_NY, W_X_LAST_INCL, W_Y_LAST_INCL,
    W_X_ORIGIN, W_X_INV_W, W_Y_ORIGIN, W_Y_INV_W, W_THR, W_THR_STRICT,
    W_CLIP, W_N_OUT_CH, W_CH_MAP0, W_CH_MAP1, W_CH_MAP2, W_CH_MAP3,
    W_ROT90_CW, W_POINT_STRIDE, W_OUT_MODE, W_LUT0, W_LUT1, W_LUT2, W_LUT3, W_RESERVED,
    W_X_EDGES = HEADER_WORDS,
    W_Y_EDGES = HEADER_WORDS + MAX_BINS + 1,
};
enum ChCode : uint32_t { CH_BELOW = 0, CH_ABOVE = 1, CH_SUM = 2 };
// OUT_U8_COUNTS_CHW: uint8 clipped counts, model channel order, CHW (host scales by 1/clip).
// OUT_I8_NHWC_LUT:   the DPU input tensor itself: int8 NHWC, lut[count] = float2fix(count/clip).
enum OutMode : uint32_t { OUT_U8_COUNTS_CHW = 0, OUT_I8_NHWC_LUT = 1 };

// Status bits returned by the kernel (0 = OK).
enum Status : uint32_t { ST_OK = 0, ST_BAD_MAGIC = 1, ST_BAD_SHAPE = 2, ST_BAD_VERSION = 4, ST_BAD_MODE = 8 };

}  // namespace bev

// pts:  n_points * point_stride float32 (x, y, z, [intensity...]) in raw CARLA sensor frame.
//       The adapter's y negation is applied inside the kernel.
// cfg:  CFG_WORDS words from golden/hw_config.py
// out:  n_out_ch * H * W bytes. out_mode 0: uint8 counts [c][h][w]; out_mode 1: int8 DPU input
//       [h][w][c] (bit patterns written through this uint8_t pointer).
extern "C" uint32_t bev_raster(const float* pts, uint32_t n_points, const uint32_t* cfg, uint8_t* out);
