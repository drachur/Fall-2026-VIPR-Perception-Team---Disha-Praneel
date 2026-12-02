// Host-side (ARM A53) glue between the HLS raster kernel, DPU subgraphs and the host transformer.
// Plain C ABI so the same library is used from C++ (VART app) and Python (ctypes tests).
//
// Conventions
//   DPU tensors: NHWC int8, real value = q * 2^-fix_point (XIR fix2float).
//   Host tensors: NCHW float32, batch 1, contiguous (PyTorch layout).
//   Quantization: XIR float2fix round_mode DPU_ROUND = round half toward +inf, then saturate
//   to [-128, 127]. (Read from the compiled xmodel's float2fix ops; re-verify on the board.)
#pragma once
#include <cstddef>
#include <cstdint>

extern "C" {

// ---- DPU boundary --------------------------------------------------------------------------
void glue_dequant_nhwc_to_nchw(const int8_t* q, int H, int W, int C, int fix_point, float* out);
void glue_quant_nchw_to_nhwc(const float* x, int C, int H, int W, int fix_point, int8_t* q);

// ---- BEV raster output -> DPU input ---------------------------------------------------------
// lut[c] = float2fix(c / clip) for c in [0, max_count]. Exactly what float2fix would produce from
// the upstream float BEV (c/clip computed in double, then cast to float, as upstream numpy).
void glue_make_bev_lut(int fix_point, int clip, int max_count, int8_t* lut);
// counts: uint8 CHW from bev_raster (model channel order/layout); out: int8 NHWC for the DPU.
// Returns 0, or 1 if a count exceeds max_count (never for a valid kernel config).
int glue_bev_counts_to_int8_nhwc(const uint8_t* counts, int C, int H, int W,
                                 const int8_t* lut, int max_count, int8_t* out);

// ---- TransFuser fusion glue (between DPU stages; GPT itself runs elsewhere on the host) -------
// PyTorch AdaptiveAvgPool2d semantics (start=floor(i*H/oh), end=ceil((i+1)*H/oh)).
void glue_adaptive_avg_pool_nchw(const float* x, int C, int H, int W, int oh, int ow, float* out);
// F.interpolate(mode="bilinear", align_corners=False) to size (H, W).
void glue_upsample_bilinear_nchw(const float* x, int C, int h, int w, int H, int W, float* out);
// x += up(gpt): the residual add after each fusion transformer (in place, n elements).
void glue_add_inplace(float* x, const float* y, size_t n);

// ---- TransFuser fusion glue, fused NHWC versions (what the board pipeline uses) ----------------
// Both are bit-identical to the reference sequence above (dequant -> pool / upsample -> add ->
// quant) but never leave the DPU's NHWC int8 layout and make one pass over memory.
// Anchors for GPT k: PyTorch adaptive avg-pool of the dequantized DPU output, written NCHW.
// (int8 sums are exact in int32, and the reference float sums of k*2^-fp terms are exact too.)
void glue_pool_anchors_nhwc(const int8_t* q, int H, int W, int C, int fix_point,
                            int oh, int ow, float* anchors_nchw);
// out = float2fix(dequant(q) + bilinear_up(gpt), fp_out), NHWC int8 -> NHWC int8.
// gpt is the GPT k LiDAR output, NCHW (C, h, w). Rounding: DPU_ROUND, exact (no float+0.5 trap).
void glue_fuse_residual_nhwc(const int8_t* q, int H, int W, int C, int fp_in,
                             const float* gpt_nchw, int h, int w, int fp_out, int8_t* out);

// ---- InterFuser ------------------------------------------------------------------------------
// torch.mean(x, [2, 3]) for one CHW tensor -> C values (global LiDAR token).
void glue_spatial_mean_nchw(const float* x, int C, int H, int W, float* out);

// ---- misc ------------------------------------------------------------------------------------
void glue_sigmoid_inplace(float* x, size_t n);

}  // extern "C"
