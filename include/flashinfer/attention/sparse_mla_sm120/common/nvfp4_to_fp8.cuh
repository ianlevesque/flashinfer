// Copyright (c) 2026 by FlashInfer team.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

#include "../arch/common.cuh"
#include "../compute/nvfp4_quantization.cuh"

namespace flashinfer::sparse_mla_sm120 {

// vLLM 352-byte nvfp4_ds_mla row layout (csrc/nvfp4_ds_mla_cache_kernels.cu):
//   [0,   256)  512 x E2M1 NoPE packed 2/byte (low nibble = even element)
//   [256, 320)  64  x E4M3 unscaled RoPE
//   [320, 352)  32  x E4M3 block-16 NoPE scales, permuted as 8*(s&3) + (s>>2)
__device__ __forceinline__ int nvfp4_ds_mla_sf_byte(int s) { return 8 * (s & 3) + (s >> 2); }

__device__ __forceinline__ float nvfp4_ceil_pow2_positive(float x) {
  uint32_t bits = __float_as_uint(x);
  if (bits & 0x007FFFFFu) bits = (bits + 0x00800000u) & 0x7F800000u;
  return __uint_as_float(bits);
}

// Expand a tile of raw 352B nvfp4_ds_mla rows in-place inside sm_kv_fp8
// (528B stride: [0,512) E4M3 NoPE + [512,528) 4 x pow2 FP32 scales per 128
// elements) and convert the 64 E4M3 RoPE bytes into BF16 inside kv_rope_smem.
// One warp handles one row at a time (lane s owns block s in [0, 32)).
template <int N_WARPS, int BI, int KV_SMEM_STRIDE, int D_ROPE_C>
__device__ __forceinline__ void expand_nvfp4_ds_mla_kv_tile(uint8_t* kv_fp8_smem,
                                                            __nv_bfloat16* kv_rope_smem,
                                                            int warp_id, int lane) {
  static_assert(KV_SMEM_STRIDE == 528, "DSV3_2_NVFP4 expands into 528B FP8+scale rows");
  static_assert(D_ROPE_C == 64, "DSV3_2_NVFP4 expects 64 RoPE dimensions");
  constexpr int kRopeOff = 256;
  constexpr int kSfNopeOff = 320;

  for (int row = warp_id; row < BI; row += N_WARPS) {
    uint8_t* row_ptr = kv_fp8_smem + (size_t)row * KV_SMEM_STRIDE;

    // Load the entire 352B raw row into registers before any lane overwrites it.
    const uint2 packed = *reinterpret_cast<const uint2*>(row_ptr + lane * 8);
    const uint8_t sf_byte = row_ptr[kSfNopeOff + nvfp4_ds_mla_sf_byte(lane)];
    const uint16_t rope_e4m3x2 = *reinterpret_cast<const uint16_t*>(row_ptr + kRopeOff + lane * 2);
    __syncwarp();

    const float sf = nvfp4::e4m3_byte_to_float(sf_byte);
    const uint32_t words[2] = {packed.x, packed.y};
    float vals[16];
    float amax = 0.f;
#pragma unroll
    for (int w = 0; w < 2; ++w) {
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float2 d = nvfp4::e2m1x2_code_to_float2(static_cast<uint8_t>(words[w] >> (b * 8)));
        const float v0 = d.x * sf;
        const float v1 = d.y * sf;
        vals[w * 8 + b * 2] = v0;
        vals[w * 8 + b * 2 + 1] = v1;
        amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
      }
    }

    // Per-128-element (8-lane) pow2 FP32 scale matches KVCacheTraits QUANT_TILE=128.
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
    const float grp_scale =
        (amax == 0.f) ? 0.f : nvfp4_ceil_pow2_positive(fmaxf(__fdiv_rn(amax, FP8_MAX), 1e-6f));
    const float inv = (amax == 0.f) ? 0.f : __fdiv_rn(1.f, grp_scale);

    uint4 out;
    out.x = cvt_e4m3x4(vals[0] * inv, vals[1] * inv, vals[2] * inv, vals[3] * inv);
    out.y = cvt_e4m3x4(vals[4] * inv, vals[5] * inv, vals[6] * inv, vals[7] * inv);
    out.z = cvt_e4m3x4(vals[8] * inv, vals[9] * inv, vals[10] * inv, vals[11] * inv);
    out.w = cvt_e4m3x4(vals[12] * inv, vals[13] * inv, vals[14] * inv, vals[15] * inv);
    *reinterpret_cast<uint4*>(row_ptr + lane * 16) = out;
    if ((lane & 7) == 0) {
      reinterpret_cast<float*>(row_ptr + 512)[lane >> 3] = grp_scale;
    }

    uint32_t f16x2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(rope_e4m3x2));
    const __half2 h2 = *reinterpret_cast<const __half2*>(&f16x2);
    reinterpret_cast<__nv_bfloat162*>(kv_rope_smem + (size_t)row * D_ROPE_C)[lane] =
        __float22bfloat162_rn(__half22float2(h2));
  }
}

}  // namespace flashinfer::sparse_mla_sm120
