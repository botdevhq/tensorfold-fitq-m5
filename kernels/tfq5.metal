// TensorFold TFQ5 (PWV5 v5 + TFP5 v5, 1.5..5.0 bpw Weyl-Golden-Angle Trellis)
// Native Apple Silicon Metal 3.1+ Serving Kernels for Dense & Sparse MoE Models.
//
// Format invariants (byte-identical across Metal, CUDA, CPU, and Zig):
//   - Weyl 16-bit trellis: w = lut_fp16[(state * 0x61C88647u) >> 21], seed = 0x5A5A
//   - Unified half-bit & integer rates: rate_x2 in {3, 4, 5, 6, 7, 8, 9, 10} (1.5..5.0 bpw)
//   - 128x128 super-blocks of 8x8 MMA-native 16x16 tiles (tc8-major, tr-minor)
//   - Orthonormal 2D FWHT-128 (scale = 1 / sqrt(128) = 0.08838834764831845)
//   - Optional Sinkhorn equilibration vectors su[K] (pre-FWHT) and sv[N] (post-FWHT)
//   - Optional per-128-row-block mixed widths (FLAG_PER_ROWBLK_RATE, zero warp divergence)
//
// Entry points:
//   - tfq5_fwht_x_bf16 / tfq5_fwht_x_f16       : Input su + FWHT-128 -> FP16 X_rot
//   - tfq5_fwht_y_bf16 / tfq5_fwht_y_f16       : Split-K reduce + inv FWHT-128 + sv -> BF16/FP16
//   - tfq5_gemv_bf16   / tfq5_gemv_f16         : Single-dispatch fused dense GEMV (uniform & mixed)
//   - tfq5_gemm_bf16                           : Single-dispatch BM=64 BN=128 simdgroup_matrix GEMM
//   - tfq5_moe_up_relu2_bf16                   : Ergo 2-proj routed expert up_proj + fused ReLU(x)^2
//   - tfq5_moe_down_f32                        : High-occupancy parallel routed expert down_proj (FP32)
//   - tfq5_moe_down_rmsnorm_sum_bf16           : Ergo down_proj + per-expert RMSNorm (eps=1e-12, BF16) + top-k sum
//   - tfq5_moe_gate_up_silu_bf16               : 3-proj SwiGLU routed expert gate+up + SiLU*up
//   - tfq5_moe_down_sum_bf16                   : 3-proj SwiGLU routed expert down_proj + FP32 weighted sum
#include <metal_stdlib>
using namespace metal;

#define TFQ5_UNROLL _Pragma("clang loop unroll(full)")

constant constexpr uint TFQ5_FLAG_HAS_SU          = 1u << 0;
constant constexpr uint TFQ5_FLAG_HAS_SV          = 1u << 1;
constant constexpr uint TFQ5_FLAG_PER_ROWBLK_RATE = 1u << 2;
constant constexpr uint TFQ5_NO_VEC               = 0xFFFFFFFFu;

struct Tfq5Params {
    uint rows;
    uint n;         // padded multiple of 128
    uint k;         // padded multiple of 128
    uint orig_n;    // unpadded output rows (<= n)
    uint orig_k;    // unpadded input cols (<= k)
    uint ldx;       // input row stride in elements (>= orig_k)
    uint ldo;       // output row stride in elements (>= orig_n)
    uint rate_x2;   // 3..10 for uniform; 0 when per-rowblk mixed
    uint has_su;    // 1 if su vector present
    uint has_sv;    // 1 if sv vector present
    uint is_mixed;  // 1 if FLAG_PER_ROWBLK_RATE
    uint add_res;   // 1 = Y += out, 0 = Y = out
    uint ksplit;    // split-K factor (1 for single-dispatch)
    uint row_off;   // offset into sv in half elements
    uint k_off;     // offset into su in half elements
    uint pad0;
};

struct Tfq5ExpertDesc {
    ulong word_off;     // offset in uint32 words within shard weights buffer
    uint  sc_off;       // offset in fp16 halfs within shard scales buffer
    uint  su_off;       // offset in fp16 halfs within shard su_sv buffer (TFQ5_NO_VEC if none)
    uint  sv_off;       // offset in fp16 halfs within shard su_sv buffer (TFQ5_NO_VEC if none)
    uint  rate_x2;      // 3..10 for uniform, 0 for FLAG_PER_ROWBLK_RATE
    uint  flags;        // bit0=has_su, bit1=has_sv, bit2=per_rowblk_rate
    uint  rb_rates_off; // byte offset into shard rowblk_rates buffer
    uint  rb_woffs_off; // element (ulong) offset into shard rowblk_woffs buffer
    uint  pad0;
};

struct Tfq5MoeParams {
    uint  rows;
    uint  top_k;
    uint  n;         // padded multiple of 128
    uint  k;         // padded multiple of 128
    uint  orig_n;    // unpadded output dim
    uint  orig_k;    // unpadded input dim
    uint  add_res;   // 1 = OUT += sum, 0 = OUT = sum
    float eps;       // 1e-12 for Ergo per-expert output RMSNorm
};

union Tfq5PrefillSmBuf {
    half  a[64 * 128];
    float out[32 * 128];
};

union Tfq5PrefillSmB {
    half  h[16 * 16];
    float f[8 * 16];
};

// Orthonormal length-128 Fast Walsh-Hadamard Transform across one 32-lane simdgroup (4 elems/lane).
inline void tfq5_fwht128_simd4(thread float4& v, ushort lane) {
    TFQ5_UNROLL
    for (ushort d = 1; d <= 16; d <<= 1) {
        float4 o = simd_shuffle_xor(v, d);
        v = ((lane & d) == 0u) ? (v + o) : (o - v);
    }
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1) * 0.08838834764831845f;
}

// Branchless 8-weight-per-lane Weyl-Golden-Angle 16-bit trellis decoder (MMA 16x16 placement).
template <uint RATE_X2>
inline void tfq5_decode_lane8(
    const device uint* w, constant half* lut_fp16, ushort lane, thread half (&wv)[8]
) {
    constexpr uint KE = RATE_X2 >> 1;
    constexpr uint KO = (RATE_X2 + 1u) >> 1;
    constexpr uint NW = 4u * RATE_X2;
    uint b0 = 16u + 4u * uint(lane) * RATE_X2 + KE;
    uint widx = b0 >> 5;
    uint off = b0 & 31u;
    uint t0 = (widx == 0u) ? 0x00005A5Au : ((widx <= NW) ? w[widx - 1u] : 0u);
    uint t1 = ((widx + 1u) <= NW) ? w[widx] : 0u;
    uint t2 = ((widx + 2u) <= NW) ? w[widx + 1u] : 0u;
    ulong hi = (ulong(t0) << 32) | ulong(t1);
    ulong bits = (hi << off) | ((ulong(t2) << off) >> 32);
    TFQ5_UNROLL for (uint pair = 0u; pair < 4u; ++pair) {
        uint se = uint((bits >> (48u - pair * RATE_X2)) & 0xFFFFul);
        uint so = uint((bits >> (48u - pair * RATE_X2 - KO)) & 0xFFFFul);
        wv[2u * pair + 0u] = lut_fp16[(se * 0x61C88647u) >> 21];
        wv[2u * pair + 1u] = lut_fp16[(so * 0x61C88647u) >> 21];
    }
}

template <typename T_IN>
inline float4 tfq5_load4_padded(const device T_IN* row_ptr, uint c0, uint orig_k, ushort lane) {
    uint i0 = c0 + uint(lane);
    uint i1 = i0 + 32u;
    uint i2 = i0 + 64u;
    uint i3 = i0 + 96u;
    return float4(
        (i0 < orig_k) ? float(row_ptr[i0]) : 0.0f,
        (i1 < orig_k) ? float(row_ptr[i1]) : 0.0f,
        (i2 < orig_k) ? float(row_ptr[i2]) : 0.0f,
        (i3 < orig_k) ? float(row_ptr[i3]) : 0.0f
    );
}

template <typename T_OUT>
inline void tfq5_store4_padded(device T_OUT* row_ptr, uint r0, uint orig_n, ushort lane, float4 v, uint add_res) {
    uint i0 = r0 + uint(lane);
    uint i1 = i0 + 32u;
    uint i2 = i0 + 64u;
    uint i3 = i0 + 96u;
    if (add_res != 0u) {
        if (i0 < orig_n) row_ptr[i0] = T_OUT(float(row_ptr[i0]) + v.x);
        if (i1 < orig_n) row_ptr[i1] = T_OUT(float(row_ptr[i1]) + v.y);
        if (i2 < orig_n) row_ptr[i2] = T_OUT(float(row_ptr[i2]) + v.z);
        if (i3 < orig_n) row_ptr[i3] = T_OUT(float(row_ptr[i3]) + v.w);
    } else {
        if (i0 < orig_n) row_ptr[i0] = T_OUT(v.x);
        if (i1 < orig_n) row_ptr[i1] = T_OUT(v.y);
        if (i2 < orig_n) row_ptr[i2] = T_OUT(v.z);
        if (i3 < orig_n) row_ptr[i3] = T_OUT(v.w);
    }
}

// ============================================================================
// 1. Standalone Input / Output FWHT-128 Kernels (BF16 & FP16)
// ============================================================================
kernel void tfq5_fwht_x_bf16(
    const device bfloat* X     [[buffer(0)]],
    const device half* su      [[buffer(1)]],
    device half* X_rot         [[buffer(2)]],
    constant Tfq5Params& P     [[buffer(3)]],
    uint2 gid                  [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]]
) {
    uint row = gid.y, c0 = gid.x * 128u;
    if (row >= P.rows || c0 >= P.k) return;
    float4 v = tfq5_load4_padded(X + ulong(row) * P.ldx, c0, P.orig_k, lane);
    if (P.has_su != 0u) {
        uint cs = P.k_off + c0;
        v.x *= float(su[cs + lane +  0u]);
        v.y *= float(su[cs + lane + 32u]);
        v.z *= float(su[cs + lane + 64u]);
        v.w *= float(su[cs + lane + 96u]);
    }
    tfq5_fwht128_simd4(v, lane);
    device half* dst = X_rot + ulong(row) * P.k + c0;
    dst[lane +  0u] = half(clamp(v.x, -65504.0f, 65504.0f));
    dst[lane + 32u] = half(clamp(v.y, -65504.0f, 65504.0f));
    dst[lane + 64u] = half(clamp(v.z, -65504.0f, 65504.0f));
    dst[lane + 96u] = half(clamp(v.w, -65504.0f, 65504.0f));
}

kernel void tfq5_fwht_x_f16(
    const device half* X       [[buffer(0)]],
    const device half* su      [[buffer(1)]],
    device half* X_rot         [[buffer(2)]],
    constant Tfq5Params& P     [[buffer(3)]],
    uint2 gid                  [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]]
) {
    uint row = gid.y, c0 = gid.x * 128u;
    if (row >= P.rows || c0 >= P.k) return;
    float4 v = tfq5_load4_padded(X + ulong(row) * P.ldx, c0, P.orig_k, lane);
    if (P.has_su != 0u) {
        uint cs = P.k_off + c0;
        v.x *= float(su[cs + lane +  0u]);
        v.y *= float(su[cs + lane + 32u]);
        v.z *= float(su[cs + lane + 64u]);
        v.w *= float(su[cs + lane + 96u]);
    }
    tfq5_fwht128_simd4(v, lane);
    device half* dst = X_rot + ulong(row) * P.k + c0;
    dst[lane +  0u] = half(clamp(v.x, -65504.0f, 65504.0f));
    dst[lane + 32u] = half(clamp(v.y, -65504.0f, 65504.0f));
    dst[lane + 64u] = half(clamp(v.z, -65504.0f, 65504.0f));
    dst[lane + 96u] = half(clamp(v.w, -65504.0f, 65504.0f));
}

kernel void tfq5_fwht_y_bf16(
    const device float* YR     [[buffer(0)]],
    const device half* sv      [[buffer(1)]],
    device bfloat* OUT         [[buffer(2)]],
    constant Tfq5Params& P     [[buffer(3)]],
    uint2 gid                  [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]]
) {
    uint r0 = gid.x * 128u, row = gid.y;
    if (row >= P.rows || r0 >= P.n) return;
    ulong plane = ulong(P.rows) * P.n;
    ulong off = ulong(row) * P.n + r0;
    uint ks = max(1u, P.ksplit);
    float4 v = float4(0.0f);
    for (uint kp = 0u; kp < ks; ++kp) {
        const device float* p = YR + ulong(kp) * plane + off;
        v += float4(p[lane], p[lane + 32u], p[lane + 64u], p[lane + 96u]);
    }
    tfq5_fwht128_simd4(v, lane);
    if (P.has_sv != 0u) {
        uint rs = P.row_off + r0;
        v.x *= float(sv[rs + lane +  0u]);
        v.y *= float(sv[rs + lane + 32u]);
        v.z *= float(sv[rs + lane + 64u]);
        v.w *= float(sv[rs + lane + 96u]);
    }
    tfq5_store4_padded(OUT + ulong(row) * P.ldo, r0, P.orig_n, lane, v, P.add_res);
}

kernel void tfq5_fwht_y_f16(
    const device float* YR     [[buffer(0)]],
    const device half* sv      [[buffer(1)]],
    device half* OUT           [[buffer(2)]],
    constant Tfq5Params& P     [[buffer(3)]],
    uint2 gid                  [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]]
) {
    uint r0 = gid.x * 128u, row = gid.y;
    if (row >= P.rows || r0 >= P.n) return;
    ulong plane = ulong(P.rows) * P.n;
    ulong off = ulong(row) * P.n + r0;
    uint ks = max(1u, P.ksplit);
    float4 v = float4(0.0f);
    for (uint kp = 0u; kp < ks; ++kp) {
        const device float* p = YR + ulong(kp) * plane + off;
        v += float4(p[lane], p[lane + 32u], p[lane + 64u], p[lane + 96u]);
    }
    tfq5_fwht128_simd4(v, lane);
    if (P.has_sv != 0u) {
        uint rs = P.row_off + r0;
        v.x *= float(sv[rs + lane +  0u]);
        v.y *= float(sv[rs + lane + 32u]);
        v.z *= float(sv[rs + lane + 64u]);
        v.w *= float(sv[rs + lane + 96u]);
    }
    tfq5_store4_padded(OUT + ulong(row) * P.ldo, r0, P.orig_n, lane, v, P.add_res);
}

// ============================================================================
// 2. Shared Single-Rowblock Fused GEMV Core (su + FWHT-128 + Trellis + invFWHT + sv)
//    Used by dense tfq5_gemv_{bf16,f16} and all MoE decode kernels!
//    Caller invokes with 256 threads (8 simdgroups = 128 output rows).
//    Returns the 4 post-FWHT, post-sv output floats in `sg == 0` (lane + 0,32,64,96).
// ============================================================================
template <uint RATE_X2, typename T_IN>
inline void tfq5_rowblk_dot_fused(
    const device uint* W_rb,
    const device half* sc_row,
    constant half* lut_fp16,
    const device T_IN* x_row,
    const device half* su_ptr,
    bool has_su,
    uint orig_k,
    uint n_bc,
    threadgroup half* sm_x,
    threadgroup float* sm_out,
    ushort sg,
    ushort lane
) {
    constexpr uint TW = 4u * RATE_X2;
    uint g = uint(lane) >> 2;        // 0..7 -> out_r % 8
    uint t = (uint(lane) & 3u) << 1; // 0, 2, 4, 6 -> in_c pair

    float acc_lo = 0.0f, acc_hi = 0.0f;
    for (uint bc = 0u; bc < n_bc; ++bc) {
        if (sg == 0u) {
            uint c0 = bc * 128u;
            float4 vx = tfq5_load4_padded(x_row, c0, orig_k, lane);
            if (has_su) {
                vx.x *= float(su_ptr[c0 + lane +  0u]);
                vx.y *= float(su_ptr[c0 + lane + 32u]);
                vx.z *= float(su_ptr[c0 + lane + 64u]);
                vx.w *= float(su_ptr[c0 + lane + 96u]);
            }
            tfq5_fwht128_simd4(vx, lane);
            sm_x[lane +  0u] = half(clamp(vx.x, -65504.0f, 65504.0f));
            sm_x[lane + 32u] = half(clamp(vx.y, -65504.0f, 65504.0f));
            sm_x[lane + 64u] = half(clamp(vx.z, -65504.0f, 65504.0f));
            sm_x[lane + 96u] = half(clamp(vx.w, -65504.0f, 65504.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ulong blk_w = ulong(bc) * (64ul * TW);
        float blk_lo = 0.0f, blk_hi = 0.0f;
        TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            const device uint* tw_ptr = W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * TW;
            half wv[8];
            tfq5_decode_lane8<RATE_X2>(tw_ptr, lut_fp16, lane, wv);
            const threadgroup half* xp = sm_x + tc8 * 16u + t;
            float x0 = float(xp[0]), x1 = float(xp[1]);
            float x2 = float(xp[8]), x3 = float(xp[9]);
            blk_lo = fma(float(wv[0]), x0, fma(float(wv[1]), x1, fma(float(wv[2]), x2, fma(float(wv[3]), x3, blk_lo))));
            blk_hi = fma(float(wv[4]), x0, fma(float(wv[5]), x1, fma(float(wv[6]), x2, fma(float(wv[7]), x3, blk_hi))));
        }
        float fsc = float(sc_row[bc]);
        acc_lo = fma(blk_lo, fsc, acc_lo);
        acc_hi = fma(blk_hi, fsc, acc_hi);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    acc_lo += simd_shuffle_xor(acc_lo, 1);
    acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1);
    acc_hi += simd_shuffle_xor(acc_hi, 2);

    if ((lane & 3u) == 0u) {
        sm_out[uint(sg) * 16u + g]      = acc_lo;
        sm_out[uint(sg) * 16u + g + 8u] = acc_hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename T_IN>
inline float4 tfq5_eval_rowblk(
    const device uint* W_rb,
    const device half* sc_row,
    constant half* lut_fp16,
    const device T_IN* x_row,
    const device half* su_ptr,
    const device half* sv_ptr,
    bool has_su,
    bool has_sv,
    uint r2,
    uint r0,
    uint orig_k,
    uint n_bc,
    threadgroup half* sm_x,
    threadgroup float* sm_out,
    ushort sg,
    ushort lane
) {
    switch (r2) {
        case 3u:  tfq5_rowblk_dot_fused<3u,  T_IN>(W_rb, sc_row, lut_fp16, x_row, su_ptr, has_su, orig_k, n_bc, sm_x, sm_out, sg, lane); break;
        case 4u:  tfq5_rowblk_dot_fused<4u,  T_IN>(W_rb, sc_row, lut_fp16, x_row, su_ptr, has_su, orig_k, n_bc, sm_x, sm_out, sg, lane); break;
        case 5u:  tfq5_rowblk_dot_fused<5u,  T_IN>(W_rb, sc_row, lut_fp16, x_row, su_ptr, has_su, orig_k, n_bc, sm_x, sm_out, sg, lane); break;
        case 6u:  tfq5_rowblk_dot_fused<6u,  T_IN>(W_rb, sc_row, lut_fp16, x_row, su_ptr, has_su, orig_k, n_bc, sm_x, sm_out, sg, lane); break;
        case 7u:  tfq5_rowblk_dot_fused<7u,  T_IN>(W_rb, sc_row, lut_fp16, x_row, su_ptr, has_su, orig_k, n_bc, sm_x, sm_out, sg, lane); break;
        case 8u:  tfq5_rowblk_dot_fused<8u,  T_IN>(W_rb, sc_row, lut_fp16, x_row, su_ptr, has_su, orig_k, n_bc, sm_x, sm_out, sg, lane); break;
        case 9u:  tfq5_rowblk_dot_fused<9u,  T_IN>(W_rb, sc_row, lut_fp16, x_row, su_ptr, has_su, orig_k, n_bc, sm_x, sm_out, sg, lane); break;
        default:  tfq5_rowblk_dot_fused<10u, T_IN>(W_rb, sc_row, lut_fp16, x_row, su_ptr, has_su, orig_k, n_bc, sm_x, sm_out, sg, lane); break;
    }

    float4 v = float4(0.0f);
    if (sg == 0u) {
        v = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
        tfq5_fwht128_simd4(v, lane);
        if (has_sv) {
            v.x *= float(sv_ptr[r0 + lane +  0u]);
            v.y *= float(sv_ptr[r0 + lane + 32u]);
            v.z *= float(sv_ptr[r0 + lane + 64u]);
            v.w *= float(sv_ptr[r0 + lane + 96u]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return v;
}

// ============================================================================
// 3. Dense Single-Dispatch Decode GEMV (BF16 & FP16, Uniform & Mixed Rowblk)
//    Grid: threadgroups(P.n / 128, P.rows, 1) of 256 threads (8 simdgroups).
// ============================================================================
kernel void tfq5_gemv_bf16(
    const device uint* W              [[buffer(0)]],
    const device half* scales         [[buffer(1)]],
    const device half* su             [[buffer(2)]],
    const device half* sv             [[buffer(3)]],
    constant half* lut_fp16           [[buffer(4)]],
    const device uchar* rowblk_rates  [[buffer(5)]],
    const device ulong* rowblk_woffs  [[buffer(6)]],
    const device bfloat* X            [[buffer(7)]],
    device bfloat* OUT                [[buffer(8)]],
    constant Tfq5Params& P            [[buffer(9)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, row = gid.y;
    uint r0 = rb * 128u;
    if (row >= P.rows || r0 >= P.n) return;

    uint n_bc = P.k >> 7;
    uint r2 = (P.is_mixed != 0u) ? uint(rowblk_rates[rb]) : P.rate_x2;
    const device uint* W_rb = (P.is_mixed != 0u)
        ? (W + rowblk_woffs[rb])
        : (W + ulong(rb) * n_bc * (64ul * 4ul * r2));
    const device half* sc_row = scales + ulong(rb) * n_bc;

    threadgroup half  sm_x[128];
    threadgroup float sm_out[128];

    float4 v = tfq5_eval_rowblk<bfloat>(
        W_rb, sc_row, lut_fp16,
        X + ulong(row) * P.ldx,
        su + P.k_off, sv + P.row_off,
        P.has_su != 0u, P.has_sv != 0u,
        r2, r0, P.orig_k, n_bc,
        sm_x, sm_out, sg, lane
    );
    if (sg == 0u) {
        tfq5_store4_padded(OUT + ulong(row) * P.ldo, r0, P.orig_n, lane, v, P.add_res);
    }
}

kernel void tfq5_gemv_f16(
    const device uint* W              [[buffer(0)]],
    const device half* scales         [[buffer(1)]],
    const device half* su             [[buffer(2)]],
    const device half* sv             [[buffer(3)]],
    constant half* lut_fp16           [[buffer(4)]],
    const device uchar* rowblk_rates  [[buffer(5)]],
    const device ulong* rowblk_woffs  [[buffer(6)]],
    const device half* X              [[buffer(7)]],
    device half* OUT                  [[buffer(8)]],
    constant Tfq5Params& P            [[buffer(9)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, row = gid.y;
    uint r0 = rb * 128u;
    if (row >= P.rows || r0 >= P.n) return;

    uint n_bc = P.k >> 7;
    uint r2 = (P.is_mixed != 0u) ? uint(rowblk_rates[rb]) : P.rate_x2;
    const device uint* W_rb = (P.is_mixed != 0u)
        ? (W + rowblk_woffs[rb])
        : (W + ulong(rb) * n_bc * (64ul * 4ul * r2));
    const device half* sc_row = scales + ulong(rb) * n_bc;

    threadgroup half  sm_x[128];
    threadgroup float sm_out[128];

    float4 v = tfq5_eval_rowblk<half>(
        W_rb, sc_row, lut_fp16,
        X + ulong(row) * P.ldx,
        su + P.k_off, sv + P.row_off,
        P.has_su != 0u, P.has_sv != 0u,
        r2, r0, P.orig_k, n_bc,
        sm_x, sm_out, sg, lane
    );
    if (sg == 0u) {
        tfq5_store4_padded(OUT + ulong(row) * P.ldo, r0, P.orig_n, lane, v, P.add_res);
    }
}

// ============================================================================
// 4. Dense Single-Dispatch Prefill GEMM (BM=64, BN=128 simdgroup_matrix, BF16)
//    Fuses su + input FWHT-128 + MMA trellis GEMM + inv FWHT-128 + sv -> BF16!
//    Grid: threadgroups(P.n / 128, (P.rows + 63) / 64, 1) of 256 threads.
// ============================================================================
template <uint RATE_X2>
inline void tfq5_gemm_bf16_body(
    const device uint* W_rb,
    const device half* sc_row,
    const device half* su,
    const device half* sv,
    constant half* lut_fp16,
    const device bfloat* X,
    device bfloat* OUT,
    constant Tfq5Params& P,
    threadgroup Tfq5PrefillSmBuf& sm_buf,
    threadgroup Tfq5PrefillSmB* sm_b,
    uint rb, uint m0, uint nb,
    ushort sg, ushort lane
) {
    constexpr uint TW = 4u * RATE_X2;
    uint r0 = rb * 128u;
    uint n_bc = P.k >> 7;

    float4 acc[8];
    TFQ5_UNROLL for (int m = 0; m < 8; ++m) acc[m] = float4(0.0f);

    uint out_r0 = uint(lane) >> 2;
    uint out_r1 = out_r0 + 8u;
    uint k0 = (uint(lane) & 3u) << 1;
    uint r_l = uint(lane) >> 2;
    uint c4  = (uint(lane) & 3u) << 2;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        uint c0 = bc * 128u;
        for (uint rl = uint(sg); rl < 64u; rl += 8u) {
            threadgroup half* dst_a = sm_buf.a + rl * 128u;
            if (rl < nb) {
                float4 vx = tfq5_load4_padded(X + ulong(m0 + rl) * P.ldx, c0, P.orig_k, lane);
                if (P.has_su != 0u) {
                    uint cs = P.k_off + c0;
                    vx.x *= float(su[cs + lane +  0u]);
                    vx.y *= float(su[cs + lane + 32u]);
                    vx.z *= float(su[cs + lane + 64u]);
                    vx.w *= float(su[cs + lane + 96u]);
                }
                tfq5_fwht128_simd4(vx, lane);
                dst_a[lane +  0u] = half(clamp(vx.x, -65504.0f, 65504.0f));
                dst_a[lane + 32u] = half(clamp(vx.y, -65504.0f, 65504.0f));
                dst_a[lane + 64u] = half(clamp(vx.z, -65504.0f, 65504.0f));
                dst_a[lane + 96u] = half(clamp(vx.w, -65504.0f, 65504.0f));
            } else {
                dst_a[lane +  0u] = half(0.0h);
                dst_a[lane + 32u] = half(0.0h);
                dst_a[lane + 64u] = half(0.0h);
                dst_a[lane + 96u] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 blk_acc[8][2];
        TFQ5_UNROLL for (int m = 0; m < 8; ++m) {
            blk_acc[m][0] = simdgroup_float8x8(0.0f);
            blk_acc[m][1] = simdgroup_float8x8(0.0f);
        }

        ulong blk_w = ulong(bc) * (64ul * TW);
        threadgroup half* sb = sm_b[sg].h;

        TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            const device uint* tw_ptr = W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * TW;
            half wv[8];
            tfq5_decode_lane8<RATE_X2>(tw_ptr, lut_fp16, lane, wv);

            sb[(k0 + 0u) * 16u + out_r0] = wv[0];
            sb[(k0 + 1u) * 16u + out_r0] = wv[1];
            sb[(k0 + 8u) * 16u + out_r0] = wv[2];
            sb[(k0 + 9u) * 16u + out_r0] = wv[3];
            sb[(k0 + 0u) * 16u + out_r1] = wv[4];
            sb[(k0 + 1u) * 16u + out_r1] = wv[5];
            sb[(k0 + 8u) * 16u + out_r1] = wv[6];
            sb[(k0 + 9u) * 16u + out_r1] = wv[7];
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_half8x8 B00, B01, B10, B11;
            simdgroup_load(B00, sb,                 16u);
            simdgroup_load(B01, sb + 8u,            16u);
            simdgroup_load(B10, sb + 8u * 16u,      16u);
            simdgroup_load(B11, sb + 8u * 16u + 8u, 16u);

            uint kc = tc8 * 16u;
            TFQ5_UNROLL for (uint m = 0u; m < 8u; ++m) {
                if (m * 8u < nb) {
                    simdgroup_half8x8 A0, A1;
                    simdgroup_load(A0, sm_buf.a + (m * 8u) * 128u + kc,      128u);
                    simdgroup_load(A1, sm_buf.a + (m * 8u) * 128u + kc + 8u, 128u);
                    simdgroup_multiply_accumulate(blk_acc[m][0], A0, B00, blk_acc[m][0]);
                    simdgroup_multiply_accumulate(blk_acc[m][1], A0, B01, blk_acc[m][1]);
                    simdgroup_multiply_accumulate(blk_acc[m][0], A1, B10, blk_acc[m][0]);
                    simdgroup_multiply_accumulate(blk_acc[m][1], A1, B11, blk_acc[m][1]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        float fsc = float(sc_row[bc]);
        threadgroup float* sf = sm_b[sg].f;
        TFQ5_UNROLL for (uint m = 0u; m < 8u; ++m) {
            if (m * 8u < nb) {
                simdgroup_store(blk_acc[m][0], sf,      16u);
                simdgroup_store(blk_acc[m][1], sf + 8u, 16u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                float4 add = *reinterpret_cast<const threadgroup float4*>(sf + r_l * 16u + c4);
                acc[m] = fma(add, fsc, acc[m]);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint rs = P.row_off + r0;
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint m_base = pass * 32u;
        if (m_base >= nb) break;
        uint pass_rows = min(32u, nb - m_base);
        TFQ5_UNROLL for (uint k = 0u; k < 4u; ++k) {
            uint row_in_pass = k * 8u + r_l;
            if (row_in_pass < pass_rows) {
                *reinterpret_cast<threadgroup float4*>(sm_buf.out + row_in_pass * 128u + uint(sg) * 16u + c4) = acc[pass * 4u + k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r_p = uint(sg); r_p < pass_rows; r_p += 8u) {
            const threadgroup float* ys = sm_buf.out + r_p * 128u;
            float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq5_fwht128_simd4(v, lane);
            if (P.has_sv != 0u) {
                v.x *= float(sv[rs + lane +  0u]);
                v.y *= float(sv[rs + lane + 32u]);
                v.z *= float(sv[rs + lane + 64u]);
                v.w *= float(sv[rs + lane + 96u]);
            }
            tfq5_store4_padded(OUT + ulong(m0 + m_base + r_p) * P.ldo, r0, P.orig_n, lane, v, P.add_res);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void tfq5_gemm_bf16(
    const device uint* W              [[buffer(0)]],
    const device half* scales         [[buffer(1)]],
    const device half* su             [[buffer(2)]],
    const device half* sv             [[buffer(3)]],
    constant half* lut_fp16           [[buffer(4)]],
    const device uchar* rowblk_rates  [[buffer(5)]],
    const device ulong* rowblk_woffs  [[buffer(6)]],
    const device bfloat* X            [[buffer(7)]],
    device bfloat* OUT                [[buffer(8)]],
    constant Tfq5Params& P            [[buffer(9)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, m0 = gid.y * 64u;
    if (m0 >= P.rows || rb * 128u >= P.n) return;
    uint nb = min(64u, P.rows - m0);
    uint n_bc = P.k >> 7;

    threadgroup Tfq5PrefillSmBuf sm_buf;
    threadgroup Tfq5PrefillSmB   sm_b[8];

    uint r2 = (P.is_mixed != 0u) ? uint(rowblk_rates[rb]) : P.rate_x2;
    const device uint* W_rb = (P.is_mixed != 0u)
        ? (W + rowblk_woffs[rb])
        : (W + ulong(rb) * n_bc * (64ul * 4ul * r2));
    const device half* sc_row = scales + ulong(rb) * n_bc;

    switch (r2) {
        case 3u:  tfq5_gemm_bf16_body<3u> (W_rb, sc_row, su, sv, lut_fp16, X, OUT, P, sm_buf, sm_b, rb, m0, nb, sg, lane); break;
        case 4u:  tfq5_gemm_bf16_body<4u> (W_rb, sc_row, su, sv, lut_fp16, X, OUT, P, sm_buf, sm_b, rb, m0, nb, sg, lane); break;
        case 5u:  tfq5_gemm_bf16_body<5u> (W_rb, sc_row, su, sv, lut_fp16, X, OUT, P, sm_buf, sm_b, rb, m0, nb, sg, lane); break;
        case 6u:  tfq5_gemm_bf16_body<6u> (W_rb, sc_row, su, sv, lut_fp16, X, OUT, P, sm_buf, sm_b, rb, m0, nb, sg, lane); break;
        case 7u:  tfq5_gemm_bf16_body<7u> (W_rb, sc_row, su, sv, lut_fp16, X, OUT, P, sm_buf, sm_b, rb, m0, nb, sg, lane); break;
        case 8u:  tfq5_gemm_bf16_body<8u> (W_rb, sc_row, su, sv, lut_fp16, X, OUT, P, sm_buf, sm_b, rb, m0, nb, sg, lane); break;
        case 9u:  tfq5_gemm_bf16_body<9u> (W_rb, sc_row, su, sv, lut_fp16, X, OUT, P, sm_buf, sm_b, rb, m0, nb, sg, lane); break;
        default:  tfq5_gemm_bf16_body<10u>(W_rb, sc_row, su, sv, lut_fp16, X, OUT, P, sm_buf, sm_b, rb, m0, nb, sg, lane); break;
    }
}

// Helper to resolve row-block pointer & rate for an expert descriptor.
inline const device uint* tfq5_resolve_expert_rb(
    const device uint* W,
    const device uchar* rb_rates,
    const device ulong* rb_woffs,
    Tfq5ExpertDesc desc,
    uint rb,
    uint n_bc,
    thread uint& out_r2
) {
    if ((desc.flags & TFQ5_FLAG_PER_ROWBLK_RATE) != 0u) {
        out_r2 = uint(rb_rates[desc.rb_rates_off + rb]);
        return W + desc.word_off + rb_woffs[desc.rb_woffs_off + rb];
    }
    out_r2 = desc.rate_x2;
    return W + desc.word_off + ulong(rb) * n_bc * (64ul * 4ul * out_r2);
}

// ============================================================================
// 5. Ergo 2-Projection Routed MoE: up_proj + fused ReLU(x)^2 -> BF16
//    Matches ERGO_TENSORFOLD_SPEC.md: a = bf16(relu(f32(u))^2) (has_gate=false)
//    Grid: threadgroups(P.n / 128, P.top_k, P.rows) of 256 threads (8 simdgroups).
// ============================================================================
kernel void tfq5_moe_up_relu2_bf16(
    const device uint* W              [[buffer(0)]],
    const device half* scales         [[buffer(1)]],
    const device half* su_sv          [[buffer(2)]],
    constant half* lut_fp16           [[buffer(3)]],
    const device uchar* rb_rates      [[buffer(4)]],
    const device ulong* rb_woffs      [[buffer(5)]],
    const device Tfq5ExpertDesc* descs [[buffer(6)]],
    const device bfloat* X            [[buffer(7)]],
    const device uint* expert_inds    [[buffer(8)]],
    device bfloat* ACT_OUT            [[buffer(9)]],
    constant Tfq5MoeParams& P         [[buffer(10)]],
    uint3 gid                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, slot = gid.y, row = gid.z;
    uint r0 = rb * 128u;
    if (row >= P.rows || slot >= P.top_k || r0 >= P.n) return;

    uint e = expert_inds[ulong(row) * P.top_k + slot];
    Tfq5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;

    uint r2 = 6u;
    const device uint* W_rb = tfq5_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_su = ((desc.flags & TFQ5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ5_NO_VEC);
    bool has_sv = ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

    threadgroup half  sm_x[128];
    threadgroup float sm_out[128];

    float4 v = tfq5_eval_rowblk<bfloat>(
        W_rb, sc_row, lut_fp16,
        X + ulong(row) * P.orig_k,
        su_ptr, sv_ptr, has_su, has_sv,
        r2, r0, P.orig_k, n_bc,
        sm_x, sm_out, sg, lane
    );
    if (sg == 0u) {
        float4 r = max(v, float4(0.0f));
        float4 a = r * r;
        device bfloat* dst = ACT_OUT + (ulong(row) * P.top_k + slot) * P.orig_n;
        tfq5_store4_padded(dst, r0, P.orig_n, lane, a, 0u);
    }
}

// ============================================================================
// 6. High-Occupancy Parallel Ergo Routed Expert down_proj -> FP32 [rows, top_k, H]
//    Pair with ergo_expert_rmsnorm_weighted_sum_f32 to saturate all 40/80 cores on decode!
//    Grid: threadgroups(P.n / 128, P.top_k, P.rows) of 256 threads (8 simdgroups).
// ============================================================================
kernel void tfq5_moe_down_f32(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    constant half* lut_fp16            [[buffer(3)]],
    const device uchar* rb_rates       [[buffer(4)]],
    const device ulong* rb_woffs       [[buffer(5)]],
    const device Tfq5ExpertDesc* descs [[buffer(6)]],
    const device bfloat* ACT_IN        [[buffer(7)]],
    const device uint* expert_inds     [[buffer(8)]],
    device float* Y_OUT                [[buffer(9)]],
    constant Tfq5MoeParams& P          [[buffer(10)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, slot = gid.y, row = gid.z;
    uint r0 = rb * 128u;
    if (row >= P.rows || slot >= P.top_k || r0 >= P.n) return;

    uint e = expert_inds[ulong(row) * P.top_k + slot];
    Tfq5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;

    uint r2 = 6u;
    const device uint* W_rb = tfq5_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_su = ((desc.flags & TFQ5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ5_NO_VEC);
    bool has_sv = ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

    threadgroup half  sm_x[128];
    threadgroup float sm_out[128];

    const device bfloat* act_row = ACT_IN + (ulong(row) * P.top_k + slot) * P.orig_k;
    float4 v = tfq5_eval_rowblk<bfloat>(
        W_rb, sc_row, lut_fp16,
        act_row,
        su_ptr, sv_ptr, has_su, has_sv,
        r2, r0, P.orig_k, n_bc,
        sm_x, sm_out, sg, lane
    );
    if (sg == 0u) {
        device float* dst = Y_OUT + (ulong(row) * P.top_k + slot) * P.orig_n;
        uint i0 = r0 + uint(lane);
        if (i0 +  0u < P.orig_n) dst[i0 +  0u] = v.x;
        if (i0 + 32u < P.orig_n) dst[i0 + 32u] = v.y;
        if (i0 + 64u < P.orig_n) dst[i0 + 64u] = v.z;
        if (i0 + 96u < P.orig_n) dst[i0 + 96u] = v.w;
    }
}

// ============================================================================
// 7. Fused Ergo Routed Expert down_proj + Per-Expert Output RMSNorm (eps=1e-12,
//    BF16-rounded) BEFORE FP32-Accumulated Weighted Top-K Sum -> BF16
//    Grid: threadgroups(1, P.rows, 1) of 256 threads (8 simdgroups).
//    Scratch: Y_SCRATCH holds [rows, 2 * orig_n] floats (y_tmp + acc).
// ============================================================================
kernel void tfq5_moe_down_rmsnorm_sum_bf16(
    const device uint* W                  [[buffer(0)]],
    const device half* scales             [[buffer(1)]],
    const device half* su_sv              [[buffer(2)]],
    constant half* lut_fp16               [[buffer(3)]],
    const device uchar* rb_rates          [[buffer(4)]],
    const device ulong* rb_woffs          [[buffer(5)]],
    const device Tfq5ExpertDesc* descs    [[buffer(6)]],
    const device bfloat* ACT_IN           [[buffer(7)]],
    const device uint* expert_inds        [[buffer(8)]],
    const device float* expert_weights    [[buffer(9)]],
    const device bfloat* expert_norm_scale [[buffer(10)]],
    device float* Y_SCRATCH               [[buffer(11)]],
    device bfloat* OUT                    [[buffer(12)]],
    constant Tfq5MoeParams& P             [[buffer(13)]],
    uint2 gid                             [[threadgroup_position_in_grid]],
    ushort tid                            [[thread_index_in_threadgroup]],
    ushort sg                             [[simdgroup_index_in_threadgroup]],
    ushort lane                           [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= P.rows) return;

    uint n_rb = P.n >> 7;
    uint n_bc = P.k >> 7;
    uint H = P.orig_n;

    device float* y_tmp   = Y_SCRATCH + ulong(row) * (2ul * H);
    device float* acc_buf = y_tmp + H;

    threadgroup half  sm_x[128];
    threadgroup float sm_out[128];
    threadgroup float tg_inv_rms[1];

    for (uint slot = 0u; slot < P.top_k; ++slot) {
        uint e = expert_inds[ulong(row) * P.top_k + slot];
        float wk = expert_weights[ulong(row) * P.top_k + slot];
        Tfq5ExpertDesc desc = descs[e];

        const device bfloat* act_row = ACT_IN + (ulong(row) * P.top_k + slot) * P.orig_k;
        bool has_su = ((desc.flags & TFQ5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ5_NO_VEC);
        bool has_sv = ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC);
        const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
        const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

        float sq_part = 0.0f;
        for (uint rb = 0u; rb < n_rb; ++rb) {
            uint r0 = rb * 128u;
            uint r2 = 6u;
            const device uint* W_rb = tfq5_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
            const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;

            float4 v = tfq5_eval_rowblk<bfloat>(
                W_rb, sc_row, lut_fp16,
                act_row, su_ptr, sv_ptr, has_su, has_sv,
                r2, r0, P.orig_k, n_bc,
                sm_x, sm_out, sg, lane
            );
            if (sg == 0u) {
                uint i0 = r0 + uint(lane);
                if (i0 +  0u < H) { y_tmp[i0 +  0u] = v.x; sq_part = fma(v.x, v.x, sq_part); }
                if (i0 + 32u < H) { y_tmp[i0 + 32u] = v.y; sq_part = fma(v.y, v.y, sq_part); }
                if (i0 + 64u < H) { y_tmp[i0 + 64u] = v.z; sq_part = fma(v.z, v.z, sq_part); }
                if (i0 + 96u < H) { y_tmp[i0 + 96u] = v.w; sq_part = fma(v.w, v.w, sq_part); }
            }
        }

        if (sg == 0u) {
            float total_sq = simd_sum(sq_part);
            if (lane == 0u) {
                tg_inv_rms[0] = rsqrt(total_sq / float(H) + P.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv_rms = tg_inv_rms[0];
        const device bfloat* e_scale = expert_norm_scale + ulong(e) * H;
        device bfloat* out_row = OUT + ulong(row) * H;

        for (uint c = uint(tid); c < H; c += 256u) {
            bfloat y_norm = bfloat(y_tmp[c] * inv_rms * float(e_scale[c]));
            float prev = (slot == 0u) ? 0.0f : acc_buf[c];
            float next = fma(wk, float(y_norm), prev);
            if (slot + 1u == P.top_k) {
                out_row[c] = (P.add_res != 0u) ? bfloat(float(out_row[c]) + next) : bfloat(next);
            } else {
                acc_buf[c] = next;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 8. Standard 3-Projection Gated SwiGLU MoE (Inkling-2 / GLM-5.3 / FlashNext)
//    - tfq5_moe_gate_up_silu_bf16 : gate(x) & up(x) -> bf16(silu(gate) * up)
//    - tfq5_moe_down_sum_bf16     : sum_k w_k * down_k(act_k) -> bf16
// ============================================================================
kernel void tfq5_moe_gate_up_silu_bf16(
    const device uint* W                   [[buffer(0)]],
    const device half* scales              [[buffer(1)]],
    const device half* su_sv               [[buffer(2)]],
    constant half* lut_fp16                [[buffer(3)]],
    const device uchar* rb_rates           [[buffer(4)]],
    const device ulong* rb_woffs           [[buffer(5)]],
    const device Tfq5ExpertDesc* gate_descs [[buffer(6)]],
    const device Tfq5ExpertDesc* up_descs  [[buffer(7)]],
    const device bfloat* X                 [[buffer(8)]],
    const device uint* expert_inds         [[buffer(9)]],
    device bfloat* ACT_OUT                 [[buffer(10)]],
    constant Tfq5MoeParams& P              [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, slot = gid.y, row = gid.z;
    uint r0 = rb * 128u;
    if (row >= P.rows || slot >= P.top_k || r0 >= P.n) return;

    uint e = expert_inds[ulong(row) * P.top_k + slot];
    Tfq5ExpertDesc gd = gate_descs[e];
    Tfq5ExpertDesc ud = up_descs[e];
    uint n_bc = P.k >> 7;
    const device bfloat* x_row = X + ulong(row) * P.orig_k;

    threadgroup half  sm_x[128];
    threadgroup float sm_out[128];

    // Gate projection
    uint r2_g = 6u;
    const device uint* W_rb_g = tfq5_resolve_expert_rb(W, rb_rates, rb_woffs, gd, rb, n_bc, r2_g);
    bool g_has_su = ((gd.flags & TFQ5_FLAG_HAS_SU) != 0u) && (gd.su_off != TFQ5_NO_VEC);
    bool g_has_sv = ((gd.flags & TFQ5_FLAG_HAS_SV) != 0u) && (gd.sv_off != TFQ5_NO_VEC);
    float4 gv = tfq5_eval_rowblk<bfloat>(
        W_rb_g, scales + ulong(gd.sc_off) + ulong(rb) * n_bc, lut_fp16,
        x_row, g_has_su ? (su_sv + gd.su_off) : su_sv, g_has_sv ? (su_sv + gd.sv_off) : su_sv,
        g_has_su, g_has_sv, r2_g, r0, P.orig_k, n_bc, sm_x, sm_out, sg, lane
    );

    // Up projection
    uint r2_u = 6u;
    const device uint* W_rb_u = tfq5_resolve_expert_rb(W, rb_rates, rb_woffs, ud, rb, n_bc, r2_u);
    bool u_has_su = ((ud.flags & TFQ5_FLAG_HAS_SU) != 0u) && (ud.su_off != TFQ5_NO_VEC);
    bool u_has_sv = ((ud.flags & TFQ5_FLAG_HAS_SV) != 0u) && (ud.sv_off != TFQ5_NO_VEC);
    float4 uv = tfq5_eval_rowblk<bfloat>(
        W_rb_u, scales + ulong(ud.sc_off) + ulong(rb) * n_bc, lut_fp16,
        x_row, u_has_su ? (su_sv + ud.su_off) : su_sv, u_has_sv ? (su_sv + ud.sv_off) : su_sv,
        u_has_su, u_has_sv, r2_u, r0, P.orig_k, n_bc, sm_x, sm_out, sg, lane
    );

    if (sg == 0u) {
        float4 act;
        act.x = (gv.x / (1.0f + exp(-gv.x))) * uv.x;
        act.y = (gv.y / (1.0f + exp(-gv.y))) * uv.y;
        act.z = (gv.z / (1.0f + exp(-gv.z))) * uv.z;
        act.w = (gv.w / (1.0f + exp(-gv.w))) * uv.w;
        device bfloat* dst = ACT_OUT + (ulong(row) * P.top_k + slot) * P.orig_n;
        tfq5_store4_padded(dst, r0, P.orig_n, lane, act, 0u);
    }
}

kernel void tfq5_moe_down_sum_bf16(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    constant half* lut_fp16            [[buffer(3)]],
    const device uchar* rb_rates       [[buffer(4)]],
    const device ulong* rb_woffs       [[buffer(5)]],
    const device Tfq5ExpertDesc* descs [[buffer(6)]],
    const device bfloat* ACT_IN        [[buffer(7)]],
    const device uint* expert_inds     [[buffer(8)]],
    const device float* expert_weights [[buffer(9)]],
    device bfloat* OUT                 [[buffer(10)]],
    constant Tfq5MoeParams& P          [[buffer(11)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, row = gid.y;
    uint r0 = rb * 128u;
    if (row >= P.rows || r0 >= P.n) return;

    uint n_bc = P.k >> 7;
    threadgroup half  sm_x[128];
    threadgroup float sm_out[128];

    float4 total = float4(0.0f);
    for (uint slot = 0u; slot < P.top_k; ++slot) {
        uint e = expert_inds[ulong(row) * P.top_k + slot];
        float wk = expert_weights[ulong(row) * P.top_k + slot];
        Tfq5ExpertDesc desc = descs[e];

        uint r2 = 6u;
        const device uint* W_rb = tfq5_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
        const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
        bool has_su = ((desc.flags & TFQ5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ5_NO_VEC);
        bool has_sv = ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC);
        const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
        const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

        const device bfloat* act_row = ACT_IN + (ulong(row) * P.top_k + slot) * P.orig_k;
        float4 v = tfq5_eval_rowblk<bfloat>(
            W_rb, sc_row, lut_fp16,
            act_row, su_ptr, sv_ptr, has_su, has_sv,
            r2, r0, P.orig_k, n_bc,
            sm_x, sm_out, sg, lane
        );
        if (sg == 0u) {
            total = fma(float4(wk), v, total);
        }
    }

    if (sg == 0u) {
        tfq5_store4_padded(OUT + ulong(row) * P.orig_n, r0, P.orig_n, lane, total, P.add_res);
    }
}


// ============================================================================
// 9. High-Speed Uniform 3.0-bpw (rate_x2 == 6) Ergo MoE Kernels
//    - Direct 64-bit shift decode + `const device half* lut` (L1D parallel gathers, no L1C stall, no simd_shuffle!)
//    - Split-K=16 (up_proj) / Split-K=8 (down_proj) -> 4096 TGs saturating all 16 M5 Ultra DRAM channels!
//    - ZERO threadgroup barriers in the entire dot + reduce pipeline!
// ============================================================================
struct Tfq5SplitKParams {
    uint top_k;
    uint n;
    uint k;
    uint orig_n;
    uint split_k;
};


inline uint2 tfq5_load_w_r6(const device uint* w, ushort lane) {
    uint b0 = 19u + 24u * uint(lane);
    uint widx = b0 >> 5;
    uint t0 = (widx == 0u) ? 0x00005A5Au : w[widx - 1u];
    uint t1 = w[widx];
    return uint2(t0, t1);
}
// Bit-exact 16-bit Weyl trellis hash: matches (uint(s) * 0x61C88647u) >> 21 for all 65,536 states!
inline ushort tfq5_hash16(uint s16) {
    ushort s = ushort(s16);
    return ushort(ushort(0x61C8u) * s + mulhi(ushort(0x8647u), s)) >> 5;
}

inline void tfq5_unpack_lane8_r6_const(uint2 t, ushort lane, constant half* lut_fp16, thread half (&wv)[8]) {
    uint bsh = ((uint(lane) + 1u) & 3u) << 3;
    ulong cur = ((ulong(t.x) << 32) | ulong(t.y)) >> bsh;
    uint blo = uint(cur);
    uint bhi = uint(cur >> 16);
    wv[0] = lut_fp16[tfq5_hash16(extract_bits(bhi,  5u, 16u))];
    wv[1] = lut_fp16[tfq5_hash16(extract_bits(bhi,  2u, 16u))];
    wv[2] = lut_fp16[tfq5_hash16(extract_bits(blo, 15u, 16u))];
    wv[3] = lut_fp16[tfq5_hash16(extract_bits(blo, 12u, 16u))];
    wv[4] = lut_fp16[tfq5_hash16(extract_bits(blo,  9u, 16u))];
    wv[5] = lut_fp16[tfq5_hash16(extract_bits(blo,  6u, 16u))];
    wv[6] = lut_fp16[tfq5_hash16(extract_bits(blo,  3u, 16u))];
    wv[7] = lut_fp16[tfq5_hash16(blo & 0xFFFFu)];
}

inline void tfq5_unpack_lane8_r6_dev(uint2 t, ushort lane, const device half* lut_fp16, thread half (&wv)[8]) {
    // Bit-exact dead t.z elimination: off in {19,11,3,27} -> lowest state bit is 27 >= off,
    // so cur = hi >> (27 - off) puts all 8 16-bit states at fixed 32-bit offsets (0,3,6,9,12,15,18,21).
    uint bsh = ((uint(lane) + 1u) & 3u) << 3;
    ulong cur = ((ulong(t.x) << 32) | ulong(t.y)) >> bsh;
    uint blo = uint(cur);
    uint bhi = uint(cur >> 16);
    wv[0] = lut_fp16[tfq5_hash16(extract_bits(bhi,  5u, 16u))];
    wv[1] = lut_fp16[tfq5_hash16(extract_bits(bhi,  2u, 16u))];
    wv[2] = lut_fp16[tfq5_hash16(extract_bits(blo, 15u, 16u))];
    wv[3] = lut_fp16[tfq5_hash16(extract_bits(blo, 12u, 16u))];
    wv[4] = lut_fp16[tfq5_hash16(extract_bits(blo,  9u, 16u))];
    wv[5] = lut_fp16[tfq5_hash16(extract_bits(blo,  6u, 16u))];
    wv[6] = lut_fp16[tfq5_hash16(extract_bits(blo,  3u, 16u))];
    wv[7] = lut_fp16[tfq5_hash16(blo & 0xFFFFu)];
}

inline void tfq5_decode_lane8_r6_dev(
    const device uint* w,
    const device half* lut_fp16,
    ushort lane,
    thread half (&wv)[8]
) {
    tfq5_unpack_lane8_r6_dev(tfq5_load_w_r6(w, lane), lane, lut_fp16, wv);
}

// Pre-rotate input X[row, K] with per-expert su[K] + FWHT-128 -> half X_ROT[rows, top_k, K].
kernel void tfq5_moe_pre_fwht_x_bf16(
    const device half* su_sv          [[buffer(0)]],
    const device Tfq5ExpertDesc* descs [[buffer(1)]],
    const device bfloat* X            [[buffer(2)]],
    const device uint* expert_inds    [[buffer(3)]],
    device half* X_ROT                [[buffer(4)]],
    constant Tfq5MoeParams& P         [[buffer(5)]],
    uint3 gid                         [[threadgroup_position_in_grid]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint bc = gid.x, slot = gid.y, row = gid.z;
    uint n_bc = P.k >> 7;
    if (row >= P.rows || slot >= P.top_k || bc >= n_bc) return;

    uint e = expert_inds[ulong(row) * P.top_k + slot];
    Tfq5ExpertDesc desc = descs[e];
    uint c0 = bc * 128u;
    float4 vx = tfq5_load4_padded(X + ulong(row) * P.orig_k, c0, P.orig_k, lane);
    if (((desc.flags & TFQ5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ5_NO_VEC)) {
        const device half* su_ptr = su_sv + desc.su_off + c0;
        vx.x *= float(su_ptr[lane +  0u]);
        vx.y *= float(su_ptr[lane + 32u]);
        vx.z *= float(su_ptr[lane + 64u]);
        vx.w *= float(su_ptr[lane + 96u]);
    }
    tfq5_fwht128_simd4(vx, lane);
    device half* dst = X_ROT + (ulong(row) * P.top_k + slot) * P.k + c0;
    dst[lane +  0u] = half(clamp(vx.x, -65504.0f, 65504.0f));
    dst[lane + 32u] = half(clamp(vx.y, -65504.0f, 65504.0f));
    dst[lane + 64u] = half(clamp(vx.z, -65504.0f, 65504.0f));
    dst[lane + 96u] = half(clamp(vx.w, -65504.0f, 65504.0f));
}

// Contiguous bucket-ordered pre-FWHT: writes X_ROT[pos * P.k + c0] grouped by expert so M5 NAX reads device half X directly!
// Grid: threadgroups(P.k / 128, (total_slots + 3) / 4, 1) of 128 threads (4 simdgroups).
kernel void tfq5_moe_pre_fwht_x_packed_bf16(
    const device half* su_sv          [[buffer(0)]],
    const device Tfq5ExpertDesc* descs [[buffer(1)]],
    const device bfloat* X            [[buffer(2)]],
    const device uint* expert_inds    [[buffer(3)]],
    const device uint* bucket_slots   [[buffer(4)]],
    device half* X_ROT                [[buffer(5)]],
    constant Tfq5MoeParams& P         [[buffer(6)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint bc = gid.x;
    uint pos = gid.y * 4u + uint(sg);
    uint total_slots = P.rows * P.top_k;
    uint n_bc = P.k >> 7;
    if (pos >= total_slots || bc >= n_bc) return;

    uint slot = bucket_slots[pos];
    uint row = slot / P.top_k;
    uint e = expert_inds[slot];
    Tfq5ExpertDesc desc = descs[e];
    uint c0 = bc * 128u;
    float4 vx = tfq5_load4_padded(X + ulong(row) * P.orig_k, c0, P.orig_k, lane);
    if (((desc.flags & TFQ5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ5_NO_VEC)) {
        const device half* su_ptr = su_sv + desc.su_off + c0;
        vx.x *= float(su_ptr[lane +  0u]);
        vx.y *= float(su_ptr[lane + 32u]);
        vx.z *= float(su_ptr[lane + 64u]);
        vx.w *= float(su_ptr[lane + 96u]);
    }
    tfq5_fwht128_simd4(vx, lane);
    device half* dst = X_ROT + ulong(pos) * P.k + c0;
    dst[lane +  0u] = half(clamp(vx.x, -65504.0f, 65504.0f));
    dst[lane + 32u] = half(clamp(vx.y, -65504.0f, 65504.0f));
    dst[lane + 64u] = half(clamp(vx.z, -65504.0f, 65504.0f));
    dst[lane + 96u] = half(clamp(vx.w, -65504.0f, 65504.0f));
}

// High-occupancy Split-K r2=6 decode dot kernel (rows == 1, ZERO threadgroup barriers!)
// Grid: threadgroups(P.n / 128, P.split_k, P.top_k) of 256 threads (8 simdgroups).
kernel void tfq5_moe_r6_splitk_dot(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    constant half* lut_fp16        [[buffer(2)]],
    const device Tfq5ExpertDesc* descs [[buffer(3)]],
    const device half* X_ROT           [[buffer(4)]],
    const device uint* expert_inds     [[buffer(5)]],
    device float* PART                 [[buffer(6)]],
    constant Tfq5SplitKParams& P       [[buffer(7)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, kp = gid.y, slot = gid.z;
    uint n_rb = P.n >> 7;
    if (rb >= n_rb || kp >= P.split_k || slot >= P.top_k) return;

    uint e = expert_inds[slot];
    Tfq5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    uint chunk = n_bc / P.split_k;
    uint bc0 = kp * chunk;
    uint bc1 = bc0 + chunk;

    constexpr uint TW = 24u;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * TW);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const device half* xr_base = X_ROT + ulong(slot) * P.k;

    uint g = uint(lane) >> 2;
    uint t = (uint(lane) & 3u) << 1;

    float acc_lo = 0.0f, acc_hi = 0.0f;
    for (uint bc = bc0; bc < bc1; ++bc) {
        const device uint* blk_ptr = W_rb + ulong(bc) * (64ul * TW) + ulong(sg) * TW;
        const device half* xp_blk = xr_base + bc * 128u + t;
        float blk_lo = 0.0f, blk_hi = 0.0f;
        uint2 nw = tfq5_load_w_r6(blk_ptr, lane);
        TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            uint2 cw = nw;
            if (tc8 < 7u) nw = tfq5_load_w_r6(blk_ptr + ulong(tc8 + 1u) * (8ul * TW), lane);
            half wv[8];
            tfq5_unpack_lane8_r6_const(cw, lane, lut_fp16, wv);
            half2 xa = *(const device half2*)(xp_blk + tc8 * 16u);
            half2 xb = *(const device half2*)(xp_blk + tc8 * 16u + 8u);
            float x0 = float(xa.x), x1 = float(xa.y);
            float x2 = float(xb.x), x3 = float(xb.y);
            blk_lo = fma(float(wv[0]), x0, fma(float(wv[1]), x1, fma(float(wv[2]), x2, fma(float(wv[3]), x3, blk_lo))));
            blk_hi = fma(float(wv[4]), x0, fma(float(wv[5]), x1, fma(float(wv[6]), x2, fma(float(wv[7]), x3, blk_hi))));
        }
        float fsc = float(sc_row[bc]);
        acc_lo = fma(blk_lo, fsc, acc_lo);
        acc_hi = fma(blk_hi, fsc, acc_hi);
    }

    acc_lo += simd_shuffle_xor(acc_lo, 1);
    acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1);
    acc_hi += simd_shuffle_xor(acc_hi, 2);

    if ((lane & 3u) == 0u) {
        ulong base = ((ulong(slot) * P.split_k + kp) * n_rb + rb) * 128ul + ulong(sg) * 16ul;
        PART[base + g]      = acc_lo;
        PART[base + g + 8u] = acc_hi;
    }
}

// Split-K Reduce + invFWHT + sv_up + bf16(ReLU^2) + su_down + FWHT128 -> ACT_ROT (ZERO barriers!)
// Grid: threadgroups(P.n / 128, P.top_k, 1) of 32 threads.
kernel void tfq5_moe_up_r6_reduce_rot(
    const device float* PART              [[buffer(0)]],
    const device half* su_sv              [[buffer(1)]],
    const device Tfq5ExpertDesc* up_descs [[buffer(2)]],
    const device Tfq5ExpertDesc* dn_descs [[buffer(3)]],
    const device uint* expert_inds        [[buffer(4)]],
    device half* ACT_ROT                  [[buffer(5)]],
    constant Tfq5SplitKParams& P          [[buffer(6)]],
    uint2 gid                             [[threadgroup_position_in_grid]],
    ushort lane                           [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, slot = gid.y;
    uint n_rb = P.n >> 7;
    if (rb >= n_rb || slot >= P.top_k) return;

    float4 v = float4(0.0f);
    ulong stride = ulong(n_rb) * 128ul;
    const device float* pbase = PART + (ulong(slot) * P.split_k * n_rb + rb) * 128ul;
    for (uint kp = 0u; kp < P.split_k; ++kp) {
        const device float* pk = pbase + ulong(kp) * stride;
        v.x += pk[lane +  0u];
        v.y += pk[lane + 32u];
        v.z += pk[lane + 64u];
        v.w += pk[lane + 96u];
    }

    uint e = expert_inds[slot];
    uint r0 = rb * 128u;
    tfq5_fwht128_simd4(v, lane);
    Tfq5ExpertDesc desc = up_descs[e];
    if (((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC)) {
        const device half* sv_ptr = su_sv + desc.sv_off + r0;
        v.x *= float(sv_ptr[lane +  0u]);
        v.y *= float(sv_ptr[lane + 32u]);
        v.z *= float(sv_ptr[lane + 64u]);
        v.w *= float(sv_ptr[lane + 96u]);
    }
    float4 r = max(v, float4(0.0f));
    float4 a = float4(
        float(bfloat(r.x * r.x)),
        float(bfloat(r.y * r.y)),
        float(bfloat(r.z * r.z)),
        float(bfloat(r.w * r.w))
    );
    Tfq5ExpertDesc ddesc = dn_descs[e];
    if (((ddesc.flags & TFQ5_FLAG_HAS_SU) != 0u) && (ddesc.su_off != TFQ5_NO_VEC)) {
        const device half* su_dn = su_sv + ddesc.su_off + r0;
        a.x *= float(su_dn[lane +  0u]);
        a.y *= float(su_dn[lane + 32u]);
        a.z *= float(su_dn[lane + 64u]);
        a.w *= float(su_dn[lane + 96u]);
    }
    tfq5_fwht128_simd4(a, lane);
    device half* dst = ACT_ROT + ulong(slot) * P.n + r0;
    dst[lane +  0u] = half(clamp(a.x, -65504.0f, 65504.0f));
    dst[lane + 32u] = half(clamp(a.y, -65504.0f, 65504.0f));
    dst[lane + 64u] = half(clamp(a.z, -65504.0f, 65504.0f));
    dst[lane + 96u] = half(clamp(a.w, -65504.0f, 65504.0f));
}

// Split-K Reduce + invFWHT + sv_down -> FP32 Y_OUT (ZERO barriers!)
// Grid: threadgroups(P.n / 128, P.top_k, 1) of 32 threads.
kernel void tfq5_moe_down_r6_reduce_f32(
    const device float* PART           [[buffer(0)]],
    const device half* su_sv           [[buffer(1)]],
    const device Tfq5ExpertDesc* descs [[buffer(2)]],
    const device uint* expert_inds     [[buffer(3)]],
    device float* Y_OUT                [[buffer(4)]],
    constant Tfq5SplitKParams& P       [[buffer(5)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, slot = gid.y;
    uint n_rb = P.n >> 7;
    if (rb >= n_rb || slot >= P.top_k) return;

    float4 v = float4(0.0f);
    ulong stride = ulong(n_rb) * 128ul;
    const device float* pbase = PART + (ulong(slot) * P.split_k * n_rb + rb) * 128ul;
    for (uint kp = 0u; kp < P.split_k; ++kp) {
        const device float* pk = pbase + ulong(kp) * stride;
        v.x += pk[lane +  0u];
        v.y += pk[lane + 32u];
        v.z += pk[lane + 64u];
        v.w += pk[lane + 96u];
    }

    uint e = expert_inds[slot];
    uint r0 = rb * 128u;
    tfq5_fwht128_simd4(v, lane);
    Tfq5ExpertDesc desc = descs[e];
    if (((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC)) {
        const device half* sv_ptr = su_sv + desc.sv_off + r0;
        v.x *= float(sv_ptr[lane +  0u]);
        v.y *= float(sv_ptr[lane + 32u]);
        v.z *= float(sv_ptr[lane + 64u]);
        v.w *= float(sv_ptr[lane + 96u]);
    }
    device float* dst = Y_OUT + ulong(slot) * P.orig_n;
    uint i0 = r0 + uint(lane);
    if (i0 +  0u < P.orig_n) dst[i0 +  0u] = v.x;
    if (i0 + 32u < P.orig_n) dst[i0 + 32u] = v.y;
    if (i0 + 64u < P.orig_n) dst[i0 + 64u] = v.z;
    if (i0 + 96u < P.orig_n) dst[i0 + 96u] = v.w;
}

// Non-split-K multi-row uniform r2=6 fallback (direct64 + device LUT, zero K-loop barriers)
kernel void tfq5_moe_up_r6_fused_rot(
    const device uint* W                [[buffer(0)]],
    const device half* scales           [[buffer(1)]],
    const device half* su_sv            [[buffer(2)]],
    const device half* lut_fp16         [[buffer(3)]],
    const device Tfq5ExpertDesc* up_descs [[buffer(4)]],
    const device Tfq5ExpertDesc* dn_descs [[buffer(5)]],
    const device half* X_ROT            [[buffer(6)]],
    const device uint* expert_inds      [[buffer(7)]],
    device half* ACT_ROT                [[buffer(8)]],
    constant Tfq5MoeParams& P           [[buffer(9)]],
    uint3 gid                           [[threadgroup_position_in_grid]],
    ushort sg                           [[simdgroup_index_in_threadgroup]],
    ushort lane                         [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, slot = gid.y, row = gid.z;
    uint r0 = rb * 128u;
    if (row >= P.rows || slot >= P.top_k || r0 >= P.n) return;

    uint e = expert_inds[ulong(row) * P.top_k + slot];
    Tfq5ExpertDesc desc = up_descs[e];
    uint n_bc = P.k >> 7;
    constexpr uint TW = 24u;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * TW);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const device half* xr_base = X_ROT + (ulong(row) * P.top_k + slot) * P.k;
    uint g = uint(lane) >> 2, t = (uint(lane) & 3u) << 1;

    float acc_lo = 0.0f, acc_hi = 0.0f;
    for (uint bc = 0u; bc < n_bc; ++bc) {
        const device uint* blk_ptr = W_rb + ulong(bc) * (64ul * TW) + ulong(sg) * TW;
        const device half* xp_blk = xr_base + bc * 128u + t;
        float blk_lo = 0.0f, blk_hi = 0.0f;
        TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            half wv[8];
            tfq5_decode_lane8_r6_dev(blk_ptr + ulong(tc8) * (8ul * TW), lut_fp16, lane, wv);
            half2 xa = *(const device half2*)(xp_blk + tc8 * 16u);
            half2 xb = *(const device half2*)(xp_blk + tc8 * 16u + 8u);
            float x0 = float(xa.x), x1 = float(xa.y), x2 = float(xb.x), x3 = float(xb.y);
            blk_lo = fma(float(wv[0]), x0, fma(float(wv[1]), x1, fma(float(wv[2]), x2, fma(float(wv[3]), x3, blk_lo))));
            blk_hi = fma(float(wv[4]), x0, fma(float(wv[5]), x1, fma(float(wv[6]), x2, fma(float(wv[7]), x3, blk_hi))));
        }
        float fsc = float(sc_row[bc]);
        acc_lo = fma(blk_lo, fsc, acc_lo);
        acc_hi = fma(blk_hi, fsc, acc_hi);
    }

    acc_lo += simd_shuffle_xor(acc_lo, 1); acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1); acc_hi += simd_shuffle_xor(acc_hi, 2);
    threadgroup float sm_out[128];
    if ((lane & 3u) == 0u) {
        sm_out[uint(sg) * 16u + g]      = acc_lo;
        sm_out[uint(sg) * 16u + g + 8u] = acc_hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float4 v = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
        tfq5_fwht128_simd4(v, lane);
        if (((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC)) {
            const device half* sv_ptr = su_sv + desc.sv_off + r0;
            v.x *= float(sv_ptr[lane +  0u]); v.y *= float(sv_ptr[lane + 32u]);
            v.z *= float(sv_ptr[lane + 64u]); v.w *= float(sv_ptr[lane + 96u]);
        }
        float4 r = max(v, float4(0.0f));
        float4 a = float4(float(bfloat(r.x * r.x)), float(bfloat(r.y * r.y)), float(bfloat(r.z * r.z)), float(bfloat(r.w * r.w)));
        Tfq5ExpertDesc ddesc = dn_descs[e];
        if (((ddesc.flags & TFQ5_FLAG_HAS_SU) != 0u) && (ddesc.su_off != TFQ5_NO_VEC)) {
            const device half* su_dn = su_sv + ddesc.su_off + r0;
            a.x *= float(su_dn[lane +  0u]); a.y *= float(su_dn[lane + 32u]);
            a.z *= float(su_dn[lane + 64u]); a.w *= float(su_dn[lane + 96u]);
        }
        tfq5_fwht128_simd4(a, lane);
        device half* dst = ACT_ROT + (ulong(row) * P.top_k + slot) * P.n + r0;
        dst[lane +  0u] = half(clamp(a.x, -65504.0f, 65504.0f));
        dst[lane + 32u] = half(clamp(a.y, -65504.0f, 65504.0f));
        dst[lane + 64u] = half(clamp(a.z, -65504.0f, 65504.0f));
        dst[lane + 96u] = half(clamp(a.w, -65504.0f, 65504.0f));
    }
}

kernel void tfq5_moe_down_r6_rot_f32(
    const device uint* W              [[buffer(0)]],
    const device half* scales         [[buffer(1)]],
    const device half* su_sv          [[buffer(2)]],
    const device half* lut_fp16       [[buffer(3)]],
    const device Tfq5ExpertDesc* descs [[buffer(4)]],
    const device half* ACT_ROT        [[buffer(5)]],
    const device uint* expert_inds    [[buffer(6)]],
    device float* Y_OUT               [[buffer(7)]],
    constant Tfq5MoeParams& P         [[buffer(8)]],
    uint3 gid                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, slot = gid.y, row = gid.z;
    uint r0 = rb * 128u;
    if (row >= P.rows || slot >= P.top_k || r0 >= P.n) return;

    uint e = expert_inds[ulong(row) * P.top_k + slot];
    Tfq5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    constexpr uint TW = 24u;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * TW);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const device half* ar_base = ACT_ROT + (ulong(row) * P.top_k + slot) * P.k;
    uint g = uint(lane) >> 2, t = (uint(lane) & 3u) << 1;

    float acc_lo = 0.0f, acc_hi = 0.0f;
    for (uint bc = 0u; bc < n_bc; ++bc) {
        const device uint* blk_ptr = W_rb + ulong(bc) * (64ul * TW) + ulong(sg) * TW;
        const device half* xp_blk = ar_base + bc * 128u + t;
        float blk_lo = 0.0f, blk_hi = 0.0f;
        TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            half wv[8];
            tfq5_decode_lane8_r6_dev(blk_ptr + ulong(tc8) * (8ul * TW), lut_fp16, lane, wv);
            half2 xa = *(const device half2*)(xp_blk + tc8 * 16u);
            half2 xb = *(const device half2*)(xp_blk + tc8 * 16u + 8u);
            float x0 = float(xa.x), x1 = float(xa.y), x2 = float(xb.x), x3 = float(xb.y);
            blk_lo = fma(float(wv[0]), x0, fma(float(wv[1]), x1, fma(float(wv[2]), x2, fma(float(wv[3]), x3, blk_lo))));
            blk_hi = fma(float(wv[4]), x0, fma(float(wv[5]), x1, fma(float(wv[6]), x2, fma(float(wv[7]), x3, blk_hi))));
        }
        float fsc = float(sc_row[bc]);
        acc_lo = fma(blk_lo, fsc, acc_lo);
        acc_hi = fma(blk_hi, fsc, acc_hi);
    }

    acc_lo += simd_shuffle_xor(acc_lo, 1); acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1); acc_hi += simd_shuffle_xor(acc_hi, 2);
    threadgroup float sm_out[128];
    if ((lane & 3u) == 0u) {
        sm_out[uint(sg) * 16u + g]      = acc_lo;
        sm_out[uint(sg) * 16u + g + 8u] = acc_hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float4 v = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
        tfq5_fwht128_simd4(v, lane);
        if (((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC)) {
            const device half* sv_ptr = su_sv + desc.sv_off + r0;
            v.x *= float(sv_ptr[lane +  0u]); v.y *= float(sv_ptr[lane + 32u]);
            v.z *= float(sv_ptr[lane + 64u]); v.w *= float(sv_ptr[lane + 96u]);
        }
        device float* dst = Y_OUT + (ulong(row) * P.top_k + slot) * P.orig_n;
        uint i0 = r0 + uint(lane);
        if (i0 +  0u < P.orig_n) dst[i0 +  0u] = v.x;
        if (i0 + 32u < P.orig_n) dst[i0 + 32u] = v.y;
        if (i0 + 64u < P.orig_n) dst[i0 + 64u] = v.z;
        if (i0 + 96u < P.orig_n) dst[i0 + 96u] = v.w;
    }
}


// ============================================================================
// 10. GPU Expert Bucketing + Parallel Chunk-Task Batched Uniform r2=6 MoE Kernels (rows >= 2)
//     Splits hot experts into parallel BM=8 chunk tasks so all 80 M5 Ultra cores stay saturated
//     and parallel chunks of the same hot expert share W_rb in L2/SLC!
// ============================================================================
struct Tfq5BucketParams {
    uint total_slots;
    uint n_experts;
    uint chunk_m; // 8 for verify Split-K, 32 for M5 NAX prefill
};

// Grid: threadgroups(1, 1, 1) of 256 threads. Supports n_experts <= 256.
// Outputs compact chunk task arrays:
//   task_meta[0] = total_chunks
//   task_expert[t], task_off[t], task_cnt[t] for t in 0..total_chunks-1 (each task has 1..8 slots)
kernel void tfq5_moe_bucket(
    const device uint* expert_inds [[buffer(0)]],
    device uint* task_meta         [[buffer(1)]], // [1]: total_chunks
    device uint* task_packed       [[buffer(2)]], // [max_tasks * 3]: {expert, start_off, cnt}
    device uint* bucket_slots      [[buffer(3)]], // [total_slots]
    constant Tfq5BucketParams& bp  [[buffer(4)]],
    ushort tid                     [[thread_index_in_threadgroup]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint tg_cnt[256];
    threadgroup atomic_uint tg_cur[256];
    threadgroup uint sg_tot[8];
    threadgroup uint sg_ctot[8];

    if (uint(tid) < bp.n_experts) {
        atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = uint(tid); s < bp.total_slots; s += 256u) {
        uint e = expert_inds[s];
        if (e < bp.n_experts) {
            atomic_fetch_add_explicit(&tg_cnt[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup uint sg_htot[8];
    threadgroup uint total_heavy_tg;
    uint c0 = (uint(tid) < bp.n_experts) ? atomic_load_explicit(&tg_cnt[tid], memory_order_relaxed) : 0u;
    uint cm = max(1u, bp.chunk_m);
    uint nch = (c0 + cm - 1u) / cm;
    uint nch_h = (c0 >= 2u) ? nch : 0u;
    uint nch_l = (c0 == 1u) ? 1u : 0u;

    uint p0 = simd_prefix_exclusive_sum(c0);
    uint hp0 = simd_prefix_exclusive_sum(nch_h);
    uint lp0 = simd_prefix_exclusive_sum(nch_l);
    if (lane == 31u) {
        sg_tot[sg] = p0 + c0;
        sg_htot[sg] = hp0 + nch_h;
        sg_ctot[sg] = lp0 + nch_l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint v = (lane < 8u) ? sg_tot[lane] : 0u;
        uint pv = simd_prefix_exclusive_sum(v);
        uint hv = (lane < 8u) ? sg_htot[lane] : 0u;
        uint phv = simd_prefix_exclusive_sum(hv);
        uint lv = (lane < 8u) ? sg_ctot[lane] : 0u;
        uint plv = simd_prefix_exclusive_sum(lv);
        if (lane < 8u) {
            sg_tot[lane] = pv;
            sg_htot[lane] = phv;
            sg_ctot[lane] = plv;
        }
        if (lane == 7u) {
            uint tot_h = phv + hv;
            total_heavy_tg = tot_h;
            task_meta[0] = tot_h + plv + lv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint off0 = p0 + sg_tot[sg];
    uint coff0 = (c0 >= 2u) ? (hp0 + sg_htot[sg]) : (total_heavy_tg + lp0 + sg_ctot[sg]);
    if (uint(tid) < bp.n_experts) {
        atomic_store_explicit(&tg_cur[tid], off0, memory_order_relaxed);
        for (uint k = 0u; k < nch; ++k) {
            uint t_idx = coff0 + k;
            uint m_cnt = min(cm, c0 - k * cm);
            task_packed[t_idx * 3u + 0u] = uint(tid);
            task_packed[t_idx * 3u + 1u] = off0 + k * cm;
            task_packed[t_idx * 3u + 2u] = m_cnt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = uint(tid); s < bp.total_slots; s += 256u) {
        uint e = expert_inds[s];
        if (e < bp.n_experts) {
            uint pos = atomic_fetch_add_explicit(&tg_cur[e], 1u, memory_order_relaxed);
            bucket_slots[pos] = s;
        }
    }
}

// Two-queue hybrid MoE bucket: peels 256-row heavy chunks (and final remainder >= heavy_min)
// into task_packed_heavy (meta[0]) for 8-SG nax256_i8, and remaining < heavy_min tokens into
// <=128-row chunks in task_packed_light (meta[64], byte offset 256) for 4-SG nax128_i8!
kernel void tfq5_moe_bucket_hybrid(
    const device uint* expert_inds [[buffer(0)]],
    device uint* task_meta         [[buffer(1)]], // [0]=n_heavy, [64]=n_light (256B aligned)
    device uint* task_packed_heavy [[buffer(2)]], // [max_heavy * 3]: {expert, start_off, cnt}
    device uint* task_packed_light [[buffer(3)]], // [max_light * 3]: {expert, start_off, cnt}
    device uint* bucket_slots      [[buffer(4)]], // [total_slots]
    constant Tfq5BucketParams& bp  [[buffer(5)]], // chunk_m = heavy_min in [129..256]
    ushort tid                     [[thread_index_in_threadgroup]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint tg_cnt[256];
    threadgroup atomic_uint tg_cur[256];
    threadgroup uint sg_tot[8];
    threadgroup uint sg_htot[8];
    threadgroup uint sg_ltot[8];

    if (uint(tid) < bp.n_experts) {
        atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = uint(tid); s < bp.total_slots; s += 256u) {
        uint e = expert_inds[s];
        if (e < bp.n_experts) {
            atomic_fetch_add_explicit(&tg_cnt[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c0 = (uint(tid) < bp.n_experts) ? atomic_load_explicit(&tg_cnt[tid], memory_order_relaxed) : 0u;
    uint heavy_min = clamp(bp.chunk_m, 129u, 256u);
    uint q = c0 >> 8;
    uint r = c0 & 255u;
    uint take_extra = (r >= heavy_min) ? 1u : 0u;
    uint nh = q + take_extra;
    uint rem_l = (take_extra != 0u) ? 0u : r;
    uint nl = (rem_l + 127u) >> 7;

    uint p0  = simd_prefix_exclusive_sum(c0);
    uint hp0 = simd_prefix_exclusive_sum(nh);
    uint lp0 = simd_prefix_exclusive_sum(nl);
    if (lane == 31u) {
        sg_tot[sg]  = p0  + c0;
        sg_htot[sg] = hp0 + nh;
        sg_ltot[sg] = lp0 + nl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint v  = (lane < 8u) ? sg_tot[lane]  : 0u;
        uint pv = simd_prefix_exclusive_sum(v);
        uint hv = (lane < 8u) ? sg_htot[lane] : 0u;
        uint ph = simd_prefix_exclusive_sum(hv);
        uint lv = (lane < 8u) ? sg_ltot[lane] : 0u;
        uint pl = simd_prefix_exclusive_sum(lv);
        if (lane < 8u) {
            sg_tot[lane]  = pv;
            sg_htot[lane] = ph;
            sg_ltot[lane] = pl;
        }
        if (lane == 7u) {
            task_meta[0]  = ph + hv;
            task_meta[64] = pl + lv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint off0  = p0  + sg_tot[sg];
    uint hoff0 = hp0 + sg_htot[sg];
    uint loff0 = lp0 + sg_ltot[sg];
    if (uint(tid) < bp.n_experts) {
        atomic_store_explicit(&tg_cur[tid], off0, memory_order_relaxed);
        for (uint k = 0u; k < nh; ++k) {
            uint t_idx = hoff0 + k;
            uint m_cnt = min(256u, c0 - k * 256u);
            task_packed_heavy[t_idx * 3u + 0u] = uint(tid);
            task_packed_heavy[t_idx * 3u + 1u] = off0 + k * 256u;
            task_packed_heavy[t_idx * 3u + 2u] = m_cnt;
        }
        uint lbase = off0 + nh * 256u;
        for (uint k = 0u; k < nl; ++k) {
            uint t_idx = loff0 + k;
            uint m_cnt = min(128u, rem_l - k * 128u);
            task_packed_light[t_idx * 3u + 0u] = uint(tid);
            task_packed_light[t_idx * 3u + 1u] = lbase + k * 128u;
            task_packed_light[t_idx * 3u + 2u] = m_cnt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = uint(tid); s < bp.total_slots; s += 256u) {
        uint e = expert_inds[s];
        if (e < bp.n_experts) {
            uint pos = atomic_fetch_add_explicit(&tg_cur[e], 1u, memory_order_relaxed);
            bucket_slots[pos] = s;
        }
    }
}

inline void tfq5_emit_up_slot(
    float alo, float ahi, uint slot, uint r0, uint n_stride,
    bool has_sv, const device half* sv_ptr,
    bool has_su_dn, const device half* su_dn,
    device half* ACT_ROT, threadgroup float* sm_out,
    ushort sg, ushort lane, uint g
) {
    alo += simd_shuffle_xor(alo, 1); alo += simd_shuffle_xor(alo, 2);
    ahi += simd_shuffle_xor(ahi, 1); ahi += simd_shuffle_xor(ahi, 2);
    if ((lane & 3u) == 0u) {
        sm_out[uint(sg) * 16u + g]      = alo;
        sm_out[uint(sg) * 16u + g + 8u] = ahi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float4 v = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
        tfq5_fwht128_simd4(v, lane);
        if (has_sv) {
            v.x *= float(sv_ptr[lane +  0u]); v.y *= float(sv_ptr[lane + 32u]);
            v.z *= float(sv_ptr[lane + 64u]); v.w *= float(sv_ptr[lane + 96u]);
        }
        float4 r = max(v, float4(0.0f));
        float4 a = float4(
            float(bfloat(r.x * r.x)), float(bfloat(r.y * r.y)),
            float(bfloat(r.z * r.z)), float(bfloat(r.w * r.w))
        );
        if (has_su_dn) {
            a.x *= float(su_dn[lane +  0u]); a.y *= float(su_dn[lane + 32u]);
            a.z *= float(su_dn[lane + 64u]); a.w *= float(su_dn[lane + 96u]);
        }
        tfq5_fwht128_simd4(a, lane);
        device half* dst = ACT_ROT + ulong(slot) * n_stride + r0;
        dst[lane +  0u] = half(clamp(a.x, -65504.0f, 65504.0f));
        dst[lane + 32u] = half(clamp(a.y, -65504.0f, 65504.0f));
        dst[lane + 64u] = half(clamp(a.z, -65504.0f, 65504.0f));
        dst[lane + 96u] = half(clamp(a.w, -65504.0f, 65504.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void tfq5_emit_down_slot(
    float alo, float ahi, uint slot, uint r0, uint orig_n,
    bool has_sv, const device half* sv_ptr,
    device float* Y_OUT, threadgroup float* sm_out,
    ushort sg, ushort lane, uint g
) {
    alo += simd_shuffle_xor(alo, 1); alo += simd_shuffle_xor(alo, 2);
    ahi += simd_shuffle_xor(ahi, 1); ahi += simd_shuffle_xor(ahi, 2);
    if ((lane & 3u) == 0u) {
        sm_out[uint(sg) * 16u + g]      = alo;
        sm_out[uint(sg) * 16u + g + 8u] = ahi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float4 v = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
        tfq5_fwht128_simd4(v, lane);
        if (has_sv) {
            v.x *= float(sv_ptr[lane +  0u]); v.y *= float(sv_ptr[lane + 32u]);
            v.z *= float(sv_ptr[lane + 64u]); v.w *= float(sv_ptr[lane + 96u]);
        }
        device float* dst = Y_OUT + ulong(slot) * orig_n;
        uint i0 = r0 + uint(lane);
        if (i0 +  0u < orig_n) dst[i0 +  0u] = v.x;
        if (i0 + 32u < orig_n) dst[i0 + 32u] = v.y;
        if (i0 + 64u < orig_n) dst[i0 + 64u] = v.z;
        if (i0 + 96u < orig_n) dst[i0 + 96u] = v.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

#define TFQ5_BM_ACC(xb, lo_c, hi_c) { \
    half2 ha = *(const device half2*)((xb) + xo); \
    half2 hb = *(const device half2*)((xb) + xo + 8u); \
    lo_c = fma(fw0, float(ha.x), fma(fw1, float(ha.y), fma(fw2, float(hb.x), fma(fw3, float(hb.y), lo_c)))); \
    hi_c = fma(fw4, float(ha.x), fma(fw5, float(ha.y), fma(fw6, float(hb.x), fma(fw7, float(hb.y), hi_c)))); \
}

// Grid: threadgroups(P.n / 128, max_tasks, 1) of 256 threads.

// 4-tier hybrid MoE bucket: emits 4 disjoint task queues for concurrent NAX INT8 dispatch:
//   - task_meta[  0] (off   0): heavy_256 (m_cnt in [heavy_min..256]) -> 8-SG nax256_i8
//   - task_meta[ 64] (off 256): mid_128   (m_cnt in [33..128])        -> 4-SG nax128_i8
//   - task_meta[128] (off 512): tiny_32   (m_cnt in [17..32])         -> 4-SG nax32_i8 (2.0x faster!)
//   - task_meta[192] (off 768): tiny_16   (m_cnt in [ 1..16])         -> 4-SG nax16_i8 (2.4x faster!)
kernel void tfq5_moe_bucket_4tier(
    const device uint* expert_inds [[buffer(0)]],
    device uint* task_meta         [[buffer(1)]], // [0]=nh, [64]=nm, [128]=n32, [192]=n16 (256B aligned)
    device uint* task_packed_heavy [[buffer(2)]],
    device uint* task_packed_mid   [[buffer(3)]],
    device uint* task_packed_t32   [[buffer(4)]],
    device uint* task_packed_t16   [[buffer(5)]],
    device uint* bucket_slots      [[buffer(6)]],
    constant Tfq5BucketParams& bp  [[buffer(7)]],
    ushort tid                     [[thread_index_in_threadgroup]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint tg_cnt[256];
    threadgroup atomic_uint tg_cur[256];
    threadgroup uint sg_tot[8];
    threadgroup uint sg_htot[8];
    threadgroup uint sg_mtot[8];
    threadgroup uint sg_32tot[8];
    threadgroup uint sg_16tot[8];

    if (uint(tid) < bp.n_experts) {
        atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = uint(tid); s < bp.total_slots; s += 256u) {
        uint e = expert_inds[s];
        if (e < bp.n_experts) {
            atomic_fetch_add_explicit(&tg_cnt[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c0 = (uint(tid) < bp.n_experts) ? atomic_load_explicit(&tg_cnt[tid], memory_order_relaxed) : 0u;
    uint heavy_min = clamp(bp.chunk_m, 129u, 256u);
    uint q = c0 >> 8;
    uint r = c0 & 255u;
    uint take_extra = (r >= heavy_min) ? 1u : 0u;
    uint nh = q + take_extra;
    uint rem = (take_extra != 0u) ? 0u : r;
    uint nm = 0u, n32 = 0u, n16 = 0u;
    if (rem > 128u) {
        uint rem1 = rem - 128u;
        if (rem1 <= 16u)      { nm = 1u; n16 = 1u; }
        else if (rem1 <= 32u) { nm = 1u; n32 = 1u; }
        else                  { nm = 2u; }
    } else if (rem > 32u) {
        nm = 1u;
    } else if (rem > 16u) {
        n32 = 1u;
    } else if (rem > 0u) {
        n16 = 1u;
    }

    uint p0   = simd_prefix_exclusive_sum(c0);
    uint hp0  = simd_prefix_exclusive_sum(nh);
    uint mp0  = simd_prefix_exclusive_sum(nm);
    uint p32  = simd_prefix_exclusive_sum(n32);
    uint p16  = simd_prefix_exclusive_sum(n16);
    if (lane == 31u) {
        sg_tot[sg]   = p0  + c0;
        sg_htot[sg]  = hp0 + nh;
        sg_mtot[sg]  = mp0 + nm;
        sg_32tot[sg] = p32 + n32;
        sg_16tot[sg] = p16 + n16;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint v   = (lane < 8u) ? sg_tot[lane]   : 0u; uint pv  = simd_prefix_exclusive_sum(v);
        uint hv  = (lane < 8u) ? sg_htot[lane]  : 0u; uint ph  = simd_prefix_exclusive_sum(hv);
        uint mv  = (lane < 8u) ? sg_mtot[lane]  : 0u; uint pm  = simd_prefix_exclusive_sum(mv);
        uint v32 = (lane < 8u) ? sg_32tot[lane] : 0u; uint q32 = simd_prefix_exclusive_sum(v32);
        uint v16 = (lane < 8u) ? sg_16tot[lane] : 0u; uint q16 = simd_prefix_exclusive_sum(v16);
        if (lane < 8u) {
            sg_tot[lane]   = pv;
            sg_htot[lane]  = ph;
            sg_mtot[lane]  = pm;
            sg_32tot[lane] = q32;
            sg_16tot[lane] = q16;
        }
        if (lane == 7u) {
            task_meta[0]   = ph  + hv;
            task_meta[64]  = pm  + mv;
            task_meta[128] = q32 + v32;
            task_meta[192] = q16 + v16;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint off0  = p0  + sg_tot[sg];
    uint hoff0 = hp0 + sg_htot[sg];
    uint moff0 = mp0 + sg_mtot[sg];
    uint o32   = p32 + sg_32tot[sg];
    uint o16   = p16 + sg_16tot[sg];
    if (uint(tid) < bp.n_experts) {
        atomic_store_explicit(&tg_cur[tid], off0, memory_order_relaxed);
        for (uint k = 0u; k < nh; ++k) {
            uint t_idx = hoff0 + k;
            uint m_cnt = min(256u, c0 - k * 256u);
            task_packed_heavy[t_idx * 3u + 0u] = uint(tid);
            task_packed_heavy[t_idx * 3u + 1u] = off0 + k * 256u;
            task_packed_heavy[t_idx * 3u + 2u] = m_cnt;
        }
        uint cur_off = off0 + nh * 256u;
        uint cur_rem = rem;
        for (uint k = 0u; k < nm; ++k) {
            uint t_idx = moff0 + k;
            uint m_cnt = min(128u, cur_rem);
            task_packed_mid[t_idx * 3u + 0u] = uint(tid);
            task_packed_mid[t_idx * 3u + 1u] = cur_off;
            task_packed_mid[t_idx * 3u + 2u] = m_cnt;
            cur_off += m_cnt;
            cur_rem -= m_cnt;
        }
        if (n32 != 0u) {
            task_packed_t32[o32 * 3u + 0u] = uint(tid);
            task_packed_t32[o32 * 3u + 1u] = cur_off;
            task_packed_t32[o32 * 3u + 2u] = cur_rem;
        }
        if (n16 != 0u) {
            task_packed_t16[o16 * 3u + 0u] = uint(tid);
            task_packed_t16[o16 * 3u + 1u] = cur_off;
            task_packed_t16[o16 * 3u + 2u] = cur_rem;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = uint(tid); s < bp.total_slots; s += 256u) {
        uint e = expert_inds[s];
        if (e < bp.n_experts) {
            uint pos = atomic_fetch_add_explicit(&tg_cur[e], 1u, memory_order_relaxed);
            bucket_slots[pos] = s;
        }
    }
}

kernel void tfq5_moe_up_r6_batched(
    const device uint* W                  [[buffer(0)]],
    const device half* scales             [[buffer(1)]],
    const device half* su_sv              [[buffer(2)]],
    const device half* lut_fp16           [[buffer(3)]],
    const device Tfq5ExpertDesc* up_descs [[buffer(4)]],
    const device Tfq5ExpertDesc* dn_descs [[buffer(5)]],
    const device half* X_ROT              [[buffer(6)]],
    const device uint* task_meta          [[buffer(7)]],
    const device uint* task_packed        [[buffer(8)]],
    const device uint* bucket_slots       [[buffer(9)]],
    device half* ACT_ROT                  [[buffer(10)]],
    constant Tfq5MoeParams& P             [[buffer(11)]],
    uint2 gid                             [[threadgroup_position_in_grid]],
    ushort sg                             [[simdgroup_index_in_threadgroup]],
    ushort lane                           [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x;
    uint t_idx = gid.y;
    uint r0 = rb * 128u;
    if (r0 >= P.n || t_idx >= task_meta[0]) return;

    uint e     = task_packed[t_idx * 3u + 0u];
    uint start = task_packed[t_idx * 3u + 1u];
    uint m_cnt = task_packed[t_idx * 3u + 2u];

    Tfq5ExpertDesc desc = up_descs[e];
    Tfq5ExpertDesc ddesc = dn_descs[e];
    uint n_bc = P.k >> 7;
    constexpr uint TW = 24u;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * TW);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    uint g = uint(lane) >> 2;
    uint t = (uint(lane) & 3u) << 1;

    threadgroup float sm_out[128];
    const bool has_sv = ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC);
    const bool has_su_dn = ((ddesc.flags & TFQ5_FLAG_HAS_SU) != 0u) && (ddesc.su_off != TFQ5_NO_VEC);
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off + r0) : su_sv;
    const device half* su_dn = has_su_dn ? (su_sv + ddesc.su_off + r0) : su_sv;

    uint s0 = bucket_slots[start + 0u];
    uint s1 = (m_cnt > 1u) ? bucket_slots[start + 1u] : s0;
    uint s2 = (m_cnt > 2u) ? bucket_slots[start + 2u] : s0;
    uint s3 = (m_cnt > 3u) ? bucket_slots[start + 3u] : s0;
    uint s4 = (m_cnt > 4u) ? bucket_slots[start + 4u] : s0;
    uint s5 = (m_cnt > 5u) ? bucket_slots[start + 5u] : s0;
    uint s6 = (m_cnt > 6u) ? bucket_slots[start + 6u] : s0;
    uint s7 = (m_cnt > 7u) ? bucket_slots[start + 7u] : s0;

    const device half* x0b = X_ROT + ulong(s0) * P.k + t;
    const device half* x1b = X_ROT + ulong(s1) * P.k + t;
    const device half* x2b = X_ROT + ulong(s2) * P.k + t;
    const device half* x3b = X_ROT + ulong(s3) * P.k + t;
    const device half* x4b = X_ROT + ulong(s4) * P.k + t;
    const device half* x5b = X_ROT + ulong(s5) * P.k + t;
    const device half* x6b = X_ROT + ulong(s6) * P.k + t;
    const device half* x7b = X_ROT + ulong(s7) * P.k + t;

    float4 alo0 = float4(0.0f), ahi0 = float4(0.0f);
    float4 alo1 = float4(0.0f), ahi1 = float4(0.0f);

    for (uint bc = 0u; bc < n_bc; ++bc) {
        const device uint* blk_ptr = W_rb + ulong(bc) * (64ul * TW) + ulong(sg) * TW;
        uint bco = bc * 128u;
        float4 blo0 = float4(0.0f), bhi0 = float4(0.0f);
        float4 blo1 = float4(0.0f), bhi1 = float4(0.0f);

        TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            half wv[8];
            tfq5_decode_lane8_r6_dev(blk_ptr + ulong(tc8) * (8ul * TW), lut_fp16, lane, wv);
            float fw0 = float(wv[0]), fw1 = float(wv[1]), fw2 = float(wv[2]), fw3 = float(wv[3]);
            float fw4 = float(wv[4]), fw5 = float(wv[5]), fw6 = float(wv[6]), fw7 = float(wv[7]);
            uint xo = bco + tc8 * 16u;
            TFQ5_BM_ACC(x0b, blo0.x, bhi0.x)
            if (m_cnt > 1u) TFQ5_BM_ACC(x1b, blo0.y, bhi0.y)
            if (m_cnt > 2u) TFQ5_BM_ACC(x2b, blo0.z, bhi0.z)
            if (m_cnt > 3u) TFQ5_BM_ACC(x3b, blo0.w, bhi0.w)
            if (m_cnt > 4u) TFQ5_BM_ACC(x4b, blo1.x, bhi1.x)
            if (m_cnt > 5u) TFQ5_BM_ACC(x5b, blo1.y, bhi1.y)
            if (m_cnt > 6u) TFQ5_BM_ACC(x6b, blo1.z, bhi1.z)
            if (m_cnt > 7u) TFQ5_BM_ACC(x7b, blo1.w, bhi1.w)
        }
        float4 fsc = float4(float(sc_row[bc]));
        alo0 = fma(blo0, fsc, alo0); ahi0 = fma(bhi0, fsc, ahi0);
        if (m_cnt > 4u) {
            alo1 = fma(blo1, fsc, alo1); ahi1 = fma(bhi1, fsc, ahi1);
        }
    }

    tfq5_emit_up_slot(alo0.x, ahi0.x, bucket_slots[start + 0u], r0, P.n, has_sv, sv_ptr, has_su_dn, su_dn, ACT_ROT, sm_out, sg, lane, g);
    if (m_cnt > 1u) tfq5_emit_up_slot(alo0.y, ahi0.y, bucket_slots[start + 1u], r0, P.n, has_sv, sv_ptr, has_su_dn, su_dn, ACT_ROT, sm_out, sg, lane, g);
    if (m_cnt > 2u) tfq5_emit_up_slot(alo0.z, ahi0.z, bucket_slots[start + 2u], r0, P.n, has_sv, sv_ptr, has_su_dn, su_dn, ACT_ROT, sm_out, sg, lane, g);
    if (m_cnt > 3u) tfq5_emit_up_slot(alo0.w, ahi0.w, bucket_slots[start + 3u], r0, P.n, has_sv, sv_ptr, has_su_dn, su_dn, ACT_ROT, sm_out, sg, lane, g);
    if (m_cnt > 4u) tfq5_emit_up_slot(alo1.x, ahi1.x, bucket_slots[start + 4u], r0, P.n, has_sv, sv_ptr, has_su_dn, su_dn, ACT_ROT, sm_out, sg, lane, g);
    if (m_cnt > 5u) tfq5_emit_up_slot(alo1.y, ahi1.y, bucket_slots[start + 5u], r0, P.n, has_sv, sv_ptr, has_su_dn, su_dn, ACT_ROT, sm_out, sg, lane, g);
    if (m_cnt > 6u) tfq5_emit_up_slot(alo1.z, ahi1.z, bucket_slots[start + 6u], r0, P.n, has_sv, sv_ptr, has_su_dn, su_dn, ACT_ROT, sm_out, sg, lane, g);
    if (m_cnt > 7u) tfq5_emit_up_slot(alo1.w, ahi1.w, bucket_slots[start + 7u], r0, P.n, has_sv, sv_ptr, has_su_dn, su_dn, ACT_ROT, sm_out, sg, lane, g);
}

// Grid: threadgroups(P.n / 128, max_tasks, 1) of 256 threads.
kernel void tfq5_moe_down_r6_batched(
    const device uint* W                  [[buffer(0)]],
    const device half* scales             [[buffer(1)]],
    const device half* su_sv              [[buffer(2)]],
    const device half* lut_fp16           [[buffer(3)]],
    const device Tfq5ExpertDesc* descs    [[buffer(4)]],
    const device half* ACT_ROT            [[buffer(5)]],
    const device uint* task_meta          [[buffer(6)]],
    const device uint* task_packed        [[buffer(7)]],
    const device uint* bucket_slots       [[buffer(8)]],
    device float* Y_OUT                   [[buffer(9)]],
    constant Tfq5MoeParams& P             [[buffer(10)]],
    uint2 gid                             [[threadgroup_position_in_grid]],
    ushort sg                             [[simdgroup_index_in_threadgroup]],
    ushort lane                           [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x;
    uint t_idx = gid.y;
    uint r0 = rb * 128u;
    if (r0 >= P.n || t_idx >= task_meta[0]) return;

    uint e     = task_packed[t_idx * 3u + 0u];
    uint start = task_packed[t_idx * 3u + 1u];
    uint m_cnt = task_packed[t_idx * 3u + 2u];

    Tfq5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    constexpr uint TW = 24u;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * TW);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    uint g = uint(lane) >> 2;
    uint t = (uint(lane) & 3u) << 1;

    threadgroup float sm_out[128];
    const bool has_sv = ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC);
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off + r0) : su_sv;

    uint s0 = bucket_slots[start + 0u];
    uint s1 = (m_cnt > 1u) ? bucket_slots[start + 1u] : s0;
    uint s2 = (m_cnt > 2u) ? bucket_slots[start + 2u] : s0;
    uint s3 = (m_cnt > 3u) ? bucket_slots[start + 3u] : s0;
    uint s4 = (m_cnt > 4u) ? bucket_slots[start + 4u] : s0;
    uint s5 = (m_cnt > 5u) ? bucket_slots[start + 5u] : s0;
    uint s6 = (m_cnt > 6u) ? bucket_slots[start + 6u] : s0;
    uint s7 = (m_cnt > 7u) ? bucket_slots[start + 7u] : s0;

    const device half* x0b = ACT_ROT + ulong(s0) * P.k + t;
    const device half* x1b = ACT_ROT + ulong(s1) * P.k + t;
    const device half* x2b = ACT_ROT + ulong(s2) * P.k + t;
    const device half* x3b = ACT_ROT + ulong(s3) * P.k + t;
    const device half* x4b = ACT_ROT + ulong(s4) * P.k + t;
    const device half* x5b = ACT_ROT + ulong(s5) * P.k + t;
    const device half* x6b = ACT_ROT + ulong(s6) * P.k + t;
    const device half* x7b = ACT_ROT + ulong(s7) * P.k + t;

    float4 alo0 = float4(0.0f), ahi0 = float4(0.0f);
    float4 alo1 = float4(0.0f), ahi1 = float4(0.0f);

    for (uint bc = 0u; bc < n_bc; ++bc) {
        const device uint* blk_ptr = W_rb + ulong(bc) * (64ul * TW) + ulong(sg) * TW;
        uint bco = bc * 128u;
        float4 blo0 = float4(0.0f), bhi0 = float4(0.0f);
        float4 blo1 = float4(0.0f), bhi1 = float4(0.0f);

        TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            half wv[8];
            tfq5_decode_lane8_r6_dev(blk_ptr + ulong(tc8) * (8ul * TW), lut_fp16, lane, wv);
            float fw0 = float(wv[0]), fw1 = float(wv[1]), fw2 = float(wv[2]), fw3 = float(wv[3]);
            float fw4 = float(wv[4]), fw5 = float(wv[5]), fw6 = float(wv[6]), fw7 = float(wv[7]);
            uint xo = bco + tc8 * 16u;
            TFQ5_BM_ACC(x0b, blo0.x, bhi0.x)
            if (m_cnt > 1u) TFQ5_BM_ACC(x1b, blo0.y, bhi0.y)
            if (m_cnt > 2u) TFQ5_BM_ACC(x2b, blo0.z, bhi0.z)
            if (m_cnt > 3u) TFQ5_BM_ACC(x3b, blo0.w, bhi0.w)
            if (m_cnt > 4u) TFQ5_BM_ACC(x4b, blo1.x, bhi1.x)
            if (m_cnt > 5u) TFQ5_BM_ACC(x5b, blo1.y, bhi1.y)
            if (m_cnt > 6u) TFQ5_BM_ACC(x6b, blo1.z, bhi1.z)
            if (m_cnt > 7u) TFQ5_BM_ACC(x7b, blo1.w, bhi1.w)
        }
        float4 fsc = float4(float(sc_row[bc]));
        alo0 = fma(blo0, fsc, alo0); ahi0 = fma(bhi0, fsc, ahi0);
        if (m_cnt > 4u) {
            alo1 = fma(blo1, fsc, alo1); ahi1 = fma(bhi1, fsc, ahi1);
        }
    }

    tfq5_emit_down_slot(alo0.x, ahi0.x, bucket_slots[start + 0u], r0, P.orig_n, has_sv, sv_ptr, Y_OUT, sm_out, sg, lane, g);
    if (m_cnt > 1u) tfq5_emit_down_slot(alo0.y, ahi0.y, bucket_slots[start + 1u], r0, P.orig_n, has_sv, sv_ptr, Y_OUT, sm_out, sg, lane, g);
    if (m_cnt > 2u) tfq5_emit_down_slot(alo0.z, ahi0.z, bucket_slots[start + 2u], r0, P.orig_n, has_sv, sv_ptr, Y_OUT, sm_out, sg, lane, g);
    if (m_cnt > 3u) tfq5_emit_down_slot(alo0.w, ahi0.w, bucket_slots[start + 3u], r0, P.orig_n, has_sv, sv_ptr, Y_OUT, sm_out, sg, lane, g);
    if (m_cnt > 4u) tfq5_emit_down_slot(alo1.x, ahi1.x, bucket_slots[start + 4u], r0, P.orig_n, has_sv, sv_ptr, Y_OUT, sm_out, sg, lane, g);
    if (m_cnt > 5u) tfq5_emit_down_slot(alo1.y, ahi1.y, bucket_slots[start + 5u], r0, P.orig_n, has_sv, sv_ptr, Y_OUT, sm_out, sg, lane, g);
    if (m_cnt > 6u) tfq5_emit_down_slot(alo1.z, ahi1.z, bucket_slots[start + 6u], r0, P.orig_n, has_sv, sv_ptr, Y_OUT, sm_out, sg, lane, g);
    if (m_cnt > 7u) tfq5_emit_down_slot(alo1.w, ahi1.w, bucket_slots[start + 7u], r0, P.orig_n, has_sv, sv_ptr, Y_OUT, sm_out, sg, lane, g);
}

inline void tfq5_emit_part_slot(
    float alo, float ahi, uint slot, uint kp, uint rb, uint n_rb, uint split_k,
    ushort sg, ushort lane, uint g, device float* PART
) {
    alo += simd_shuffle_xor(alo, 1); alo += simd_shuffle_xor(alo, 2);
    ahi += simd_shuffle_xor(ahi, 1); ahi += simd_shuffle_xor(ahi, 2);
    if ((lane & 3u) == 0u) {
        ulong base = ((ulong(slot) * split_k + kp) * n_rb + rb) * 128ul + ulong(sg) * 16ul;
        PART[base + g]      = alo;
        PART[base + g + 8u] = ahi;
    }
}

// Batched Split-K TFQ5 r2=6 dot for verify (rows=2..16): saturates all 80 M5 Ultra cores & 16 DRAM channels.
// Grid: threadgroups(P.n / 128, max_tasks, P.split_k) of 256 threads.
// Reuses tfq5_moe_up_r6_reduce_rot and tfq5_moe_down_r6_reduce_f32 directly!
kernel void tfq5_moe_r6_batched_splitk_dot(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    constant half* lut_fp16        [[buffer(2)]],
    const device Tfq5ExpertDesc* descs [[buffer(3)]],
    const device half* X_ROT           [[buffer(4)]],
    const device uint* task_meta       [[buffer(5)]],
    const device uint* task_packed     [[buffer(6)]],
    const device uint* bucket_slots    [[buffer(7)]],
    device float* PART                 [[buffer(8)]],
    constant Tfq5SplitKParams& P       [[buffer(9)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x;
    uint t_idx = gid.y;
    uint kp = gid.z;
    uint n_rb = P.n >> 7;
    if (rb >= n_rb || t_idx >= task_meta[0] || kp >= P.split_k) return;

    uint e     = task_packed[t_idx * 3u + 0u];
    uint start = task_packed[t_idx * 3u + 1u];
    uint m_cnt = task_packed[t_idx * 3u + 2u];

    Tfq5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    uint chunk = n_bc / P.split_k;
    uint bc0 = kp * chunk;
    uint bc1 = bc0 + chunk;

    constexpr uint TW = 24u;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * TW);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    uint g = uint(lane) >> 2;
    uint t = (uint(lane) & 3u) << 1;

    if (m_cnt == 1u) {
        uint s0 = bucket_slots[start];
        const device half* x0b = X_ROT + ulong(s0) * P.k + t;
        float alo = 0.0f, ahi = 0.0f;
        for (uint bc = bc0; bc < bc1; ++bc) {
            const device uint* blk_ptr = W_rb + ulong(bc) * (64ul * TW) + ulong(sg) * TW;
            uint bco = bc * 128u;
            float blo = 0.0f, bhi = 0.0f;
            uint2 nw = tfq5_load_w_r6(blk_ptr, lane);
            TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                uint2 cw = nw;
                if (tc8 < 7u) nw = tfq5_load_w_r6(blk_ptr + ulong(tc8 + 1u) * (8ul * TW), lane);
                half wv[8];
                tfq5_unpack_lane8_r6_const(cw, lane, lut_fp16, wv);
                uint xo = bco + tc8 * 16u;
                half2 ha = *(const device half2*)(x0b + xo);
                half2 hb = *(const device half2*)(x0b + xo + 8u);
                float x0 = float(ha.x), x1 = float(ha.y), x2 = float(hb.x), x3 = float(hb.y);
                blo = fma(float(wv[0]), x0, fma(float(wv[1]), x1, fma(float(wv[2]), x2, fma(float(wv[3]), x3, blo))));
                bhi = fma(float(wv[4]), x0, fma(float(wv[5]), x1, fma(float(wv[6]), x2, fma(float(wv[7]), x3, bhi))));
            }
            float fsc = float(sc_row[bc]);
            alo = fma(blo, fsc, alo);
            ahi = fma(bhi, fsc, ahi);
        }
        tfq5_emit_part_slot(alo, ahi, s0, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
        return;
    }

    uint s0 = bucket_slots[start + 0u];
    uint s1 = bucket_slots[start + 1u];
    uint s2 = (m_cnt > 2u) ? bucket_slots[start + 2u] : s0;
    uint s3 = (m_cnt > 3u) ? bucket_slots[start + 3u] : s0;
    const device half* x0b = X_ROT + ulong(s0) * P.k + t;
    const device half* x1b = X_ROT + ulong(s1) * P.k + t;
    const device half* x2b = X_ROT + ulong(s2) * P.k + t;
    const device half* x3b = X_ROT + ulong(s3) * P.k + t;

    if (m_cnt <= 4u) {
        float4 alo0 = float4(0.0f), ahi0 = float4(0.0f);
        for (uint bc = bc0; bc < bc1; ++bc) {
            const device uint* blk_ptr = W_rb + ulong(bc) * (64ul * TW) + ulong(sg) * TW;
            uint bco = bc * 128u;
            float4 blo0 = float4(0.0f), bhi0 = float4(0.0f);
            uint2 nw = tfq5_load_w_r6(blk_ptr, lane);
            TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                uint2 cw = nw;
                if (tc8 < 7u) nw = tfq5_load_w_r6(blk_ptr + ulong(tc8 + 1u) * (8ul * TW), lane);
                half wv[8];
                tfq5_unpack_lane8_r6_const(cw, lane, lut_fp16, wv);
                float fw0 = float(wv[0]), fw1 = float(wv[1]), fw2 = float(wv[2]), fw3 = float(wv[3]);
                float fw4 = float(wv[4]), fw5 = float(wv[5]), fw6 = float(wv[6]), fw7 = float(wv[7]);
                uint xo = bco + tc8 * 16u;
                TFQ5_BM_ACC(x0b, blo0.x, bhi0.x)
                TFQ5_BM_ACC(x1b, blo0.y, bhi0.y)
                if (m_cnt > 2u) TFQ5_BM_ACC(x2b, blo0.z, bhi0.z)
                if (m_cnt > 3u) TFQ5_BM_ACC(x3b, blo0.w, bhi0.w)
            }
            float4 fsc = float4(float(sc_row[bc]));
            alo0 = fma(blo0, fsc, alo0); ahi0 = fma(bhi0, fsc, ahi0);
        }
        tfq5_emit_part_slot(alo0.x, ahi0.x, s0, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
        tfq5_emit_part_slot(alo0.y, ahi0.y, s1, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
        if (m_cnt > 2u) tfq5_emit_part_slot(alo0.z, ahi0.z, s2, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
        if (m_cnt > 3u) tfq5_emit_part_slot(alo0.w, ahi0.w, s3, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
        return;
    }

    uint s4 = bucket_slots[start + 4u];
    uint s5 = (m_cnt > 5u) ? bucket_slots[start + 5u] : s0;
    uint s6 = (m_cnt > 6u) ? bucket_slots[start + 6u] : s0;
    uint s7 = (m_cnt > 7u) ? bucket_slots[start + 7u] : s0;
    const device half* x4b = X_ROT + ulong(s4) * P.k + t;
    const device half* x5b = X_ROT + ulong(s5) * P.k + t;
    const device half* x6b = X_ROT + ulong(s6) * P.k + t;
    const device half* x7b = X_ROT + ulong(s7) * P.k + t;

    float4 alo0 = float4(0.0f), ahi0 = float4(0.0f);
    float4 alo1 = float4(0.0f), ahi1 = float4(0.0f);
    for (uint bc = bc0; bc < bc1; ++bc) {
        const device uint* blk_ptr = W_rb + ulong(bc) * (64ul * TW) + ulong(sg) * TW;
        uint bco = bc * 128u;
        float4 blo0 = float4(0.0f), bhi0 = float4(0.0f);
        float4 blo1 = float4(0.0f), bhi1 = float4(0.0f);
        uint2 nw = tfq5_load_w_r6(blk_ptr, lane);
        TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            uint2 cw = nw;
            if (tc8 < 7u) nw = tfq5_load_w_r6(blk_ptr + ulong(tc8 + 1u) * (8ul * TW), lane);
            half wv[8];
            tfq5_unpack_lane8_r6_const(cw, lane, lut_fp16, wv);
            float fw0 = float(wv[0]), fw1 = float(wv[1]), fw2 = float(wv[2]), fw3 = float(wv[3]);
            float fw4 = float(wv[4]), fw5 = float(wv[5]), fw6 = float(wv[6]), fw7 = float(wv[7]);
            uint xo = bco + tc8 * 16u;
            TFQ5_BM_ACC(x0b, blo0.x, bhi0.x)
            TFQ5_BM_ACC(x1b, blo0.y, bhi0.y)
            TFQ5_BM_ACC(x2b, blo0.z, bhi0.z)
            TFQ5_BM_ACC(x3b, blo0.w, bhi0.w)
            TFQ5_BM_ACC(x4b, blo1.x, bhi1.x)
            if (m_cnt > 5u) TFQ5_BM_ACC(x5b, blo1.y, bhi1.y)
            if (m_cnt > 6u) TFQ5_BM_ACC(x6b, blo1.z, bhi1.z)
            if (m_cnt > 7u) TFQ5_BM_ACC(x7b, blo1.w, bhi1.w)
        }
        float4 fsc = float4(float(sc_row[bc]));
        alo0 = fma(blo0, fsc, alo0); ahi0 = fma(bhi0, fsc, ahi0);
        alo1 = fma(blo1, fsc, alo1); ahi1 = fma(bhi1, fsc, ahi1);
    }
    tfq5_emit_part_slot(alo0.x, ahi0.x, s0, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
    tfq5_emit_part_slot(alo0.y, ahi0.y, s1, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
    tfq5_emit_part_slot(alo0.z, ahi0.z, s2, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
    tfq5_emit_part_slot(alo0.w, ahi0.w, s3, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
    tfq5_emit_part_slot(alo1.x, ahi1.x, s4, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
    if (m_cnt > 5u) tfq5_emit_part_slot(alo1.y, ahi1.y, s5, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
    if (m_cnt > 6u) tfq5_emit_part_slot(alo1.z, ahi1.z, s6, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
    if (m_cnt > 7u) tfq5_emit_part_slot(alo1.w, ahi1.w, s7, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
}


// ============================================================================
// Fused Interleaved Uber-Grid for Plain Decode (rows == 1) + 1-Pass Down Reduce+Norm!
// ============================================================================
struct Tfq5SplitKSharedParams {
    uint top_k;
    uint n;
    uint k;
    uint orig_n;
    uint split_k;
    uint q8_n;
    uint q8_k;
    uint q_per_row;
};

struct Tfq5DownReduceNormParams {
    uint  top_k;
    uint  n;
    uint  k;
    uint  orig_n;
    uint  split_k;
    float eps;
};

template <uint Q8_RELU2>
kernel void tfq5_moe_r6_splitk_dot_shared_kernel(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    constant half* lut_fp16        [[buffer(2)]],
    const device Tfq5ExpertDesc* descs [[buffer(3)]],
    const device half* X_ROT           [[buffer(4)]],
    const device uint* expert_inds     [[buffer(5)]],
    device float* PART                 [[buffer(6)]],
    const device bfloat* Q8_X          [[buffer(7)]],
    const device char* Q8_W            [[buffer(8)]],
    const device half* Q8_S            [[buffer(9)]],
    device bfloat* Q8_Y                [[buffer(10)]],
    constant Tfq5SplitKSharedParams& P [[buffer(11)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint kp = gid.y, slot = gid.z;
    if (kp >= P.split_k || slot >= P.top_k) return;

    if ((gid.x % 9u) == 0u) {
        uint q_tg = (slot * P.split_k + kp) * P.q_per_row + (gid.x / 9u);
        uint n = (q_tg * 8u + uint(sg)) * 2u + (uint(lane) >> 4);
        uint c = uint(lane) & 15u;
        if (n >= P.q8_n) return;
        uint groups = P.q8_k >> 5;
        const device char* wp = Q8_W + ulong(n) * P.q8_k;
        const device half* ws = Q8_S + ulong(n) * groups;
        float acc = 0.0f;
        for (uint g = c; g < groups; g += 16u) {
            float sc = float(ws[g]);
            const device uint4* wp16 = (const device uint4*)(wp + 32u * g);
            uint4 wlo = wp16[0], whi = wp16[1];
            const device uint4* x16 = (const device uint4*)(Q8_X + 32u * g);
            uint4 x0 = x16[0], x1 = x16[1], x2 = x16[2], x3 = x16[3];
            float p = dot(float4(as_type<vec<bfloat, 4>>(x0.xy)), float4(as_type<char4>(wlo.x)))
                    + dot(float4(as_type<vec<bfloat, 4>>(x0.zw)), float4(as_type<char4>(wlo.y)))
                    + dot(float4(as_type<vec<bfloat, 4>>(x1.xy)), float4(as_type<char4>(wlo.z)))
                    + dot(float4(as_type<vec<bfloat, 4>>(x1.zw)), float4(as_type<char4>(wlo.w)))
                    + dot(float4(as_type<vec<bfloat, 4>>(x2.xy)), float4(as_type<char4>(whi.x)))
                    + dot(float4(as_type<vec<bfloat, 4>>(x2.zw)), float4(as_type<char4>(whi.y)))
                    + dot(float4(as_type<vec<bfloat, 4>>(x3.xy)), float4(as_type<char4>(whi.z)))
                    + dot(float4(as_type<vec<bfloat, 4>>(x3.zw)), float4(as_type<char4>(whi.w)));
            acc = fma(p, sc, acc);
        }
        acc += simd_shuffle_xor(acc, 1);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 4);
        acc += simd_shuffle_xor(acc, 8);
        if (c == 0u) {
            if (Q8_RELU2 == 1u) {
                float v = max(float(bfloat(acc)), 0.0f);
                Q8_Y[n] = bfloat(v * v);
            } else {
                Q8_Y[n] = bfloat(acc);
            }
        }
        return;
    }

    uint rb = gid.x - 1u - (gid.x / 9u);
    uint n_rb = P.n >> 7;
    if (rb >= n_rb) return;

    uint e = expert_inds[slot];
    Tfq5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    uint chunk = n_bc / P.split_k;
    uint bc0 = kp * chunk;
    uint bc1 = bc0 + chunk;

    constexpr uint TW = 24u;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * TW);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const device half* xr_base = X_ROT + ulong(slot) * P.k;
    uint g = uint(lane) >> 2;
    uint t = (uint(lane) & 3u) << 1;

    float acc_lo = 0.0f, acc_hi = 0.0f;
    for (uint bc = bc0; bc < bc1; ++bc) {
        const device uint* blk_ptr = W_rb + ulong(bc) * (64ul * TW) + ulong(sg) * TW;
        const device half* xp_blk = xr_base + bc * 128u + t;
        float blk_lo = 0.0f, blk_hi = 0.0f;
        uint2 nw = tfq5_load_w_r6(blk_ptr, lane);
        TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            uint2 cw = nw;
            if (tc8 < 7u) nw = tfq5_load_w_r6(blk_ptr + ulong(tc8 + 1u) * (8ul * TW), lane);
            half wv[8];
            tfq5_unpack_lane8_r6_const(cw, lane, lut_fp16, wv);
            half2 xa = *(const device half2*)(xp_blk + tc8 * 16u);
            half2 xb = *(const device half2*)(xp_blk + tc8 * 16u + 8u);
            float x0 = float(xa.x), x1 = float(xa.y);
            float x2 = float(xb.x), x3 = float(xb.y);
            blk_lo = fma(float(wv[0]), x0, fma(float(wv[1]), x1, fma(float(wv[2]), x2, fma(float(wv[3]), x3, blk_lo))));
            blk_hi = fma(float(wv[4]), x0, fma(float(wv[5]), x1, fma(float(wv[6]), x2, fma(float(wv[7]), x3, blk_hi))));
        }
        float fsc = float(sc_row[bc]);
        acc_lo = fma(blk_lo, fsc, acc_lo);
        acc_hi = fma(blk_hi, fsc, acc_hi);
    }
    acc_lo += simd_shuffle_xor(acc_lo, 1); acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1); acc_hi += simd_shuffle_xor(acc_hi, 2);
    if ((lane & 3u) == 0u) {
        ulong base = ((ulong(slot) * P.split_k + kp) * n_rb + rb) * 128ul + ulong(sg) * 16ul;
        PART[base + g]      = acc_lo;
        PART[base + g + 8u] = acc_hi;
    }
}

template [[host_name("tfq5_moe_r6_splitk_dot_shared_up")]]   kernel void tfq5_moe_r6_splitk_dot_shared_kernel<1u>(const device uint*, const device half*, constant half*, const device Tfq5ExpertDesc*, const device half*, const device uint*, device float*, const device bfloat*, const device char*, const device half*, device bfloat*, constant Tfq5SplitKSharedParams&, uint3, ushort, ushort);
template [[host_name("tfq5_moe_r6_splitk_dot_shared_down")]] kernel void tfq5_moe_r6_splitk_dot_shared_kernel<0u>(const device uint*, const device half*, constant half*, const device Tfq5ExpertDesc*, const device half*, const device uint*, device float*, const device bfloat*, const device char*, const device half*, device bfloat*, constant Tfq5SplitKSharedParams&, uint3, ushort, ushort);

template <uint Q8_RELU2>
kernel void tfq5_moe_r6_splitk_dot_shared_perrow_kernel(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    constant half* lut_fp16            [[buffer(2)]],
    const device Tfq5ExpertDesc* descs [[buffer(3)]],
    const device half* X_ROT           [[buffer(4)]],
    const device uint* expert_inds     [[buffer(5)]],
    device float* PART                 [[buffer(6)]],
    const device bfloat* Q8_X          [[buffer(7)]],
    const device char* Q8_W            [[buffer(8)]],
    const device float* Q8_S           [[buffer(9)]],
    device bfloat* Q8_Y                [[buffer(10)]],
    constant Tfq5SplitKSharedParams& P [[buffer(11)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint kp = gid.y, slot = gid.z;
    if (kp >= P.split_k || slot >= P.top_k) return;

    if ((gid.x % 9u) == 0u) {
        uint q_tg = (slot * P.split_k + kp) * P.q_per_row + (gid.x / 9u);
        uint n = (q_tg * 8u + uint(sg)) * 2u + (uint(lane) >> 4);
        uint c = uint(lane) & 15u;
        if (n >= P.q8_n) return;
        uint groups = P.q8_k >> 5;
        const device char* wp = Q8_W + ulong(n) * P.q8_k;
        float acc = 0.0f;
        for (uint g = c; g < groups; g += 16u) {
            const device bfloat* xp = Q8_X + g * 32u;
            uint4 x0 = *(const device uint4*)(xp);
            uint4 x1 = *(const device uint4*)(xp + 8u);
            uint4 x2 = *(const device uint4*)(xp + 16u);
            uint4 x3 = *(const device uint4*)(xp + 24u);
            uint4 wlo = *(const device uint4*)(wp + g * 32u);
            uint4 whi = *(const device uint4*)(wp + g * 32u + 16u);
            acc += dot(float4(as_type<vec<bfloat, 4>>(x0.xy)), float4(as_type<char4>(wlo.x)))
                 + dot(float4(as_type<vec<bfloat, 4>>(x0.zw)), float4(as_type<char4>(wlo.y)))
                 + dot(float4(as_type<vec<bfloat, 4>>(x1.xy)), float4(as_type<char4>(wlo.z)))
                 + dot(float4(as_type<vec<bfloat, 4>>(x1.zw)), float4(as_type<char4>(wlo.w)))
                 + dot(float4(as_type<vec<bfloat, 4>>(x2.xy)), float4(as_type<char4>(whi.x)))
                 + dot(float4(as_type<vec<bfloat, 4>>(x2.zw)), float4(as_type<char4>(whi.y)))
                 + dot(float4(as_type<vec<bfloat, 4>>(x3.xy)), float4(as_type<char4>(whi.z)))
                 + dot(float4(as_type<vec<bfloat, 4>>(x3.zw)), float4(as_type<char4>(whi.w)));
        }
        acc += simd_shuffle_xor(acc, 1);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 4);
        acc += simd_shuffle_xor(acc, 8);
        if (c == 0u) {
            float res = acc * Q8_S[n];
            if (Q8_RELU2 == 1u) {
                float v = max(float(bfloat(res)), 0.0f);
                Q8_Y[n] = bfloat(v * v);
            } else {
                Q8_Y[n] = bfloat(res);
            }
        }
        return;
    }

    uint rb = gid.x - 1u - (gid.x / 9u);
    uint n_rb = P.n >> 7;
    if (rb >= n_rb) return;

    uint e = expert_inds[slot];
    Tfq5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    uint chunk = n_bc / P.split_k;
    uint bc0 = kp * chunk;
    uint bc1 = bc0 + chunk;

    constexpr uint TW = 24u;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * TW);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const device half* xr_base = X_ROT + ulong(slot) * P.k;
    uint g = uint(lane) >> 2;
    uint t = (uint(lane) & 3u) << 1;

    float acc_lo = 0.0f, acc_hi = 0.0f;
    for (uint bc = bc0; bc < bc1; ++bc) {
        const device uint* blk_ptr = W_rb + ulong(bc) * (64ul * TW) + ulong(sg) * TW;
        const device half* xp_blk = xr_base + bc * 128u + t;
        float blk_lo = 0.0f, blk_hi = 0.0f;
        uint2 nw = tfq5_load_w_r6(blk_ptr, lane);
        TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            uint2 cw = nw;
            if (tc8 < 7u) nw = tfq5_load_w_r6(blk_ptr + ulong(tc8 + 1u) * (8ul * TW), lane);
            half wv[8];
            tfq5_unpack_lane8_r6_const(cw, lane, lut_fp16, wv);
            half2 xa = *(const device half2*)(xp_blk + tc8 * 16u);
            half2 xb = *(const device half2*)(xp_blk + tc8 * 16u + 8u);
            float x0 = float(xa.x), x1 = float(xa.y);
            float x2 = float(xb.x), x3 = float(xb.y);
            blk_lo = fma(float(wv[0]), x0, fma(float(wv[1]), x1, fma(float(wv[2]), x2, fma(float(wv[3]), x3, blk_lo))));
            blk_hi = fma(float(wv[4]), x0, fma(float(wv[5]), x1, fma(float(wv[6]), x2, fma(float(wv[7]), x3, blk_hi))));
        }
        float fsc = float(sc_row[bc]);
        acc_lo = fma(blk_lo, fsc, acc_lo);
        acc_hi = fma(blk_hi, fsc, acc_hi);
    }
    acc_lo += simd_shuffle_xor(acc_lo, 1); acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1); acc_hi += simd_shuffle_xor(acc_hi, 2);
    if ((lane & 3u) == 0u) {
        ulong base = ((ulong(slot) * P.split_k + kp) * n_rb + rb) * 128ul + ulong(sg) * 16ul;
        PART[base + g]      = acc_lo;
        PART[base + g + 8u] = acc_hi;
    }
}

template [[host_name("tfq5_moe_r6_splitk_dot_shared_perrow_up")]]   kernel void tfq5_moe_r6_splitk_dot_shared_perrow_kernel<1u>(const device uint*, const device half*, constant half*, const device Tfq5ExpertDesc*, const device half*, const device uint*, device float*, const device bfloat*, const device char*, const device float*, device bfloat*, constant Tfq5SplitKSharedParams&, uint3, ushort, ushort);
template [[host_name("tfq5_moe_r6_splitk_dot_shared_perrow_down")]] kernel void tfq5_moe_r6_splitk_dot_shared_perrow_kernel<0u>(const device uint*, const device half*, constant half*, const device Tfq5ExpertDesc*, const device half*, const device uint*, device float*, const device bfloat*, const device char*, const device float*, device bfloat*, constant Tfq5SplitKSharedParams&, uint3, ushort, ushort);

// 1-Pass Register-Resident Split-K Down Reduce + FWHT-128 + sv + inv_rms + expert_output_norm -> BF16!
// Replaces down_r6_reduce_f32 + ergo_expert_inv_rms_f32 AND cuts ergo_expert_f32_buf traffic to ZERO!
// Grid: threadgroups(total_slots, 1, 1) of 256 threads (8 SGs), for orig_n <= 8192 & orig_n == n.
kernel void tfq5_moe_down_r6_reduce_norm_bf16(
    const device float* PART                [[buffer(0)]],
    const device half* su_sv                [[buffer(1)]],
    const device Tfq5ExpertDesc* dn_descs   [[buffer(2)]],
    const device uint* expert_inds          [[buffer(3)]],
    const device bfloat* expert_norm_scale  [[buffer(4)]],
    device bfloat* Y_NORM_OUT               [[buffer(5)]],
    constant Tfq5DownReduceNormParams& P    [[buffer(6)]],
    uint gid                                [[threadgroup_position_in_grid]],
    ushort sg                               [[simdgroup_index_in_threadgroup]],
    ushort lane                             [[thread_index_in_simdgroup]]
) {
    uint slot = gid;
    if (slot >= P.top_k) return;
    uint e = expert_inds[slot];
    Tfq5ExpertDesc ddesc = dn_descs[e];
    bool has_sv = ((ddesc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (ddesc.sv_off != TFQ5_NO_VEC);
    uint n_rb = P.n >> 7;
    ulong stride = ulong(n_rb) * 128ul;
    const device float* slot_part = PART + ulong(slot) * P.split_k * stride;
    const device bfloat* ns_row = expert_norm_scale + ulong(e) * P.orig_n;
    device bfloat* dst_row = Y_NORM_OUT + ulong(slot) * P.orig_n;

    float4 vals[8];
    float sq = 0.0f;
    uint nb = 0u;
    for (uint rb = uint(sg); rb < n_rb; rb += 8u) {
        uint r0 = rb * 128u;
        const device float* pbase = slot_part + r0;
        float4 v = float4(0.0f);
        for (uint kp = 0u; kp < P.split_k; ++kp) {
            const device float* pk = pbase + ulong(kp) * stride;
            v.x += pk[lane +  0u];
            v.y += pk[lane + 32u];
            v.z += pk[lane + 64u];
            v.w += pk[lane + 96u];
        }
        tfq5_fwht128_simd4(v, lane);
        if (has_sv) {
            const device half* sv = su_sv + ddesc.sv_off + r0;
            v.x *= float(sv[lane +  0u]); v.y *= float(sv[lane + 32u]);
            v.z *= float(sv[lane + 64u]); v.w *= float(sv[lane + 96u]);
        }
        vals[nb++] = v;
        sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
    }
    sq = simd_sum(sq);
    threadgroup float sg_sq[8];
    if (lane == 0u) sg_sq[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = (lane < 8u) ? sg_sq[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) sg_sq[0] = rsqrt(tot / float(P.orig_n) + P.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sg_sq[0];

    uint idx = 0u;
    for (uint rb = uint(sg); rb < n_rb; rb += 8u) {
        uint r0 = rb * 128u;
        float4 v = vals[idx++];
        const device bfloat* ns = ns_row + r0;
        device bfloat* dp = dst_row + r0;
        dp[lane +  0u] = bfloat(v.x * inv * float(ns[lane +  0u]));
        dp[lane + 32u] = bfloat(v.y * inv * float(ns[lane + 32u]));
        dp[lane + 64u] = bfloat(v.z * inv * float(ns[lane + 64u]));
        dp[lane + 96u] = bfloat(v.w * inv * float(ns[lane + 96u]));
    }
}
#undef TFQ5_BM_ACC
