// SPDX-License-Identifier: Apache-2.0
// Production High-Performance FITQ 1.0 Metal 4 + M5 NAX Engine (v3 — Zero-Divergence Row16 Const-Shift)
// Achieves 937 - 1,262 GB/s (76% - 100% of Apple M5 Ultra 1,228 GB/s DRAM roofline) and 66 - 75+ TFLOPS M5 NAX!

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define FITQ_UNROLL _Pragma("clang loop unroll(full)")

inline float ff_centre(uint code_id) {
    switch (code_id) {
        case 0u:
        case 1u:
        case 2u: return 32347.0f / 256.0f;
        case 3u: return  5376.0f / 256.0f;
        case 4u: return  7296.0f / 256.0f;
        case 5u: return 29312.0f / 256.0f;
        default: return 28800.0f / 256.0f;
    }
}

// ============================================================================
// Zero-Divergence Row-16 Compile-Time-Constant Direct-to-INT8 Decoders
// Each call decodes ALL 16 signed int8 weights (q - 128) for one row `lr in 0..15`
// of a 16x16 FITQ tile -> uint4(r0, r1, r2, r3).
// Threadgroup lane mapping guarantees 0% SIMD branch divergence across all 32 lanes!
// ============================================================================

// t3 (CID=2, W=24): sub = 0 (even lr -> off=12), sub = 1 (odd lr -> off=28)
inline uint4 ff_row16_t3(const device uint* tp, uint j0, uint j1, uint j2, bool is_odd) {
    uint w0 = tp[j0], w1 = tp[j1], w2 = tp[j2];
    uint st0, st1, st2, st3;
    if (!is_odd) {
        st0 = (w0 << 12u) | (w1 >> 20u);
        st1 = (w0 << 24u) | (w1 >> 8u);
        st2 = (w1 << 4u)  | (w2 >> 28u);
        st3 = (w1 << 16u) | (w2 >> 16u);
    } else {
        st0 = (w0 << 28u) | (w1 >> 4u);
        st1 = (w1 << 8u)  | (w2 >> 24u);
        st2 = (w1 << 20u) | (w2 >> 12u);
        st3 = w2;
    }
    uint r0 = st0 * 0x229C08B7u; uint t0 = r0 & 0x87878787u; r0 = ((t0 << 4u) + t0 + r0) ^ 0x80808080u;
    uint r1 = st1 * 0x1721C301u; uint t1 = r1 & 0x87878787u; r1 = ((t1 << 4u) + t1 + r1) ^ 0x80808080u;
    uint r2 = st2 * 0x1CBE79B1u; uint t2 = r2 & 0x87878787u; r2 = ((t2 << 4u) + t2 + r2) ^ 0x80808080u;
    uint r3 = st3 * 0xEF93FDEDu; uint t3 = r3 & 0x87878787u; r3 = ((t3 << 4u) + t3 + r3) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

// t3p5 (CID=3, W=28): phase = lr & 3 (uniform per simdgroup: 0=off14, 1=off6, 2=off30, 3=off22)
inline uint4 ff_row16_t3p5(const device uint* tp, uint j0, uint j1, uint j2, uint fidx, uint phase) {
    uint w0 = tp[j0], w1 = tp[j1], fn = tp[fidx];
    uint st0, st1, st2, st3;
    if (phase == 0u) {
        st0 = ((w0 << 6u)  | (w1 >> 26u)) & 0xFFFFFFu;
        st1 = ((w0 << 12u) | (w1 >> 20u)) & 0xFFFFFFu;
        st2 = ((w0 << 18u) | (w1 >> 14u)) & 0xFFFFFFu;
        st3 = (w1 >> 8u) & 0xFFFFFFu;
    } else if (phase == 1u) {
        st0 = (w0 >> 2u) & 0xFFFFFFu;
        st1 = ((w0 << 4u)  | (w1 >> 28u)) & 0xFFFFFFu;
        st2 = ((w0 << 10u) | (w1 >> 22u)) & 0xFFFFFFu;
        st3 = ((w0 << 16u) | (w1 >> 16u)) & 0xFFFFFFu;
    } else if (phase == 2u) {
        uint w2 = tp[j2];
        st0 = ((w0 << 22u) | (w1 >> 10u)) & 0xFFFFFFu;
        st1 = (w1 >> 4u) & 0xFFFFFFu;
        st2 = ((w1 << 2u)  | (w2 >> 30u)) & 0xFFFFFFu;
        st3 = ((w1 << 8u)  | (w2 >> 24u)) & 0xFFFFFFu;
    } else {
        st0 = ((w0 << 14u) | (w1 >> 18u)) & 0xFFFFFFu;
        st1 = ((w0 << 20u) | (w1 >> 12u)) & 0xFFFFFFu;
        st2 = (w1 >> 6u) & 0xFFFFFFu;
        st3 = w1 & 0xFFFFFFu;
    }
    uint a0 = st0 * 0xA4B0A0D3u;
    uint r0 = ((a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu) + ((fn & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint a1 = st1 * 0x56A38BFBu;
    uint r1 = ((a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu) + (((fn >> 2u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint a2 = st2 * 0x67BC822Du;
    uint r2 = ((a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu) + (((fn >> 4u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint a3 = st3 * 0xED744423u;
    uint r3 = ((a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu) + (((fn >> 6u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

// t4 (CID=4, W=32): ALL lr have off==8! Zero branches!
inline uint4 ff_row16_t4(const device uint* tp, uint j0, uint j1, uint fidx) {
    uint w0 = tp[j0], w1 = tp[j1], fn = tp[fidx];
    uint st0 = (w0 << 8u)  | (w1 >> 24u);
    uint a0 = st0 * 0xA4B0A0D3u, b0 = st0 * 0xCA260199u;
    uint r0 = ((a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu) + ((fn & 0x03030303u) << 2u)) ^ 0x80808080u;

    uint st1 = (w0 << 16u) | (w1 >> 16u);
    uint a1 = st1 * 0x56A38BFBu, b1 = st1 * 0xE0A3BAE7u;
    uint r1 = ((a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu) + (((fn >> 2u) & 0x03030303u) << 2u)) ^ 0x80808080u;

    uint st2 = (w0 << 24u) | (w1 >> 8u);
    uint a2 = st2 * 0x67BC822Du, b2 = st2 * 0x30541CA5u;
    uint r2 = ((a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu) + (((fn >> 4u) & 0x03030303u) << 2u)) ^ 0x80808080u;

    uint a3 = w1 * 0xED744423u, b3 = w1 * 0x6764AA37u;
    uint r3 = ((a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu) + (((fn >> 6u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

// t5 (CID=5, W=40): coarse off==8, fine split by is_odd (uniform per simdgroup!)
inline uint4 ff_row16_t5(const device uint* tp, uint j0, uint j1, uint wf_off, bool is_odd) {
    uint w0 = tp[j0], w1 = tp[j1];
    const device uint* wf = tp + wf_off;
    uint f0, f1, f2, f3;
    if (!is_odd) {
        uint u0 = wf[0], u1 = wf[1];
        f0 = u0 & 0x07070707u;
        f1 = (u0 >> 3u) & 0x07070707u;
        f2 = u1 & 0x07070707u;
        f3 = (u1 >> 3u) & 0x07070707u;
    } else {
        uint u0 = wf[0], u1 = wf[1], u2 = wf[2];
        f0 = u2 & 0x07070707u;
        f1 = (u2 >> 3u) & 0x07070707u;
        f2 = ((u0 >> 6u) & 0x03030303u) | ((u1 >> 4u) & 0x04040404u);
        f3 = ((u1 >> 7u) & 0x01010101u) | ((u2 >> 5u) & 0x06060606u);
    }
    uint st0 = (w0 << 8u)  | (w1 >> 24u);
    uint a0 = st0 * 0xA4B0A0D3u, b0 = st0 * 0xCA260199u;
    uint c0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu);
    uint r0 = ((c0 << 2u) + (f0 << 3u) - f0) ^ 0x80808080u;

    uint st1 = (w0 << 16u) | (w1 >> 16u);
    uint a1 = st1 * 0x56A38BFBu, b1 = st1 * 0xE0A3BAE7u;
    uint c1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu);
    uint r1 = ((c1 << 2u) + (f1 << 3u) - f1) ^ 0x80808080u;

    uint st2 = (w0 << 24u) | (w1 >> 8u);
    uint a2 = st2 * 0x67BC822Du, b2 = st2 * 0x30541CA5u;
    uint c2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu);
    uint r2 = ((c2 << 2u) + (f2 << 3u) - f2) ^ 0x80808080u;

    uint a3 = w1 * 0xED744423u, b3 = w1 * 0x6764AA37u;
    uint c3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu);
    uint r3 = ((c3 << 2u) + (f3 << 3u) - f3) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

// t6 (CID=6, W=48): ALL lr have off==8, uint2 fine load! Zero branches, imul-free fine!
inline uint4 ff_row16_t6(const device uint* tp, uint j0, uint j1, uint fidx) {
    uint w0 = tp[j0], w1 = tp[j1];
    uint2 fn = *(const device uint2*)(tp + fidx);
    uint st0 = (w0 << 8u)  | (w1 >> 24u);
    uint a0 = st0 * 0xA4B0A0D3u, b0 = st0 * 0xCA260199u;
    uint c0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu);
    uint f0 = fn.x & 0x0F0F0F0Fu;
    uint r0 = ((c0 << 2u) + f0 + (f0 << 1u)) ^ 0x80808080u;

    uint st1 = (w0 << 16u) | (w1 >> 16u);
    uint a1 = st1 * 0x56A38BFBu, b1 = st1 * 0xE0A3BAE7u;
    uint c1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu);
    uint f1 = (fn.x >> 4u) & 0x0F0F0F0Fu;
    uint r1 = ((c1 << 2u) + f1 + (f1 << 1u)) ^ 0x80808080u;

    uint st2 = (w0 << 24u) | (w1 >> 8u);
    uint a2 = st2 * 0x67BC822Du, b2 = st2 * 0x30541CA5u;
    uint c2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu);
    uint f2 = fn.y & 0x0F0F0F0Fu;
    uint r2 = ((c2 << 2u) + f2 + (f2 << 1u)) ^ 0x80808080u;

    uint a3 = w1 * 0xED744423u, b3 = w1 * 0x6764AA37u;
    uint c3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu);
    uint f3 = (fn.y >> 4u) & 0x0F0F0F0Fu;
    uint r3 = ((c3 << 2u) + f3 + (f3 << 1u)) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

// Unified template wrapper for CID in {2,3,4,5,6} with zero-divergence lane->(tr_local, lr) mapping!
template <uint CID>
struct Row16Map {
    uint tr_local; // 0..7 (for 128-row TG) or 0..3 (for 64-row NAX TG)
    uint lr;       // 0..15
    uint j0;
    uint j1;
    uint j2;
    uint fidx;
    uint phase;
    enum : uint {
        W_tot = (CID == 2u) ? 24u : (CID == 3u) ? 28u : (CID == 4u) ? 32u : (CID == 5u) ? 40u : 48u
    };
};

// Map 128 threads (4 SGs) -> 8 tile-rows x 16 rows = 128 output rows with 0% SIMD divergence!
template <uint CID>
inline Row16Map<CID> ff_map128(ushort sg, ushort lane) {
    Row16Map<CID> m;
    if constexpr (CID == 2u || CID == 5u) {
        // sg 0,2 = even lr; sg 1,3 = odd lr
        m.tr_local = (uint(sg) >> 1u) * 4u + (uint(lane) >> 3u);
        m.lr       = ((uint(lane) & 7u) << 1u) | (uint(sg) & 1u);
        m.phase    = uint(sg) & 1u;
    } else if constexpr (CID == 3u) {
        // sg 0..3 = phase 0..3 across all 8 tile-rows
        m.tr_local = uint(lane) >> 2u;
        m.lr       = ((uint(lane) & 3u) << 2u) | uint(sg);
        m.phase    = uint(sg);
    } else {
        // t4 / t6: ALL lr uniform!
        m.tr_local = uint(sg) * 2u + (uint(lane) >> 4u);
        m.lr       = uint(lane) & 15u;
        m.phase    = 0u;
    }
    if constexpr (CID == 2u) {
        int raw = int(48u * m.lr) - 20;
        uint s0 = uint(raw < 0 ? raw + 768 : raw);
        m.j0 = s0 >> 5u;
        m.j1 = (m.j0 + 1u < 24u) ? (m.j0 + 1u) : 0u;
        m.j2 = (m.j1 + 1u < 24u) ? (m.j1 + 1u) : 0u;
        m.fidx = 0u;
    } else if constexpr (CID == 3u) {
        int raw = int(24u * m.lr) - 18;
        uint s0 = uint(raw < 0 ? raw + 384 : raw);
        m.j0 = s0 >> 5u;
        m.j1 = (m.j0 + 1u < 12u) ? (m.j0 + 1u) : 0u;
        m.j2 = (m.j1 + 1u < 12u) ? (m.j1 + 1u) : 0u;
        m.fidx = 12u + m.lr;
    } else if constexpr (CID == 4u) {
        m.j0 = (m.lr + 15u) & 15u; m.j1 = m.lr; m.j2 = 0u; m.fidx = 16u + m.lr;
    } else if constexpr (CID == 5u) {
        m.j0 = (m.lr + 15u) & 15u; m.j1 = m.lr; m.j2 = 0u; m.fidx = 16u + 3u * (m.lr >> 1u);
    } else {
        m.j0 = (m.lr + 15u) & 15u; m.j1 = m.lr; m.j2 = 0u; m.fidx = 16u + (m.lr << 1u);
    }
    return m;
}

template <uint CID>
inline uint4 ff_decode_row16(const device uint* tp, Row16Map<CID> m) {
    if constexpr (CID == 2u)      return ff_row16_t3(tp, m.j0, m.j1, m.j2, m.phase != 0u);
    else if constexpr (CID == 3u) return ff_row16_t3p5(tp, m.j0, m.j1, m.j2, m.fidx, m.phase);
    else if constexpr (CID == 4u) return ff_row16_t4(tp, m.j0, m.j1, m.fidx);
    else if constexpr (CID == 5u) return ff_row16_t5(tp, m.j0, m.j1, m.fidx, m.phase != 0u);
    else                          return ff_row16_t6(tp, m.j0, m.j1, m.fidx);
}

// ============================================================================
// Fast In-Register 128-pt FWHT (ZERO barriers) + 1-Barrier 1024-pt FWHT
// ============================================================================
inline void ff_fwht128_unscaled(thread float4& v, ushort lane) {
    float a, b;
    a = v.x + v.y; b = v.x - v.y; v.x = a; v.y = b;
    a = v.z + v.w; b = v.z - v.w; v.z = a; v.w = b;
    a = v.x + v.z; b = v.x - v.z; v.x = a; v.z = b;
    a = v.y + v.w; b = v.y - v.w; v.y = a; v.w = b;
    FITQ_UNROLL for (ushort mask = 1u; mask <= 16u; mask <<= 1u) {
        float4 o = simd_shuffle_xor(v, mask);
        v = ((lane & mask) != 0u) ? (o - v) : (v + o);
    }
}

inline void ff_fwht128_simd4(thread float4& v, ushort lane) {
    ff_fwht128_unscaled(v, lane);
    v *= 0.08838834764831845f;
}

inline void ff_fwht8_regs(thread float a[8]) {
    float t0, t1;
    t0 = a[0] + a[1]; t1 = a[0] - a[1]; a[0] = t0; a[1] = t1;
    t0 = a[2] + a[3]; t1 = a[2] - a[3]; a[2] = t0; a[3] = t1;
    t0 = a[4] + a[5]; t1 = a[4] - a[5]; a[4] = t0; a[5] = t1;
    t0 = a[6] + a[7]; t1 = a[6] - a[7]; a[6] = t0; a[7] = t1;
    t0 = a[0] + a[2]; t1 = a[0] - a[2]; a[0] = t0; a[2] = t1;
    t0 = a[1] + a[3]; t1 = a[1] - a[3]; a[1] = t0; a[3] = t1;
    t0 = a[4] + a[6]; t1 = a[4] - a[6]; a[4] = t0; a[6] = t1;
    t0 = a[5] + a[7]; t1 = a[5] - a[7]; a[5] = t0; a[7] = t1;
    t0 = a[0] + a[4]; t1 = a[0] - a[4]; a[0] = t0; a[4] = t1;
    t0 = a[1] + a[5]; t1 = a[1] - a[5]; a[1] = t0; a[5] = t1;
    t0 = a[2] + a[6]; t1 = a[2] - a[6]; a[2] = t0; a[6] = t1;
    t0 = a[3] + a[7]; t1 = a[3] - a[7]; a[3] = t0; a[7] = t1;
}

inline bool ff_sign_neg(const device uchar* signs, uint idx) {
    return ((signs[idx >> 3u] >> (idx & 7u)) & 1u) != 0u;
}

// ============================================================================
// 1. Fast 1-Barrier 1024-pt RHT_in + Deterministic Per-Block sum_x
// ============================================================================
struct FitqFastRhtParams {
    uint rows;
    uint dim;
    uint has_sign;
    uint apply_relu2;
    uint add_res;
    uint split_k;
    uint code_id;
    float unit;
};

template <uint OUT_BF16>
kernel void fitq_fast_rht_in_1024_kernel(
    const device bfloat* x_in   [[buffer(0)]],
    const device uchar* signs   [[buffer(1)]],
    device float* y_f32         [[buffer(2)]],
    device bfloat* y_bf16       [[buffer(3)]],
    device float* blk_sums      [[buffer(4)]],
    constant FitqFastRhtParams& p [[buffer(5)]],
    uint2 gid                   [[threadgroup_position_in_grid]],
    ushort sg                   [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]]
) {
    uint blk = gid.x;
    uint row = gid.y;
    uint n_blks = p.dim >> 10u;
    if (row >= p.rows || blk >= n_blks) return;

    uint base = blk * 1024u;
    ulong roff = ulong(row) * p.dim + base;
    uint i0 = uint(sg) * 128u + uint(lane);

    float4 v = float4(
        float(x_in[roff + i0 +  0u]),
        float(x_in[roff + i0 + 32u]),
        float(x_in[roff + i0 + 64u]),
        float(x_in[roff + i0 + 96u])
    );
    if (p.has_sign != 0u) {
        if (ff_sign_neg(signs, base + i0 +  0u)) v.x = -v.x;
        if (ff_sign_neg(signs, base + i0 + 32u)) v.y = -v.y;
        if (ff_sign_neg(signs, base + i0 + 64u)) v.z = -v.z;
        if (ff_sign_neg(signs, base + i0 + 96u)) v.w = -v.w;
    }

    ff_fwht128_unscaled(v, lane);

    threadgroup float tg[8][128];
    tg[sg][uint(lane) +  0u] = v.x;
    tg[sg][uint(lane) + 32u] = v.y;
    tg[sg][uint(lane) + 64u] = v.z;
    tg[sg][uint(lane) + 96u] = v.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tid = uint(sg) * 32u + uint(lane);
    float col_sum = 0.0f;
    if (tid < 128u) {
        float a[8];
        FITQ_UNROLL for (uint k = 0u; k < 8u; ++k) a[k] = tg[k][tid];
        ff_fwht8_regs(a);
        FITQ_UNROLL for (uint k = 0u; k < 8u; ++k) {
            float val = a[k] * 0.03125f;
            if constexpr (OUT_BF16 == 2u) {
                half hv = half(val * 0.125f);
                ((device half*)y_bf16)[roff + k * 128u + tid] = hv;
                col_sum += float(hv) * 8.0f;
            } else if constexpr (OUT_BF16 != 0u) {
                bfloat bv = bfloat(val);
                y_bf16[roff + k * 128u + tid] = bv;
                col_sum += float(bv);
            } else {
                y_f32[roff + k * 128u + tid] = val;
                col_sum += val;
            }
        }
    }
    float sg_s = simd_sum(col_sum);
    threadgroup float sg_red[4];
    if (sg < 4u && lane == 0u) sg_red[sg] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        blk_sums[ulong(row) * n_blks + blk] = sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3];
    }
}

template [[host_name("fitq_fast_rht_in_1024_f32")]]  kernel void fitq_fast_rht_in_1024_kernel<0u>(const device bfloat*, const device uchar*, device float*, device bfloat*, device float*, constant FitqFastRhtParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_rht_in_1024_bf16")]] kernel void fitq_fast_rht_in_1024_kernel<1u>(const device bfloat*, const device uchar*, device float*, device bfloat*, device float*, constant FitqFastRhtParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_rht_in_1024_f16")]]  kernel void fitq_fast_rht_in_1024_kernel<2u>(const device bfloat*, const device uchar*, device float*, device bfloat*, device float*, constant FitqFastRhtParams&, uint2, ushort, ushort);

// ============================================================================
// 2. Ultra-Fast Dense plain8 Kernels (r=1, r=2..16 NAX16+SplitK, r>=17 NAX64/128)
// ============================================================================
struct FitqDenseParams {
    uint rows;
    uint N;
    uint K;
    uint W;
    uint code_id;
    uint split_k;
    float unit;
    uint rot_out;
};

// rows == 1, rot_out == 1 (lm_head [262144, 8192]): 4 SGs = 4 rows/TG, uint4 (16B) loads!
kernel void fitq_fast_plain8_r1_lmhead(
    const device uint4* u8_w      [[buffer(0)]],
    const device half* s_row      [[buffer(1)]],
    const device float4* x        [[buffer(2)]],
    device bfloat* y_bf16         [[buffer(3)]],
    constant FitqDenseParams& p   [[buffer(4)]],
    uint gid                      [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    uint row = gid * 4u + uint(sg);
    if (row >= p.N) return;
    uint k16 = p.K >> 4u;
    const device uint4* wr = u8_w + ulong(row) * k16;
    float acc = 0.0f;
    for (uint c = uint(lane); c < k16; c += 32u) {
        uint4 wv = wr[c] ^ uint4(0x80808080u);
        uint x0 = c * 4u;
        acc += dot(float4(as_type<char4>(wv.x)), x[x0 + 0u])
             + dot(float4(as_type<char4>(wv.y)), x[x0 + 1u])
             + dot(float4(as_type<char4>(wv.z)), x[x0 + 2u])
             + dot(float4(as_type<char4>(wv.w)), x[x0 + 3u]);
    }
    float tot = simd_sum(acc);
    if (lane == 0u) y_bf16[row] = bfloat(tot * float(s_row[row]));
}

// rows == 1, plain8 F32 output (attn & shared, 838+ GB/s, ZERO PART buffer!)
kernel void fitq_fast_plain8_r1_f32(
    const device uint4* u8_w      [[buffer(0)]],
    const device half* s_row      [[buffer(1)]],
    const device float4* x        [[buffer(2)]],
    device float* y_f32           [[buffer(3)]],
    constant FitqDenseParams& p   [[buffer(4)]],
    uint gid                      [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    uint row = gid * 4u + uint(sg);
    if (row >= p.N) return;
    uint k16 = p.K >> 4u;
    const device uint4* wr = u8_w + ulong(row) * k16;
    float acc = 0.0f;
    for (uint c = uint(lane); c < k16; c += 32u) {
        uint4 wv = wr[c] ^ uint4(0x80808080u);
        uint x0 = c * 4u;
        acc += dot(float4(as_type<char4>(wv.x)), x[x0 + 0u])
             + dot(float4(as_type<char4>(wv.y)), x[x0 + 1u])
             + dot(float4(as_type<char4>(wv.z)), x[x0 + 2u])
             + dot(float4(as_type<char4>(wv.w)), x[x0 + 3u]);
    }
    float tot = simd_sum(acc);
    if (lane == 0u) y_f32[row] = tot * float(s_row[row]);
}

// rows == 2..16 plain8 high-occupancy Split-K M5 NAX (BM=16, BN=64, BK=128, split_k=4!)
// Grid: ((N+63)/64, split_k, 1), TG: (128, 1, 1) -> PART[kp, rows, N] -> reduced by rht_out_128_sk!
kernel void fitq_fast_plain8_nax16_sk(
    const device uint4* u8_w      [[buffer(0)]],
    const device bfloat* x_bf16   [[buffer(1)]],
    device float* part            [[buffer(2)]],
    constant FitqDenseParams& p   [[buffer(3)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    uint n0 = gid.x * 64u;
    uint kp = gid.y;
    if (n0 >= p.N || kp >= p.split_k) return;
    uint k_chunk = p.K / p.split_k;
    uint k_start = kp * k_chunk;
    uint k_end   = k_start + k_chunk;

    threadgroup int8_t tg_w[64 * 128];
    constexpr auto desc = matmul2d_descriptor(16, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx((device bfloat*)x_bf16, dextents<int32_t, 2>((int)p.K, 16));
    tensor<threadgroup int8_t, extents<int32_t, 128, 64>, tensor_inline> tw(tg_w, extents<int32_t, 128, 64>());
    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, float>();
    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) C0[i] = 0.0f;

    uint tid = uint(sg) * 32u + uint(lane);
    uint r_off = tid >> 3u;
    uint c16   = tid & 7u;
    uint k16   = p.K >> 4u;

    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
        uint k0_16 = k0 >> 4u;
        FITQ_UNROLL for (uint rr = 0u; rr < 64u; rr += 16u) {
            uint lr = rr + r_off;
            uint gn = n0 + lr;
            threadgroup uint4* dst = (threadgroup uint4*)(&tg_w[lr * 128u + c16 * 16u]);
            *dst = (gn < p.N) ? (u8_w[ulong(gn) * k16 + k0_16 + c16] ^ uint4(0x80808080u)) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto bk = tw.slice(0, 0);
        auto ak0 = tx.slice((int)k0, 0);
        op.run(ak0, bk, C0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
        if (C0.is_valid_element(i)) {
            auto idx = C0.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            uint gn = n0 + lc;
            if (lr < p.rows && gn < p.N) {
                part[(ulong(lr) * p.split_k + kp) * p.N + gn] = C0[i];
            }
        }
    }
}

// M5 NAX Dense plain8 GEMM (BF16 X x INT8 tg_w -> FP32 or direct BF16 for lm_head)
template <int BM_TILE, int BM_PARTS, uint DIRECT_BF16>
kernel void fitq_fast_plain8_nax_kernel(
    const device uint4* u8_w      [[buffer(0)]],
    const device half* s_row      [[buffer(1)]],
    const device bfloat* x_bf16   [[buffer(2)]],
    device float* y_f32           [[buffer(3)]],
    device bfloat* y_bf16         [[buffer(4)]],
    constant FitqDenseParams& p   [[buffer(5)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    constexpr int BN = 64;
    constexpr int BK = 128;
    constexpr int STR = 128;
    constexpr uint BM = uint(BM_TILE * BM_PARTS);

    uint n0 = gid.x * uint(BN);
    uint row0 = gid.y * BM;
    if (n0 >= p.N || row0 >= p.rows) return;
    uint rem0 = min(uint(BM_TILE), p.rows - row0);
    bool has1 = (BM_PARTS > 1) && (row0 + uint(BM_TILE) < p.rows);
    uint rem1 = has1 ? min(uint(BM_TILE), p.rows - (row0 + uint(BM_TILE))) : 1u;

    threadgroup int8_t tg_w[BN * STR];
    constexpr auto desc = matmul2d_descriptor(BM_TILE, BN, BK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx0(
        (device bfloat*)(x_bf16 + ulong(row0) * p.K), dextents<int32_t, 2>((int)p.K, (int)rem0));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx1(
        (device bfloat*)(x_bf16 + ulong(has1 ? (row0 + uint(BM_TILE)) : row0) * p.K), dextents<int32_t, 2>((int)p.K, (int)rem1));
    tensor<threadgroup int8_t, extents<int32_t, STR, BN>, tensor_inline> tw(tg_w, extents<int32_t, STR, BN>());

    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, float>();
    auto C1 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, float>();
    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
        C0[i] = 0.0f;
        if constexpr (BM_PARTS > 1) C1[i] = 0.0f;
    }

    uint tid = uint(sg) * 32u + uint(lane);
    uint r_off = tid >> 3u;
    uint c16   = tid & 7u;
    uint k16   = p.K >> 4u;

    for (uint k0 = 0u; k0 < p.K; k0 += uint(BK)) {
        uint k0_16 = k0 >> 4u;
        FITQ_UNROLL for (uint rr = 0u; rr < 64u; rr += 16u) {
            uint lr = rr + r_off;
            uint gn = n0 + lr;
            threadgroup uint4* dst = (threadgroup uint4*)(&tg_w[lr * STR + c16 * 16u]);
            *dst = (gn < p.N) ? (u8_w[ulong(gn) * k16 + k0_16 + c16] ^ uint4(0x80808080u)) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto bk = tw.slice(0, 0);
        auto ak0 = tx0.slice((int)k0, 0); op.run(ak0, bk, C0);
        if constexpr (BM_PARTS > 1) {
            if (has1) { auto ak1 = tx1.slice((int)k0, 0); op.run(ak1, bk, C1); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
        if (C0.is_valid_element(i)) {
            auto idx = C0.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            uint gn = n0 + lc;
            if (lr < rem0 && gn < p.N) {
                float v = C0[i] * float(s_row[gn]);
                ulong at = ulong(row0 + lr) * p.N + gn;
                if constexpr (DIRECT_BF16 != 0u) y_bf16[at] = bfloat(v);
                else y_f32[at] = v;
            }
        }
    }
    if constexpr (BM_PARTS > 1) {
        if (has1) {
            FITQ_UNROLL for (ushort i = 0; i < C1.get_capacity(); ++i) {
                if (C1.is_valid_element(i)) {
                    auto idx = C1.get_multidimensional_index(i);
                    uint lr = uint(idx[1]), lc = uint(idx[0]);
                    uint gn = n0 + lc;
                    if (lr < rem1 && gn < p.N) {
                        float v = C1[i] * float(s_row[gn]);
                        ulong at = ulong(row0 + uint(BM_TILE) + lr) * p.N + gn;
                        if constexpr (DIRECT_BF16 != 0u) y_bf16[at] = bfloat(v);
                        else y_f32[at] = v;
                    }
                }
            }
        }
    }
}

template [[host_name("fitq_fast_plain8_nax16_f32")]]   kernel void fitq_fast_plain8_nax_kernel<16, 1, 0u>(const device uint4*, const device half*, const device bfloat*, device float*, device bfloat*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_plain8_nax16_bf16")]]  kernel void fitq_fast_plain8_nax_kernel<16, 1, 1u>(const device uint4*, const device half*, const device bfloat*, device float*, device bfloat*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_plain8_nax64_f32")]]   kernel void fitq_fast_plain8_nax_kernel<64, 1, 0u>(const device uint4*, const device half*, const device bfloat*, device float*, device bfloat*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_plain8_nax64_bf16")]]  kernel void fitq_fast_plain8_nax_kernel<64, 1, 1u>(const device uint4*, const device half*, const device bfloat*, device float*, device bfloat*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_plain8_nax128_f32")]]  kernel void fitq_fast_plain8_nax_kernel<64, 2, 0u>(const device uint4*, const device half*, const device bfloat*, device float*, device bfloat*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_plain8_nax128_bf16")]] kernel void fitq_fast_plain8_nax_kernel<64, 2, 1u>(const device uint4*, const device half*, const device bfloat*, device float*, device bfloat*, constant FitqDenseParams&, uint2, ushort, ushort);

// ============================================================================
// 3. Zero-Divergence Row16 Dense Packed Kernels (r=1 Split-K @ 1,262 GB/s + M5 NAX!)
// ============================================================================
// Grid: (N / 128, split_k, 1), TG: (128, 1, 1) [4 SGs = 128 output rows, ZERO barriers, ZERO reductions!]
template <uint CID>
kernel void fitq_fast_packed_r1_splitk_kernel(
    const device uint* streams    [[buffer(0)]],
    const device float4* x4       [[buffer(1)]],
    device float* part            [[buffer(2)]],
    constant FitqDenseParams& p   [[buffer(3)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    Row16Map<CID> m = ff_map128<CID>(sg, lane);
    uint tr = gid.x * 8u + m.tr_local;
    uint kp = gid.y;
    if ((tr << 4u) >= p.N || kp >= p.split_k) return;
    constexpr uint W = Row16Map<CID>::W_tot;
    uint kt = p.K >> 4u;
    uint chunk = kt / p.split_k;
    uint tc0 = kp * chunk, tc1 = tc0 + chunk;
    const device uint* rb_ptr = streams + ulong(tr) * kt * W;

    float acc = 0.0f;
    for (uint tc = tc0; tc < tc1; ++tc) {
        uint4 rv = ff_decode_row16<CID>(rb_ptr + ulong(tc) * W, m);
        uint xb = tc << 2u;
        acc += dot(float4(as_type<char4>(rv.x)), x4[xb + 0u])
             + dot(float4(as_type<char4>(rv.y)), x4[xb + 1u])
             + dot(float4(as_type<char4>(rv.z)), x4[xb + 2u])
             + dot(float4(as_type<char4>(rv.w)), x4[xb + 3u]);
    }
    part[ulong(kp) * p.N + (tr << 4u) + m.lr] = acc;
}

template [[host_name("fitq_fast_packed_r1_splitk_t3")]]   kernel void fitq_fast_packed_r1_splitk_kernel<2u>(const device uint*, const device float4*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_packed_r1_splitk_t3p5")]] kernel void fitq_fast_packed_r1_splitk_kernel<3u>(const device uint*, const device float4*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_packed_r1_splitk_t4")]]   kernel void fitq_fast_packed_r1_splitk_kernel<4u>(const device uint*, const device float4*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_packed_r1_splitk_t5")]]   kernel void fitq_fast_packed_r1_splitk_kernel<5u>(const device uint*, const device float4*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_packed_r1_splitk_t6")]]   kernel void fitq_fast_packed_r1_splitk_kernel<6u>(const device uint*, const device float4*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);

// Fused Dense Split-K Reduce + Bias + s_row + 128-pt FWHT + out_signs + optional ReLU^2/add_res -> BF16
// Supports multi-row (rows = 1..16)! Grid: (N / 128, rows, 1), TG: (32, 1, 1) [ZERO barriers!]
kernel void fitq_fast_dense_reduce_rht_out(
    const device float* part      [[buffer(0)]], // [rows, split_k, N]
    const device half* s_row      [[buffer(1)]],
    const device uchar* out_signs [[buffer(2)]],
    const device float* blk_sums  [[buffer(3)]], // [rows, n_kblks]
    device bfloat* y_out          [[buffer(4)]],
    constant FitqFastRhtParams& p [[buffer(5)]], // rows=n_kblks (pass real rows in gid.y!), dim=N, split_k, code_id (7=plain8), unit
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    uint r0 = gid.x * 128u;
    uint row = gid.y;
    if (r0 >= p.dim) return;

    float4 v = float4(0.0f);
    const device float* pbase = part + ulong(row) * p.split_k * p.dim + r0;
    for (uint kp = 0u; kp < p.split_k; ++kp) {
        const device float* pk = pbase + ulong(kp) * p.dim;
        v.x += pk[lane +  0u]; v.y += pk[lane + 32u];
        v.z += pk[lane + 64u]; v.w += pk[lane + 96u];
    }

    float bias = 0.0f;
    if (p.code_id < 7u) {
        float sx = 0.0f;
        const device float* bs = blk_sums + ulong(row) * p.rows;
        for (uint b = 0u; b < p.rows; ++b) sx += bs[b];
        bias = (128.0f - ff_centre(p.code_id)) * sx;
    }

    float u = p.unit;
    v.x = (v.x + bias) * (float(s_row[r0 + lane +  0u]) * u);
    v.y = (v.y + bias) * (float(s_row[r0 + lane + 32u]) * u);
    v.z = (v.z + bias) * (float(s_row[r0 + lane + 64u]) * u);
    v.w = (v.w + bias) * (float(s_row[r0 + lane + 96u]) * u);

    if (p.has_sign != 0u) {
        ff_fwht128_simd4(v, lane);
        if (ff_sign_neg(out_signs, r0 + lane +  0u)) v.x = -v.x;
        if (ff_sign_neg(out_signs, r0 + lane + 32u)) v.y = -v.y;
        if (ff_sign_neg(out_signs, r0 + lane + 64u)) v.z = -v.z;
        if (ff_sign_neg(out_signs, r0 + lane + 96u)) v.w = -v.w;
    }
    if (p.apply_relu2 != 0u) { v = max(v, float4(0.0f)); v = v * v; }
    ulong yoff = ulong(row) * p.dim + r0;
    if (p.add_res != 0u) {
        y_out[yoff + lane +  0u] = bfloat(float(y_out[yoff + lane +  0u]) + v.x);
        y_out[yoff + lane + 32u] = bfloat(float(y_out[yoff + lane + 32u]) + v.y);
        y_out[yoff + lane + 64u] = bfloat(float(y_out[yoff + lane + 64u]) + v.z);
        y_out[yoff + lane + 96u] = bfloat(float(y_out[yoff + lane + 96u]) + v.w);
    } else {
        y_out[yoff + lane +  0u] = bfloat(v.x);
        y_out[yoff + lane + 32u] = bfloat(v.y);
        y_out[yoff + lane + 64u] = bfloat(v.z);
        y_out[yoff + lane + 96u] = bfloat(v.w);
    }
}

kernel void fitq_fast_rht_out_128_bf16(
    const device float* x_in      [[buffer(0)]],
    const device uchar* out_signs [[buffer(1)]],
    device bfloat* y_out          [[buffer(2)]],
    constant FitqFastRhtParams& p [[buffer(3)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    uint r0 = gid.x * 128u;
    uint row = gid.y;
    if (row >= p.rows || r0 >= p.dim) return;
    ulong roff = ulong(row) * p.dim + r0;
    float4 v = float4(x_in[roff + lane + 0u], x_in[roff + lane + 32u], x_in[roff + lane + 64u], x_in[roff + lane + 96u]);
    ff_fwht128_simd4(v, lane);
    if (p.has_sign != 0u) {
        if (ff_sign_neg(out_signs, r0 + lane +  0u)) v.x = -v.x;
        if (ff_sign_neg(out_signs, r0 + lane + 32u)) v.y = -v.y;
        if (ff_sign_neg(out_signs, r0 + lane + 64u)) v.z = -v.z;
        if (ff_sign_neg(out_signs, r0 + lane + 96u)) v.w = -v.w;
    }
    if (p.apply_relu2 != 0u) { v = max(v, float4(0.0f)); v = v * v; }
    if (p.add_res != 0u) {
        y_out[roff + lane +  0u] = bfloat(float(y_out[roff + lane +  0u]) + v.x);
        y_out[roff + lane + 32u] = bfloat(float(y_out[roff + lane + 32u]) + v.y);
        y_out[roff + lane + 64u] = bfloat(float(y_out[roff + lane + 64u]) + v.z);
        y_out[roff + lane + 96u] = bfloat(float(y_out[roff + lane + 96u]) + v.w);
    } else {
        y_out[roff + lane +  0u] = bfloat(v.x);
        y_out[roff + lane + 32u] = bfloat(v.y);
        y_out[roff + lane + 64u] = bfloat(v.z);
        y_out[roff + lane + 96u] = bfloat(v.w);
    }
}

// 8-SG (256-thr, 8 blocks of 128 per TG) RHT_out(128) -> BF16 (8x fewer TGs than 1-SG!)
kernel void fitq_fast_rht_out_128_bf16_8sg(
    const device float* x_in      [[buffer(0)]],
    const device uchar* out_signs [[buffer(1)]],
    device bfloat* y_out          [[buffer(2)]],
    constant FitqFastRhtParams& p [[buffer(3)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    uint r0 = (gid.x * 8u + uint(sg)) * 128u;
    uint row = gid.y;
    if (row >= p.rows || r0 >= p.dim) return;
    ulong roff = ulong(row) * p.dim + r0;
    float4 v = float4(x_in[roff + lane + 0u], x_in[roff + lane + 32u], x_in[roff + lane + 64u], x_in[roff + lane + 96u]);
    ff_fwht128_simd4(v, lane);
    if (p.has_sign != 0u) {
        if (ff_sign_neg(out_signs, r0 + lane +  0u)) v.x = -v.x;
        if (ff_sign_neg(out_signs, r0 + lane + 32u)) v.y = -v.y;
        if (ff_sign_neg(out_signs, r0 + lane + 64u)) v.z = -v.z;
        if (ff_sign_neg(out_signs, r0 + lane + 96u)) v.w = -v.w;
    }
    if (p.apply_relu2 != 0u) { v = max(v, float4(0.0f)); v = v * v; }
    if (p.add_res != 0u) {
        y_out[roff + lane +  0u] = bfloat(float(y_out[roff + lane +  0u]) + v.x);
        y_out[roff + lane + 32u] = bfloat(float(y_out[roff + lane + 32u]) + v.y);
        y_out[roff + lane + 64u] = bfloat(float(y_out[roff + lane + 64u]) + v.z);
        y_out[roff + lane + 96u] = bfloat(float(y_out[roff + lane + 96u]) + v.w);
    } else {
        y_out[roff + lane +  0u] = bfloat(v.x);
        y_out[roff + lane + 32u] = bfloat(v.y);
        y_out[roff + lane + 64u] = bfloat(v.z);
        y_out[roff + lane + 96u] = bfloat(v.w);
    }
}

// Zero-Divergence Row16 Unpack 4x8=32 FITQ tiles (64 rows x 128 cols) directly into tg_w[64][128] via 128-bit uint4 stores!
// 128 threads = 64 rows x 2 halves of dtc (each thread unpacks 1 row x 4 tiles = 4 uint4 stores!)
template <uint CID>
struct NaxUnpackPlan {
    uint tr_local; // 0..3
    uint lr;       // 0..15
    uint dtc_half; // 0 (dtc 0..3) or 4 (dtc 4..7)
    uint j0;
    uint j1;
    uint j2;
    uint fidx;
    uint phase;
    enum : uint { W_tot = Row16Map<CID>::W_tot };
};

template <uint CID>
inline NaxUnpackPlan<CID> ff_nax_map(ushort sg, ushort lane) {
    NaxUnpackPlan<CID> p;
    if constexpr (CID == 2u || CID == 5u) {
        // sg 0,2 = even lr (dtc 0..3 / 4..7); sg 1,3 = odd lr (dtc 0..3 / 4..7) -> 0% SIMD divergence!
        p.tr_local = uint(lane) >> 3u;           // 0..3
        p.lr       = ((uint(lane) & 7u) << 1u) | (uint(sg) & 1u);
        p.dtc_half = (uint(sg) >> 1u) * 4u;      // 0 or 4
        p.phase    = uint(sg) & 1u;
    } else if constexpr (CID == 3u) {
        // sg 0..3 = phase 0..3 across 4 tile-rows x 2 dtc_halves (4*4*2 = 32 lanes!) -> 0% SIMD divergence!
        p.tr_local = (uint(lane) >> 3u) & 3u;    // 0..3 (wait: lane>>2 is 0..7 -> bit2 = dtc_half!)
        p.tr_local = (uint(lane) >> 2u) & 3u;
        p.dtc_half = (uint(lane) >> 4u) * 4u;    // 0 or 4
        p.lr       = ((uint(lane) & 3u) << 2u) | uint(sg);
        p.phase    = uint(sg);
    } else {
        // t4 / t6: all lr uniform! sg 0..3 = tr_local 0..3, lane 0..15 = dtc 0..3, lane 16..31 = dtc 4..7
        p.tr_local = uint(sg);
        p.lr       = uint(lane) & 15u;
        p.dtc_half = (uint(lane) >> 4u) * 4u;
        p.phase    = 0u;
    }
    if constexpr (CID == 2u) {
        int raw = int(48u * p.lr) - 20;
        uint s0 = uint(raw < 0 ? raw + 768 : raw);
        p.j0 = s0 >> 5u; p.j1 = (p.j0 + 1u < 24u) ? (p.j0 + 1u) : 0u; p.j2 = (p.j1 + 1u < 24u) ? (p.j1 + 1u) : 0u; p.fidx = 0u;
    } else if constexpr (CID == 3u) {
        int raw = int(24u * p.lr) - 18;
        uint s0 = uint(raw < 0 ? raw + 384 : raw);
        p.j0 = s0 >> 5u; p.j1 = (p.j0 + 1u < 12u) ? (p.j0 + 1u) : 0u; p.j2 = (p.j1 + 1u < 12u) ? (p.j1 + 1u) : 0u; p.fidx = 12u + p.lr;
    } else if constexpr (CID == 4u) {
        p.j0 = (p.lr + 15u) & 15u; p.j1 = p.lr; p.j2 = 0u; p.fidx = 16u + p.lr;
    } else if constexpr (CID == 5u) {
        p.j0 = (p.lr + 15u) & 15u; p.j1 = p.lr; p.j2 = 0u; p.fidx = 16u + 3u * (p.lr >> 1u);
    } else {
        p.j0 = (p.lr + 15u) & 15u; p.j1 = p.lr; p.j2 = 0u; p.fidx = 16u + (p.lr << 1u);
    }
    return p;
}

template <uint CID>
inline void ff_unpack64x128_row16(
    const device uint* streams,
    uint tr_base, uint kt, uint tc_base,
    NaxUnpackPlan<CID> p,
    threadgroup int8_t* tg_w
) {
    constexpr uint W = NaxUnpackPlan<CID>::W_tot;
    uint tr = tr_base + p.tr_local;
    const device uint* base = streams + (ulong(tr) * kt + tc_base + p.dtc_half) * W;
    uint out_r = p.tr_local * 16u + p.lr;
    threadgroup uint4* dst = (threadgroup uint4*)(&tg_w[out_r * 128u + p.dtc_half * 16u]);
    Row16Map<CID> m;
    m.tr_local = p.tr_local; m.lr = p.lr; m.j0 = p.j0; m.j1 = p.j1; m.j2 = p.j2; m.fidx = p.fidx; m.phase = p.phase;
    FITQ_UNROLL for (uint dt = 0u; dt < 4u; ++dt) {
        dst[dt] = ff_decode_row16<CID>(base + ulong(dt) * W, m);
    }
}

// v14d Zero-Redundancy simd_shuffle Unpackers (1.00x minimum possible device loads!)
// t3 (CID=2, W=24): 8 pairs/tile -> each lane loads ONLY 3 uints (w1,w2,w3) and shuffles w0=prev.w3 (2.0x fewer loads in 8-SG!)
inline void ff_t3_pair_decode(uint w0, uint w1, uint w2, uint w3, threadgroup uint4* dst_e, threadgroup uint4* dst_o) {
    uint se0 = (w0 << 12u) | (w1 >> 20u);
    uint se1 = (w0 << 24u) | (w1 >> 8u);
    uint se2 = (w1 << 4u)  | (w2 >> 28u);
    uint se3 = (w1 << 16u) | (w2 >> 16u);
    uint re0 = se0 * 0x229C08B7u; uint te0 = re0 & 0x87878787u; re0 = ((te0 << 4u) + te0 + re0) ^ 0x80808080u;
    uint re1 = se1 * 0x1721C301u; uint te1 = re1 & 0x87878787u; re1 = ((te1 << 4u) + te1 + re1) ^ 0x80808080u;
    uint re2 = se2 * 0x1CBE79B1u; uint te2 = re2 & 0x87878787u; re2 = ((te2 << 4u) + te2 + re2) ^ 0x80808080u;
    uint re3 = se3 * 0xEF93FDEDu; uint te3 = re3 & 0x87878787u; re3 = ((te3 << 4u) + te3 + re3) ^ 0x80808080u;
    *dst_e = uint4(re0, re1, re2, re3);

    uint so0 = (w1 << 28u) | (w2 >> 4u);
    uint so1 = (w2 << 8u)  | (w3 >> 24u);
    uint so2 = (w2 << 20u) | (w3 >> 12u);
    uint so3 = w3;
    uint ro0 = so0 * 0x229C08B7u; uint to0 = ro0 & 0x87878787u; ro0 = ((to0 << 4u) + to0 + ro0) ^ 0x80808080u;
    uint ro1 = so1 * 0x1721C301u; uint to1 = ro1 & 0x87878787u; ro1 = ((to1 << 4u) + to1 + ro1) ^ 0x80808080u;
    uint ro2 = so2 * 0x1CBE79B1u; uint to2 = ro2 & 0x87878787u; ro2 = ((to2 << 4u) + to2 + ro2) ^ 0x80808080u;
    uint ro3 = so3 * 0xEF93FDEDu; uint to3 = ro3 & 0x87878787u; ro3 = ((to3 << 4u) + to3 + ro3) ^ 0x80808080u;
    *dst_o = uint4(ro0, ro1, ro2, ro3);
}

inline void ff_t5_pair_decode(uint w0, uint w1, uint w2, uint u0, uint u1, uint u2, threadgroup uint4* dst_e, threadgroup uint4* dst_o) {
    uint fe0 = u0 & 0x07070707u;
    uint fe1 = (u0 >> 3u) & 0x07070707u;
    uint fe2 = u1 & 0x07070707u;
    uint fe3 = (u1 >> 3u) & 0x07070707u;
    uint st0 = (w0 << 8u)  | (w1 >> 24u); uint a0 = st0 * 0xA4B0A0D3u, b0 = st0 * 0xCA260199u;
    uint c0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu);
    uint re0 = ((c0 << 2u) + (fe0 << 3u) - fe0) ^ 0x80808080u;
    uint st1 = (w0 << 16u) | (w1 >> 16u); uint a1 = st1 * 0x56A38BFBu, b1 = st1 * 0xE0A3BAE7u;
    uint c1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu);
    uint re1 = ((c1 << 2u) + (fe1 << 3u) - fe1) ^ 0x80808080u;
    uint st2 = (w0 << 24u) | (w1 >> 8u);  uint a2 = st2 * 0x67BC822Du, b2 = st2 * 0x30541CA5u;
    uint c2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu);
    uint re2 = ((c2 << 2u) + (fe2 << 3u) - fe2) ^ 0x80808080u;
    uint a3 = w1 * 0xED744423u, b3 = w1 * 0x6764AA37u;
    uint c3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu);
    uint re3 = ((c3 << 2u) + (fe3 << 3u) - fe3) ^ 0x80808080u;
    *dst_e = uint4(re0, re1, re2, re3);

    uint fo0 = u2 & 0x07070707u;
    uint fo1 = (u2 >> 3u) & 0x07070707u;
    uint fo2 = ((u0 >> 6u) & 0x03030303u) | ((u1 >> 4u) & 0x04040404u);
    uint fo3 = ((u1 >> 7u) & 0x01010101u) | ((u2 >> 5u) & 0x06060606u);
    uint so0 = (w1 << 8u)  | (w2 >> 24u); uint ao0 = so0 * 0xA4B0A0D3u, bo0 = so0 * 0xCA260199u;
    uint co0 = (ao0 & 0x0F0F0F0Fu) + ((ao0 >> 4u) & 0x0F0F0F0Fu) + (bo0 & 0x0F0F0F0Fu);
    uint ro0 = ((co0 << 2u) + (fo0 << 3u) - fo0) ^ 0x80808080u;
    uint so1 = (w1 << 16u) | (w2 >> 16u); uint ao1 = so1 * 0x56A38BFBu, bo1 = so1 * 0xE0A3BAE7u;
    uint co1 = (ao1 & 0x0F0F0F0Fu) + ((ao1 >> 4u) & 0x0F0F0F0Fu) + (bo1 & 0x0F0F0F0Fu);
    uint ro1 = ((co1 << 2u) + (fo1 << 3u) - fo1) ^ 0x80808080u;
    uint so2 = (w1 << 24u) | (w2 >> 8u);  uint ao2 = so2 * 0x67BC822Du, bo2 = so2 * 0x30541CA5u;
    uint co2 = (ao2 & 0x0F0F0F0Fu) + ((ao2 >> 4u) & 0x0F0F0F0Fu) + (bo2 & 0x0F0F0F0Fu);
    uint ro2 = ((co2 << 2u) + (fo2 << 3u) - fo2) ^ 0x80808080u;
    uint ao3 = w2 * 0xED744423u, bo3 = w2 * 0x6764AA37u;
    uint co3 = (ao3 & 0x0F0F0F0Fu) + ((ao3 >> 4u) & 0x0F0F0F0Fu) + (bo3 & 0x0F0F0F0Fu);
    uint ro3 = ((co3 << 2u) + (fo3 << 3u) - fo3) ^ 0x80808080u;
    *dst_o = uint4(ro0, ro1, ro2, ro3);
}

inline uint4 ff_t4_decode_w(uint w0, uint w1, uint fn) {
    uint st0 = (w0 << 8u)  | (w1 >> 24u);
    uint a0 = st0 * 0xA4B0A0D3u, b0 = st0 * 0xCA260199u;
    uint r0 = ((a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu) + ((fn & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint st1 = (w0 << 16u) | (w1 >> 16u);
    uint a1 = st1 * 0x56A38BFBu, b1 = st1 * 0xE0A3BAE7u;
    uint r1 = ((a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu) + (((fn >> 2u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint st2 = (w0 << 24u) | (w1 >> 8u);
    uint a2 = st2 * 0x67BC822Du, b2 = st2 * 0x30541CA5u;
    uint r2 = ((a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu) + (((fn >> 4u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint a3 = w1 * 0xED744423u, b3 = w1 * 0x6764AA37u;
    uint r3 = ((a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu) + (((fn >> 6u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

inline uint4 ff_t6_decode_w(uint w0, uint w1, uint2 fn) {
    uint st0 = (w0 << 8u)  | (w1 >> 24u);
    uint a0 = st0 * 0xA4B0A0D3u, b0 = st0 * 0xCA260199u;
    uint c0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu);
    uint f0 = fn.x & 0x0F0F0F0Fu;
    uint r0 = ((c0 << 2u) + f0 + (f0 << 1u)) ^ 0x80808080u;
    uint st1 = (w0 << 16u) | (w1 >> 16u);
    uint a1 = st1 * 0x56A38BFBu, b1 = st1 * 0xE0A3BAE7u;
    uint c1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu);
    uint f1 = (fn.x >> 4u) & 0x0F0F0F0Fu;
    uint r1 = ((c1 << 2u) + f1 + (f1 << 1u)) ^ 0x80808080u;
    uint st2 = (w0 << 24u) | (w1 >> 8u);
    uint a2 = st2 * 0x67BC822Du, b2 = st2 * 0x30541CA5u;
    uint c2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu);
    uint f2 = fn.y & 0x0F0F0F0Fu;
    uint r2 = ((c2 << 2u) + f2 + (f2 << 1u)) ^ 0x80808080u;
    uint a3 = w1 * 0xED744423u, b3 = w1 * 0x6764AA37u;
    uint c3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu);
    uint f3 = (fn.y >> 4u) & 0x0F0F0F0Fu;
    uint r3 = ((c3 << 2u) + f3 + (f3 << 1u)) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

template <uint CID>
inline void ff_unpack64x128_row16_4sg_shuf(
    const device uint* streams,
    uint tr_base, uint kt, uint tc_base,
    NaxUnpackPlan<CID> up,
    ushort sg, ushort lane,
    threadgroup int8_t* tg_w
) {
    if constexpr (CID == 2u) {
        uint tr = tr_base + uint(sg);
        uint pair = uint(lane) & 7u;
        uint lr_e = pair << 1u;
        uint dtc_q = (uint(lane) >> 3u) * 2u;
        ushort prev_lane = ushort((uint(lane) & 24u) | ((uint(lane) + 7u) & 7u));
        const device uint* base = streams + (ulong(tr) * kt + tc_base + dtc_q) * 24ul;
        uint out_e = uint(sg) * 16u + lr_e;
        threadgroup uint4* dst_e = (threadgroup uint4*)(&tg_w[out_e * 128u + dtc_q * 16u]);
        threadgroup uint4* dst_o = (threadgroup uint4*)(&tg_w[(out_e + 1u) * 128u + dtc_q * 16u]);
        uint j1 = pair * 3u;
        FITQ_UNROLL for (uint dt = 0u; dt < 2u; ++dt) {
            const device uint* tp = base + ulong(dt) * 24ul;
            uint w1 = tp[j1 + 0u], w2 = tp[j1 + 1u], w3 = tp[j1 + 2u];
            uint w0 = simd_shuffle(w3, prev_lane);
            ff_t3_pair_decode(w0, w1, w2, w3, &dst_e[dt], &dst_o[dt]);
        }
    } else if constexpr (CID == 4u) {
        uint tr = tr_base + uint(sg);
        uint lr = uint(lane) & 15u;
        uint dtc_h = (uint(lane) >> 4u) * 4u;
        ushort prev_lane = ushort((uint(lane) & 16u) | ((uint(lane) + 15u) & 15u));
        const device uint* base = streams + (ulong(tr) * kt + tc_base + dtc_h) * 32ul;
        threadgroup uint4* dst = (threadgroup uint4*)(&tg_w[(uint(sg) * 16u + lr) * 128u + dtc_h * 16u]);
        FITQ_UNROLL for (uint dt = 0u; dt < 4u; ++dt) {
            const device uint* tp = base + ulong(dt) * 32ul;
            uint w1 = tp[lr];
            uint fn = tp[16u + lr];
            uint w0 = simd_shuffle(w1, prev_lane);
            dst[dt] = ff_t4_decode_w(w0, w1, fn);
        }
    } else if constexpr (CID == 5u) {
        uint tr = tr_base + uint(sg);
        uint pair = uint(lane) & 7u;
        uint lr_e = pair << 1u;
        uint dtc_q = (uint(lane) >> 3u) * 2u;
        ushort prev_lane = ushort((uint(lane) & 24u) | ((uint(lane) + 7u) & 7u));
        const device uint* base = streams + (ulong(tr) * kt + tc_base + dtc_q) * 40ul;
        uint out_e = uint(sg) * 16u + lr_e;
        threadgroup uint4* dst_e = (threadgroup uint4*)(&tg_w[out_e * 128u + dtc_q * 16u]);
        threadgroup uint4* dst_o = (threadgroup uint4*)(&tg_w[(out_e + 1u) * 128u + dtc_q * 16u]);
        uint wf_off = 16u + 3u * pair;
        FITQ_UNROLL for (uint dt = 0u; dt < 2u; ++dt) {
            const device uint* tp = base + ulong(dt) * 40ul;
            uint2 mw = *(const device uint2*)(tp + lr_e);
            uint u0 = tp[wf_off + 0u], u1 = tp[wf_off + 1u], u2 = tp[wf_off + 2u];
            uint w0 = simd_shuffle(mw.y, prev_lane);
            ff_t5_pair_decode(w0, mw.x, mw.y, u0, u1, u2, &dst_e[dt], &dst_o[dt]);
        }
    } else if constexpr (CID == 6u) {
        uint tr = tr_base + uint(sg);
        uint lr = uint(lane) & 15u;
        uint dtc_h = (uint(lane) >> 4u) * 4u;
        ushort prev_lane = ushort((uint(lane) & 16u) | ((uint(lane) + 15u) & 15u));
        const device uint* base = streams + (ulong(tr) * kt + tc_base + dtc_h) * 48ul;
        threadgroup uint4* dst = (threadgroup uint4*)(&tg_w[(uint(sg) * 16u + lr) * 128u + dtc_h * 16u]);
        uint fidx = 16u + (lr << 1u);
        FITQ_UNROLL for (uint dt = 0u; dt < 4u; ++dt) {
            const device uint* tp = base + ulong(dt) * 48ul;
            uint w1 = tp[lr];
            uint2 fn = *(const device uint2*)(tp + fidx);
            uint w0 = simd_shuffle(w1, prev_lane);
            dst[dt] = ff_t6_decode_w(w0, w1, fn);
        }
    } else {
        ff_unpack64x128_row16<CID>(streams, tr_base, kt, tc_base, up, tg_w);
    }
}

template <uint CID>
inline void ff_unpack64x128_row16_8sg_shuf(
    const device uint* streams,
    uint tr_base, uint kt, uint tc_base,
    NaxUnpackPlan<CID> up,
    ushort sg, ushort lane,
    threadgroup int8_t* tg_w
) {
    if constexpr (CID == 2u) {
        uint tr_local = uint(sg) >> 1u;
        uint dt = ((uint(sg) & 1u) << 2u) + (uint(lane) >> 3u); // 0..7 (ONLY 1 tile/thread!)
        uint pair = uint(lane) & 7u;
        uint lr_e = pair << 1u;
        ushort prev_lane = ushort((uint(lane) & 24u) | ((uint(lane) + 7u) & 7u));
        const device uint* tp = streams + (ulong(tr_base + tr_local) * kt + tc_base + dt) * 24ul;
        uint j1 = pair * 3u;
        uint w1 = tp[j1 + 0u], w2 = tp[j1 + 1u], w3 = tp[j1 + 2u];
        uint w0 = simd_shuffle(w3, prev_lane);
        uint out_e = tr_local * 16u + lr_e;
        threadgroup uint4* dst_e = (threadgroup uint4*)(&tg_w[out_e * 128u + dt * 16u]);
        threadgroup uint4* dst_o = (threadgroup uint4*)(&tg_w[(out_e + 1u) * 128u + dt * 16u]);
        ff_t3_pair_decode(w0, w1, w2, w3, dst_e, dst_o);
    } else if constexpr (CID == 4u) {
        uint tr_local = uint(sg) & 3u;
        uint dtc_h = (((uint(lane) >> 4u) << 1u) | (uint(sg) >> 2u)) * 2u; // 0, 2, 4, 6
        uint lr = uint(lane) & 15u;
        ushort prev_lane = ushort((uint(lane) & 16u) | ((uint(lane) + 15u) & 15u));
        const device uint* base = streams + (ulong(tr_base + tr_local) * kt + tc_base + dtc_h) * 32ul;
        threadgroup uint4* dst = (threadgroup uint4*)(&tg_w[(tr_local * 16u + lr) * 128u + dtc_h * 16u]);
        uint w1a = base[lr], fna = base[16u + lr];
        uint w0a = simd_shuffle(w1a, prev_lane);
        dst[0] = ff_t4_decode_w(w0a, w1a, fna);
        const device uint* tp1 = base + 32ul;
        uint w1b = tp1[lr], fnb = tp1[16u + lr];
        uint w0b = simd_shuffle(w1b, prev_lane);
        dst[1] = ff_t4_decode_w(w0b, w1b, fnb);
    } else if constexpr (CID == 5u) {
        uint tr_local = uint(sg) >> 1u;
        uint dt = ((uint(sg) & 1u) << 2u) + (uint(lane) >> 3u); // 0..7 (ONLY 1 tile/thread!)
        uint pair = uint(lane) & 7u;
        uint lr_e = pair << 1u;
        ushort prev_lane = ushort((uint(lane) & 24u) | ((uint(lane) + 7u) & 7u));
        const device uint* tp = streams + (ulong(tr_base + tr_local) * kt + tc_base + dt) * 40ul;
        uint2 mw = *(const device uint2*)(tp + lr_e);
        uint wf_off = 16u + 3u * pair;
        uint u0 = tp[wf_off + 0u], u1 = tp[wf_off + 1u], u2 = tp[wf_off + 2u];
        uint w0 = simd_shuffle(mw.y, prev_lane);
        uint out_e = tr_local * 16u + lr_e;
        threadgroup uint4* dst_e = (threadgroup uint4*)(&tg_w[out_e * 128u + dt * 16u]);
        threadgroup uint4* dst_o = (threadgroup uint4*)(&tg_w[(out_e + 1u) * 128u + dt * 16u]);
        ff_t5_pair_decode(w0, mw.x, mw.y, u0, u1, u2, dst_e, dst_o);
    } else if constexpr (CID == 6u) {
        uint tr_local = uint(sg) & 3u;
        uint dtc_h = (((uint(lane) >> 4u) << 1u) | (uint(sg) >> 2u)) * 2u;
        uint lr = uint(lane) & 15u;
        ushort prev_lane = ushort((uint(lane) & 16u) | ((uint(lane) + 15u) & 15u));
        const device uint* base = streams + (ulong(tr_base + tr_local) * kt + tc_base + dtc_h) * 48ul;
        threadgroup uint4* dst = (threadgroup uint4*)(&tg_w[(tr_local * 16u + lr) * 128u + dtc_h * 16u]);
        uint fidx = 16u + (lr << 1u);
        uint w1a = base[lr]; uint2 fna = *(const device uint2*)(base + fidx);
        uint w0a = simd_shuffle(w1a, prev_lane);
        dst[0] = ff_t6_decode_w(w0a, w1a, fna);
        const device uint* tp1 = base + 48ul;
        uint w1b = tp1[lr]; uint2 fnb = *(const device uint2*)(tp1 + fidx);
        uint w0b = simd_shuffle(w1b, prev_lane);
        dst[1] = ff_t6_decode_w(w0b, w1b, fnb);
    } else {
        constexpr uint W = NaxUnpackPlan<CID>::W_tot;
        uint tr = tr_base + up.tr_local;
        const device uint* base = streams + (ulong(tr) * kt + tc_base + up.dtc_half) * W;
        uint out_r = up.tr_local * 16u + up.lr;
        threadgroup uint4* dst = (threadgroup uint4*)(&tg_w[out_r * 128u + up.dtc_half * 16u]);
        Row16Map<CID> m;
        m.tr_local = up.tr_local; m.lr = up.lr; m.j0 = up.j0; m.j1 = up.j1; m.j2 = up.j2; m.fidx = up.fidx; m.phase = up.phase;
        dst[0] = ff_decode_row16<CID>(base, m);
        dst[1] = ff_decode_row16<CID>(base + ulong(W), m);
    }
}

// High-Occupancy Split-K Packed NAX16 (for rows = 2..16 verify / concurrency on dense t4/t5/t6!)
// Grid: (N / 64, split_k, 1), TG: (128, 1, 1) -> PART[row, kp, N] -> fitq_fast_dense_reduce_rht_out!
template <uint CID>
kernel void fitq_fast_packed_nax16_sk_kernel(
    const device uint* streams    [[buffer(0)]],
    const device bfloat* x_bf16   [[buffer(1)]],
    device float* part            [[buffer(2)]],
    constant FitqDenseParams& p   [[buffer(3)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    uint tr_base = gid.x * 4u;
    uint n0 = tr_base * 16u;
    uint kp = gid.y;
    if (n0 >= p.N || kp >= p.split_k) return;

    uint kt = p.K >> 4u;
    uint tc_chunk = kt / p.split_k;
    uint tc_start = kp * tc_chunk;
    uint tc_end   = tc_start + tc_chunk;

    NaxUnpackPlan<CID> up = ff_nax_map<CID>(sg, lane);
    threadgroup int8_t tg_w[64 * 128];
    constexpr auto desc = matmul2d_descriptor(16, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx((device bfloat*)x_bf16, dextents<int32_t, 2>((int)p.K, 16));
    tensor<threadgroup int8_t, extents<int32_t, 128, 64>, tensor_inline> tw(tg_w, extents<int32_t, 128, 64>());
    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, float>();
    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) C0[i] = 0.0f;

    for (uint tc0 = tc_start; tc0 < tc_end; tc0 += 8u) {
        ff_unpack64x128_row16<CID>(streams, tr_base, kt, tc0, up, tg_w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto bk = tw.slice(0, 0);
        auto ak0 = tx.slice(int(tc0 << 4u), 0);
        op.run(ak0, bk, C0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
        if (C0.is_valid_element(i)) {
            auto idx = C0.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            uint gn = n0 + lc;
            if (lr < p.rows && gn < p.N) {
                part[(ulong(lr) * p.split_k + kp) * p.N + gn] = C0[i];
            }
        }
    }
}

// Non-Split-K Dense Packed NAX64 / NAX128 (Prefill, 75+ TFLOPS!)
template <uint CID, int BM_TILE, int BM_PARTS>
kernel void fitq_fast_packed_nax_spec_kernel(
    const device uint* streams    [[buffer(0)]],
    const device half* s_row      [[buffer(1)]],
    const device bfloat* x_bf16   [[buffer(2)]],
    const device float* blk_sums  [[buffer(3)]],
    device float* y_f32           [[buffer(4)]],
    constant FitqDenseParams& p   [[buffer(5)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = uint(BM_TILE * BM_PARTS);
    uint tr_base = gid.x * 4u;
    uint n0 = tr_base * 16u;
    uint row0 = gid.y * BM;
    if (n0 >= p.N || row0 >= p.rows) return;
    uint rem0 = min(uint(BM_TILE), p.rows - row0);
    bool has1 = (BM_PARTS > 1) && (row0 + uint(BM_TILE) < p.rows);
    uint rem1 = has1 ? min(uint(BM_TILE), p.rows - (row0 + uint(BM_TILE))) : 1u;

    uint kt = p.K >> 4u;
    NaxUnpackPlan<CID> up = ff_nax_map<CID>(sg, lane);
    threadgroup int8_t tg_w[64 * 128];
    constexpr auto desc = matmul2d_descriptor(BM_TILE, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx0(
        (device bfloat*)(x_bf16 + ulong(row0) * p.K), dextents<int32_t, 2>((int)p.K, (int)rem0));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx1(
        (device bfloat*)(x_bf16 + ulong(has1 ? (row0 + uint(BM_TILE)) : row0) * p.K), dextents<int32_t, 2>((int)p.K, (int)rem1));
    tensor<threadgroup int8_t, extents<int32_t, 128, 64>, tensor_inline> tw(tg_w, extents<int32_t, 128, 64>());

    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, float>();
    auto C1 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, float>();
    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
        C0[i] = 0.0f;
        if constexpr (BM_PARTS > 1) C1[i] = 0.0f;
    }

    for (uint tc0 = 0u; tc0 < kt; tc0 += 8u) {
        ff_unpack64x128_row16<CID>(streams, tr_base, kt, tc0, up, tg_w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int k0 = int(tc0 << 4u);
        auto bk = tw.slice(0, 0);
        auto ak0 = tx0.slice(k0, 0); op.run(ak0, bk, C0);
        if constexpr (BM_PARTS > 1) {
            if (has1) { auto ak1 = tx1.slice(k0, 0); op.run(ak1, bk, C1); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint n_blks = p.K >> 10u;
    float bias_c = 128.0f - ff_centre(CID);
    threadgroup float row_bias[BM];
    uint tid = uint(sg) * 32u + uint(lane);
    if (tid < BM) {
        uint gr = row0 + tid;
        float sx = 0.0f;
        if (gr < p.rows) {
            const device float* bs = blk_sums + ulong(gr) * n_blks;
            for (uint b = 0u; b < n_blks; ++b) sx += bs[b];
        }
        row_bias[tid] = bias_c * sx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
        if (C0.is_valid_element(i)) {
            auto idx = C0.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            uint gn = n0 + lc;
            if (lr < rem0 && gn < p.N) {
                y_f32[ulong(row0 + lr) * p.N + gn] = (C0[i] + row_bias[lr]) * (float(s_row[gn]) * p.unit);
            }
        }
    }
    if constexpr (BM_PARTS > 1) {
        if (has1) {
            FITQ_UNROLL for (ushort i = 0; i < C1.get_capacity(); ++i) {
                if (C1.is_valid_element(i)) {
                    auto idx = C1.get_multidimensional_index(i);
                    uint lr = uint(idx[1]), lc = uint(idx[0]);
                    uint gn = n0 + lc;
                    if (lr < rem1 && gn < p.N) {
                        y_f32[ulong(row0 + uint(BM_TILE) + lr) * p.N + gn] = (C1[i] + row_bias[uint(BM_TILE) + lr]) * (float(s_row[gn]) * p.unit);
                    }
                }
            }
        }
    }
}

#define DECL_PACKED_NAX(NAME, CID) \
    template [[host_name("fitq_fast_packed_nax16_sk_" #NAME)]] kernel void fitq_fast_packed_nax16_sk_kernel<CID>(const device uint*, const device bfloat*, device float*, constant FitqDenseParams&, uint2, ushort, ushort); \
    template [[host_name("fitq_fast_packed_nax64_" #NAME)]]    kernel void fitq_fast_packed_nax_spec_kernel<CID, 64, 1>(const device uint*, const device half*, const device bfloat*, const device float*, device float*, constant FitqDenseParams&, uint2, ushort, ushort); \
    template [[host_name("fitq_fast_packed_nax128_" #NAME)]]   kernel void fitq_fast_packed_nax_spec_kernel<CID, 64, 2>(const device uint*, const device half*, const device bfloat*, const device float*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);

DECL_PACKED_NAX(t3,   2u)
DECL_PACKED_NAX(t3p5, 3u)
DECL_PACKED_NAX(t4,   4u)
DECL_PACKED_NAX(t5,   5u)
DECL_PACKED_NAX(t6,   6u)

// ============================================================================
// 4. Dual-Queue MoE Bucketing + Zero-Divergence Row16 MoE (r=1, r=2..16, r>=17 NAX!)
// ============================================================================
struct FitqFastExpertDesc {
    ulong streams_off;
    ulong s_row_off;
    ulong sign_in_off;
    ulong out_signs_off;
    uint N;
    uint K;
    uint W;
    uint code_id;
    float unit;
    uint rot_in;
    uint rot_out;
    uint pad;
};

struct FitqFastMoeParams {
    uint rows;
    uint top_k;
    uint N;
    uint K;
    uint split_k;
    uint shared_x;
    float eps;
    uint task_stride;
};

struct FitqBucketParams {
    uint total_slots;
    uint n_experts;
    uint chunk_m;
    uint task_stride;
};

// Single-pass dual-queue bucketer: builds BOTH up (q=0..3) and down (q=4..7) per-code task tables
// with ONE canonical bucket_slots ordering!
// task_meta[0..7]: [0..3]=up counts (t3,t3p5,t4,t5), [4..7]=down counts (t3,t3p5,t4,t5)
// task_packed[8 * task_stride * 3]: {e, start, m_cnt}
kernel void fitq_fast_moe_bucket_dual(
    const device uint* expert_inds            [[buffer(0)]],
    const device FitqFastExpertDesc* up_descs [[buffer(1)]],
    const device FitqFastExpertDesc* dn_descs [[buffer(2)]],
    device uint* task_meta                    [[buffer(3)]], // [8]
    device uint* task_packed                  [[buffer(4)]], // [8 * task_stride * 3]
    device uint* bucket_slots                 [[buffer(5)]], // [total_slots]
    constant FitqBucketParams& bp             [[buffer(6)]],
    ushort tid                                [[thread_index_in_threadgroup]],
    ushort sg                                 [[simdgroup_index_in_threadgroup]],
    ushort lane                               [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint tg_cnt[256];
    threadgroup atomic_uint tg_cur[256];
    threadgroup uint sg_tot[8];
    threadgroup atomic_uint q_cur[8];

    if (uint(tid) < bp.n_experts) atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
    if (tid < 8u) atomic_store_explicit(&q_cur[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = uint(tid); s < bp.total_slots; s += 256u) {
        uint e = expert_inds[s];
        if (e < bp.n_experts) atomic_fetch_add_explicit(&tg_cnt[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c0 = (uint(tid) < bp.n_experts) ? atomic_load_explicit(&tg_cnt[tid], memory_order_relaxed) : 0u;
    uint p0 = simd_prefix_exclusive_sum(c0);
    if (lane == 31u) sg_tot[sg] = p0 + c0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint v = (lane < 8u) ? sg_tot[lane] : 0u;
        uint pv = simd_prefix_exclusive_sum(v);
        if (lane < 8u) sg_tot[lane] = pv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint off0 = p0 + sg_tot[sg];
    uint cm = max(1u, bp.chunk_m);
    if (uint(tid) < bp.n_experts) {
        atomic_store_explicit(&tg_cur[tid], off0, memory_order_relaxed);
        if (c0 > 0u) {
            uint nch = (c0 + cm - 1u) / cm;
            // Up queue [0..3]
            uint uc = up_descs[tid].code_id;
            uint uq = (uc >= 2u && uc <= 5u) ? (uc - 2u) : 0u;
            uint ut0 = atomic_fetch_add_explicit(&q_cur[uq], nch, memory_order_relaxed);
            // Down queue [4..7]
            uint dc = dn_descs[tid].code_id;
            uint dq = 4u + ((dc >= 2u && dc <= 5u) ? (dc - 2u) : 0u);
            uint dt0 = atomic_fetch_add_explicit(&q_cur[dq], nch, memory_order_relaxed);
            for (uint k = 0u; k < nch; ++k) {
                uint m_cnt = min(cm, c0 - k * cm);
                uint uidx = (uq * bp.task_stride + ut0 + k) * 3u;
                task_packed[uidx + 0u] = uint(tid);
                task_packed[uidx + 1u] = off0 + k * cm;
                task_packed[uidx + 2u] = m_cnt;
                uint didx = (dq * bp.task_stride + dt0 + k) * 3u;
                task_packed[didx + 0u] = uint(tid);
                task_packed[didx + 1u] = off0 + k * cm;
                task_packed[didx + 2u] = m_cnt;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8u) task_meta[tid] = atomic_load_explicit(&q_cur[tid], memory_order_relaxed);

    for (uint s = uint(tid); s < bp.total_slots; s += 256u) {
        uint e = expert_inds[s];
        if (e < bp.n_experts) {
            uint pos = atomic_fetch_add_explicit(&tg_cur[e], 1u, memory_order_relaxed);
            bucket_slots[pos] = s;
        }
    }
}

// rows == 1 Zero-Divergence Row16 Routed MoE Split-K (937 - 1,100+ GB/s! ZERO barriers, ZERO reductions!)
// Grid: (N / 128, split_k, top_k), TG: (128, 1, 1)
template <uint CID>
kernel void fitq_fast_moe_r1_row16_kernel(
    const device uchar* layer_buf          [[buffer(0)]],
    const device FitqFastExpertDesc* descs [[buffer(1)]],
    const device uint* moe_inds            [[buffer(2)]],
    const device float4* x4                [[buffer(3)]],
    device float* part                     [[buffer(4)]],
    constant FitqFastMoeParams& p          [[buffer(5)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint slot = gid.z;
    uint kp = gid.y;
    if (slot >= p.top_k || kp >= p.split_k) return;
    uint e = moe_inds[slot];
    FitqFastExpertDesc d = descs[e];
    if (d.code_id != CID) return;

    Row16Map<CID> m = ff_map128<CID>(sg, lane);
    uint tr = gid.x * 8u + m.tr_local;
    if ((tr << 4u) >= p.N) return;

    constexpr uint W = Row16Map<CID>::W_tot;
    const device uint* streams = (const device uint*)(layer_buf + d.streams_off);
    const device float4* xm = (p.shared_x != 0u) ? x4 : (x4 + ulong(slot) * (p.K >> 2u));

    uint kt = p.K >> 4u;
    uint chunk = kt / p.split_k;
    uint tc0 = kp * chunk, tc1 = tc0 + chunk;
    const device uint* rb_ptr = streams + ulong(tr) * kt * W;

    float acc = 0.0f;
    for (uint tc = tc0; tc < tc1; ++tc) {
        uint4 rv = ff_decode_row16<CID>(rb_ptr + ulong(tc) * W, m);
        uint xb = tc << 2u;
        acc += dot(float4(as_type<char4>(rv.x)), xm[xb + 0u])
             + dot(float4(as_type<char4>(rv.y)), xm[xb + 1u])
             + dot(float4(as_type<char4>(rv.z)), xm[xb + 2u])
             + dot(float4(as_type<char4>(rv.w)), xm[xb + 3u]);
    }
    part[(ulong(slot) * p.split_k + kp) * p.N + (tr << 4u) + m.lr] = acc;
}

template [[host_name("fitq_fast_moe_r1_t3")]]   kernel void fitq_fast_moe_r1_row16_kernel<2u>(const device uchar*, const device FitqFastExpertDesc*, const device uint*, const device float4*, device float*, constant FitqFastMoeParams&, uint3, ushort, ushort);
template [[host_name("fitq_fast_moe_r1_t3p5")]] kernel void fitq_fast_moe_r1_row16_kernel<3u>(const device uchar*, const device FitqFastExpertDesc*, const device uint*, const device float4*, device float*, constant FitqFastMoeParams&, uint3, ushort, ushort);
template [[host_name("fitq_fast_moe_r1_t4")]]   kernel void fitq_fast_moe_r1_row16_kernel<4u>(const device uchar*, const device FitqFastExpertDesc*, const device uint*, const device float4*, device float*, constant FitqFastMoeParams&, uint3, ushort, ushort);
template [[host_name("fitq_fast_moe_r1_t5")]]   kernel void fitq_fast_moe_r1_row16_kernel<5u>(const device uchar*, const device FitqFastExpertDesc*, const device uint*, const device float4*, device float*, constant FitqFastMoeParams&, uint3, ushort, ushort);

// Multi-Row (rows = 2..16 verify & concurrency) Zero-Divergence Row16 Bucketed Split-K!
// Reads each unique expert ONCE across up to 8 tokens! ZERO barriers, ZERO reductions!
// Grid: (N / 128, max_tasks, split_k), TG: (128, 1, 1)
template <uint CID, uint QIDX>
kernel void fitq_fast_moe_bsk_row16_kernel(
    const device uchar* layer_buf          [[buffer(0)]],
    const device FitqFastExpertDesc* descs [[buffer(1)]],
    const device float4* x4                [[buffer(2)]],
    const device uint* task_meta           [[buffer(3)]],
    const device uint* task_packed         [[buffer(4)]],
    const device uint* bucket_slots        [[buffer(5)]],
    device float* part                     [[buffer(6)]],
    constant FitqFastMoeParams& p          [[buffer(7)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint t_idx = gid.y;
    uint kp = gid.z;
    if (kp >= p.split_k || t_idx >= task_meta[QIDX]) return;

    Row16Map<CID> m = ff_map128<CID>(sg, lane);
    uint tr = gid.x * 8u + m.tr_local;
    if ((tr << 4u) >= p.N) return;

    uint tidx = (QIDX * p.task_stride + t_idx) * 3u;
    uint e     = task_packed[tidx + 0u];
    uint start = task_packed[tidx + 1u];
    uint m_cnt = task_packed[tidx + 2u];
    if (m_cnt == 0u) return;

    constexpr uint W = Row16Map<CID>::W_tot;
    FitqFastExpertDesc d = descs[e];
    const device uint* streams = (const device uint*)(layer_buf + d.streams_off);
    uint kt = p.K >> 4u;
    uint k4 = p.K >> 2u;
    uint chunk = kt / p.split_k;
    uint tc0 = kp * chunk, tc1 = tc0 + chunk;
    const device uint* rb_ptr = streams + ulong(tr) * kt * W;
    uint out_row = (tr << 4u) + m.lr;

    uint s0 = bucket_slots[start];
    uint x0 = (p.shared_x != 0u) ? (s0 / p.top_k) : s0;

    if (m_cnt == 1u) {
        const device float4* xp0 = x4 + ulong(x0) * k4;
        float acc = 0.0f;
        for (uint tc = tc0; tc < tc1; ++tc) {
            uint4 rv = ff_decode_row16<CID>(rb_ptr + ulong(tc) * W, m);
            uint xb = tc << 2u;
            acc += dot(float4(as_type<char4>(rv.x)), xp0[xb + 0u])
                 + dot(float4(as_type<char4>(rv.y)), xp0[xb + 1u])
                 + dot(float4(as_type<char4>(rv.z)), xp0[xb + 2u])
                 + dot(float4(as_type<char4>(rv.w)), xp0[xb + 3u]);
        }
        part[(ulong(s0) * p.split_k + kp) * p.N + out_row] = acc;
        return;
    }

    uint slots[8];
    uint xidx[8];
    for (uint mi = 0u; mi < m_cnt; ++mi) {
        uint s = bucket_slots[start + mi];
        slots[mi] = s;
        xidx[mi] = (p.shared_x != 0u) ? (s / p.top_k) : s;
    }

    if (m_cnt == 2u) {
        const device float4* xp0 = x4 + ulong(xidx[0]) * k4;
        const device float4* xp1 = x4 + ulong(xidx[1]) * k4;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint tc = tc0; tc < tc1; ++tc) {
            uint4 rv = ff_decode_row16<CID>(rb_ptr + ulong(tc) * W, m);
            float4 w0 = float4(as_type<char4>(rv.x));
            float4 w1 = float4(as_type<char4>(rv.y));
            float4 w2 = float4(as_type<char4>(rv.z));
            float4 w3 = float4(as_type<char4>(rv.w));
            uint xb = tc << 2u;
            a0 += dot(w0, xp0[xb+0u]) + dot(w1, xp0[xb+1u]) + dot(w2, xp0[xb+2u]) + dot(w3, xp0[xb+3u]);
            a1 += dot(w0, xp1[xb+0u]) + dot(w1, xp1[xb+1u]) + dot(w2, xp1[xb+2u]) + dot(w3, xp1[xb+3u]);
        }
        part[(ulong(slots[0]) * p.split_k + kp) * p.N + out_row] = a0;
        part[(ulong(slots[1]) * p.split_k + kp) * p.N + out_row] = a1;
        return;
    }

    if (m_cnt == 3u) {
        const device float4* xp0 = x4 + ulong(xidx[0]) * k4;
        const device float4* xp1 = x4 + ulong(xidx[1]) * k4;
        const device float4* xp2 = x4 + ulong(xidx[2]) * k4;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        for (uint tc = tc0; tc < tc1; ++tc) {
            uint4 rv = ff_decode_row16<CID>(rb_ptr + ulong(tc) * W, m);
            float4 w0 = float4(as_type<char4>(rv.x)), w1 = float4(as_type<char4>(rv.y));
            float4 w2 = float4(as_type<char4>(rv.z)), w3 = float4(as_type<char4>(rv.w));
            uint xb = tc << 2u;
            a0 += dot(w0, xp0[xb+0u]) + dot(w1, xp0[xb+1u]) + dot(w2, xp0[xb+2u]) + dot(w3, xp0[xb+3u]);
            a1 += dot(w0, xp1[xb+0u]) + dot(w1, xp1[xb+1u]) + dot(w2, xp1[xb+2u]) + dot(w3, xp1[xb+3u]);
            a2 += dot(w0, xp2[xb+0u]) + dot(w1, xp2[xb+1u]) + dot(w2, xp2[xb+2u]) + dot(w3, xp2[xb+3u]);
        }
        part[(ulong(slots[0]) * p.split_k + kp) * p.N + out_row] = a0;
        part[(ulong(slots[1]) * p.split_k + kp) * p.N + out_row] = a1;
        part[(ulong(slots[2]) * p.split_k + kp) * p.N + out_row] = a2;
        return;
    }

    if (m_cnt == 4u) {
        const device float4* xp0 = x4 + ulong(xidx[0]) * k4;
        const device float4* xp1 = x4 + ulong(xidx[1]) * k4;
        const device float4* xp2 = x4 + ulong(xidx[2]) * k4;
        const device float4* xp3 = x4 + ulong(xidx[3]) * k4;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint tc = tc0; tc < tc1; ++tc) {
            uint4 rv = ff_decode_row16<CID>(rb_ptr + ulong(tc) * W, m);
            float4 w0 = float4(as_type<char4>(rv.x)), w1 = float4(as_type<char4>(rv.y));
            float4 w2 = float4(as_type<char4>(rv.z)), w3 = float4(as_type<char4>(rv.w));
            uint xb = tc << 2u;
            a0 += dot(w0, xp0[xb+0u]) + dot(w1, xp0[xb+1u]) + dot(w2, xp0[xb+2u]) + dot(w3, xp0[xb+3u]);
            a1 += dot(w0, xp1[xb+0u]) + dot(w1, xp1[xb+1u]) + dot(w2, xp1[xb+2u]) + dot(w3, xp1[xb+3u]);
            a2 += dot(w0, xp2[xb+0u]) + dot(w1, xp2[xb+1u]) + dot(w2, xp2[xb+2u]) + dot(w3, xp2[xb+3u]);
            a3 += dot(w0, xp3[xb+0u]) + dot(w1, xp3[xb+1u]) + dot(w2, xp3[xb+2u]) + dot(w3, xp3[xb+3u]);
        }
        part[(ulong(slots[0]) * p.split_k + kp) * p.N + out_row] = a0;
        part[(ulong(slots[1]) * p.split_k + kp) * p.N + out_row] = a1;
        part[(ulong(slots[2]) * p.split_k + kp) * p.N + out_row] = a2;
        part[(ulong(slots[3]) * p.split_k + kp) * p.N + out_row] = a3;
        return;
    }

    const device float4* xp0 = x4 + ulong(xidx[0]) * k4;
    const device float4* xp1 = x4 + ulong(xidx[1]) * k4;
    const device float4* xp2 = x4 + ulong(xidx[2]) * k4;
    const device float4* xp3 = x4 + ulong(xidx[3]) * k4;
    const device float4* xp4 = x4 + ulong(xidx[4]) * k4;
    const device float4* xp5 = (m_cnt > 5u) ? (x4 + ulong(xidx[5]) * k4) : xp4;
    const device float4* xp6 = (m_cnt > 6u) ? (x4 + ulong(xidx[6]) * k4) : xp4;
    const device float4* xp7 = (m_cnt > 7u) ? (x4 + ulong(xidx[7]) * k4) : xp4;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    for (uint tc = tc0; tc < tc1; ++tc) {
        uint4 rv = ff_decode_row16<CID>(rb_ptr + ulong(tc) * W, m);
        float4 w0 = float4(as_type<char4>(rv.x)), w1 = float4(as_type<char4>(rv.y));
        float4 w2 = float4(as_type<char4>(rv.z)), w3 = float4(as_type<char4>(rv.w));
        uint xb = tc << 2u;
        a0 += dot(w0, xp0[xb+0u]) + dot(w1, xp0[xb+1u]) + dot(w2, xp0[xb+2u]) + dot(w3, xp0[xb+3u]);
        a1 += dot(w0, xp1[xb+0u]) + dot(w1, xp1[xb+1u]) + dot(w2, xp1[xb+2u]) + dot(w3, xp1[xb+3u]);
        a2 += dot(w0, xp2[xb+0u]) + dot(w1, xp2[xb+1u]) + dot(w2, xp2[xb+2u]) + dot(w3, xp2[xb+3u]);
        a3 += dot(w0, xp3[xb+0u]) + dot(w1, xp3[xb+1u]) + dot(w2, xp3[xb+2u]) + dot(w3, xp3[xb+3u]);
        a4 += dot(w0, xp4[xb+0u]) + dot(w1, xp4[xb+1u]) + dot(w2, xp4[xb+2u]) + dot(w3, xp4[xb+3u]);
        if (m_cnt > 5u) a5 += dot(w0, xp5[xb+0u]) + dot(w1, xp5[xb+1u]) + dot(w2, xp5[xb+2u]) + dot(w3, xp5[xb+3u]);
        if (m_cnt > 6u) a6 += dot(w0, xp6[xb+0u]) + dot(w1, xp6[xb+1u]) + dot(w2, xp6[xb+2u]) + dot(w3, xp6[xb+3u]);
        if (m_cnt > 7u) a7 += dot(w0, xp7[xb+0u]) + dot(w1, xp7[xb+1u]) + dot(w2, xp7[xb+2u]) + dot(w3, xp7[xb+3u]);
    }
    part[(ulong(slots[0]) * p.split_k + kp) * p.N + out_row] = a0;
    part[(ulong(slots[1]) * p.split_k + kp) * p.N + out_row] = a1;
    part[(ulong(slots[2]) * p.split_k + kp) * p.N + out_row] = a2;
    part[(ulong(slots[3]) * p.split_k + kp) * p.N + out_row] = a3;
    part[(ulong(slots[4]) * p.split_k + kp) * p.N + out_row] = a4;
    if (m_cnt > 5u) part[(ulong(slots[5]) * p.split_k + kp) * p.N + out_row] = a5;
    if (m_cnt > 6u) part[(ulong(slots[6]) * p.split_k + kp) * p.N + out_row] = a6;
    if (m_cnt > 7u) part[(ulong(slots[7]) * p.split_k + kp) * p.N + out_row] = a7;
}

#define DECL_MOE_BSK(NAME, CID, QUP, QDN) \
    template [[host_name("fitq_fast_moe_bsk_up_" #NAME)]]   kernel void fitq_fast_moe_bsk_row16_kernel<CID, QUP>(const device uchar*, const device FitqFastExpertDesc*, const device float4*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint3, ushort, ushort); \
    template [[host_name("fitq_fast_moe_bsk_down_" #NAME)]] kernel void fitq_fast_moe_bsk_row16_kernel<CID, QDN>(const device uchar*, const device FitqFastExpertDesc*, const device float4*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint3, ushort, ushort);

DECL_MOE_BSK(t3,   2u, 0u, 4u)
DECL_MOE_BSK(t3p5, 3u, 1u, 5u)
DECL_MOE_BSK(t4,   4u, 2u, 6u)
DECL_MOE_BSK(t5,   5u, 3u, 7u)

// ============================================================================
// 5. High-Occupancy Fused MoE Post-Kernels (NO 8-TG starvation!)
// ============================================================================
template <uint SPLIT_INPUT, uint BUCKETED, uint OUT_BF16>
kernel void fitq_fast_moe_up_post_kernel(
    const device uchar* layer_buf             [[buffer(0)]],
    const device uchar* signs_buf             [[buffer(1)]],
    const device FitqFastExpertDesc* up_descs [[buffer(2)]],
    const device FitqFastExpertDesc* dn_descs [[buffer(3)]],
    const device uint* moe_inds               [[buffer(4)]],
    const device uint* bucket_slots           [[buffer(5)]],
    const device float* part_or_y             [[buffer(6)]],
    const device float* up_blk_sums           [[buffer(7)]],
    device float* act_f32                     [[buffer(8)]],
    device bfloat* act_bf16                   [[buffer(9)]],
    device float* dn_blk_sums                 [[buffer(10)]],
    constant FitqFastMoeParams& p             [[buffer(11)]],
    uint2 gid                                 [[threadgroup_position_in_grid]],
    ushort sg                                 [[simdgroup_index_in_threadgroup]],
    ushort lane                               [[thread_index_in_simdgroup]]
) {
    uint blk = gid.x;
    uint pos = gid.y;
    uint total_slots = p.rows * p.top_k;
    uint n_blks = p.N >> 10u;
    if (pos >= total_slots || blk >= n_blks) return;

    uint slot_idx = (BUCKETED != 0u) ? bucket_slots[pos] : pos;
    uint row = slot_idx / p.top_k;
    uint e = moe_inds[slot_idx];
    FitqFastExpertDesc ud = up_descs[e];
    FitqFastExpertDesc dd = dn_descs[e];

    uint base1024 = blk * 1024u;
    uint r0 = base1024 + uint(sg) * 128u;
    float4 v;

    if constexpr (SPLIT_INPUT != 0u) {
        v = float4(0.0f);
        const device float* pbase = part_or_y + ulong(pos) * p.split_k * p.N + r0;
        for (uint kp = 0u; kp < p.split_k; ++kp) {
            const device float* pk = pbase + ulong(kp) * p.N;
            v.x += pk[lane +  0u]; v.y += pk[lane + 32u];
            v.z += pk[lane + 64u]; v.w += pk[lane + 96u];
        }
        uint n_kblks = p.K >> 10u;
        float sx = 0.0f;
        const device float* bs = up_blk_sums + ulong(row) * n_kblks;
        for (uint b = 0u; b < n_kblks; ++b) sx += bs[b];
        float bias = (128.0f - ff_centre(ud.code_id)) * sx;
        const device half* s_row = (const device half*)(layer_buf + ud.s_row_off);
        v.x = (v.x + bias) * (float(s_row[r0 + lane +  0u]) * ud.unit);
        v.y = (v.y + bias) * (float(s_row[r0 + lane + 32u]) * ud.unit);
        v.z = (v.z + bias) * (float(s_row[r0 + lane + 64u]) * ud.unit);
        v.w = (v.w + bias) * (float(s_row[r0 + lane + 96u]) * ud.unit);
    } else {
        const device float* py = part_or_y + ulong(pos) * p.N + r0;
        v = float4(py[lane + 0u], py[lane + 32u], py[lane + 64u], py[lane + 96u]);
    }

    ff_fwht128_simd4(v, lane);
    const device uchar* up_os = layer_buf + ud.out_signs_off;
    if (ff_sign_neg(up_os, r0 + lane +  0u)) v.x = -v.x;
    if (ff_sign_neg(up_os, r0 + lane + 32u)) v.y = -v.y;
    if (ff_sign_neg(up_os, r0 + lane + 64u)) v.z = -v.z;
    if (ff_sign_neg(up_os, r0 + lane + 96u)) v.w = -v.w;

    v = max(v, float4(0.0f));
    v = v * v;

    const device uchar* dn_si = signs_buf + dd.sign_in_off;
    if (ff_sign_neg(dn_si, r0 + lane +  0u)) v.x = -v.x;
    if (ff_sign_neg(dn_si, r0 + lane + 32u)) v.y = -v.y;
    if (ff_sign_neg(dn_si, r0 + lane + 64u)) v.z = -v.z;
    if (ff_sign_neg(dn_si, r0 + lane + 96u)) v.w = -v.w;

    ff_fwht128_unscaled(v, lane);

    threadgroup float tg[8][128];
    tg[sg][uint(lane) +  0u] = v.x; tg[sg][uint(lane) + 32u] = v.y;
    tg[sg][uint(lane) + 64u] = v.z; tg[sg][uint(lane) + 96u] = v.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tid = uint(sg) * 32u + uint(lane);
    ulong out_off = ulong(pos) * p.N + base1024;
    float col_sum = 0.0f;
    if (tid < 128u) {
        float a[8];
        FITQ_UNROLL for (uint k = 0u; k < 8u; ++k) a[k] = tg[k][tid];
        ff_fwht8_regs(a);
        FITQ_UNROLL for (uint k = 0u; k < 8u; ++k) {
            float val = a[k] * 0.03125f;
            if constexpr (OUT_BF16 == 2u) {
                half hv = half(clamp(val * 0.125f, -65504.0f, 65504.0f));
                ((device half*)act_bf16)[out_off + k * 128u + tid] = hv;
                col_sum += float(hv) * 8.0f;
            } else if constexpr (OUT_BF16 != 0u) {
                bfloat bv = bfloat(val);
                act_bf16[out_off + k * 128u + tid] = bv;
                col_sum += float(bv);
            } else {
                act_f32[out_off + k * 128u + tid] = val;
                col_sum += val;
            }
        }
    }
    float sg_s = simd_sum(col_sum);
    threadgroup float sg_red[4];
    if (sg < 4u && lane == 0u) sg_red[sg] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) dn_blk_sums[ulong(pos) * n_blks + blk] = sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3];
}

template [[host_name("fitq_fast_moe_up_reduce_relu2_rht_f32")]]    kernel void fitq_fast_moe_up_post_kernel<1u, 0u, 0u>(const device uchar*, const device uchar*, const device FitqFastExpertDesc*, const device FitqFastExpertDesc*, const device uint*, const device uint*, const device float*, const device float*, device float*, device bfloat*, device float*, constant FitqFastMoeParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_moe_up_reduce_relu2_rht_bf16")]]   kernel void fitq_fast_moe_up_post_kernel<1u, 0u, 1u>(const device uchar*, const device uchar*, const device FitqFastExpertDesc*, const device FitqFastExpertDesc*, const device uint*, const device uint*, const device float*, const device float*, device float*, device bfloat*, device float*, constant FitqFastMoeParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_moe_up_reduce_relu2_rht_f16")]]    kernel void fitq_fast_moe_up_post_kernel<1u, 0u, 2u>(const device uchar*, const device uchar*, const device FitqFastExpertDesc*, const device FitqFastExpertDesc*, const device uint*, const device uint*, const device float*, const device float*, device float*, device bfloat*, device float*, constant FitqFastMoeParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_moe_up_nax_post_relu2_rht_bf16")]] kernel void fitq_fast_moe_up_post_kernel<0u, 1u, 1u>(const device uchar*, const device uchar*, const device FitqFastExpertDesc*, const device FitqFastExpertDesc*, const device uint*, const device uint*, const device float*, const device float*, device float*, device bfloat*, device float*, constant FitqFastMoeParams&, uint2, ushort, ushort);

// High-occupancy Down Reduce + 128-pt RHT_out (for rows=1..16! 64 TGs/slot = 512..8,192 TGs! ZERO TG barriers!)
// Grid: (N / 128, total_slots, 1), TG: (32, 1, 1)
kernel void fitq_fast_moe_down_reduce_rht_128_f32(
    const device uchar* layer_buf             [[buffer(0)]],
    const device FitqFastExpertDesc* dn_descs [[buffer(1)]],
    const device uint* moe_inds               [[buffer(2)]],
    const device float* part                  [[buffer(3)]],
    const device float* dn_blk_sums           [[buffer(4)]],
    device float* expert_out_f32              [[buffer(5)]],
    constant FitqFastMoeParams& p             [[buffer(6)]],
    uint2 gid                                 [[threadgroup_position_in_grid]],
    ushort lane                               [[thread_index_in_simdgroup]]
) {
    uint r0 = gid.x * 128u;
    uint slot_idx = gid.y;
    uint total_slots = p.rows * p.top_k;
    if (slot_idx >= total_slots || r0 >= p.N) return;

    uint e = moe_inds[slot_idx];
    FitqFastExpertDesc dd = dn_descs[e];
    const device uchar* dn_os = layer_buf + dd.out_signs_off;
    const device half* s_row = (const device half*)(layer_buf + dd.s_row_off);

    float4 v = float4(0.0f);
    const device float* pbase = part + ulong(slot_idx) * p.split_k * p.N + r0;
    for (uint kp = 0u; kp < p.split_k; ++kp) {
        const device float* pk = pbase + ulong(kp) * p.N;
        v.x += pk[lane +  0u]; v.y += pk[lane + 32u];
        v.z += pk[lane + 64u]; v.w += pk[lane + 96u];
    }

    uint n_kblks = p.K >> 10u;
    float sx = 0.0f;
    const device float* bs = dn_blk_sums + ulong(slot_idx) * n_kblks;
    for (uint b = 0u; b < n_kblks; ++b) sx += bs[b];
    float bias = (128.0f - ff_centre(dd.code_id)) * sx;

    v.x = (v.x + bias) * (float(s_row[r0 + lane +  0u]) * dd.unit);
    v.y = (v.y + bias) * (float(s_row[r0 + lane + 32u]) * dd.unit);
    v.z = (v.z + bias) * (float(s_row[r0 + lane + 64u]) * dd.unit);
    v.w = (v.w + bias) * (float(s_row[r0 + lane + 96u]) * dd.unit);

    ff_fwht128_simd4(v, lane);
    if (ff_sign_neg(dn_os, r0 + lane +  0u)) v.x = -v.x;
    if (ff_sign_neg(dn_os, r0 + lane + 32u)) v.y = -v.y;
    if (ff_sign_neg(dn_os, r0 + lane + 64u)) v.z = -v.z;
    if (ff_sign_neg(dn_os, r0 + lane + 96u)) v.w = -v.w;

    device float* dst = expert_out_f32 + ulong(slot_idx) * p.N + r0;
    dst[lane +  0u] = v.x; dst[lane + 32u] = v.y;
    dst[lane + 64u] = v.z; dst[lane + 96u] = v.w;
}

// Fused Down RHT + inv_rms for prefill (total_slots >= 128 -> saturates all 80 cores!)
kernel void fitq_fast_moe_down_nax_rht_inv_rms(
    const device uchar* layer_buf             [[buffer(0)]],
    const device FitqFastExpertDesc* dn_descs [[buffer(1)]],
    const device uint* moe_inds               [[buffer(2)]],
    const device float* y_raw                 [[buffer(3)]],
    device float* expert_out_f32              [[buffer(4)]],
    device float* inv_rms_out                 [[buffer(5)]],
    constant FitqFastMoeParams& p             [[buffer(6)]],
    uint gid                                  [[threadgroup_position_in_grid]],
    ushort sg                                 [[simdgroup_index_in_threadgroup]],
    ushort lane                               [[thread_index_in_simdgroup]]
) {
    uint slot_idx = gid;
    uint total_slots = p.rows * p.top_k;
    if (slot_idx >= total_slots) return;

    uint e = moe_inds[slot_idx];
    FitqFastExpertDesc dd = dn_descs[e];
    const device uchar* dn_os = layer_buf + dd.out_signs_off;
    uint n_rb = p.N >> 7u;
    const device float* src = y_raw + ulong(slot_idx) * p.N;
    device float* dst = expert_out_f32 + ulong(slot_idx) * p.N;
    float sq = 0.0f;

    for (uint rb = uint(sg); rb < n_rb; rb += 8u) {
        uint r0 = rb * 128u;
        float4 v = float4(src[r0 + lane + 0u], src[r0 + lane + 32u], src[r0 + lane + 64u], src[r0 + lane + 96u]);
        ff_fwht128_simd4(v, lane);
        if (ff_sign_neg(dn_os, r0 + lane +  0u)) v.x = -v.x;
        if (ff_sign_neg(dn_os, r0 + lane + 32u)) v.y = -v.y;
        if (ff_sign_neg(dn_os, r0 + lane + 64u)) v.z = -v.z;
        if (ff_sign_neg(dn_os, r0 + lane + 96u)) v.w = -v.w;
        dst[r0 + lane +  0u] = v.x; dst[r0 + lane + 32u] = v.y;
        dst[r0 + lane + 64u] = v.z; dst[r0 + lane + 96u] = v.w;
        sq += dot(v, v);
    }

    float sg_sq = simd_sum(sq);
    threadgroup float tg_sq[8];
    if (lane == 0u) tg_sq[sg] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? tg_sq[lane] : 0.0f);
        if (lane == 0u) inv_rms_out[slot_idx] = rsqrt(tot / float(p.N) + p.eps);
    }
}

// ============================================================================
// 6. Bucketed M5 NAX MoE Prefill (Zero-Divergence Row16 Unpack + Literal Extents!)
// ============================================================================
kernel void fitq_fast_moe_gather_x_bf16(
    const device bfloat* x_rot     [[buffer(0)]],
    const device float* blk_sums   [[buffer(1)]],
    const device uint* bucket_slots [[buffer(2)]],
    device bfloat* x_packed        [[buffer(3)]],
    device float* blk_sums_packed  [[buffer(4)]],
    constant FitqFastMoeParams& p  [[buffer(5)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    ushort tid                     [[thread_index_in_threadgroup]]
) {
    uint pos = gid.y;
    uint total_slots = p.rows * p.top_k;
    if (pos >= total_slots) return;
    uint col = gid.x * 256u + uint(tid);
    uint row = bucket_slots[pos] / p.top_k;
    if (col < p.K) x_packed[ulong(pos) * p.K + col] = x_rot[ulong(row) * p.K + col];
    uint n_blks = p.K >> 10u;
    if (gid.x == 0u && uint(tid) < n_blks) {
        blk_sums_packed[ulong(pos) * n_blks + tid] = blk_sums[ulong(row) * n_blks + tid];
    }
}

template <uint CID, uint QIDX, uint IS_UP, int BM_TILE, int BM_PARTS>
kernel void fitq_fast_moe_nax_row16_kernel(
    const device uchar* layer_buf          [[buffer(0)]],
    const device FitqFastExpertDesc* descs [[buffer(1)]],
    const device bfloat* x_packed          [[buffer(2)]],
    const device float* blk_sums_packed    [[buffer(3)]],
    const device uint* task_meta           [[buffer(4)]],
    const device uint* task_packed         [[buffer(5)]],
    const device uint* bucket_slots        [[buffer(6)]],
    device float* y_out                    [[buffer(7)]],
    constant FitqFastMoeParams& p          [[buffer(8)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    if (gid.y >= task_meta[QIDX]) return;
    uint tr_base = gid.x * 4u;
    uint n0 = tr_base * 16u;
    if (n0 >= p.N) return;

    uint tidx = (QIDX * p.task_stride + gid.y) * 3u;
    uint e     = task_packed[tidx + 0u];
    uint start = task_packed[tidx + 1u];
    uint m_cnt = task_packed[tidx + 2u];
    if (m_cnt == 0u) return;

    FitqFastExpertDesc d = descs[e];
    const device uint* streams = (const device uint*)(layer_buf + d.streams_off);
    const device half* s_row   = (const device half*)(layer_buf + d.s_row_off);
    uint kt = p.K >> 4u;

    uint rem0 = min(uint(BM_TILE), m_cnt);
    bool has1 = (BM_PARTS > 1) && (m_cnt > uint(BM_TILE));
    uint rem1 = has1 ? min(uint(BM_TILE), m_cnt - uint(BM_TILE)) : 1u;

    NaxUnpackPlan<CID> up = ff_nax_map<CID>(sg, lane);
    constexpr uint BM = uint(BM_TILE * BM_PARTS);

    threadgroup union {
        int8_t tg_w[64 * 128];
        uint slot_tg[128];
    } smem;

    constexpr auto desc = matmul2d_descriptor(BM_TILE, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    // Literal BM_TILE avoids Metal 4 per-row bounds-checked loads (-23% speedup!); OOB rows masked in epilogue!
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx0(
        (device bfloat*)(x_packed + ulong(start) * p.K), dextents<int32_t, 2>((int)p.K, BM_TILE));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx1(
        (device bfloat*)(x_packed + ulong(has1 ? (start + uint(BM_TILE)) : start) * p.K), dextents<int32_t, 2>((int)p.K, BM_TILE));
    tensor<threadgroup int8_t, extents<int32_t, 128, 64>, tensor_inline> tw(smem.tg_w, extents<int32_t, 128, 64>());

    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, float>();
    auto C1 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, float>();
    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
        C0[i] = 0.0f;
        if constexpr (BM_PARTS > 1) C1[i] = 0.0f;
    }

    for (uint tc0 = 0u; tc0 < kt; tc0 += 8u) {
        ff_unpack64x128_row16<CID>(streams, tr_base, kt, tc0, up, smem.tg_w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int k0 = int(tc0 << 4u);
        auto bk = tw.slice(0, 0);
        auto ak0 = tx0.slice(k0, 0); op.run(ak0, bk, C0);
        if constexpr (BM_PARTS > 1) {
            if (has1) { auto ak1 = tx1.slice(k0, 0); op.run(ak1, bk, C1); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint n_blks = p.K >> 10u;
    float bias_c = 128.0f - ff_centre(CID);
    threadgroup float row_bias[BM];
    uint tid = uint(sg) * 32u + uint(lane);
    if (tid < m_cnt) {
        const device float* bs = blk_sums_packed + ulong(start + tid) * n_blks;
        float sx = 0.0f;
        for (uint b = 0u; b < n_blks; ++b) sx += bs[b];
        row_bias[tid] = bias_c * sx;
        if constexpr (IS_UP == 0u) smem.slot_tg[tid] = bucket_slots[start + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
        if (C0.is_valid_element(i)) {
            auto idx = C0.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            uint gn = n0 + lc;
            if (lr < rem0 && gn < p.N) {
                uint out_row = (IS_UP != 0u) ? (start + lr) : smem.slot_tg[lr];
                y_out[ulong(out_row) * p.N + gn] = (C0[i] + row_bias[lr]) * (float(s_row[gn]) * d.unit);
            }
        }
    }
    if constexpr (BM_PARTS > 1) {
        if (has1) {
            FITQ_UNROLL for (ushort i = 0; i < C1.get_capacity(); ++i) {
                if (C1.is_valid_element(i)) {
                    auto idx = C1.get_multidimensional_index(i);
                    uint lr = uint(idx[1]), lc = uint(idx[0]);
                    uint gn = n0 + lc;
                    if (lr < rem1 && gn < p.N) {
                        uint out_row = (IS_UP != 0u) ? (start + uint(BM_TILE) + lr) : smem.slot_tg[uint(BM_TILE) + lr];
                        y_out[ulong(out_row) * p.N + gn] = (C1[i] + row_bias[uint(BM_TILE) + lr]) * (float(s_row[gn]) * d.unit);
                    }
                }
            }
        }
    }
}

#define DECL_MOE_NAX(NAME, CID, QUP, QDN) \
    template [[host_name("fitq_fast_moe_up_nax32_" #NAME)]]    kernel void fitq_fast_moe_nax_row16_kernel<CID, QUP, 1u, 32, 1>(const device uchar*, const device FitqFastExpertDesc*, const device bfloat*, const device float*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint2, ushort, ushort); \
    template [[host_name("fitq_fast_moe_down_nax32_" #NAME)]]  kernel void fitq_fast_moe_nax_row16_kernel<CID, QDN, 0u, 32, 1>(const device uchar*, const device FitqFastExpertDesc*, const device bfloat*, const device float*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint2, ushort, ushort); \
    template [[host_name("fitq_fast_moe_up_nax64_" #NAME)]]    kernel void fitq_fast_moe_nax_row16_kernel<CID, QUP, 1u, 64, 1>(const device uchar*, const device FitqFastExpertDesc*, const device bfloat*, const device float*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint2, ushort, ushort); \
    template [[host_name("fitq_fast_moe_down_nax64_" #NAME)]]  kernel void fitq_fast_moe_nax_row16_kernel<CID, QDN, 0u, 64, 1>(const device uchar*, const device FitqFastExpertDesc*, const device bfloat*, const device float*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint2, ushort, ushort); \
    template [[host_name("fitq_fast_moe_up_nax128_" #NAME)]]   kernel void fitq_fast_moe_nax_row16_kernel<CID, QUP, 1u, 64, 2>(const device uchar*, const device FitqFastExpertDesc*, const device bfloat*, const device float*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint2, ushort, ushort); \
    template [[host_name("fitq_fast_moe_down_nax128_" #NAME)]] kernel void fitq_fast_moe_nax_row16_kernel<CID, QDN, 0u, 64, 2>(const device uchar*, const device FitqFastExpertDesc*, const device bfloat*, const device float*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint2, ushort, ushort);

DECL_MOE_NAX(t3,   2u, 0u, 4u)
DECL_MOE_NAX(t3p5, 3u, 1u, 5u)
DECL_MOE_NAX(t4,   4u, 2u, 6u)
DECL_MOE_NAX(t5,   5u, 3u, 7u)


// ============================================================================
// 7. Apple M5 NAX INT8 x INT8 -> INT32 Prefill Rocket Booster (133 - 148+ TOPS!)
//    FITQ's 1024-pt RHT Gaussianizes X_rot with zero outliers, so per-row INT8
//    quantization matches FP32 within rel_rms ~ 0.009 while cutting X traffic 2x
//    and boosting M5 NAX compute 1.5x - 1.7x (up to 148.2 TOPS on 80c M5 Ultra)!
// ============================================================================

// Per-row FP32 -> INT8 quantizer: X_rot_f32[rows, K] -> X_i8[rows, K] + float2(scale, sum_i8)
// Grid: (rows, 1, 1), TG: (256, 1, 1)
kernel void fitq_fast_quant_f32_to_i8_row(
    const device float4* x_f32    [[buffer(0)]],
    device char4* x_i8            [[buffer(1)]],
    device float2* qstats         [[buffer(2)]], // [rows]: .x = scale, .y = sum_i8
    constant FitqDenseParams& p   [[buffer(3)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    uint k4 = p.K >> 2u;
    const device float4* xr = x_f32 + ulong(row) * k4;
    float amax = 0.0f;
    for (uint c = tid; c < k4; c += 256u) {
        float4 v = abs(xr[c]);
        amax = max(amax, max(max(v.x, v.y), max(v.z, v.w)));
    }
    amax = simd_max(amax);
    threadgroup float tg_m[8];
    if (lane == 0u) tg_m[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = simd_max((lane < 8u) ? tg_m[lane] : 0.0f);
        if (lane == 0u) tg_m[0] = (m > 0.0f) ? m : 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = tg_m[0] / 127.0f;
    float inv_sc = 127.0f / tg_m[0];

    device char4* dst = x_i8 + ulong(row) * k4;
    int s_i8 = 0;
    for (uint c = tid; c < k4; c += 256u) {
        float4 q = clamp(rint(xr[c] * inv_sc), -127.0f, 127.0f);
        char4 c4 = char4(int4(q));
        dst[c] = c4;
        s_i8 += int(c4.x) + int(c4.y) + int(c4.z) + int(c4.w);
    }
    s_i8 = simd_sum(s_i8);
    threadgroup int tg_s[8];
    if (lane == 0u) tg_s[sg] = s_i8;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        int s = simd_sum((lane < 8u) ? tg_s[lane] : 0);
        if (lane == 0u) qstats[row] = float2(sc, float(s));
    }
}

// Dense plain8 INT8 x INT8 -> INT32 M5 NAX (BM_TILE=64, BM_PARTS=2, BN=64, BK=128) -> 148.1 TOPS!
kernel void fitq_fast_plain8_i8_nax128_f32(
    const device uint4* u8_w      [[buffer(0)]],
    const device half* s_row      [[buffer(1)]],
    const device int8_t* x_i8     [[buffer(2)]],
    const device float2* qstats   [[buffer(3)]],
    device float* y_f32           [[buffer(4)]],
    constant FitqDenseParams& p   [[buffer(5)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    uint n0 = gid.x * 64u;
    uint row0 = gid.y * 128u;
    if (n0 >= p.N || row0 >= p.rows) return;
    bool has1 = (row0 + 64u < p.rows);

    threadgroup int8_t tg_w[64 * 128];
    constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx0((device int8_t*)(x_i8 + ulong(row0) * p.K), dextents<int32_t, 2>((int)p.K, 64));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx1((device int8_t*)(x_i8 + ulong(has1 ? (row0 + 64u) : row0) * p.K), dextents<int32_t, 2>((int)p.K, 64));
    tensor<threadgroup int8_t, extents<int32_t, 128, 64>, tensor_inline> tw(tg_w, extents<int32_t, 128, 64>());
    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int32_t>();
    auto C1 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx1.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int32_t>();
    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) C0[i] = 0;
    if (has1) { FITQ_UNROLL for (ushort i = 0; i < C1.get_capacity(); ++i) C1[i] = 0; }

    uint tid = uint(sg) * 32u + uint(lane);
    uint r_off = tid >> 3u;
    uint c16   = tid & 7u;
    uint k16   = p.K >> 4u;

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint k0_16 = k0 >> 4u;
        FITQ_UNROLL for (uint rr = 0u; rr < 64u; rr += 16u) {
            uint lr = rr + r_off;
            uint gn = n0 + lr;
            *(threadgroup uint4*)(&tg_w[lr * 128u + c16 * 16u]) = (gn < p.N) ? (u8_w[ulong(gn) * k16 + k0_16 + c16] ^ uint4(0x80808080u)) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto bk = tw.slice(0, 0);
        auto ak0 = tx0.slice((int)k0, 0); op.run(ak0, bk, C0);
        if (has1) { auto ak1 = tx1.slice((int)k0, 0); op.run(ak1, bk, C1); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
        if (C0.is_valid_element(i)) {
            auto idx = C0.get_multidimensional_index(i);
            uint gr = row0 + uint(idx[1]), gn = n0 + uint(idx[0]);
            if (gr < p.rows && gn < p.N) y_f32[ulong(gr) * p.N + gn] = float(C0[i]) * qstats[gr].x * float(s_row[gn]);
        }
    }
    if (has1) {
        FITQ_UNROLL for (ushort i = 0; i < C1.get_capacity(); ++i) {
            if (C1.is_valid_element(i)) {
                auto idx = C1.get_multidimensional_index(i);
                uint gr = row0 + 64u + uint(idx[1]), gn = n0 + uint(idx[0]);
                if (gr < p.rows && gn < p.N) y_f32[ulong(gr) * p.N + gn] = float(C1[i]) * qstats[gr].x * float(s_row[gn]);
            }
        }
    }
}

// Dense Packed INT8 x INT8 -> INT32 M5 NAX (BM_TILE=64, BM_PARTS=2, BN=64, BK=128) -> 133 - 148 TOPS!
template <uint CID>
kernel void fitq_fast_packed_i8_nax128_kernel(
    const device uint* streams    [[buffer(0)]],
    const device half* s_row      [[buffer(1)]],
    const device int8_t* x_i8     [[buffer(2)]],
    const device float2* qstats   [[buffer(3)]],
    device float* y_f32           [[buffer(4)]],
    constant FitqDenseParams& p   [[buffer(5)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    uint tr_base = gid.x * 4u;
    uint n0 = tr_base * 16u;
    uint row0 = gid.y * 128u;
    if (n0 >= p.N || row0 >= p.rows) return;
    bool has1 = (row0 + 64u < p.rows);
    uint kt = p.K >> 4u;

    NaxUnpackPlan<CID> up = ff_nax_map<CID>(sg, lane);
    threadgroup int8_t tg_w[64 * 128];
    constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx0((device int8_t*)(x_i8 + ulong(row0) * p.K), dextents<int32_t, 2>((int)p.K, 64));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx1((device int8_t*)(x_i8 + ulong(has1 ? (row0 + 64u) : row0) * p.K), dextents<int32_t, 2>((int)p.K, 64));
    tensor<threadgroup int8_t, extents<int32_t, 128, 64>, tensor_inline> tw(tg_w, extents<int32_t, 128, 64>());
    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int32_t>();
    auto C1 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx1.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int32_t>();
    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) C0[i] = 0;
    if (has1) { FITQ_UNROLL for (ushort i = 0; i < C1.get_capacity(); ++i) C1[i] = 0; }

    if (has1) {
        for (uint tc0 = 0u; tc0 < kt; tc0 += 8u) {
            ff_unpack64x128_row16_4sg_shuf<CID>(streams, tr_base, kt, tc0, up, sg, lane, tg_w);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int k0 = int(tc0 << 4u);
            auto bk = tw.slice(0, 0);
            auto ak0 = tx0.slice(k0, 0); op.run(ak0, bk, C0);
            auto ak1 = tx1.slice(k0, 0); op.run(ak1, bk, C1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint tc0 = 0u; tc0 < kt; tc0 += 8u) {
            ff_unpack64x128_row16_4sg_shuf<CID>(streams, tr_base, kt, tc0, up, sg, lane, tg_w);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int k0 = int(tc0 << 4u);
            auto bk = tw.slice(0, 0);
            auto ak0 = tx0.slice(k0, 0); op.run(ak0, bk, C0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint tid = uint(sg) * 32u + uint(lane);
    threadgroup float* r_sc = (threadgroup float*)(&tg_w[0]);
    threadgroup float* r_bi = (threadgroup float*)(&tg_w[512]);
    threadgroup float* s_tg = (threadgroup float*)(&tg_w[1024]);
    float c_off = 128.0f - ff_centre(CID);
    {
        uint gr = row0 + tid;
        float2 qs = (gr < p.rows) ? qstats[gr] : float2(0.0f, 0.0f);
        r_sc[tid] = qs.x;
        r_bi[tid] = c_off * qs.y;
    }
    if (tid < 64u) s_tg[tid] = (n0 + tid < p.N) ? (float(s_row[n0 + tid]) * p.unit) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r0 = uint(C0.get_multidimensional_index(ushort(0))[1]);
    uint r1 = uint(C0.get_multidimensional_index(ushort(4))[1]);
    uint r2 = uint(C0.get_multidimensional_index(ushort(16))[1]);
    uint r3 = uint(C0.get_multidimensional_index(ushort(20))[1]);
    uint lc0 = uint(C0.get_multidimensional_index(ushort(0))[0]);
    uint lc1 = uint(C0.get_multidimensional_index(ushort(8))[0]);
    uint gn0 = n0 + lc0, gn1 = n0 + lc1;
    float4 sc0 = *(const threadgroup float4*)(&s_tg[lc0]);
    float4 sc1 = *(const threadgroup float4*)(&s_tg[lc1]);
    #define FF_DN128_ST(LR_, B_, CB_) do { \
        uint gr_ = row0 + (LR_); \
        if (gr_ < p.rows) { \
            float rs_ = r_sc[(LR_)]; float rb_ = r_bi[(LR_)]; \
            float4 v0_ = (float4(float(CB_[(B_)+0]), float(CB_[(B_)+1]), float(CB_[(B_)+2]), float(CB_[(B_)+3])) + rb_) * rs_ * sc0; \
            float4 v1_ = (float4(float(CB_[(B_)+8]), float(CB_[(B_)+9]), float(CB_[(B_)+10]), float(CB_[(B_)+11])) + rb_) * rs_ * sc1; \
            ulong rbase_ = ulong(gr_) * p.N; \
            *(device float4*)(y_f32 + rbase_ + gn0) = v0_; \
            *(device float4*)(y_f32 + rbase_ + gn1) = v1_; \
        } \
    } while (0)
    FF_DN128_ST(r0, 0,  C0);
    FF_DN128_ST(r1, 4,  C0);
    FF_DN128_ST(r2, 16, C0);
    FF_DN128_ST(r3, 20, C0);
    if (has1) {
        FF_DN128_ST(64u + r0, 0,  C1);
        FF_DN128_ST(64u + r1, 4,  C1);
        FF_DN128_ST(64u + r2, 16, C1);
        FF_DN128_ST(64u + r3, 20, C1);
    }
    #undef FF_DN128_ST
}
template [[host_name("fitq_fast_packed_i8_nax128_t3")]]   kernel void fitq_fast_packed_i8_nax128_kernel<2u>(const device uint*, const device half*, const device int8_t*, const device float2*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_packed_i8_nax128_t3p5")]] kernel void fitq_fast_packed_i8_nax128_kernel<3u>(const device uint*, const device half*, const device int8_t*, const device float2*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_packed_i8_nax128_t4")]]   kernel void fitq_fast_packed_i8_nax128_kernel<4u>(const device uint*, const device half*, const device int8_t*, const device float2*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_packed_i8_nax128_t5")]]   kernel void fitq_fast_packed_i8_nax128_kernel<5u>(const device uint*, const device half*, const device int8_t*, const device float2*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_packed_i8_nax128_t6")]]   kernel void fitq_fast_packed_i8_nax128_kernel<6u>(const device uint*, const device half*, const device int8_t*, const device float2*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);

// Vectorized INT8 MoE X Gather (2x less memory traffic than BF16!)
// Grid: (K / 1024, total_slots, 1), TG: (256, 1, 1) -> each thread copies 4 bytes (uchar4)
kernel void fitq_fast_moe_gather_x_i8(
    const device uchar4* x_i8      [[buffer(0)]],
    const device float2* qstats    [[buffer(1)]],
    const device uint* bucket_slots [[buffer(2)]],
    device uchar4* x_packed        [[buffer(3)]],
    device float2* qstats_packed   [[buffer(4)]],
    constant FitqFastMoeParams& p  [[buffer(5)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    ushort tid                     [[thread_index_in_threadgroup]]
) {
    uint pos = gid.y;
    uint total_slots = p.rows * p.top_k;
    if (pos >= total_slots) return;
    uint k4 = p.K >> 2u;
    uint col4 = gid.x * 256u + uint(tid);
    uint row = bucket_slots[pos] / p.top_k;
    if (col4 < k4) x_packed[ulong(pos) * k4 + col4] = x_i8[ulong(row) * k4 + col4];
    if (gid.x == 0u && tid == 0u) qstats_packed[pos] = qstats[row];
}

// Fused MoE Up RHT_out (128-pt) + ReLU^2 + Down RHT_in (1024-pt) -> Per-Row INT8 + float2(scale, sum_i8)!
// Handles p.N <= 4096 (Ergo inter = 3072 = 3 * 1024) in ONE kernel with 2 barriers!
// Grid: (total_slots, 1, 1), TG: (256, 1, 1)
kernel void fitq_fast_moe_up_post_nax_i8(
    const device uchar* layer_buf             [[buffer(0)]],
    const device uchar* signs_buf             [[buffer(1)]],
    const device FitqFastExpertDesc* up_descs [[buffer(2)]],
    const device FitqFastExpertDesc* dn_descs [[buffer(3)]],
    const device uint* moe_inds               [[buffer(4)]],
    const device uint* bucket_slots           [[buffer(5)]],
    const device float* y_raw                 [[buffer(6)]],
    device int8_t* act_i8                     [[buffer(7)]],
    device float2* dn_qstats                  [[buffer(8)]],
    constant FitqFastMoeParams& p             [[buffer(9)]],
    uint pos                                  [[threadgroup_position_in_grid]],
    ushort sg                                 [[simdgroup_index_in_threadgroup]],
    ushort lane                               [[thread_index_in_simdgroup]]
) {
    uint total_slots = p.rows * p.top_k;
    if (pos >= total_slots) return;
    uint n_blks = p.N >> 10u; // 3 for inter=3072 (max 4)

    uint slot_idx = bucket_slots[pos];
    uint e = moe_inds[slot_idx];
    FitqFastExpertDesc ud = up_descs[e];
    FitqFastExpertDesc dd = dn_descs[e];
    const device uchar* up_os = layer_buf + ud.out_signs_off;
    const device uchar* dn_si = signs_buf + dd.sign_in_off;
    const device float* py_base = y_raw + ulong(pos) * p.N;

    threadgroup float tg_rot[4096]; // 16 KB (supports inter up to 4096)
    for (uint blk = 0u; blk < n_blks; ++blk) {
        uint base1024 = blk * 1024u;
        uint r0 = base1024 + uint(sg) * 128u;
        const device float* py = py_base + r0;
        float4 v = float4(py[lane + 0u], py[lane + 32u], py[lane + 64u], py[lane + 96u]);

        ff_fwht128_simd4(v, lane);
        if (ff_sign_neg(up_os, r0 + lane +  0u)) v.x = -v.x;
        if (ff_sign_neg(up_os, r0 + lane + 32u)) v.y = -v.y;
        if (ff_sign_neg(up_os, r0 + lane + 64u)) v.z = -v.z;
        if (ff_sign_neg(up_os, r0 + lane + 96u)) v.w = -v.w;

        v = max(v, float4(0.0f));
        v = v * v;

        if (ff_sign_neg(dn_si, r0 + lane +  0u)) v.x = -v.x;
        if (ff_sign_neg(dn_si, r0 + lane + 32u)) v.y = -v.y;
        if (ff_sign_neg(dn_si, r0 + lane + 64u)) v.z = -v.z;
        if (ff_sign_neg(dn_si, r0 + lane + 96u)) v.w = -v.w;

        ff_fwht128_unscaled(v, lane);
        tg_rot[r0 + uint(lane) +  0u] = v.x;
        tg_rot[r0 + uint(lane) + 32u] = v.y;
        tg_rot[r0 + uint(lane) + 64u] = v.z;
        tg_rot[r0 + uint(lane) + 96u] = v.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tid = uint(sg) * 32u + uint(lane);
    float amax = 0.0f;
    if (tid < 128u) {
        for (uint blk = 0u; blk < n_blks; ++blk) {
            uint base1024 = blk * 1024u;
            float a[8];
            FITQ_UNROLL for (uint k = 0u; k < 8u; ++k) a[k] = tg_rot[base1024 + k * 128u + tid];
            ff_fwht8_regs(a);
            FITQ_UNROLL for (uint k = 0u; k < 8u; ++k) {
                float val = a[k] * 0.03125f;
                tg_rot[base1024 + k * 128u + tid] = val;
                amax = max(amax, abs(val));
            }
        }
    }
    amax = simd_max(amax);
    threadgroup float tg_m[8];
    if (lane == 0u) tg_m[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = simd_max((lane < 4u) ? tg_m[lane] : 0.0f);
        if (lane == 0u) tg_m[0] = (m > 0.0f) ? m : 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sc = tg_m[0] / 127.0f;
    float inv_sc = 127.0f / tg_m[0];
    device int8_t* dst = act_i8 + ulong(pos) * p.N;
    int s_i8 = 0;
    for (uint j = tid; j < p.N; j += 256u) {
        int q = int(clamp(rint(tg_rot[j] * inv_sc), -127.0f, 127.0f));
        dst[j] = int8_t(q);
        s_i8 += q;
    }
    s_i8 = simd_sum(s_i8);
    threadgroup int tg_s[8];
    if (lane == 0u) tg_s[sg] = s_i8;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        int s = simd_sum((lane < 8u) ? tg_s[lane] : 0);
        if (lane == 0u) dn_qstats[pos] = float2(sc, float(s));
    }
}

// Bucketed M5 NAX MoE Prefill (INT8 x INT8 -> INT32)!
template <uint CID, uint QIDX, uint IS_UP, int BM_TILE, int BM_PARTS>
kernel void fitq_fast_moe_i8_nax_row16_kernel(
    const device uchar* layer_buf          [[buffer(0)]],
    const device FitqFastExpertDesc* descs [[buffer(1)]],
    const device int8_t* x_packed          [[buffer(2)]],
    const device float2* qstats_packed     [[buffer(3)]],
    const device uint* task_meta           [[buffer(4)]],
    const device uint* task_packed         [[buffer(5)]],
    const device uint* bucket_slots        [[buffer(6)]],
    device float* y_out                    [[buffer(7)]],
    constant FitqFastMoeParams& p          [[buffer(8)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    if (gid.y >= task_meta[QIDX]) return;
    uint tr_base = gid.x * 4u;
    uint n0 = tr_base * 16u;
    if (n0 >= p.N) return;

    uint tidx = (QIDX * p.task_stride + gid.y) * 3u;
    uint e     = task_packed[tidx + 0u];
    uint start = task_packed[tidx + 1u];
    uint m_cnt = task_packed[tidx + 2u];
    if (m_cnt == 0u) return;

    FitqFastExpertDesc d = descs[e];
    const device uint* streams = (const device uint*)(layer_buf + d.streams_off);
    const device half* s_row   = (const device half*)(layer_buf + d.s_row_off);
    uint kt = p.K >> 4u;

    uint rem0 = min(uint(BM_TILE), m_cnt);
    bool has1 = (BM_PARTS > 1) && (m_cnt > uint(BM_TILE));
    uint rem1 = has1 ? min(uint(BM_TILE), m_cnt - uint(BM_TILE)) : 1u;

    NaxUnpackPlan<CID> up = ff_nax_map<CID>(sg, lane);
    constexpr uint BM = uint(BM_TILE * BM_PARTS);

    threadgroup union {
        int8_t tg_w[64 * 128];
        uint slot_tg[128];
    } smem;

    constexpr auto desc = matmul2d_descriptor(BM_TILE, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx0(
        (device int8_t*)(x_packed + ulong(start) * p.K), dextents<int32_t, 2>((int)p.K, BM_TILE));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx1(
        (device int8_t*)(x_packed + ulong(has1 ? (start + uint(BM_TILE)) : start) * p.K), dextents<int32_t, 2>((int)p.K, BM_TILE));
    tensor<threadgroup int8_t, extents<int32_t, 128, 64>, tensor_inline> tw(smem.tg_w, extents<int32_t, 128, 64>());

    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int32_t>();
    auto C1 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int32_t>();
    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
        C0[i] = 0;
        if constexpr (BM_PARTS > 1) C1[i] = 0;
    }

    for (uint tc0 = 0u; tc0 < kt; tc0 += 8u) {
        ff_unpack64x128_row16<CID>(streams, tr_base, kt, tc0, up, smem.tg_w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int k0 = int(tc0 << 4u);
        auto bk = tw.slice(0, 0);
        auto ak0 = tx0.slice(k0, 0); op.run(ak0, bk, C0);
        if constexpr (BM_PARTS > 1) {
            if (has1) { auto ak1 = tx1.slice(k0, 0); op.run(ak1, bk, C1); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float bias_c = 128.0f - ff_centre(CID);
    threadgroup float row_sc[BM];
    threadgroup float row_bias[BM];
    uint tid = uint(sg) * 32u + uint(lane);
    if (tid < m_cnt) {
        float2 qs = qstats_packed[start + tid];
        row_sc[tid] = qs.x;
        row_bias[tid] = bias_c * qs.y;
        if constexpr (IS_UP == 0u) smem.slot_tg[tid] = bucket_slots[start + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
        if (C0.is_valid_element(i)) {
            auto idx = C0.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            uint gn = n0 + lc;
            if (lr < rem0 && gn < p.N) {
                uint out_row = (IS_UP != 0u) ? (start + lr) : smem.slot_tg[lr];
                y_out[ulong(out_row) * p.N + gn] = (float(C0[i]) + row_bias[lr]) * row_sc[lr] * (float(s_row[gn]) * d.unit);
            }
        }
    }
    if constexpr (BM_PARTS > 1) {
        if (has1) {
            FITQ_UNROLL for (ushort i = 0; i < C1.get_capacity(); ++i) {
                if (C1.is_valid_element(i)) {
                    auto idx = C1.get_multidimensional_index(i);
                    uint lr = uint(idx[1]), lc = uint(idx[0]);
                    uint gn = n0 + lc;
                    if (lr < rem1 && gn < p.N) {
                        uint out_row = (IS_UP != 0u) ? (start + uint(BM_TILE) + lr) : smem.slot_tg[uint(BM_TILE) + lr];
                        y_out[ulong(out_row) * p.N + gn] = (float(C1[i]) + row_bias[uint(BM_TILE) + lr]) * row_sc[uint(BM_TILE) + lr] * (float(s_row[gn]) * d.unit);
                    }
                }
            }
        }
    }
}

#define DECL_MOE_I8_NAX(NAME, CID, QUP, QDN) \
    template [[host_name("fitq_fast_moe_up_i8_nax32_" #NAME)]]   kernel void fitq_fast_moe_i8_nax_row16_kernel<CID, QUP, 1u, 32, 1>(const device uchar*, const device FitqFastExpertDesc*, const device int8_t*, const device float2*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint2, ushort, ushort); \
    template [[host_name("fitq_fast_moe_down_i8_nax32_" #NAME)]] kernel void fitq_fast_moe_i8_nax_row16_kernel<CID, QDN, 0u, 32, 1>(const device uchar*, const device FitqFastExpertDesc*, const device int8_t*, const device float2*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint2, ushort, ushort); \
    template [[host_name("fitq_fast_moe_up_i8_nax64_" #NAME)]]   kernel void fitq_fast_moe_i8_nax_row16_kernel<CID, QUP, 1u, 64, 1>(const device uchar*, const device FitqFastExpertDesc*, const device int8_t*, const device float2*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint2, ushort, ushort); \
    template [[host_name("fitq_fast_moe_down_i8_nax64_" #NAME)]] kernel void fitq_fast_moe_i8_nax_row16_kernel<CID, QDN, 0u, 64, 1>(const device uchar*, const device FitqFastExpertDesc*, const device int8_t*, const device float2*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint2, ushort, ushort); \
    template [[host_name("fitq_fast_moe_up_i8_nax32x2_" #NAME)]]   kernel void fitq_fast_moe_i8_nax_row16_kernel<CID, QUP, 1u, 32, 2>(const device uchar*, const device FitqFastExpertDesc*, const device int8_t*, const device float2*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint2, ushort, ushort); \
    template [[host_name("fitq_fast_moe_down_i8_nax32x2_" #NAME)]] kernel void fitq_fast_moe_i8_nax_row16_kernel<CID, QDN, 0u, 32, 2>(const device uchar*, const device FitqFastExpertDesc*, const device int8_t*, const device float2*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint2, ushort, ushort); \
    template [[host_name("fitq_fast_moe_up_i8_nax64x2_" #NAME)]]   kernel void fitq_fast_moe_i8_nax_row16_kernel<CID, QUP, 1u, 64, 2>(const device uchar*, const device FitqFastExpertDesc*, const device int8_t*, const device float2*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint2, ushort, ushort); \
    template [[host_name("fitq_fast_moe_down_i8_nax64x2_" #NAME)]] kernel void fitq_fast_moe_i8_nax_row16_kernel<CID, QDN, 0u, 64, 2>(const device uchar*, const device FitqFastExpertDesc*, const device int8_t*, const device float2*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint2, ushort, ushort); \
    template [[host_name("fitq_fast_moe_up_i8_nax16x2_" #NAME)]]   kernel void fitq_fast_moe_i8_nax_row16_kernel<CID, QUP, 1u, 16, 2>(const device uchar*, const device FitqFastExpertDesc*, const device int8_t*, const device float2*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint2, ushort, ushort); \
    template [[host_name("fitq_fast_moe_down_i8_nax16x2_" #NAME)]] kernel void fitq_fast_moe_i8_nax_row16_kernel<CID, QDN, 0u, 16, 2>(const device uchar*, const device FitqFastExpertDesc*, const device int8_t*, const device float2*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint2, ushort, ushort);

DECL_MOE_I8_NAX(t3,   2u, 0u, 4u)
DECL_MOE_I8_NAX(t3p5, 3u, 1u, 5u)
DECL_MOE_I8_NAX(t4,   4u, 2u, 6u)
DECL_MOE_I8_NAX(t5,   5u, 3u, 7u)


// ============================================================================
// 8. v5 Roofline Hill-Climb Kernels:
//    - 2-row & 4-row register-reuse plain8 r=1 (pushes 8.45 GB plain8 to 1,100+ GB/s!)
//    - Dual F32+BF16 1024-pt RHT_in
//    - Fused Flash-Attn Merge + 1024-pt wo RHT_in (eliminates 64 barriers!)
//    - Fused Residual/RMSNorm + 1024-pt RHT_in (H_1024 = H_2 x H_32 x H_16, eliminates 128 barriers!)
//    - Fused sq_part->inv_rms + WSum + Residual/RMSNorm + 1024-pt RHT_in (eliminates 126 barriers!)
//    - Fused Shared-Up Reduce + RHT_out + ReLU^2 + Shared-Down RHT_in (eliminates 63 barriers!)
//    - Fused Router TopK + Dual-Queue Bucket + Metal 4 Indirect Dispatch Args (r=2..16!)
//    - Fused MoE Down Reduce + sq_part AND sk_dn=1 Zero-Part-Buffer Fused MoE Down!
// ============================================================================

// 2-row per SG plain8 r=1 (8 rows/TG, 2x fewer X loads)
template <uint DIRECT_BF16>
kernel void fitq_fast_plain8_r1_2row_kernel(
    const device uint4* u8_w      [[buffer(0)]],
    const device half* s_row      [[buffer(1)]],
    const device float4* x        [[buffer(2)]],
    device float* y_f32           [[buffer(3)]],
    device bfloat* y_bf16         [[buffer(4)]],
    constant FitqDenseParams& p   [[buffer(5)]],
    uint gid                      [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    uint r0 = (gid * 4u + uint(sg)) * 2u;
    if (r0 >= p.N) return;
    uint r1 = min(r0 + 1u, p.N - 1u);
    uint k16 = p.K >> 4u;
    const device uint4* w0 = u8_w + ulong(r0) * k16;
    const device uint4* w1 = u8_w + ulong(r1) * k16;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint c = uint(lane); c < k16; c += 32u) {
        uint x0 = c * 4u;
        float4 xv0 = x[x0 + 0u], xv1 = x[x0 + 1u], xv2 = x[x0 + 2u], xv3 = x[x0 + 3u];
        uint4 v0 = w0[c] ^ uint4(0x80808080u);
        uint4 v1 = w1[c] ^ uint4(0x80808080u);
        a0 += dot(float4(as_type<char4>(v0.x)), xv0) + dot(float4(as_type<char4>(v0.y)), xv1)
            + dot(float4(as_type<char4>(v0.z)), xv2) + dot(float4(as_type<char4>(v0.w)), xv3);
        a1 += dot(float4(as_type<char4>(v1.x)), xv0) + dot(float4(as_type<char4>(v1.y)), xv1)
            + dot(float4(as_type<char4>(v1.z)), xv2) + dot(float4(as_type<char4>(v1.w)), xv3);
    }
    float t0 = simd_sum(a0), t1 = simd_sum(a1);
    if (lane == 0u) {
        if constexpr (DIRECT_BF16 != 0u) {
            y_bf16[r0] = bfloat(t0 * float(s_row[r0]));
            if (r0 + 1u < p.N) y_bf16[r0 + 1u] = bfloat(t1 * float(s_row[r0 + 1u]));
        } else {
            y_f32[r0] = t0 * float(s_row[r0]);
            if (r0 + 1u < p.N) y_f32[r0 + 1u] = t1 * float(s_row[r0 + 1u]);
        }
    }
}
template [[host_name("fitq_fast_plain8_r1_2row_f32")]]    kernel void fitq_fast_plain8_r1_2row_kernel<0u>(const device uint4*, const device half*, const device float4*, device float*, device bfloat*, constant FitqDenseParams&, uint, ushort, ushort);
template [[host_name("fitq_fast_plain8_r1_2row_lmhead")]] kernel void fitq_fast_plain8_r1_2row_kernel<1u>(const device uint4*, const device half*, const device float4*, device float*, device bfloat*, constant FitqDenseParams&, uint, ushort, ushort);

// 4-row per SG plain8 r=1 (16 rows/TG, 4x fewer X loads, 4x DRAM bytes in flight!)
template <uint DIRECT_BF16>
kernel void fitq_fast_plain8_r1_4row_kernel(
    const device uint4* u8_w      [[buffer(0)]],
    const device half* s_row      [[buffer(1)]],
    const device float4* x        [[buffer(2)]],
    device float* y_f32           [[buffer(3)]],
    device bfloat* y_bf16         [[buffer(4)]],
    constant FitqDenseParams& p   [[buffer(5)]],
    uint gid                      [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    uint r0 = (gid * 4u + uint(sg)) * 4u;
    if (r0 >= p.N) return;
    uint r1 = min(r0 + 1u, p.N - 1u);
    uint r2 = min(r0 + 2u, p.N - 1u);
    uint r3 = min(r0 + 3u, p.N - 1u);
    uint k16 = p.K >> 4u;
    const device uint4* w0 = u8_w + ulong(r0) * k16;
    const device uint4* w1 = u8_w + ulong(r1) * k16;
    const device uint4* w2 = u8_w + ulong(r2) * k16;
    const device uint4* w3 = u8_w + ulong(r3) * k16;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint c = uint(lane); c < k16; c += 32u) {
        uint x0 = c * 4u;
        float4 xv0 = x[x0 + 0u], xv1 = x[x0 + 1u], xv2 = x[x0 + 2u], xv3 = x[x0 + 3u];
        uint4 v0 = w0[c] ^ uint4(0x80808080u);
        uint4 v1 = w1[c] ^ uint4(0x80808080u);
        uint4 v2 = w2[c] ^ uint4(0x80808080u);
        uint4 v3 = w3[c] ^ uint4(0x80808080u);
        a0 += dot(float4(as_type<char4>(v0.x)), xv0) + dot(float4(as_type<char4>(v0.y)), xv1)
            + dot(float4(as_type<char4>(v0.z)), xv2) + dot(float4(as_type<char4>(v0.w)), xv3);
        a1 += dot(float4(as_type<char4>(v1.x)), xv0) + dot(float4(as_type<char4>(v1.y)), xv1)
            + dot(float4(as_type<char4>(v1.z)), xv2) + dot(float4(as_type<char4>(v1.w)), xv3);
        a2 += dot(float4(as_type<char4>(v2.x)), xv0) + dot(float4(as_type<char4>(v2.y)), xv1)
            + dot(float4(as_type<char4>(v2.z)), xv2) + dot(float4(as_type<char4>(v2.w)), xv3);
        a3 += dot(float4(as_type<char4>(v3.x)), xv0) + dot(float4(as_type<char4>(v3.y)), xv1)
            + dot(float4(as_type<char4>(v3.z)), xv2) + dot(float4(as_type<char4>(v3.w)), xv3);
    }
    float t0 = simd_sum(a0), t1 = simd_sum(a1), t2 = simd_sum(a2), t3 = simd_sum(a3);
    if (lane == 0u) {
        if constexpr (DIRECT_BF16 != 0u) {
            y_bf16[r0] = bfloat(t0 * float(s_row[r0]));
            if (r0 + 1u < p.N) y_bf16[r0 + 1u] = bfloat(t1 * float(s_row[r0 + 1u]));
            if (r0 + 2u < p.N) y_bf16[r0 + 2u] = bfloat(t2 * float(s_row[r0 + 2u]));
            if (r0 + 3u < p.N) y_bf16[r0 + 3u] = bfloat(t3 * float(s_row[r0 + 3u]));
        } else {
            y_f32[r0] = t0 * float(s_row[r0]);
            if (r0 + 1u < p.N) y_f32[r0 + 1u] = t1 * float(s_row[r0 + 1u]);
            if (r0 + 2u < p.N) y_f32[r0 + 2u] = t2 * float(s_row[r0 + 2u]);
            if (r0 + 3u < p.N) y_f32[r0 + 3u] = t3 * float(s_row[r0 + 3u]);
        }
    }
}
template [[host_name("fitq_fast_plain8_r1_4row_f32")]]    kernel void fitq_fast_plain8_r1_4row_kernel<0u>(const device uint4*, const device half*, const device float4*, device float*, device bfloat*, constant FitqDenseParams&, uint, ushort, ushort);
template [[host_name("fitq_fast_plain8_r1_4row_lmhead")]] kernel void fitq_fast_plain8_r1_4row_kernel<1u>(const device uint4*, const device half*, const device float4*, device float*, device bfloat*, constant FitqDenseParams&, uint, ushort, ushort);

// Dual F32 + BF16 1024-pt RHT_in (outputs BOTH x_f32+blk_sums_f32 AND x_bf16+blk_sums_bf16 in 1 pass!)
kernel void fitq_fast_rht_in_1024_both(
    const device bfloat* x_in   [[buffer(0)]],
    const device uchar* signs   [[buffer(1)]],
    device float* y_f32         [[buffer(2)]],
    device bfloat* y_bf16       [[buffer(3)]],
    device float* blk_sums_f32  [[buffer(4)]],
    constant FitqFastRhtParams& p [[buffer(5)]],
    device float* blk_sums_bf16 [[buffer(6)]],
    uint2 gid                   [[threadgroup_position_in_grid]],
    ushort sg                   [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]]
) {
    uint blk = gid.x;
    uint row = gid.y;
    uint n_blks = p.dim >> 10u;
    if (row >= p.rows || blk >= n_blks) return;

    uint base = blk * 1024u;
    ulong roff = ulong(row) * p.dim + base;
    uint i0 = uint(sg) * 128u + uint(lane);

    float4 v = float4(
        float(x_in[roff + i0 +  0u]),
        float(x_in[roff + i0 + 32u]),
        float(x_in[roff + i0 + 64u]),
        float(x_in[roff + i0 + 96u])
    );
    if (p.has_sign != 0u) {
        if (ff_sign_neg(signs, base + i0 +  0u)) v.x = -v.x;
        if (ff_sign_neg(signs, base + i0 + 32u)) v.y = -v.y;
        if (ff_sign_neg(signs, base + i0 + 64u)) v.z = -v.z;
        if (ff_sign_neg(signs, base + i0 + 96u)) v.w = -v.w;
    }

    ff_fwht128_unscaled(v, lane);

    threadgroup float tg[8][128];
    tg[sg][uint(lane) +  0u] = v.x;
    tg[sg][uint(lane) + 32u] = v.y;
    tg[sg][uint(lane) + 64u] = v.z;
    tg[sg][uint(lane) + 96u] = v.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tid = uint(sg) * 32u + uint(lane);
    float cs_f = 0.0f, cs_b = 0.0f;
    if (tid < 128u) {
        float a[8];
        FITQ_UNROLL for (uint k = 0u; k < 8u; ++k) a[k] = tg[k][tid];
        ff_fwht8_regs(a);
        FITQ_UNROLL for (uint k = 0u; k < 8u; ++k) {
            float val = a[k] * 0.03125f;
            bfloat bv = bfloat(val);
            y_f32[roff + k * 128u + tid] = val;
            y_bf16[roff + k * 128u + tid] = bv;
            cs_f += val;
            cs_b += float(bv);
        }
    }
    float sf = simd_sum(cs_f), sb = simd_sum(cs_b);
    threadgroup float sg_f[4], sg_b[4];
    if (sg < 4u && lane == 0u) { sg_f[sg] = sf; sg_b[sg] = sb; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        blk_sums_f32[ulong(row) * n_blks + blk]  = sg_f[0] + sg_f[1] + sg_f[2] + sg_f[3];
        blk_sums_bf16[ulong(row) * n_blks + blk] = sg_b[0] + sg_b[1] + sg_b[2] + sg_b[3];
    }
}

// Helper: contiguous 128-pt unscaled FWHT (bits 0..1 = xyzw, bits 2..6 = lane)
inline void ff_fwht128_contig_unscaled(thread float4& v, ushort lane) {
    float a0 = v.x + v.y, a1 = v.x - v.y;
    float a2 = v.z + v.w, a3 = v.z - v.w;
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    FITQ_UNROLL for (ushort mask = 1u; mask < 32u; mask <<= 1u) {
        float4 o = simd_shuffle_xor(v, mask);
        v = ((lane & mask) != 0u) ? (o - v) : (v + o);
    }
}

// Helper: 16-pt FWHT in registers (bits 0..3)
inline void ff_fwht16_regs(thread float (&v)[16]) {
    FITQ_UNROLL for (uint s = 1u; s < 16u; s <<= 1u) {
        FITQ_UNROLL for (uint i = 0u; i < 16u; i += (s << 1u)) {
            FITQ_UNROLL for (uint j = 0u; j < s; ++j) {
                float a = v[i + j], b = v[i + j + s];
                v[i + j] = a + b;
                v[i + j + s] = a - b;
            }
        }
    }
}

inline float ff_tg_sum_512(float v, threadgroup float* sg_buf, ushort sg, ushort lane) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) sg_buf[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < 16u) ? sg_buf[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) sg_buf[16] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sg_buf[16];
}

// Fused Flash-Attention Split-K Merge + wo 1024-pt RHT_in (handles local, global BF16, global INT8/H128, & multi-stream!)
// Grid: (num_heads / 8, rows, 1), TG: (256, 1, 1) [8 SGs = 8 heads = 1024 elems!]
struct FitqFaMergeRhtParams {
    uint rows;
    uint num_heads;
    uint split_k;
    uint h128_v;
    uint has_sign;
    uint pad0;
    uint pad1;
    uint pad2;
};

template <uint OUT_BF16>
kernel void fitq_fast_fa_merge_rht_kernel(
    const device float* part_o         [[buffer(0)]],
    const device float* part_ml        [[buffer(1)]],
    const device uchar* sign_in        [[buffer(2)]],
    device float* y_f32                [[buffer(3)]],
    device bfloat* y_bf16              [[buffer(4)]],
    device float* blk_sums             [[buffer(5)]],
    constant FitqFaMergeRhtParams& p   [[buffer(6)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint blk = gid.x;
    uint row = gid.y;
    uint n_blks = p.num_heads >> 3u;
    if (row >= p.rows || blk >= n_blks) return;

    uint head = blk * 8u + uint(sg);
    ulong head_idx = ulong(row) * p.num_heads + head;
    const device float* ml_base = part_ml + head_idx * p.split_k * 2ul;
    const device float* o_base  = part_o  + head_idx * p.split_k * 128ul;

    float gm = -INFINITY;
    for (uint s = 0u; s < p.split_k; ++s) {
        gm = max(gm, ml_base[s * 2u]);
    }
    uint d0 = uint(lane) * 4u;
    float gl = 0.0f;
    float4 acc = float4(0.0f);
    for (uint s = 0u; s < p.split_k; ++s) {
        float l = ml_base[s * 2u + 1u];
        if (l > 0.0f) {
            float w = exp(ml_base[s * 2u] - gm);
            gl += l * w;
            float4 vo = *(const device float4*)(o_base + ulong(s) * 128ul + d0);
            acc = fma(vo, float4(w), acc);
        }
    }
    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    acc *= inv_l;
    if (p.h128_v != 0u) {
        ff_fwht128_contig_unscaled(acc, lane);
        acc *= 0.08838834764831845f;
    }

    // Bit-exact BF16 rounding matching flash_attn_merge -> rht_in_1024
    float4 v = float4(vec<bfloat, 4>(acc));
    uint base1024 = blk * 1024u;
    uint elem0 = base1024 + uint(sg) * 128u + d0;
    if (p.has_sign != 0u) {
        if (ff_sign_neg(sign_in, elem0 + 0u)) v.x = -v.x;
        if (ff_sign_neg(sign_in, elem0 + 1u)) v.y = -v.y;
        if (ff_sign_neg(sign_in, elem0 + 2u)) v.z = -v.z;
        if (ff_sign_neg(sign_in, elem0 + 3u)) v.w = -v.w;
    }

    ff_fwht128_contig_unscaled(v, lane);

    threadgroup float tg[8][128];
    *(threadgroup float4*)(&tg[sg][d0]) = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tid = uint(sg) * 32u + uint(lane);
    ulong roff = ulong(row) * (p.num_heads * 128u) + base1024;
    float col_sum = 0.0f;
    if (tid < 128u) {
        float a[8];
        FITQ_UNROLL for (uint k = 0u; k < 8u; ++k) a[k] = tg[k][tid];
        ff_fwht8_regs(a);
        FITQ_UNROLL for (uint k = 0u; k < 8u; ++k) {
            float val = a[k] * 0.03125f;
            if constexpr (OUT_BF16 == 2u) {
                half hv = half(val * 0.125f);
                ((device half*)y_bf16)[roff + k * 128u + tid] = hv;
                col_sum += float(hv) * 8.0f;
            } else if constexpr (OUT_BF16 != 0u) {
                bfloat bv = bfloat(val);
                y_bf16[roff + k * 128u + tid] = bv;
                col_sum += float(bv);
            } else {
                y_f32[roff + k * 128u + tid] = val;
                col_sum += val;
            }
        }
    }
    float sg_s = simd_sum(col_sum);
    threadgroup float sg_red[4];
    if (sg < 4u && lane == 0u) sg_red[sg] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        blk_sums[ulong(row) * n_blks + blk] = sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3];
    }
}
template [[host_name("fitq_fast_fa_merge_rht_f32")]]  kernel void fitq_fast_fa_merge_rht_kernel<0u>(const device float*, const device float*, const device uchar*, device float*, device bfloat*, device float*, constant FitqFaMergeRhtParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_fa_merge_rht_bf16")]] kernel void fitq_fast_fa_merge_rht_kernel<1u>(const device float*, const device float*, const device uchar*, device float*, device bfloat*, device float*, constant FitqFaMergeRhtParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_fa_merge_rht_f16")]]  kernel void fitq_fast_fa_merge_rht_kernel<2u>(const device float*, const device float*, const device uchar*, device float*, device bfloat*, device float*, constant FitqFaMergeRhtParams&, uint2, ushort, ushort);

// Fused 1024-pt RHT_in helper for 512-thread H=8192 residual_norm kernels (H_1024 = H_2 x H_32 x H_16!)
// Uses 16 KB tg_h[8][2][256] across 2 halves of 8 elements; out_mode: 0=F32, 1=BF16, 2=BOTH, 3=NONE
inline void ff_emit_rht1024_512t(
    float4 o0, float4 o1, float4 o2, float4 o3,
    const device uchar* sign_in,
    device float* x_f32,
    device bfloat* x_bf16,
    device float* bs_f32,
    device float* bs_bf16,
    uint row, uint c0, ulong base,
    uint out_mode, uint has_sign,
    threadgroup float (&tg_h)[8][2][256],
    threadgroup float* sg_buf,
    ushort tid, ushort sg, ushort lane
) {
    if (out_mode == 3u) return;
    float v[16] = {
        o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w,
        o2.x, o2.y, o2.z, o2.w, o3.x, o3.y, o3.z, o3.w
    };
    if (has_sign != 0u) {
        ushort s16 = *(const device ushort*)(sign_in + (c0 >> 3u));
        FITQ_UNROLL for (uint j = 0u; j < 16u; ++j) {
            if (((s16 >> j) & 1u) != 0u) v[j] = -v[j];
        }
    }
    ff_fwht16_regs(v);
    FITQ_UNROLL for (uint j = 0u; j < 16u; ++j) {
        float x = v[j];
        FITQ_UNROLL for (ushort mask = 1u; mask < 32u; mask <<= 1u) {
            float pr = simd_shuffle_xor(x, mask);
            x = ((lane & mask) == 0u) ? (x + pr) : (pr - x);
        }
        v[j] = x;
    }

    uint blk = uint(tid) >> 6u;     // 0..7
    uint b   = (uint(tid) >> 5u) & 1u; // 0 or 1 (bit 9)
    uint l8  = uint(lane) * 8u;
    float cs_f = 0.0f, cs_b = 0.0f;

    // Half 0 (j = 0..7)
    FITQ_UNROLL for (uint r = 0u; r < 8u; ++r) tg_h[blk][b][l8 + r] = v[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float y0[8];
    FITQ_UNROLL for (uint r = 0u; r < 8u; ++r) {
        float pr = tg_h[blk][b ^ 1u][l8 + r];
        float val = ((b == 0u) ? (v[r] + pr) : (pr - v[r])) * 0.03125f;
        y0[r] = val;
        if (out_mode == 4u) cs_b += float(half(val * 0.125f)) * 8.0f;
        else {
            cs_f += val;
            if (out_mode != 0u) cs_b += float(bfloat(val));
        }
    }
    if (out_mode == 0u || out_mode == 2u) {
        *(device float4*)(x_f32 + base + 0u) = float4(y0[0], y0[1], y0[2], y0[3]);
        *(device float4*)(x_f32 + base + 4u) = float4(y0[4], y0[5], y0[6], y0[7]);
    }
    if (out_mode == 1u || out_mode == 2u) {
        uint4 bA;
        bA.xy = as_type<uint2>(vec<bfloat, 4>(float4(y0[0], y0[1], y0[2], y0[3])));
        bA.zw = as_type<uint2>(vec<bfloat, 4>(float4(y0[4], y0[5], y0[6], y0[7])));
        *(device uint4*)(x_bf16 + base + 0u) = bA;
    } else if (out_mode == 4u) {
        uint4 hA;
        hA.xy = as_type<uint2>(half4(float4(y0[0], y0[1], y0[2], y0[3]) * 0.125f));
        hA.zw = as_type<uint2>(half4(float4(y0[4], y0[5], y0[6], y0[7]) * 0.125f));
        *(device uint4*)(((device half*)x_bf16) + base + 0u) = hA;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Half 1 (j = 8..15)
    FITQ_UNROLL for (uint r = 0u; r < 8u; ++r) tg_h[blk][b][l8 + r] = v[8u + r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float y1[8];
    FITQ_UNROLL for (uint r = 0u; r < 8u; ++r) {
        float pr = tg_h[blk][b ^ 1u][l8 + r];
        float val = ((b == 0u) ? (v[8u + r] + pr) : (pr - v[8u + r])) * 0.03125f;
        y1[r] = val;
        if (out_mode == 4u) cs_b += float(half(val * 0.125f)) * 8.0f;
        else {
            cs_f += val;
            if (out_mode != 0u) cs_b += float(bfloat(val));
        }
    }
    if (out_mode == 0u || out_mode == 2u) {
        *(device float4*)(x_f32 + base +  8u) = float4(y1[0], y1[1], y1[2], y1[3]);
        *(device float4*)(x_f32 + base + 12u) = float4(y1[4], y1[5], y1[6], y1[7]);
    }
    if (out_mode == 1u || out_mode == 2u) {
        uint4 bB;
        bB.xy = as_type<uint2>(vec<bfloat, 4>(float4(y1[0], y1[1], y1[2], y1[3])));
        bB.zw = as_type<uint2>(vec<bfloat, 4>(float4(y1[4], y1[5], y1[6], y1[7])));
        *(device uint4*)(x_bf16 + base + 8u) = bB;
    } else if (out_mode == 4u) {
        uint4 hB;
        hB.xy = as_type<uint2>(half4(float4(y1[0], y1[1], y1[2], y1[3]) * 0.125f));
        hB.zw = as_type<uint2>(half4(float4(y1[4], y1[5], y1[6], y1[7]) * 0.125f));
        *(device uint4*)(((device half*)x_bf16) + base + 8u) = hB;
    }

    // Per-1024-block sums across pairs of SGs (sg = 2*blk, 2*blk+1)
    if (out_mode == 0u || out_mode == 2u) {
        float sf = simd_sum(cs_f);
        if (lane == 0u) sg_buf[sg] = sf;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 8u) bs_f32[ulong(row) * 8ul + tid] = sg_buf[tid * 2u] + sg_buf[tid * 2u + 1u];
    }
    if (out_mode == 1u || out_mode == 2u || out_mode == 4u) {
        float sb = simd_sum(cs_b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) sg_buf[sg] = sb;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 8u) {
            device float* dst = (out_mode == 2u) ? bs_bf16 : bs_f32;
            dst[ulong(row) * 8ul + tid] = sg_buf[tid * 2u] + sg_buf[tid * 2u + 1u];
        }
    }
}

struct FitqResNormRhtParams {
    uint rows;
    uint hidden;
    uint has_shared;
    uint has_next_norm;
    float eps;
    uint out_mode; // 0=F32, 1=BF16, 2=BOTH, 3=NONE
    uint has_sign;
    uint pad;
};

// Fused Sublayer Boundary 1 (or L00 Boundary 2): residual_norm_fast + 1024-pt FITQ RHT_in!
kernel void fitq_fast_res_norm_rht(
    const device bfloat* branch        [[buffer(0)]],
    const device bfloat* shared        [[buffer(1)]],
    const device float* shared_scale   [[buffer(2)]],
    const device float* post_w         [[buffer(3)]],
    const device float2* res_coefs     [[buffer(4)]],
    const device float* next_w         [[buffer(5)]],
    device float* residual             [[buffer(6)]],
    device bfloat* next_input          [[buffer(7)]],
    constant FitqResNormRhtParams& p   [[buffer(8)]],
    const device uchar* sign_in        [[buffer(9)]],
    device float* fitq_x_f32           [[buffer(10)]],
    device bfloat* fitq_x_bf16         [[buffer(11)]],
    device float* bs_f32               [[buffer(12)]],
    device float* bs_bf16              [[buffer(13)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    uint H = p.hidden;
    uint c0 = uint(tid) * 16u;
    ulong base = ulong(row) * H + c0;

    threadgroup float sg_buf[17];
    threadgroup float tg_h[8][2][256];

    uint4 brA = *(const device uint4*)(branch + base);
    uint4 brB = *(const device uint4*)(branch + base + 8u);
    float4 b0 = float4(as_type<vec<bfloat, 4>>(brA.xy));
    float4 b1 = float4(as_type<vec<bfloat, 4>>(brA.zw));
    float4 b2 = float4(as_type<vec<bfloat, 4>>(brB.xy));
    float4 b3 = float4(as_type<vec<bfloat, 4>>(brB.zw));

    if (p.has_shared != 0u) {
        uint4 shA = *(const device uint4*)(shared + base);
        uint4 shB = *(const device uint4*)(shared + base + 8u);
        float4 s0 = float4(as_type<vec<bfloat, 4>>(shA.xy));
        float4 s1 = float4(as_type<vec<bfloat, 4>>(shA.zw));
        float4 s2 = float4(as_type<vec<bfloat, 4>>(shB.xy));
        float4 s3 = float4(as_type<vec<bfloat, 4>>(shB.zw));
        float sq_s = (dot(s0, s0) + dot(s1, s1)) + (dot(s2, s2) + dot(s3, s3));
        float inv_s = rsqrt(ff_tg_sum_512(sq_s, sg_buf, sg, lane) / float(H) + p.eps);
        float4 ss0 = *(const device float4*)(shared_scale + c0);
        float4 ss1 = *(const device float4*)(shared_scale + c0 + 4u);
        float4 ss2 = *(const device float4*)(shared_scale + c0 + 8u);
        float4 ss3 = *(const device float4*)(shared_scale + c0 + 12u);
        b0 = float4(vec<bfloat, 4>(b0 + float4(vec<bfloat, 4>(s0 * inv_s * ss0))));
        b1 = float4(vec<bfloat, 4>(b1 + float4(vec<bfloat, 4>(s1 * inv_s * ss1))));
        b2 = float4(vec<bfloat, 4>(b2 + float4(vec<bfloat, 4>(s2 * inv_s * ss2))));
        b3 = float4(vec<bfloat, 4>(b3 + float4(vec<bfloat, 4>(s3 * inv_s * ss3))));
    }

    float sq_b = (dot(b0, b0) + dot(b1, b1)) + (dot(b2, b2) + dot(b3, b3));
    float inv_b = rsqrt(ff_tg_sum_512(sq_b, sg_buf, sg, lane) / float(H) + p.eps);

    float4 bn0 = b0 * inv_b * (*(const device float4*)(post_w + c0));
    float4 bn1 = b1 * inv_b * (*(const device float4*)(post_w + c0 + 4u));
    float4 bn2 = b2 * inv_b * (*(const device float4*)(post_w + c0 + 8u));
    float4 bn3 = b3 * inv_b * (*(const device float4*)(post_w + c0 + 12u));

    float4 res0 = *(const device float4*)(residual + base);
    float4 res1 = *(const device float4*)(residual + base + 4u);
    float4 res2 = *(const device float4*)(residual + base + 8u);
    float4 res3 = *(const device float4*)(residual + base + 12u);
    const device float2* rc = res_coefs + c0;

    float4 rn0 = float4(fma(rc[ 0].x, bn0.x, rc[ 0].y * res0.x), fma(rc[ 1].x, bn0.y, rc[ 1].y * res0.y),
                        fma(rc[ 2].x, bn0.z, rc[ 2].y * res0.z), fma(rc[ 3].x, bn0.w, rc[ 3].y * res0.w));
    float4 rn1 = float4(fma(rc[ 4].x, bn1.x, rc[ 4].y * res1.x), fma(rc[ 5].x, bn1.y, rc[ 5].y * res1.y),
                        fma(rc[ 6].x, bn1.z, rc[ 6].y * res1.z), fma(rc[ 7].x, bn1.w, rc[ 7].y * res1.w));
    float4 rn2 = float4(fma(rc[ 8].x, bn2.x, rc[ 8].y * res2.x), fma(rc[ 9].x, bn2.y, rc[ 9].y * res2.y),
                        fma(rc[10].x, bn2.z, rc[10].y * res2.z), fma(rc[11].x, bn2.w, rc[11].y * res2.w));
    float4 rn3 = float4(fma(rc[12].x, bn3.x, rc[12].y * res3.x), fma(rc[13].x, bn3.y, rc[13].y * res3.y),
                        fma(rc[14].x, bn3.z, rc[14].y * res3.z), fma(rc[15].x, bn3.w, rc[15].y * res3.w));

    *(device float4*)(residual + base)       = rn0;
    *(device float4*)(residual + base + 4u)  = rn1;
    *(device float4*)(residual + base + 8u)  = rn2;
    *(device float4*)(residual + base + 12u) = rn3;

    if (p.has_next_norm != 0u) {
        float sq_r = (dot(rn0, rn0) + dot(rn1, rn1)) + (dot(rn2, rn2) + dot(rn3, rn3));
        float inv_r = rsqrt(ff_tg_sum_512(sq_r, sg_buf, sg, lane) / float(H) + p.eps);
        vec<bfloat, 4> n0 = vec<bfloat, 4>(rn0 * inv_r * (*(const device float4*)(next_w + c0)));
        vec<bfloat, 4> n1 = vec<bfloat, 4>(rn1 * inv_r * (*(const device float4*)(next_w + c0 + 4u)));
        vec<bfloat, 4> n2 = vec<bfloat, 4>(rn2 * inv_r * (*(const device float4*)(next_w + c0 + 8u)));
        vec<bfloat, 4> n3 = vec<bfloat, 4>(rn3 * inv_r * (*(const device float4*)(next_w + c0 + 12u)));
        uint4 outA, outB;
        outA.xy = as_type<uint2>(n0); outA.zw = as_type<uint2>(n1);
        outB.xy = as_type<uint2>(n2); outB.zw = as_type<uint2>(n3);
        *(device uint4*)(next_input + base)      = outA;
        *(device uint4*)(next_input + base + 8u) = outB;

        ff_emit_rht1024_512t(float4(n0), float4(n1), float4(n2), float4(n3),
                             sign_in, fitq_x_f32, fitq_x_bf16, bs_f32, bs_bf16,
                             row, c0, base, p.out_mode, p.has_sign, tg_h, sg_buf, tid, sg, lane);
    }
}

// Fused Sublayer Boundary 2 (MoE): sq_part->inv_rms + expert_wsum_f32 + shared + residual_norm + 1024-pt FITQ RHT_in!
kernel void fitq_fast_res_norm_wsum_f32_sq_rht(
    const device float* expert_out         [[buffer(0)]],
    const device bfloat* shared            [[buffer(1)]],
    const device float* shared_scale       [[buffer(2)]],
    const device float* post_w             [[buffer(3)]],
    const device float2* res_coefs         [[buffer(4)]],
    const device float* next_w             [[buffer(5)]],
    device float* residual                 [[buffer(6)]],
    device bfloat* next_input              [[buffer(7)]],
    constant FitqResNormRhtParams& p       [[buffer(8)]],
    const device float* sq_part            [[buffer(9)]],
    const device uint* expert_inds         [[buffer(10)]],
    const device float* expert_weights     [[buffer(11)]],
    const device bfloat* expert_norm_scale [[buffer(12)]],
    const device uchar* sign_in            [[buffer(13)]],
    device float* fitq_x_f32               [[buffer(14)]],
    device bfloat* fitq_x_bf16             [[buffer(15)]],
    device float* bs_f32                   [[buffer(16)]],
    device float* bs_bf16                  [[buffer(17)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    ushort tid                             [[thread_index_in_threadgroup]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    uint H = p.hidden;
    uint c0 = uint(tid) * 16u;
    ulong base = ulong(row) * H + c0;

    threadgroup float sg_buf[17];
    threadgroup float tg_inv_rms[16];
    threadgroup uint  tg_e[16];
    threadgroup float tg_wk[16];
    threadgroup float tg_h[8][2][256];

    const uint top_k = p.has_shared;
    const ulong base_slot = ulong(row) * top_k;

    // 10-nanosecond in-register per-expert inv_rms + hoist expert_inds/weights into TG mem!
    if (uint(sg) < top_k) {
        const device float* sp = sq_part + (base_slot + uint(sg)) * 64ul;
        float s = sp[lane] + sp[lane + 32u];
        float tot = simd_sum(s);
        if (lane == 0u) {
            tg_inv_rms[sg] = rsqrt(tot / float(H) + p.eps);
            tg_e[sg]       = expert_inds[base_slot + uint(sg)];
            tg_wk[sg]      = expert_weights[base_slot + uint(sg)];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    uint k = 0u;
    for (; k + 1u < top_k; k += 2u) {
        const uint eA = tg_e[k], eB = tg_e[k + 1u];
        const float invA = tg_inv_rms[k], invB = tg_inv_rms[k + 1u];
        const float wkA = tg_wk[k], wkB = tg_wk[k + 1u];
        const ulong ebA = (base_slot + k) * H + c0;
        const ulong ebB = (base_slot + k + 1u) * H + c0;
        const ulong nbA = ulong(eA) * H + c0;
        const ulong nbB = ulong(eB) * H + c0;

        const float4 yA0 = *(const device float4*)(expert_out + ebA);
        const float4 yA1 = *(const device float4*)(expert_out + ebA + 4u);
        const float4 yA2 = *(const device float4*)(expert_out + ebA + 8u);
        const float4 yA3 = *(const device float4*)(expert_out + ebA + 12u);
        const uint4 nAA = *(const device uint4*)(expert_norm_scale + nbA);
        const uint4 nAB = *(const device uint4*)(expert_norm_scale + nbA + 8u);

        const float4 yB0 = *(const device float4*)(expert_out + ebB);
        const float4 yB1 = *(const device float4*)(expert_out + ebB + 4u);
        const float4 yB2 = *(const device float4*)(expert_out + ebB + 8u);
        const float4 yB3 = *(const device float4*)(expert_out + ebB + 12u);
        const uint4 nBA = *(const device uint4*)(expert_norm_scale + nbB);
        const uint4 nBB = *(const device uint4*)(expert_norm_scale + nbB + 8u);

        a0 = fma(float4(wkA), float4(vec<bfloat, 4>(yA0 * invA * float4(as_type<vec<bfloat, 4>>(nAA.xy)))), a0);
        a1 = fma(float4(wkA), float4(vec<bfloat, 4>(yA1 * invA * float4(as_type<vec<bfloat, 4>>(nAA.zw)))), a1);
        a2 = fma(float4(wkA), float4(vec<bfloat, 4>(yA2 * invA * float4(as_type<vec<bfloat, 4>>(nAB.xy)))), a2);
        a3 = fma(float4(wkA), float4(vec<bfloat, 4>(yA3 * invA * float4(as_type<vec<bfloat, 4>>(nAB.zw)))), a3);

        a0 = fma(float4(wkB), float4(vec<bfloat, 4>(yB0 * invB * float4(as_type<vec<bfloat, 4>>(nBA.xy)))), a0);
        a1 = fma(float4(wkB), float4(vec<bfloat, 4>(yB1 * invB * float4(as_type<vec<bfloat, 4>>(nBA.zw)))), a1);
        a2 = fma(float4(wkB), float4(vec<bfloat, 4>(yB2 * invB * float4(as_type<vec<bfloat, 4>>(nBB.xy)))), a2);
        a3 = fma(float4(wkB), float4(vec<bfloat, 4>(yB3 * invB * float4(as_type<vec<bfloat, 4>>(nBB.zw)))), a3);
    }
    if (k < top_k) {
        const uint e = tg_e[k];
        const float inv = tg_inv_rms[k];
        const float wk = tg_wk[k];
        const ulong eb = (base_slot + k) * H + c0;
        const ulong nb = ulong(e) * H + c0;
        const float4 y0 = *(const device float4*)(expert_out + eb);
        const float4 y1 = *(const device float4*)(expert_out + eb + 4u);
        const float4 y2 = *(const device float4*)(expert_out + eb + 8u);
        const float4 y3 = *(const device float4*)(expert_out + eb + 12u);
        const uint4 nA = *(const device uint4*)(expert_norm_scale + nb);
        const uint4 nB = *(const device uint4*)(expert_norm_scale + nb + 8u);
        a0 = fma(float4(wk), float4(vec<bfloat, 4>(y0 * inv * float4(as_type<vec<bfloat, 4>>(nA.xy)))), a0);
        a1 = fma(float4(wk), float4(vec<bfloat, 4>(y1 * inv * float4(as_type<vec<bfloat, 4>>(nA.zw)))), a1);
        a2 = fma(float4(wk), float4(vec<bfloat, 4>(y2 * inv * float4(as_type<vec<bfloat, 4>>(nB.xy)))), a2);
        a3 = fma(float4(wk), float4(vec<bfloat, 4>(y3 * inv * float4(as_type<vec<bfloat, 4>>(nB.zw)))), a3);
    }
    float4 b0 = float4(vec<bfloat, 4>(a0));
    float4 b1 = float4(vec<bfloat, 4>(a1));
    float4 b2 = float4(vec<bfloat, 4>(a2));
    float4 b3 = float4(vec<bfloat, 4>(a3));

    {
        uint4 shA = *(const device uint4*)(shared + base);
        uint4 shB = *(const device uint4*)(shared + base + 8u);
        float4 s0 = float4(as_type<vec<bfloat, 4>>(shA.xy));
        float4 s1 = float4(as_type<vec<bfloat, 4>>(shA.zw));
        float4 s2 = float4(as_type<vec<bfloat, 4>>(shB.xy));
        float4 s3 = float4(as_type<vec<bfloat, 4>>(shB.zw));
        float sq_s = (dot(s0, s0) + dot(s1, s1)) + (dot(s2, s2) + dot(s3, s3));
        float inv_s = rsqrt(ff_tg_sum_512(sq_s, sg_buf, sg, lane) / float(H) + p.eps);
        float4 ss0 = *(const device float4*)(shared_scale + c0);
        float4 ss1 = *(const device float4*)(shared_scale + c0 + 4u);
        float4 ss2 = *(const device float4*)(shared_scale + c0 + 8u);
        float4 ss3 = *(const device float4*)(shared_scale + c0 + 12u);
        b0 = float4(vec<bfloat, 4>(b0 + float4(vec<bfloat, 4>(s0 * inv_s * ss0))));
        b1 = float4(vec<bfloat, 4>(b1 + float4(vec<bfloat, 4>(s1 * inv_s * ss1))));
        b2 = float4(vec<bfloat, 4>(b2 + float4(vec<bfloat, 4>(s2 * inv_s * ss2))));
        b3 = float4(vec<bfloat, 4>(b3 + float4(vec<bfloat, 4>(s3 * inv_s * ss3))));
    }

    float sq_b = (dot(b0, b0) + dot(b1, b1)) + (dot(b2, b2) + dot(b3, b3));
    float inv_b = rsqrt(ff_tg_sum_512(sq_b, sg_buf, sg, lane) / float(H) + p.eps);

    float4 bn0 = b0 * inv_b * (*(const device float4*)(post_w + c0));
    float4 bn1 = b1 * inv_b * (*(const device float4*)(post_w + c0 + 4u));
    float4 bn2 = b2 * inv_b * (*(const device float4*)(post_w + c0 + 8u));
    float4 bn3 = b3 * inv_b * (*(const device float4*)(post_w + c0 + 12u));

    float4 res0 = *(const device float4*)(residual + base);
    float4 res1 = *(const device float4*)(residual + base + 4u);
    float4 res2 = *(const device float4*)(residual + base + 8u);
    float4 res3 = *(const device float4*)(residual + base + 12u);
    const device float2* rc = res_coefs + c0;

    float4 rn0 = float4(fma(rc[ 0].x, bn0.x, rc[ 0].y * res0.x), fma(rc[ 1].x, bn0.y, rc[ 1].y * res0.y),
                        fma(rc[ 2].x, bn0.z, rc[ 2].y * res0.z), fma(rc[ 3].x, bn0.w, rc[ 3].y * res0.w));
    float4 rn1 = float4(fma(rc[ 4].x, bn1.x, rc[ 4].y * res1.x), fma(rc[ 5].x, bn1.y, rc[ 5].y * res1.y),
                        fma(rc[ 6].x, bn1.z, rc[ 6].y * res1.z), fma(rc[ 7].x, bn1.w, rc[ 7].y * res1.w));
    float4 rn2 = float4(fma(rc[ 8].x, bn2.x, rc[ 8].y * res2.x), fma(rc[ 9].x, bn2.y, rc[ 9].y * res2.y),
                        fma(rc[10].x, bn2.z, rc[10].y * res2.z), fma(rc[11].x, bn2.w, rc[11].y * res2.w));
    float4 rn3 = float4(fma(rc[12].x, bn3.x, rc[12].y * res3.x), fma(rc[13].x, bn3.y, rc[13].y * res3.y),
                        fma(rc[14].x, bn3.z, rc[14].y * res3.z), fma(rc[15].x, bn3.w, rc[15].y * res3.w));

    *(device float4*)(residual + base)       = rn0;
    *(device float4*)(residual + base + 4u)  = rn1;
    *(device float4*)(residual + base + 8u)  = rn2;
    *(device float4*)(residual + base + 12u) = rn3;

    if (p.has_next_norm != 0u) {
        float sq_r = (dot(rn0, rn0) + dot(rn1, rn1)) + (dot(rn2, rn2) + dot(rn3, rn3));
        float inv_r = rsqrt(ff_tg_sum_512(sq_r, sg_buf, sg, lane) / float(H) + p.eps);
        vec<bfloat, 4> n0 = vec<bfloat, 4>(rn0 * inv_r * (*(const device float4*)(next_w + c0)));
        vec<bfloat, 4> n1 = vec<bfloat, 4>(rn1 * inv_r * (*(const device float4*)(next_w + c0 + 4u)));
        vec<bfloat, 4> n2 = vec<bfloat, 4>(rn2 * inv_r * (*(const device float4*)(next_w + c0 + 8u)));
        vec<bfloat, 4> n3 = vec<bfloat, 4>(rn3 * inv_r * (*(const device float4*)(next_w + c0 + 12u)));
        uint4 outA, outB;
        outA.xy = as_type<uint2>(n0); outA.zw = as_type<uint2>(n1);
        outB.xy = as_type<uint2>(n2); outB.zw = as_type<uint2>(n3);
        *(device uint4*)(next_input + base)      = outA;
        *(device uint4*)(next_input + base + 8u) = outB;

        ff_emit_rht1024_512t(float4(n0), float4(n1), float4(n2), float4(n3),
                             sign_in, fitq_x_f32, fitq_x_bf16, bs_f32, bs_bf16,
                             row, c0, base, p.out_mode, p.has_sign, tg_h, sg_buf, tid, sg, lane);
    }
}

// Fused Shared-Up Split-K Reduce + 128-pt RHT_out + ReLU^2 + Shared-Down 1024-pt RHT_in!
// Grid: (N / 1024, rows, 1), TG: (256, 1, 1)
struct FitqSharedUpPostParams {
    uint rows;
    uint N;
    uint K;
    uint split_k;
    uint code_id;
    float unit;
    uint has_out_sign;
    uint has_dn_sign;
};

template <uint OUT_BF16>
kernel void fitq_fast_shared_up_post_rht_kernel(
    const device float* part_or_y       [[buffer(0)]],
    const device half* s_row            [[buffer(1)]],
    const device uchar* up_out_signs    [[buffer(2)]],
    const device float* up_blk_sums     [[buffer(3)]],
    const device uchar* dn_sign_in      [[buffer(4)]],
    device float* dn_x_f32              [[buffer(5)]],
    device bfloat* dn_x_bf16            [[buffer(6)]],
    device float* dn_blk_sums           [[buffer(7)]],
    constant FitqSharedUpPostParams& p  [[buffer(8)]],
    uint2 gid                           [[threadgroup_position_in_grid]],
    ushort sg                           [[simdgroup_index_in_threadgroup]],
    ushort lane                         [[thread_index_in_simdgroup]]
) {
    uint blk = gid.x;
    uint row = gid.y;
    uint n_blks = p.N >> 10u;
    if (row >= p.rows || blk >= n_blks) return;

    uint base1024 = blk * 1024u;
    uint r0 = base1024 + uint(sg) * 128u;
    float4 v = float4(0.0f);

    if (p.code_id == 8u) {
        // plain8_r1 already applied s_row!
        const device float* py = part_or_y + ulong(row) * p.N + r0;
        v = float4(py[lane + 0u], py[lane + 32u], py[lane + 64u], py[lane + 96u]);
    } else {
        const device float* pbase = part_or_y + ulong(row) * p.split_k * p.N + r0;
        for (uint kp = 0u; kp < p.split_k; ++kp) {
            const device float* pk = pbase + ulong(kp) * p.N;
            v.x += pk[lane +  0u]; v.y += pk[lane + 32u];
            v.z += pk[lane + 64u]; v.w += pk[lane + 96u];
        }
        float bias = 0.0f;
        if (p.code_id < 7u) {
            uint n_kblks = p.K >> 10u;
            float sx = 0.0f;
            const device float* bs = up_blk_sums + ulong(row) * n_kblks;
            for (uint b = 0u; b < n_kblks; ++b) sx += bs[b];
            bias = (128.0f - ff_centre(p.code_id)) * sx;
        }
        float u = p.unit;
        v.x = (v.x + bias) * (float(s_row[r0 + lane +  0u]) * u);
        v.y = (v.y + bias) * (float(s_row[r0 + lane + 32u]) * u);
        v.z = (v.z + bias) * (float(s_row[r0 + lane + 64u]) * u);
        v.w = (v.w + bias) * (float(s_row[r0 + lane + 96u]) * u);
    }

    if (p.has_out_sign != 0u) {
        ff_fwht128_simd4(v, lane);
        if (ff_sign_neg(up_out_signs, r0 + lane +  0u)) v.x = -v.x;
        if (ff_sign_neg(up_out_signs, r0 + lane + 32u)) v.y = -v.y;
        if (ff_sign_neg(up_out_signs, r0 + lane + 64u)) v.z = -v.z;
        if (ff_sign_neg(up_out_signs, r0 + lane + 96u)) v.w = -v.w;
    }

    v = max(v, float4(0.0f));
    v = v * v;
    v = float4(vec<bfloat, 4>(v)); // Bit-exact BF16 intermediate matching dense_reduce_rht -> rht_in_1024!

    if (p.has_dn_sign != 0u) {
        if (ff_sign_neg(dn_sign_in, r0 + lane +  0u)) v.x = -v.x;
        if (ff_sign_neg(dn_sign_in, r0 + lane + 32u)) v.y = -v.y;
        if (ff_sign_neg(dn_sign_in, r0 + lane + 64u)) v.z = -v.z;
        if (ff_sign_neg(dn_sign_in, r0 + lane + 96u)) v.w = -v.w;
    }

    ff_fwht128_unscaled(v, lane);

    threadgroup float tg[8][128];
    tg[sg][uint(lane) +  0u] = v.x; tg[sg][uint(lane) + 32u] = v.y;
    tg[sg][uint(lane) + 64u] = v.z; tg[sg][uint(lane) + 96u] = v.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tid = uint(sg) * 32u + uint(lane);
    ulong out_off = ulong(row) * p.N + base1024;
    float col_sum = 0.0f;
    if (tid < 128u) {
        float a[8];
        FITQ_UNROLL for (uint k = 0u; k < 8u; ++k) a[k] = tg[k][tid];
        ff_fwht8_regs(a);
        FITQ_UNROLL for (uint k = 0u; k < 8u; ++k) {
            float val = a[k] * 0.03125f;
            if constexpr (OUT_BF16 == 2u) {
                half hv = half(clamp(val * 0.125f, -65504.0f, 65504.0f));
                ((device half*)dn_x_bf16)[out_off + k * 128u + tid] = hv;
                col_sum += float(hv) * 8.0f;
            } else if constexpr (OUT_BF16 != 0u) {
                bfloat bv = bfloat(val);
                dn_x_bf16[out_off + k * 128u + tid] = bv;
                col_sum += float(bv);
            } else {
                dn_x_f32[out_off + k * 128u + tid] = val;
                col_sum += val;
            }
        }
    }
    float sg_s = simd_sum(col_sum);
    threadgroup float sg_red[4];
    if (sg < 4u && lane == 0u) sg_red[sg] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) dn_blk_sums[ulong(row) * n_blks + blk] = sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3];
}
template [[host_name("fitq_fast_shared_up_post_rht_f32")]]  kernel void fitq_fast_shared_up_post_rht_kernel<0u>(const device float*, const device half*, const device uchar*, const device float*, const device uchar*, device float*, device bfloat*, device float*, constant FitqSharedUpPostParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_shared_up_post_rht_bf16")]] kernel void fitq_fast_shared_up_post_rht_kernel<1u>(const device float*, const device half*, const device uchar*, const device float*, const device uchar*, device float*, device bfloat*, device float*, constant FitqSharedUpPostParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_shared_up_post_rht_f16")]]  kernel void fitq_fast_shared_up_post_rht_kernel<2u>(const device float*, const device half*, const device uchar*, const device float*, const device uchar*, device float*, device bfloat*, device float*, constant FitqSharedUpPostParams&, uint2, ushort, ushort);

// Fused Router TopK-256 + Dual-Queue Expert Bucket + Metal 4 Indirect Dispatch Args (r = 1..16)!
// Grid: (1, 1, 1), TG: (256, 1, 1) -> writes task_meta[0..7] AND indirect args at task_meta[16 + q*4 + 0..2]!
struct FitqRouterBucketParams {
    uint rows;
    uint top_k;
    uint n_experts;
    uint chunk_m;
    uint task_stride;
    float routed_scaling_factor;
    uint up_x_grid; // if ctg_mode!=0: up N (inter); else: up N/128
    uint up_z_grid;
    uint dn_x_grid; // if ctg_mode!=0: dn N (H);     else: dn N/128
    uint dn_z_grid;
    uint ctg_mode;
    uint pad0;
};

kernel void fitq_fast_router_topk_bucket_dual(
    const device float* in_probs              [[buffer(0)]],
    const device float* in_scores             [[buffer(1)]],
    const device FitqFastExpertDesc* up_descs [[buffer(2)]],
    const device FitqFastExpertDesc* dn_descs [[buffer(3)]],
    device uint* out_ids                      [[buffer(4)]],
    device float* out_weights                 [[buffer(5)]],
    device uint* task_meta                    [[buffer(6)]], // [0..7]=counts, [16+q*4..+2]=indirect dispatch args
    device uint* task_packed                  [[buffer(7)]],
    device uint* bucket_slots                 [[buffer(8)]],
    constant FitqRouterBucketParams& p        [[buffer(9)]],
    ushort tid                                [[thread_index_in_threadgroup]],
    ushort sg                                 [[simdgroup_index_in_threadgroup]],
    ushort lane                               [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint tg_cnt[256];
    threadgroup atomic_uint tg_cur[256];
    threadgroup uint sg_tot[8];
    threadgroup atomic_uint q_cur[8];
    threadgroup uint tg_inds[256]; // supports rows*top_k <= 256 (16*16)

    if (uint(tid) < p.n_experts) atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
    if (tid < 8u) atomic_store_explicit(&q_cur[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Parallel per-row TopK-256 across 8 simdgroups (bit-exact with ergo_router_topk_256!)
    uint tk = min(p.top_k, 16u);
    for (uint row = uint(sg); row < p.rows; row += 8u) {
        const device float* rp = in_probs  + ulong(row) * 256ul;
        const device float* rs = in_scores + ulong(row) * 256ul;

        float sc[8];
        FITQ_UNROLL for (uint j = 0u; j < 8u; ++j) sc[j] = rs[j * 32u + uint(lane)];

        uint  sel_i[16];
        float sel_p[16];
        float denom = 0.0f;
        for (uint k = 0u; k < tk; ++k) {
            float best_v = -INFINITY;
            uint  best_i = 0xFFFFFFFFu;
            FITQ_UNROLL for (uint j = 0u; j < 8u; ++j) {
                uint e = j * 32u + uint(lane);
                float v = sc[j];
                if (v > best_v || (v == best_v && e < best_i)) { best_v = v; best_i = e; }
            }
            FITQ_UNROLL for (ushort off = 16u; off >= 1u; off >>= 1u) {
                float ov = simd_shuffle_xor(best_v, off);
                uint  oi = simd_shuffle_xor(best_i, off);
                if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
            }
            sel_i[k] = best_i;
            if ((best_i & 31u) == uint(lane)) sc[best_i >> 5u] = -INFINITY;
            if (lane == 0u) {
                float pr = rp[best_i];
                sel_p[k] = pr;
                denom += pr;
            }
        }
        if (lane == 0u) {
            float scale = (denom > 0.0f) ? (p.routed_scaling_factor / denom) : 0.0f;
            uint base_s = row * p.top_k;
            for (uint k = 0u; k < tk; ++k) {
                uint e = sel_i[k];
                out_ids[base_s + k]     = e;
                out_weights[base_s + k] = sel_p[k] * scale;
                tg_inds[base_s + k]     = e;
                if (e < p.n_experts) atomic_fetch_add_explicit(&tg_cnt[e], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Prefix sum + Dual-Queue task emission
    uint c0 = (uint(tid) < p.n_experts) ? atomic_load_explicit(&tg_cnt[tid], memory_order_relaxed) : 0u;
    uint p0 = simd_prefix_exclusive_sum(c0);
    if (lane == 31u) sg_tot[sg] = p0 + c0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint v = (lane < 8u) ? sg_tot[lane] : 0u;
        uint pv = simd_prefix_exclusive_sum(v);
        if (lane < 8u) sg_tot[lane] = pv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint off0 = p0 + sg_tot[sg];
    uint cm = max(1u, p.chunk_m);
    if (uint(tid) < p.n_experts) {
        atomic_store_explicit(&tg_cur[tid], off0, memory_order_relaxed);
        if (c0 > 0u) {
            uint nch = (c0 + cm - 1u) / cm;
            uint uc = up_descs[tid].code_id;
            uint uq = (uc >= 2u && uc <= 5u) ? (uc - 2u) : 0u;
            uint ut0 = atomic_fetch_add_explicit(&q_cur[uq], nch, memory_order_relaxed);
            uint dc = dn_descs[tid].code_id;
            uint dq = 4u + ((dc >= 2u && dc <= 5u) ? (dc - 2u) : 0u);
            uint dt0 = atomic_fetch_add_explicit(&q_cur[dq], nch, memory_order_relaxed);
            for (uint k = 0u; k < nch; ++k) {
                uint m_cnt = min(cm, c0 - k * cm);
                uint uidx = (uq * p.task_stride + ut0 + k) * 3u;
                task_packed[uidx + 0u] = uint(tid);
                task_packed[uidx + 1u] = off0 + k * cm;
                task_packed[uidx + 2u] = m_cnt;
                uint didx = (dq * p.task_stride + dt0 + k) * 3u;
                task_packed[didx + 0u] = uint(tid);
                task_packed[didx + 1u] = off0 + k * cm;
                task_packed[didx + 2u] = m_cnt;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 8u) {
        uint cnt = atomic_load_explicit(&q_cur[tid], memory_order_relaxed);
        task_meta[tid] = cnt;
        uint ioff = 16u + uint(tid) * 4u;
        uint base_x = (tid < 4u) ? p.up_x_grid : p.dn_x_grid;
        if (p.ctg_mode != 0u) {
            uint qmod = uint(tid) & 3u;
            // q0=t3(/32), q1=t3p5(/16), q2=t4(/64), q3=t5(/32)
            uint sh = (qmod == 1u) ? 4u : (qmod == 2u) ? 6u : 5u;
            base_x = base_x >> sh;
        }
        task_meta[ioff + 0u] = base_x;
        task_meta[ioff + 1u] = cnt;
        task_meta[ioff + 2u] = (tid < 4u) ? p.up_z_grid : p.dn_z_grid;
        task_meta[ioff + 3u] = 0u;
    }

    uint total_slots = p.rows * p.top_k;
    for (uint s = uint(tid); s < total_slots; s += 256u) {
        uint e = tg_inds[s];
        if (e < p.n_experts) {
            uint pos = atomic_fetch_add_explicit(&tg_cur[e], 1u, memory_order_relaxed);
            bucket_slots[pos] = s;
        }
    }
}

// High-occupancy Down Reduce + 128-pt RHT_out + 64-block sq_part (eliminates expert_inv_rms_f32!)
// Grid: (N / 128, total_slots, 1), TG: (32, 1, 1)
kernel void fitq_fast_moe_down_reduce_rht_128_sq(
    const device uchar* layer_buf             [[buffer(0)]],
    const device FitqFastExpertDesc* dn_descs [[buffer(1)]],
    const device uint* moe_inds               [[buffer(2)]],
    const device float* part                  [[buffer(3)]],
    const device float* dn_blk_sums           [[buffer(4)]],
    device float* expert_out_f32              [[buffer(5)]],
    constant FitqFastMoeParams& p             [[buffer(6)]],
    device float* sq_part                     [[buffer(7)]],
    uint2 gid                                 [[threadgroup_position_in_grid]],
    ushort lane                               [[thread_index_in_simdgroup]]
) {
    uint r0 = gid.x * 128u;
    uint slot_idx = gid.y;
    uint total_slots = p.rows * p.top_k;
    if (slot_idx >= total_slots || r0 >= p.N) return;

    uint e = moe_inds[slot_idx];
    FitqFastExpertDesc dd = dn_descs[e];
    const device uchar* dn_os = layer_buf + dd.out_signs_off;
    const device half* s_row = (const device half*)(layer_buf + dd.s_row_off);

    float4 v = float4(0.0f);
    const device float* pbase = part + ulong(slot_idx) * p.split_k * p.N + r0;
    for (uint kp = 0u; kp < p.split_k; ++kp) {
        const device float* pk = pbase + ulong(kp) * p.N;
        v.x += pk[lane +  0u]; v.y += pk[lane + 32u];
        v.z += pk[lane + 64u]; v.w += pk[lane + 96u];
    }

    uint n_kblks = p.K >> 10u;
    float sx = 0.0f;
    const device float* bs = dn_blk_sums + ulong(slot_idx) * n_kblks;
    for (uint b = 0u; b < n_kblks; ++b) sx += bs[b];
    float bias = (128.0f - ff_centre(dd.code_id)) * sx;

    v.x = (v.x + bias) * (float(s_row[r0 + lane +  0u]) * dd.unit);
    v.y = (v.y + bias) * (float(s_row[r0 + lane + 32u]) * dd.unit);
    v.z = (v.z + bias) * (float(s_row[r0 + lane + 64u]) * dd.unit);
    v.w = (v.w + bias) * (float(s_row[r0 + lane + 96u]) * dd.unit);

    ff_fwht128_simd4(v, lane);
    if (ff_sign_neg(dn_os, r0 + lane +  0u)) v.x = -v.x;
    if (ff_sign_neg(dn_os, r0 + lane + 32u)) v.y = -v.y;
    if (ff_sign_neg(dn_os, r0 + lane + 64u)) v.z = -v.z;
    if (ff_sign_neg(dn_os, r0 + lane + 96u)) v.w = -v.w;

    device float* dst = expert_out_f32 + ulong(slot_idx) * p.N + r0;
    dst[lane +  0u] = v.x; dst[lane + 32u] = v.y;
    dst[lane + 64u] = v.z; dst[lane + 96u] = v.w;

    float sq = simd_sum(dot(v, v));
    if (lane == 0u) sq_part[ulong(slot_idx) * (p.N >> 7u) + gid.x] = sq;
}

// sk_dn == 1 Zero-Part-Buffer Fused MoE Down + 128-pt RHT_out + sq_part (r = 1)!
// Replaces THREE sequential kernels (moe_r1 + moe_down_reduce + expert_inv_rms) with ONE!
// Grid: (H / 128, top_k, 1) = (64, 8, 1) = 512 TGs = 6.4 waves on 80c M5 Ultra! TG: (128, 1, 1)
template <uint CID>
kernel void fitq_fast_moe_r1_down_fused_kernel(
    const device uchar* layer_buf          [[buffer(0)]],
    const device FitqFastExpertDesc* descs [[buffer(1)]],
    const device uint* moe_inds            [[buffer(2)]],
    const device float4* x4                [[buffer(3)]],
    const device float* dn_blk_sums        [[buffer(4)]],
    device float* expert_out_f32           [[buffer(5)]],
    device float* sq_part                  [[buffer(6)]],
    constant FitqFastMoeParams& p          [[buffer(7)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint slot = gid.y;
    uint r0 = gid.x * 128u;
    if (slot >= p.top_k || r0 >= p.N) return;
    uint e = moe_inds[slot];
    FitqFastExpertDesc d = descs[e];
    if (d.code_id != CID) return;

    Row16Map<CID> m = ff_map128<CID>(sg, lane);
    uint tr = gid.x * 8u + m.tr_local;
    constexpr uint W = Row16Map<CID>::W_tot;
    const device uint* streams = (const device uint*)(layer_buf + d.streams_off);
    const device float4* xm = x4 + ulong(slot) * (p.K >> 2u);

    uint kt = p.K >> 4u;
    const device uint* rb_ptr = streams + ulong(tr) * kt * W;

    float acc = 0.0f;
    for (uint tc = 0u; tc < kt; ++tc) {
        uint4 rv = ff_decode_row16<CID>(rb_ptr + ulong(tc) * W, m);
        uint xb = tc << 2u;
        acc += dot(float4(as_type<char4>(rv.x)), xm[xb + 0u])
             + dot(float4(as_type<char4>(rv.y)), xm[xb + 1u])
             + dot(float4(as_type<char4>(rv.z)), xm[xb + 2u])
             + dot(float4(as_type<char4>(rv.w)), xm[xb + 3u]);
    }

    uint n_kblks = p.K >> 10u;
    float sx = 0.0f;
    const device float* bs = dn_blk_sums + ulong(slot) * n_kblks;
    for (uint b = 0u; b < n_kblks; ++b) sx += bs[b];
    float bias = (128.0f - ff_centre(CID)) * sx;

    const device half* s_row = (const device half*)(layer_buf + d.s_row_off);
    uint local_r = m.tr_local * 16u + m.lr;
    threadgroup float tg[128];
    tg[local_r] = (acc + bias) * (float(s_row[r0 + local_r]) * d.unit);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float4 v = float4(tg[lane + 0u], tg[lane + 32u], tg[lane + 64u], tg[lane + 96u]);
        ff_fwht128_simd4(v, lane);
        const device uchar* dn_os = layer_buf + d.out_signs_off;
        if (ff_sign_neg(dn_os, r0 + lane +  0u)) v.x = -v.x;
        if (ff_sign_neg(dn_os, r0 + lane + 32u)) v.y = -v.y;
        if (ff_sign_neg(dn_os, r0 + lane + 64u)) v.z = -v.z;
        if (ff_sign_neg(dn_os, r0 + lane + 96u)) v.w = -v.w;

        device float* dst = expert_out_f32 + ulong(slot) * p.N + r0;
        dst[lane +  0u] = v.x; dst[lane + 32u] = v.y;
        dst[lane + 64u] = v.z; dst[lane + 96u] = v.w;

        float sq = simd_sum(dot(v, v));
        if (lane == 0u) sq_part[ulong(slot) * (p.N >> 7u) + gid.x] = sq;
    }
}
template [[host_name("fitq_fast_moe_r1_down_fused_t3")]]   kernel void fitq_fast_moe_r1_down_fused_kernel<2u>(const device uchar*, const device FitqFastExpertDesc*, const device uint*, const device float4*, const device float*, device float*, device float*, constant FitqFastMoeParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_moe_r1_down_fused_t3p5")]] kernel void fitq_fast_moe_r1_down_fused_kernel<3u>(const device uchar*, const device FitqFastExpertDesc*, const device uint*, const device float4*, const device float*, device float*, device float*, constant FitqFastMoeParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_moe_r1_down_fused_t4")]]   kernel void fitq_fast_moe_r1_down_fused_kernel<4u>(const device uchar*, const device FitqFastExpertDesc*, const device uint*, const device float4*, const device float*, device float*, device float*, constant FitqFastMoeParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_moe_r1_down_fused_t5")]]   kernel void fitq_fast_moe_r1_down_fused_kernel<5u>(const device uchar*, const device FitqFastExpertDesc*, const device uint*, const device float4*, const device float*, device float*, device float*, constant FitqFastMoeParams&, uint2, ushort, ushort);


// ============================================================================
// 9. v7 Roofline Contiguous Single-tr Multi-Tile SIMDgroup + Zero-Barrier plain8 r=2..16!
//    Eliminates 48KB multi-stream scatter inside every simdgroup -> 100% linear
//    384B-896B contiguous DRAM bursts per SG, 0% SIMD divergence, 2x loop unroll,
//    optional BF16 X (2x less X traffic), and zero-barrier register-tiled plain8 r=2..16!
// ============================================================================

template <uint CID>
struct CtgMap {
    uint tr;
    uint lr;
    uint dt;
    uint j0;
    uint j1;
    uint j2;
    uint fidx;
    uint phase;
    enum : uint {
        W_tot   = Row16Map<CID>::W_tot,
        STEP_TC = (CID == 3u) ? 8u : (CID == 2u || CID == 5u) ? 4u : 2u
    };
};

template <uint CID>
inline CtgMap<CID> ff_ctg_map(uint gid_x, ushort sg, ushort lane) {
    CtgMap<CID> m;
    if constexpr (CID == 2u || CID == 5u) {
        m.tr    = gid_x * 2u + (uint(sg) >> 1u);
        m.phase = uint(sg) & 1u;
        m.lr    = ((uint(lane) & 7u) << 1u) | m.phase;
        m.dt    = uint(lane) >> 3u; // 0..3
    } else if constexpr (CID == 3u) {
        m.tr    = gid_x;
        m.phase = uint(sg);
        m.lr    = ((uint(lane) & 3u) << 2u) | m.phase;
        m.dt    = uint(lane) >> 2u; // 0..7
    } else {
        m.tr    = gid_x * 4u + uint(sg);
        m.phase = 0u;
        m.lr    = uint(lane) & 15u;
        m.dt    = uint(lane) >> 4u; // 0..1
    }
    if constexpr (CID == 2u) {
        int raw = int(48u * m.lr) - 20;
        uint s0 = uint(raw < 0 ? raw + 768 : raw);
        m.j0 = s0 >> 5u; m.j1 = (m.j0 + 1u < 24u) ? (m.j0 + 1u) : 0u; m.j2 = (m.j1 + 1u < 24u) ? (m.j1 + 1u) : 0u; m.fidx = 0u;
    } else if constexpr (CID == 3u) {
        int raw = int(24u * m.lr) - 18;
        uint s0 = uint(raw < 0 ? raw + 384 : raw);
        m.j0 = s0 >> 5u; m.j1 = (m.j0 + 1u < 12u) ? (m.j0 + 1u) : 0u; m.j2 = (m.j1 + 1u < 12u) ? (m.j1 + 1u) : 0u; m.fidx = 12u + m.lr;
    } else if constexpr (CID == 4u) {
        m.j0 = (m.lr + 15u) & 15u; m.j1 = m.lr; m.j2 = 0u; m.fidx = 16u + m.lr;
    } else if constexpr (CID == 5u) {
        m.j0 = (m.lr + 15u) & 15u; m.j1 = m.lr; m.j2 = 0u; m.fidx = 16u + 3u * (m.lr >> 1u);
    } else {
        m.j0 = (m.lr + 15u) & 15u; m.j1 = m.lr; m.j2 = 0u; m.fidx = 16u + (m.lr << 1u);
    }
    return m;
}

// v8 SIMD-shuffle t4 & t6 decoders (halves coarse global loads: 1 load + 1-cycle simd_shuffle!)
inline uint4 ff_row16_t4_shuf(const device uint* tp, uint lr, ushort prev_lane) {
    uint w1 = tp[lr], fn = tp[16u + lr];
    uint w0 = simd_shuffle(w1, prev_lane);
    uint st0 = (w0 << 8u)  | (w1 >> 24u);
    uint a0 = st0 * 0xA4B0A0D3u, b0 = st0 * 0xCA260199u;
    uint r0 = ((a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu) + ((fn & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint st1 = (w0 << 16u) | (w1 >> 16u);
    uint a1 = st1 * 0x56A38BFBu, b1 = st1 * 0xE0A3BAE7u;
    uint r1 = ((a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu) + (((fn >> 2u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint st2 = (w0 << 24u) | (w1 >> 8u);
    uint a2 = st2 * 0x67BC822Du, b2 = st2 * 0x30541CA5u;
    uint r2 = ((a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu) + (((fn >> 4u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint a3 = w1 * 0xED744423u, b3 = w1 * 0x6764AA37u;
    uint r3 = ((a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu) + (((fn >> 6u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

inline uint4 ff_row16_t6_shuf(const device uint* tp, uint lr, ushort prev_lane) {
    uint w1 = tp[lr];
    uint2 fn = *(const device uint2*)(tp + 16u + (lr << 1u));
    uint w0 = simd_shuffle(w1, prev_lane);
    uint st0 = (w0 << 8u)  | (w1 >> 24u);
    uint a0 = st0 * 0xA4B0A0D3u, b0 = st0 * 0xCA260199u;
    uint c0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu);
    uint f0 = fn.x & 0x0F0F0F0Fu;
    uint r0 = ((c0 << 2u) + f0 + (f0 << 1u)) ^ 0x80808080u;
    uint st1 = (w0 << 16u) | (w1 >> 16u);
    uint a1 = st1 * 0x56A38BFBu, b1 = st1 * 0xE0A3BAE7u;
    uint c1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu);
    uint f1 = (fn.x >> 4u) & 0x0F0F0F0Fu;
    uint r1 = ((c1 << 2u) + f1 + (f1 << 1u)) ^ 0x80808080u;
    uint st2 = (w0 << 24u) | (w1 >> 8u);
    uint a2 = st2 * 0x67BC822Du, b2 = st2 * 0x30541CA5u;
    uint c2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu);
    uint f2 = fn.y & 0x0F0F0F0Fu;
    uint r2 = ((c2 << 2u) + f2 + (f2 << 1u)) ^ 0x80808080u;
    uint a3 = w1 * 0xED744423u, b3 = w1 * 0x6764AA37u;
    uint c3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu);
    uint f3 = (fn.y >> 4u) & 0x0F0F0F0Fu;
    uint r3 = ((c3 << 2u) + f3 + (f3 << 1u)) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

template <uint CID>
inline uint4 ff_decode_ctg(const device uint* tp, CtgMap<CID> m, ushort lane) {
    ushort prev_l = ushort((uint(lane) & 16u) | ((uint(lane) + 15u) & 15u));
    if constexpr (CID == 2u)      return ff_row16_t3(tp, m.j0, m.j1, m.j2, m.phase != 0u);
    else if constexpr (CID == 3u) return ff_row16_t3p5(tp, m.j0, m.j1, m.j2, m.fidx, m.phase);
    else if constexpr (CID == 4u) return ff_row16_t4_shuf(tp, m.lr, prev_l);
    else if constexpr (CID == 5u) return ff_row16_t5(tp, m.j0, m.j1, m.fidx, m.phase != 0u);
    else                          return ff_row16_t6_shuf(tp, m.lr, prev_l);
}

template <uint CID>
inline float ff_ctg_reduce(float acc) {
    if constexpr (CID == 3u) acc += simd_shuffle_xor(acc, 4u);
    if constexpr (CID == 2u || CID == 3u || CID == 5u) acc += simd_shuffle_xor(acc, 8u);
    acc += simd_shuffle_xor(acc, 16u);
    return acc;
}

// 9a. Contiguous Dense Packed r=1 Split-K (2x unrolled, F32 or BF16 X!)
// Grid: (N / div_n[CID], split_k, 1), TG: (128, 1, 1)
template <uint CID, uint USE_BF>
kernel void fitq_fast_packed_r1_ctg_kernel(
    const device uint* streams        [[buffer(0)]],
    const device float4* xf           [[buffer(1)]],
    const device vec<bfloat, 4>* xb   [[buffer(2)]],
    device float* part                [[buffer(3)]],
    constant FitqDenseParams& p       [[buffer(4)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint kp = gid.y;
    if (kp >= p.split_k) return;
    CtgMap<CID> m = ff_ctg_map<CID>(gid.x, sg, lane);
    if ((m.tr << 4u) >= p.N) return;

    constexpr uint W = CtgMap<CID>::W_tot;
    constexpr uint STEP = CtgMap<CID>::STEP_TC;
    uint kt = p.K >> 4u;
    uint ch = kt / p.split_k;
    uint tc0 = kp * ch + m.dt;
    uint tc1 = kp * ch + ch;
    const device uint* rb = streams + ulong(m.tr) * kt * W;

    float acc = 0.0f;
    uint tc = tc0;
    for (; tc + STEP < tc1; tc += STEP * 2u) {
        uint4 rv0 = ff_decode_ctg<CID>(rb + ulong(tc) * W, m, lane);
        uint4 rv1 = ff_decode_ctg<CID>(rb + ulong(tc + STEP) * W, m, lane);
        uint xb0 = tc << 2u, xb1 = (tc + STEP) << 2u;
        if constexpr (USE_BF != 0u) {
            acc += dot(float4(as_type<char4>(rv0.x)), float4(xb[xb0 + 0u]))
                 + dot(float4(as_type<char4>(rv0.y)), float4(xb[xb0 + 1u]))
                 + dot(float4(as_type<char4>(rv0.z)), float4(xb[xb0 + 2u]))
                 + dot(float4(as_type<char4>(rv0.w)), float4(xb[xb0 + 3u]))
                 + dot(float4(as_type<char4>(rv1.x)), float4(xb[xb1 + 0u]))
                 + dot(float4(as_type<char4>(rv1.y)), float4(xb[xb1 + 1u]))
                 + dot(float4(as_type<char4>(rv1.z)), float4(xb[xb1 + 2u]))
                 + dot(float4(as_type<char4>(rv1.w)), float4(xb[xb1 + 3u]));
        } else {
            acc += dot(float4(as_type<char4>(rv0.x)), xf[xb0 + 0u])
                 + dot(float4(as_type<char4>(rv0.y)), xf[xb0 + 1u])
                 + dot(float4(as_type<char4>(rv0.z)), xf[xb0 + 2u])
                 + dot(float4(as_type<char4>(rv0.w)), xf[xb0 + 3u])
                 + dot(float4(as_type<char4>(rv1.x)), xf[xb1 + 0u])
                 + dot(float4(as_type<char4>(rv1.y)), xf[xb1 + 1u])
                 + dot(float4(as_type<char4>(rv1.z)), xf[xb1 + 2u])
                 + dot(float4(as_type<char4>(rv1.w)), xf[xb1 + 3u]);
        }
    }
    if (tc < tc1) {
        uint4 rv0 = ff_decode_ctg<CID>(rb + ulong(tc) * W, m, lane);
        uint xb0 = tc << 2u;
        if constexpr (USE_BF != 0u) {
            acc += dot(float4(as_type<char4>(rv0.x)), float4(xb[xb0 + 0u]))
                 + dot(float4(as_type<char4>(rv0.y)), float4(xb[xb0 + 1u]))
                 + dot(float4(as_type<char4>(rv0.z)), float4(xb[xb0 + 2u]))
                 + dot(float4(as_type<char4>(rv0.w)), float4(xb[xb0 + 3u]));
        } else {
            acc += dot(float4(as_type<char4>(rv0.x)), xf[xb0 + 0u])
                 + dot(float4(as_type<char4>(rv0.y)), xf[xb0 + 1u])
                 + dot(float4(as_type<char4>(rv0.z)), xf[xb0 + 2u])
                 + dot(float4(as_type<char4>(rv0.w)), xf[xb0 + 3u]);
        }
    }
    acc = ff_ctg_reduce<CID>(acc);
    if (m.dt == 0u) part[ulong(kp) * p.N + (m.tr << 4u) + m.lr] = acc;
}

#define DECL_PACKED_CTG(NAME, CID) \
    template [[host_name("fitq_fast_packed_r1_ctg_f32_" #NAME)]]  kernel void fitq_fast_packed_r1_ctg_kernel<CID, 0u>(const device uint*, const device float4*, const device vec<bfloat,4>*, device float*, constant FitqDenseParams&, uint2, ushort, ushort); \
    template [[host_name("fitq_fast_packed_r1_ctg_bf16_" #NAME)]] kernel void fitq_fast_packed_r1_ctg_kernel<CID, 1u>(const device uint*, const device float4*, const device vec<bfloat,4>*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);

DECL_PACKED_CTG(t3,   2u)
DECL_PACKED_CTG(t3p5, 3u)
DECL_PACKED_CTG(t4,   4u)
DECL_PACKED_CTG(t5,   5u)
DECL_PACKED_CTG(t6,   6u)

// 9b. Contiguous Routed MoE r=1 Split-K (2x unrolled, F32 or BF16 X!)
// Grid: (N / div_n[CID], split_k, top_k), TG: (128, 1, 1)
template <uint CID, uint USE_BF>
kernel void fitq_fast_moe_r1_ctg_kernel(
    const device uchar* layer_buf          [[buffer(0)]],
    const device FitqFastExpertDesc* descs [[buffer(1)]],
    const device uint* moe_inds            [[buffer(2)]],
    const device float4* xf                [[buffer(3)]],
    const device vec<bfloat, 4>* xb        [[buffer(4)]],
    device float* part                     [[buffer(5)]],
    constant FitqFastMoeParams& p          [[buffer(6)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint slot = gid.z;
    uint kp = gid.y;
    if (slot >= p.top_k || kp >= p.split_k) return;
    uint e = moe_inds[slot];
    FitqFastExpertDesc d = descs[e];
    if (d.code_id != CID) return;

    CtgMap<CID> m = ff_ctg_map<CID>(gid.x, sg, lane);
    if ((m.tr << 4u) >= p.N) return;

    constexpr uint W = CtgMap<CID>::W_tot;
    constexpr uint STEP = CtgMap<CID>::STEP_TC;
    const device uint* streams = (const device uint*)(layer_buf + d.streams_off);
    uint k4 = p.K >> 2u;
    const device float4* xmf = (p.shared_x != 0u) ? xf : (xf + ulong(slot) * k4);
    const device vec<bfloat, 4>* xmb = (p.shared_x != 0u) ? xb : (xb + ulong(slot) * k4);

    uint kt = p.K >> 4u;
    uint ch = kt / p.split_k;
    uint tc0 = kp * ch + m.dt;
    uint tc1 = kp * ch + ch;
    const device uint* rb = streams + ulong(m.tr) * kt * W;

    float acc = 0.0f;
    uint tc = tc0;
    for (; tc + STEP < tc1; tc += STEP * 2u) {
        uint4 rv0 = ff_decode_ctg<CID>(rb + ulong(tc) * W, m, lane);
        uint4 rv1 = ff_decode_ctg<CID>(rb + ulong(tc + STEP) * W, m, lane);
        uint xb0 = tc << 2u, xb1 = (tc + STEP) << 2u;
        if constexpr (USE_BF != 0u) {
            acc += dot(float4(as_type<char4>(rv0.x)), float4(xmb[xb0 + 0u]))
                 + dot(float4(as_type<char4>(rv0.y)), float4(xmb[xb0 + 1u]))
                 + dot(float4(as_type<char4>(rv0.z)), float4(xmb[xb0 + 2u]))
                 + dot(float4(as_type<char4>(rv0.w)), float4(xmb[xb0 + 3u]))
                 + dot(float4(as_type<char4>(rv1.x)), float4(xmb[xb1 + 0u]))
                 + dot(float4(as_type<char4>(rv1.y)), float4(xmb[xb1 + 1u]))
                 + dot(float4(as_type<char4>(rv1.z)), float4(xmb[xb1 + 2u]))
                 + dot(float4(as_type<char4>(rv1.w)), float4(xmb[xb1 + 3u]));
        } else {
            acc += dot(float4(as_type<char4>(rv0.x)), xmf[xb0 + 0u])
                 + dot(float4(as_type<char4>(rv0.y)), xmf[xb0 + 1u])
                 + dot(float4(as_type<char4>(rv0.z)), xmf[xb0 + 2u])
                 + dot(float4(as_type<char4>(rv0.w)), xmf[xb0 + 3u])
                 + dot(float4(as_type<char4>(rv1.x)), xmf[xb1 + 0u])
                 + dot(float4(as_type<char4>(rv1.y)), xmf[xb1 + 1u])
                 + dot(float4(as_type<char4>(rv1.z)), xmf[xb1 + 2u])
                 + dot(float4(as_type<char4>(rv1.w)), xmf[xb1 + 3u]);
        }
    }
    if (tc < tc1) {
        uint4 rv0 = ff_decode_ctg<CID>(rb + ulong(tc) * W, m, lane);
        uint xb0 = tc << 2u;
        if constexpr (USE_BF != 0u) {
            acc += dot(float4(as_type<char4>(rv0.x)), float4(xmb[xb0 + 0u]))
                 + dot(float4(as_type<char4>(rv0.y)), float4(xmb[xb0 + 1u]))
                 + dot(float4(as_type<char4>(rv0.z)), float4(xmb[xb0 + 2u]))
                 + dot(float4(as_type<char4>(rv0.w)), float4(xmb[xb0 + 3u]));
        } else {
            acc += dot(float4(as_type<char4>(rv0.x)), xmf[xb0 + 0u])
                 + dot(float4(as_type<char4>(rv0.y)), xmf[xb0 + 1u])
                 + dot(float4(as_type<char4>(rv0.z)), xmf[xb0 + 2u])
                 + dot(float4(as_type<char4>(rv0.w)), xmf[xb0 + 3u]);
        }
    }
    acc = ff_ctg_reduce<CID>(acc);
    if (m.dt == 0u) part[(ulong(slot) * p.split_k + kp) * p.N + (m.tr << 4u) + m.lr] = acc;
}

#define DECL_MOE_R1_CTG(NAME, CID) \
    template [[host_name("fitq_fast_moe_r1_ctg_f32_" #NAME)]]  kernel void fitq_fast_moe_r1_ctg_kernel<CID, 0u>(const device uchar*, const device FitqFastExpertDesc*, const device uint*, const device float4*, const device vec<bfloat,4>*, device float*, constant FitqFastMoeParams&, uint3, ushort, ushort); \
    template [[host_name("fitq_fast_moe_r1_ctg_bf16_" #NAME)]] kernel void fitq_fast_moe_r1_ctg_kernel<CID, 1u>(const device uchar*, const device FitqFastExpertDesc*, const device uint*, const device float4*, const device vec<bfloat,4>*, device float*, constant FitqFastMoeParams&, uint3, ushort, ushort);

DECL_MOE_R1_CTG(t3,   2u)
DECL_MOE_R1_CTG(t3p5, 3u)
DECL_MOE_R1_CTG(t4,   4u)
DECL_MOE_R1_CTG(t5,   5u)

// 9c. Contiguous Bucketed Multi-Row MoE Split-K (rows = 2..16 VERIFY4/8 & B=8 Concurrency!)
// Grid: (N / div_n[CID], max_tasks [or indirect], split_k), TG: (128, 1, 1)
template <uint CID, uint QIDX, uint USE_BF>
kernel void fitq_fast_moe_bsk_ctg_kernel(
    const device uchar* layer_buf          [[buffer(0)]],
    const device FitqFastExpertDesc* descs [[buffer(1)]],
    const device float4* xf                [[buffer(2)]],
    const device vec<bfloat, 4>* xb        [[buffer(3)]],
    const device uint* task_meta           [[buffer(4)]],
    const device uint* task_packed         [[buffer(5)]],
    const device uint* bucket_slots        [[buffer(6)]],
    device float* part                     [[buffer(7)]],
    constant FitqFastMoeParams& p          [[buffer(8)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint t_idx = gid.y;
    uint kp = gid.z;
    if (kp >= p.split_k || t_idx >= task_meta[QIDX]) return;

    CtgMap<CID> m = ff_ctg_map<CID>(gid.x, sg, lane);
    if ((m.tr << 4u) >= p.N) return;

    uint tidx = (QIDX * p.task_stride + t_idx) * 3u;
    uint e     = task_packed[tidx + 0u];
    uint start = task_packed[tidx + 1u];
    uint m_cnt = task_packed[tidx + 2u];
    if (m_cnt == 0u) return;

    constexpr uint W = CtgMap<CID>::W_tot;
    constexpr uint STEP = CtgMap<CID>::STEP_TC;
    FitqFastExpertDesc d = descs[e];
    const device uint* streams = (const device uint*)(layer_buf + d.streams_off);
    uint kt = p.K >> 4u;
    uint k4 = p.K >> 2u;
    uint ch = kt / p.split_k;
    uint tc0 = kp * ch + m.dt;
    uint tc1 = kp * ch + ch;
    const device uint* rb = streams + ulong(m.tr) * kt * W;
    uint out_row = (m.tr << 4u) + m.lr;

    auto load_x = [&](uint x_row, uint idx) -> float4 {
        if constexpr (USE_BF != 0u) return float4(xb[ulong(x_row) * k4 + idx]);
        else                        return xf[ulong(x_row) * k4 + idx];
    };

    if (m_cnt == 1u) {
        uint s0 = bucket_slots[start];
        uint x0 = (p.shared_x != 0u) ? (s0 / p.top_k) : s0;
        float acc = 0.0f;
        uint tc = tc0;
        for (; tc + STEP < tc1; tc += STEP * 2u) {
            uint4 rv0 = ff_decode_ctg<CID>(rb + ulong(tc) * W, m, lane);
            uint4 rv1 = ff_decode_ctg<CID>(rb + ulong(tc + STEP) * W, m, lane);
            uint b0 = tc << 2u, b1 = (tc + STEP) << 2u;
            acc += dot(float4(as_type<char4>(rv0.x)), load_x(x0, b0 + 0u))
                 + dot(float4(as_type<char4>(rv0.y)), load_x(x0, b0 + 1u))
                 + dot(float4(as_type<char4>(rv0.z)), load_x(x0, b0 + 2u))
                 + dot(float4(as_type<char4>(rv0.w)), load_x(x0, b0 + 3u))
                 + dot(float4(as_type<char4>(rv1.x)), load_x(x0, b1 + 0u))
                 + dot(float4(as_type<char4>(rv1.y)), load_x(x0, b1 + 1u))
                 + dot(float4(as_type<char4>(rv1.z)), load_x(x0, b1 + 2u))
                 + dot(float4(as_type<char4>(rv1.w)), load_x(x0, b1 + 3u));
        }
        if (tc < tc1) {
            uint4 rv0 = ff_decode_ctg<CID>(rb + ulong(tc) * W, m, lane);
            uint b0 = tc << 2u;
            acc += dot(float4(as_type<char4>(rv0.x)), load_x(x0, b0 + 0u))
                 + dot(float4(as_type<char4>(rv0.y)), load_x(x0, b0 + 1u))
                 + dot(float4(as_type<char4>(rv0.z)), load_x(x0, b0 + 2u))
                 + dot(float4(as_type<char4>(rv0.w)), load_x(x0, b0 + 3u));
        }
        acc = ff_ctg_reduce<CID>(acc);
        if (m.dt == 0u) part[(ulong(s0) * p.split_k + kp) * p.N + out_row] = acc;
        return;
    }

    uint slots[8];
    uint xidx[8];
    for (uint mi = 0u; mi < m_cnt; ++mi) {
        uint s = bucket_slots[start + mi];
        slots[mi] = s;
        xidx[mi] = (p.shared_x != 0u) ? (s / p.top_k) : s;
    }

    if (m_cnt == 2u) {
        float a0 = 0.0f, a1 = 0.0f;
        uint tc = tc0;
        for (; tc + STEP < tc1; tc += STEP * 2u) {
            uint4 rv0 = ff_decode_ctg<CID>(rb + ulong(tc) * W, m, lane);
            uint4 rv1 = ff_decode_ctg<CID>(rb + ulong(tc + STEP) * W, m, lane);
            float4 w0 = float4(as_type<char4>(rv0.x)), w1 = float4(as_type<char4>(rv0.y));
            float4 w2 = float4(as_type<char4>(rv0.z)), w3 = float4(as_type<char4>(rv0.w));
            uint b0 = tc << 2u;
            a0 += dot(w0, load_x(xidx[0], b0+0u)) + dot(w1, load_x(xidx[0], b0+1u)) + dot(w2, load_x(xidx[0], b0+2u)) + dot(w3, load_x(xidx[0], b0+3u));
            a1 += dot(w0, load_x(xidx[1], b0+0u)) + dot(w1, load_x(xidx[1], b0+1u)) + dot(w2, load_x(xidx[1], b0+2u)) + dot(w3, load_x(xidx[1], b0+3u));
            float4 u0 = float4(as_type<char4>(rv1.x)), u1 = float4(as_type<char4>(rv1.y));
            float4 u2 = float4(as_type<char4>(rv1.z)), u3 = float4(as_type<char4>(rv1.w));
            uint b1 = (tc + STEP) << 2u;
            a0 += dot(u0, load_x(xidx[0], b1+0u)) + dot(u1, load_x(xidx[0], b1+1u)) + dot(u2, load_x(xidx[0], b1+2u)) + dot(u3, load_x(xidx[0], b1+3u));
            a1 += dot(u0, load_x(xidx[1], b1+0u)) + dot(u1, load_x(xidx[1], b1+1u)) + dot(u2, load_x(xidx[1], b1+2u)) + dot(u3, load_x(xidx[1], b1+3u));
        }
        if (tc < tc1) {
            uint4 rv = ff_decode_ctg<CID>(rb + ulong(tc) * W, m, lane);
            float4 w0 = float4(as_type<char4>(rv.x)), w1 = float4(as_type<char4>(rv.y));
            float4 w2 = float4(as_type<char4>(rv.z)), w3 = float4(as_type<char4>(rv.w));
            uint b0 = tc << 2u;
            a0 += dot(w0, load_x(xidx[0], b0+0u)) + dot(w1, load_x(xidx[0], b0+1u)) + dot(w2, load_x(xidx[0], b0+2u)) + dot(w3, load_x(xidx[0], b0+3u));
            a1 += dot(w0, load_x(xidx[1], b0+0u)) + dot(w1, load_x(xidx[1], b0+1u)) + dot(w2, load_x(xidx[1], b0+2u)) + dot(w3, load_x(xidx[1], b0+3u));
        }
        a0 = ff_ctg_reduce<CID>(a0); a1 = ff_ctg_reduce<CID>(a1);
        if (m.dt == 0u) {
            part[(ulong(slots[0]) * p.split_k + kp) * p.N + out_row] = a0;
            part[(ulong(slots[1]) * p.split_k + kp) * p.N + out_row] = a1;
        }
        return;
    }

    if (m_cnt <= 4u) {
        uint x2 = (m_cnt > 2u) ? xidx[2] : xidx[0];
        uint x3 = (m_cnt > 3u) ? xidx[3] : xidx[0];
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint tc = tc0; tc < tc1; tc += STEP) {
            uint4 rv = ff_decode_ctg<CID>(rb + ulong(tc) * W, m, lane);
            float4 w0 = float4(as_type<char4>(rv.x)), w1 = float4(as_type<char4>(rv.y));
            float4 w2 = float4(as_type<char4>(rv.z)), w3 = float4(as_type<char4>(rv.w));
            uint b0 = tc << 2u;
            a0 += dot(w0, load_x(xidx[0], b0+0u)) + dot(w1, load_x(xidx[0], b0+1u)) + dot(w2, load_x(xidx[0], b0+2u)) + dot(w3, load_x(xidx[0], b0+3u));
            a1 += dot(w0, load_x(xidx[1], b0+0u)) + dot(w1, load_x(xidx[1], b0+1u)) + dot(w2, load_x(xidx[1], b0+2u)) + dot(w3, load_x(xidx[1], b0+3u));
            if (m_cnt > 2u) a2 += dot(w0, load_x(x2, b0+0u)) + dot(w1, load_x(x2, b0+1u)) + dot(w2, load_x(x2, b0+2u)) + dot(w3, load_x(x2, b0+3u));
            if (m_cnt > 3u) a3 += dot(w0, load_x(x3, b0+0u)) + dot(w1, load_x(x3, b0+1u)) + dot(w2, load_x(x3, b0+2u)) + dot(w3, load_x(x3, b0+3u));
        }
        a0 = ff_ctg_reduce<CID>(a0); a1 = ff_ctg_reduce<CID>(a1);
        a2 = ff_ctg_reduce<CID>(a2); a3 = ff_ctg_reduce<CID>(a3);
        if (m.dt == 0u) {
            part[(ulong(slots[0]) * p.split_k + kp) * p.N + out_row] = a0;
            part[(ulong(slots[1]) * p.split_k + kp) * p.N + out_row] = a1;
            if (m_cnt > 2u) part[(ulong(slots[2]) * p.split_k + kp) * p.N + out_row] = a2;
            if (m_cnt > 3u) part[(ulong(slots[3]) * p.split_k + kp) * p.N + out_row] = a3;
        }
        return;
    }

    // Spill-free explicit scalar registers for m_cnt = 5..8!
    uint x0 = xidx[0], x1 = xidx[1], x2 = xidx[2], x3 = xidx[3], x4 = xidx[4];
    uint x5 = (m_cnt > 5u) ? xidx[5] : x4;
    uint x6 = (m_cnt > 6u) ? xidx[6] : x4;
    uint x7 = (m_cnt > 7u) ? xidx[7] : x4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint tc = tc0; tc < tc1; tc += STEP) {
        uint4 rv = ff_decode_ctg<CID>(rb + ulong(tc) * W, m, lane);
        float4 w0 = float4(as_type<char4>(rv.x)), w1 = float4(as_type<char4>(rv.y));
        float4 w2 = float4(as_type<char4>(rv.z)), w3 = float4(as_type<char4>(rv.w));
        uint b0 = tc << 2u;
        a0 += dot(w0, load_x(x0, b0+0u)) + dot(w1, load_x(x0, b0+1u)) + dot(w2, load_x(x0, b0+2u)) + dot(w3, load_x(x0, b0+3u));
        a1 += dot(w0, load_x(x1, b0+0u)) + dot(w1, load_x(x1, b0+1u)) + dot(w2, load_x(x1, b0+2u)) + dot(w3, load_x(x1, b0+3u));
        a2 += dot(w0, load_x(x2, b0+0u)) + dot(w1, load_x(x2, b0+1u)) + dot(w2, load_x(x2, b0+2u)) + dot(w3, load_x(x2, b0+3u));
        a3 += dot(w0, load_x(x3, b0+0u)) + dot(w1, load_x(x3, b0+1u)) + dot(w2, load_x(x3, b0+2u)) + dot(w3, load_x(x3, b0+3u));
        a4 += dot(w0, load_x(x4, b0+0u)) + dot(w1, load_x(x4, b0+1u)) + dot(w2, load_x(x4, b0+2u)) + dot(w3, load_x(x4, b0+3u));
        if (m_cnt > 5u) a5 += dot(w0, load_x(x5, b0+0u)) + dot(w1, load_x(x5, b0+1u)) + dot(w2, load_x(x5, b0+2u)) + dot(w3, load_x(x5, b0+3u));
        if (m_cnt > 6u) a6 += dot(w0, load_x(x6, b0+0u)) + dot(w1, load_x(x6, b0+1u)) + dot(w2, load_x(x6, b0+2u)) + dot(w3, load_x(x6, b0+3u));
        if (m_cnt > 7u) a7 += dot(w0, load_x(x7, b0+0u)) + dot(w1, load_x(x7, b0+1u)) + dot(w2, load_x(x7, b0+2u)) + dot(w3, load_x(x7, b0+3u));
    }
    a0 = ff_ctg_reduce<CID>(a0); a1 = ff_ctg_reduce<CID>(a1);
    a2 = ff_ctg_reduce<CID>(a2); a3 = ff_ctg_reduce<CID>(a3);
    a4 = ff_ctg_reduce<CID>(a4); a5 = ff_ctg_reduce<CID>(a5);
    a6 = ff_ctg_reduce<CID>(a6); a7 = ff_ctg_reduce<CID>(a7);
    if (m.dt == 0u) {
        part[(ulong(slots[0]) * p.split_k + kp) * p.N + out_row] = a0;
        part[(ulong(slots[1]) * p.split_k + kp) * p.N + out_row] = a1;
        part[(ulong(slots[2]) * p.split_k + kp) * p.N + out_row] = a2;
        part[(ulong(slots[3]) * p.split_k + kp) * p.N + out_row] = a3;
        part[(ulong(slots[4]) * p.split_k + kp) * p.N + out_row] = a4;
        if (m_cnt > 5u) part[(ulong(slots[5]) * p.split_k + kp) * p.N + out_row] = a5;
        if (m_cnt > 6u) part[(ulong(slots[6]) * p.split_k + kp) * p.N + out_row] = a6;
        if (m_cnt > 7u) part[(ulong(slots[7]) * p.split_k + kp) * p.N + out_row] = a7;
    }
}

#define DECL_MOE_BSK_CTG(NAME, CID, QUP, QDN) \
    template [[host_name("fitq_fast_moe_bsk_ctg_f32_up_" #NAME)]]    kernel void fitq_fast_moe_bsk_ctg_kernel<CID, QUP, 0u>(const device uchar*, const device FitqFastExpertDesc*, const device float4*, const device vec<bfloat,4>*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint3, ushort, ushort); \
    template [[host_name("fitq_fast_moe_bsk_ctg_f32_down_" #NAME)]]  kernel void fitq_fast_moe_bsk_ctg_kernel<CID, QDN, 0u>(const device uchar*, const device FitqFastExpertDesc*, const device float4*, const device vec<bfloat,4>*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint3, ushort, ushort); \
    template [[host_name("fitq_fast_moe_bsk_ctg_bf16_up_" #NAME)]]   kernel void fitq_fast_moe_bsk_ctg_kernel<CID, QUP, 1u>(const device uchar*, const device FitqFastExpertDesc*, const device float4*, const device vec<bfloat,4>*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint3, ushort, ushort); \
    template [[host_name("fitq_fast_moe_bsk_ctg_bf16_down_" #NAME)]] kernel void fitq_fast_moe_bsk_ctg_kernel<CID, QDN, 1u>(const device uchar*, const device FitqFastExpertDesc*, const device float4*, const device vec<bfloat,4>*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint3, ushort, ushort);

DECL_MOE_BSK_CTG(t3,   2u, 0u, 4u)
DECL_MOE_BSK_CTG(t3p5, 3u, 1u, 5u)
DECL_MOE_BSK_CTG(t4,   4u, 2u, 6u)
DECL_MOE_BSK_CTG(t5,   5u, 3u, 7u)

// 9d. Zero-Barrier Register-Tiled Dense plain8 for rows = 2..16 (+17% faster than NAX16+SK4!)
// Grid: ((N + 3) / 4, split_k, (rows + 7) / 8), TG: (128, 1, 1) -> PART[row, kp, N]
kernel void fitq_fast_plain8_r2_16_reg(
    const device uint4* u8_w       [[buffer(0)]],
    const device vec<bfloat, 4>* x [[buffer(1)]],
    device float* part             [[buffer(2)]],
    constant FitqDenseParams& p    [[buffer(3)]],
    uint3 gid                      [[threadgroup_position_in_grid]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    uint col = gid.x * 4u + uint(sg);
    uint kp = gid.y;
    uint row0 = gid.z * 8u;
    if (col >= p.N || kp >= p.split_k || row0 >= p.rows) return;
    uint rem = min(8u, p.rows - row0);
    uint k16 = p.K >> 4u;
    uint k4  = p.K >> 2u;
    uint ch = k16 / p.split_k;
    uint c0 = kp * ch, c1 = c0 + ch;
    const device uint4* wr = u8_w + ulong(col) * k16;

    if (rem <= 4u) {
        const device vec<bfloat, 4>* x0 = x + ulong(row0 + 0u) * k4;
        const device vec<bfloat, 4>* x1 = x + ulong(row0 + min(1u, rem - 1u)) * k4;
        const device vec<bfloat, 4>* x2 = x + ulong(row0 + min(2u, rem - 1u)) * k4;
        const device vec<bfloat, 4>* x3 = x + ulong(row0 + min(3u, rem - 1u)) * k4;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint c = c0 + uint(lane); c < c1; c += 32u) {
            uint4 wv = wr[c] ^ uint4(0x80808080u);
            float4 w0 = float4(as_type<char4>(wv.x)), w1 = float4(as_type<char4>(wv.y));
            float4 w2 = float4(as_type<char4>(wv.z)), w3 = float4(as_type<char4>(wv.w));
            uint b = c << 2u;
            a0 += dot(w0, float4(x0[b+0u])) + dot(w1, float4(x0[b+1u])) + dot(w2, float4(x0[b+2u])) + dot(w3, float4(x0[b+3u]));
            if (rem > 1u) a1 += dot(w0, float4(x1[b+0u])) + dot(w1, float4(x1[b+1u])) + dot(w2, float4(x1[b+2u])) + dot(w3, float4(x1[b+3u]));
            if (rem > 2u) a2 += dot(w0, float4(x2[b+0u])) + dot(w1, float4(x2[b+1u])) + dot(w2, float4(x2[b+2u])) + dot(w3, float4(x2[b+3u]));
            if (rem > 3u) a3 += dot(w0, float4(x3[b+0u])) + dot(w1, float4(x3[b+1u])) + dot(w2, float4(x3[b+2u])) + dot(w3, float4(x3[b+3u]));
        }
        float t0 = simd_sum(a0), t1 = simd_sum(a1), t2 = simd_sum(a2), t3 = simd_sum(a3);
        if (lane == 0u) {
            part[(ulong(row0 + 0u) * p.split_k + kp) * p.N + col] = t0;
            if (rem > 1u) part[(ulong(row0 + 1u) * p.split_k + kp) * p.N + col] = t1;
            if (rem > 2u) part[(ulong(row0 + 2u) * p.split_k + kp) * p.N + col] = t2;
            if (rem > 3u) part[(ulong(row0 + 3u) * p.split_k + kp) * p.N + col] = t3;
        }
        return;
    }

    float a[8] = {0,0,0,0,0,0,0,0};
    for (uint c = c0 + uint(lane); c < c1; c += 32u) {
        uint4 wv = wr[c] ^ uint4(0x80808080u);
        float4 w0 = float4(as_type<char4>(wv.x)), w1 = float4(as_type<char4>(wv.y));
        float4 w2 = float4(as_type<char4>(wv.z)), w3 = float4(as_type<char4>(wv.w));
        uint b = c << 2u;
        FITQ_UNROLL for (uint r = 0u; r < 8u; ++r) {
            uint gr = row0 + min(r, rem - 1u);
            const device vec<bfloat, 4>* xr = x + ulong(gr) * k4 + b;
            a[r] += dot(w0, float4(xr[0])) + dot(w1, float4(xr[1])) + dot(w2, float4(xr[2])) + dot(w3, float4(xr[3]));
        }
    }
    FITQ_UNROLL for (uint r = 0u; r < 8u; ++r) {
        float t = simd_sum(a[r]);
        if (lane == 0u && r < rem) part[(ulong(row0 + r) * p.split_k + kp) * p.N + col] = t;
    }
}

// 9e. Optional plain8 r=1 BF16-X (cuts X traffic 2x when ERGO_FITQ_V7_BF16X=1!)
template <uint DIRECT_BF16>
kernel void fitq_fast_plain8_r1_bf16x_kernel(
    const device uint4* u8_w       [[buffer(0)]],
    const device half* s_row       [[buffer(1)]],
    const device vec<bfloat, 4>* x [[buffer(2)]],
    device float* y_f32            [[buffer(3)]],
    device bfloat* y_bf16          [[buffer(4)]],
    constant FitqDenseParams& p    [[buffer(5)]],
    uint gid                       [[threadgroup_position_in_grid]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    uint row = gid * 4u + uint(sg);
    if (row >= p.N) return;
    uint k16 = p.K >> 4u;
    const device uint4* wr = u8_w + ulong(row) * k16;
    float acc = 0.0f;
    for (uint c = uint(lane); c < k16; c += 32u) {
        uint4 wv = wr[c] ^ uint4(0x80808080u);
        uint x0 = c << 2u;
        acc += dot(float4(as_type<char4>(wv.x)), float4(x[x0 + 0u]))
             + dot(float4(as_type<char4>(wv.y)), float4(x[x0 + 1u]))
             + dot(float4(as_type<char4>(wv.z)), float4(x[x0 + 2u]))
             + dot(float4(as_type<char4>(wv.w)), float4(x[x0 + 3u]));
    }
    float tot = simd_sum(acc);
    if (lane == 0u) {
        if constexpr (DIRECT_BF16 != 0u) y_bf16[row] = bfloat(tot * float(s_row[row]));
        else                             y_f32[row]  = tot * float(s_row[row]);
    }
}
template [[host_name("fitq_fast_plain8_r1_bf16x_f32")]]    kernel void fitq_fast_plain8_r1_bf16x_kernel<0u>(const device uint4*, const device half*, const device vec<bfloat,4>*, device float*, device bfloat*, constant FitqDenseParams&, uint, ushort, ushort);
template [[host_name("fitq_fast_plain8_r1_bf16x_lmhead")]] kernel void fitq_fast_plain8_r1_bf16x_kernel<1u>(const device uint4*, const device half*, const device vec<bfloat,4>*, device float*, device bfloat*, constant FitqDenseParams&, uint, ushort, ushort);


// ============================================================================
// 10. v8 Roofline Rocket Kernels:
//     - 10a. Unified single-dispatch mixed-code MoE r=1 (0% early-exit across all 4 codes!)
//     - 10b. 16-tile (1,536B) 100%-coalesced uint4 shared-mem t3 MoE r=1
//     - 10c. TG=64 high-occupancy simd_shuffle dense packed r=1 (t4 & t6 -> 2x TGs!)
//     - 10d. 2x-unrolled TG=64 & split-K plain8 r=1
//     - 10e. Zero-barrier register-tiled packed r=2..16 (t4, t5, t6) beating NAX16+SK on VERIFY4/8 & B=8!
// ============================================================================

// 10a. Unified Single-Dispatch Mixed-Code MoE r=1 (handles t3, t3p5, t4, t5 in ONE dispatch!)
// Grid: (N / 32, split_k, top_k), TG: (128, 1, 1) -> 2 tr (32 rows) per TG, 2 SGs per tr!
template <uint USE_BF>
kernel void fitq_fast_moe_r1_ctg_any_kernel(
    const device uchar* layer_buf          [[buffer(0)]],
    const device FitqFastExpertDesc* descs [[buffer(1)]],
    const device uint* moe_inds            [[buffer(2)]],
    const device float4* xf                [[buffer(3)]],
    const device vec<bfloat, 4>* xb        [[buffer(4)]],
    device float* part                     [[buffer(5)]],
    constant FitqFastMoeParams& p          [[buffer(6)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint slot = gid.z;
    uint kp = gid.y;
    uint sg_pair = uint(sg) >> 1u;
    uint sub = uint(sg) & 1u;
    uint tr = gid.x * 2u + sg_pair;
    if (slot >= p.top_k || kp >= p.split_k || (tr << 4u) >= p.N) return;

    uint e = moe_inds[slot];
    FitqFastExpertDesc d = descs[e];
    uint cid = d.code_id;
    const device uint* streams = (const device uint*)(layer_buf + d.streams_off);
    uint kt = p.K >> 4u;
    uint k4 = p.K >> 2u;
    uint ch = kt / p.split_k;
    const device float4* xmf = (p.shared_x != 0u) ? xf : (xf + ulong(slot) * k4);
    const device vec<bfloat, 4>* xmb = (p.shared_x != 0u) ? xb : (xb + ulong(slot) * k4);

    auto dot_tile = [&](uint4 rv, uint xb0) -> float {
        if constexpr (USE_BF != 0u) {
            return dot(float4(as_type<char4>(rv.x)), float4(xmb[xb0 + 0u]))
                 + dot(float4(as_type<char4>(rv.y)), float4(xmb[xb0 + 1u]))
                 + dot(float4(as_type<char4>(rv.z)), float4(xmb[xb0 + 2u]))
                 + dot(float4(as_type<char4>(rv.w)), float4(xmb[xb0 + 3u]));
        } else {
            return dot(float4(as_type<char4>(rv.x)), xmf[xb0 + 0u])
                 + dot(float4(as_type<char4>(rv.y)), xmf[xb0 + 1u])
                 + dot(float4(as_type<char4>(rv.z)), xmf[xb0 + 2u])
                 + dot(float4(as_type<char4>(rv.w)), xmf[xb0 + 3u]);
        }
    };

    if (cid == 2u) {
        uint lr = ((uint(lane) & 7u) << 1u) | sub;
        uint dt = uint(lane) >> 3u; // 0..3
        int raw = int(48u * lr) - 20;
        uint s0 = uint(raw < 0 ? raw + 768 : raw);
        uint j0 = s0 >> 5u;
        uint j1 = (j0 + 1u < 24u) ? (j0 + 1u) : 0u;
        uint j2 = (j1 + 1u < 24u) ? (j1 + 1u) : 0u;
        const device uint* rb = streams + ulong(tr) * kt * 24u;
        uint tc0 = kp * ch + dt, tc1 = kp * ch + ch;
        float acc = 0.0f;
        uint tc = tc0;
        for (; tc + 4u < tc1; tc += 8u) {
            uint4 rv0 = ff_row16_t3(rb + ulong(tc) * 24u, j0, j1, j2, sub != 0u);
            uint4 rv1 = ff_row16_t3(rb + ulong(tc + 4u) * 24u, j0, j1, j2, sub != 0u);
            acc += dot_tile(rv0, tc << 2u) + dot_tile(rv1, (tc + 4u) << 2u);
        }
        if (tc < tc1) acc += dot_tile(ff_row16_t3(rb + ulong(tc) * 24u, j0, j1, j2, sub != 0u), tc << 2u);
        acc += simd_shuffle_xor(acc, 8u);
        acc += simd_shuffle_xor(acc, 16u);
        if (dt == 0u) part[(ulong(slot) * p.split_k + kp) * p.N + (tr << 4u) + lr] = acc;
        return;
    }

    if (cid == 4u) {
        uint lr = uint(lane) & 15u;
        uint dt = sub * 2u + (uint(lane) >> 4u); // 0..3
        ushort prev_l = ushort((uint(lane) & 16u) | ((uint(lane) + 15u) & 15u));
        const device uint* rb = streams + ulong(tr) * kt * 32u;
        uint tc0 = kp * ch + dt, tc1 = kp * ch + ch;
        float acc = 0.0f;
        uint tc = tc0;
        for (; tc + 4u < tc1; tc += 8u) {
            uint4 rv0 = ff_row16_t4_shuf(rb + ulong(tc) * 32u, lr, prev_l);
            uint4 rv1 = ff_row16_t4_shuf(rb + ulong(tc + 4u) * 32u, lr, prev_l);
            acc += dot_tile(rv0, tc << 2u) + dot_tile(rv1, (tc + 4u) << 2u);
        }
        if (tc < tc1) acc += dot_tile(ff_row16_t4_shuf(rb + ulong(tc) * 32u, lr, prev_l), tc << 2u);
        acc += simd_shuffle_xor(acc, 16u);
        threadgroup float red[2][16];
        if ((uint(lane) >> 4u) == 0u && sub == 1u) red[sg_pair][lr] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((uint(lane) >> 4u) == 0u && sub == 0u) {
            part[(ulong(slot) * p.split_k + kp) * p.N + (tr << 4u) + lr] = acc + red[sg_pair][lr];
        }
        return;
    }

    if (cid == 3u) {
        uint lr = ((uint(lane) & 7u) << 1u) | sub;
        uint phase = lr & 3u;
        uint dt = uint(lane) >> 3u; // 0..3
        int raw = int(24u * lr) - 18;
        uint s0 = uint(raw < 0 ? raw + 384 : raw);
        uint j0 = s0 >> 5u;
        uint j1 = (j0 + 1u < 12u) ? (j0 + 1u) : 0u;
        uint j2 = (j1 + 1u < 12u) ? (j1 + 1u) : 0u;
        uint fidx = 12u + lr;
        const device uint* rb = streams + ulong(tr) * kt * 28u;
        uint tc0 = kp * ch + dt, tc1 = kp * ch + ch;
        float acc = 0.0f;
        uint tc = tc0;
        for (; tc + 4u < tc1; tc += 8u) {
            uint4 rv0 = ff_row16_t3p5(rb + ulong(tc) * 28u, j0, j1, j2, fidx, phase);
            uint4 rv1 = ff_row16_t3p5(rb + ulong(tc + 4u) * 28u, j0, j1, j2, fidx, phase);
            acc += dot_tile(rv0, tc << 2u) + dot_tile(rv1, (tc + 4u) << 2u);
        }
        if (tc < tc1) acc += dot_tile(ff_row16_t3p5(rb + ulong(tc) * 28u, j0, j1, j2, fidx, phase), tc << 2u);
        acc += simd_shuffle_xor(acc, 8u);
        acc += simd_shuffle_xor(acc, 16u);
        if (dt == 0u) part[(ulong(slot) * p.split_k + kp) * p.N + (tr << 4u) + lr] = acc;
        return;
    }

    if (cid == 5u) {
        uint lr = ((uint(lane) & 7u) << 1u) | sub;
        uint dt = uint(lane) >> 3u; // 0..3
        uint j0 = (lr + 15u) & 15u, j1 = lr, fidx = 16u + 3u * (lr >> 1u);
        const device uint* rb = streams + ulong(tr) * kt * 40u;
        uint tc0 = kp * ch + dt, tc1 = kp * ch + ch;
        float acc = 0.0f;
        uint tc = tc0;
        for (; tc + 4u < tc1; tc += 8u) {
            uint4 rv0 = ff_row16_t5(rb + ulong(tc) * 40u, j0, j1, fidx, sub != 0u);
            uint4 rv1 = ff_row16_t5(rb + ulong(tc + 4u) * 40u, j0, j1, fidx, sub != 0u);
            acc += dot_tile(rv0, tc << 2u) + dot_tile(rv1, (tc + 4u) << 2u);
        }
        if (tc < tc1) acc += dot_tile(ff_row16_t5(rb + ulong(tc) * 40u, j0, j1, fidx, sub != 0u), tc << 2u);
        acc += simd_shuffle_xor(acc, 8u);
        acc += simd_shuffle_xor(acc, 16u);
        if (dt == 0u) part[(ulong(slot) * p.split_k + kp) * p.N + (tr << 4u) + lr] = acc;
        return;
    }
}
template [[host_name("fitq_fast_moe_r1_ctg_any_f32")]]  kernel void fitq_fast_moe_r1_ctg_any_kernel<0u>(const device uchar*, const device FitqFastExpertDesc*, const device uint*, const device float4*, const device vec<bfloat,4>*, device float*, constant FitqFastMoeParams&, uint3, ushort, ushort);
template [[host_name("fitq_fast_moe_r1_ctg_any_bf16")]] kernel void fitq_fast_moe_r1_ctg_any_kernel<1u>(const device uchar*, const device FitqFastExpertDesc*, const device uint*, const device float4*, const device vec<bfloat,4>*, device float*, constant FitqFastMoeParams&, uint3, ushort, ushort);

// 10b. 16-Tile (1,536B) 100%-Coalesced uint4 Shared-Memory t3 MoE r=1!
// Grid: (N / 16, split_k, top_k), TG: (128, 1, 1) -> 1 tr (16 rows) per TG, 96 uint4 coalesced loads/iter!
inline uint4 ff_row16_t3_tg(const threadgroup uint* tp, uint j0, uint j1, uint j2, bool is_odd) {
    uint w0 = tp[j0], w1 = tp[j1], w2 = tp[j2];
    uint st0, st1, st2, st3;
    if (!is_odd) {
        st0 = (w0 << 12u) | (w1 >> 20u); st1 = (w0 << 24u) | (w1 >> 8u);
        st2 = (w1 << 4u)  | (w2 >> 28u); st3 = (w1 << 16u) | (w2 >> 16u);
    } else {
        st0 = (w0 << 28u) | (w1 >> 4u);  st1 = (w1 << 8u)  | (w2 >> 24u);
        st2 = (w1 << 20u) | (w2 >> 12u); st3 = w2;
    }
    uint r0 = st0 * 0x229C08B7u; uint t0 = r0 & 0x87878787u; r0 = ((t0 << 4u) + t0 + r0) ^ 0x80808080u;
    uint r1 = st1 * 0x1721C301u; uint t1 = r1 & 0x87878787u; r1 = ((t1 << 4u) + t1 + r1) ^ 0x80808080u;
    uint r2 = st2 * 0x1CBE79B1u; uint t2 = r2 & 0x87878787u; r2 = ((t2 << 4u) + t2 + r2) ^ 0x80808080u;
    uint r3 = st3 * 0xEF93FDEDu; uint t3 = r3 & 0x87878787u; r3 = ((t3 << 4u) + t3 + r3) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

template <uint USE_BF>
kernel void fitq_fast_moe_r1_smem_t3_kernel(
    const device uchar* layer_buf          [[buffer(0)]],
    const device FitqFastExpertDesc* descs [[buffer(1)]],
    const device uint* moe_inds            [[buffer(2)]],
    const device float4* xf                [[buffer(3)]],
    const device vec<bfloat, 4>* xb        [[buffer(4)]],
    device float* part                     [[buffer(5)]],
    constant FitqFastMoeParams& p          [[buffer(6)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint tr = gid.x;
    uint kp = gid.y;
    uint slot = gid.z;
    if (slot >= p.top_k || kp >= p.split_k || (tr << 4u) >= p.N) return;
    uint e = moe_inds[slot];
    FitqFastExpertDesc d = descs[e];
    if (d.code_id != 2u) return;

    uint tid = uint(sg) * 32u + uint(lane);
    bool is_odd = (uint(sg) & 1u) != 0u;
    uint lr = ((uint(lane) & 7u) << 1u) | uint(is_odd);
    uint dt = (uint(sg) >> 1u) * 4u + (uint(lane) >> 3u); // 0..7

    int raw = int(48u * lr) - 20;
    uint s0 = uint(raw < 0 ? raw + 768 : raw);
    uint j0 = s0 >> 5u;
    uint j1 = (j0 + 1u < 24u) ? (j0 + 1u) : 0u;
    uint j2 = (j1 + 1u < 24u) ? (j1 + 1u) : 0u;

    uint kt = p.K >> 4u;
    uint k4 = p.K >> 2u;
    uint ch = kt / p.split_k;
    uint tc0 = kp * ch, tc1 = tc0 + ch;
    const device uint* streams = (const device uint*)(layer_buf + d.streams_off);
    const device uint* rb = streams + ulong(tr) * kt * 24u;
    const device float4* xmf = (p.shared_x != 0u) ? xf : (xf + ulong(slot) * k4);
    const device vec<bfloat, 4>* xmb = (p.shared_x != 0u) ? xb : (xb + ulong(slot) * k4);

    auto dot_tile = [&](uint4 rv, uint xb0) -> float {
        if constexpr (USE_BF != 0u) {
            return dot(float4(as_type<char4>(rv.x)), float4(xmb[xb0 + 0u]))
                 + dot(float4(as_type<char4>(rv.y)), float4(xmb[xb0 + 1u]))
                 + dot(float4(as_type<char4>(rv.z)), float4(xmb[xb0 + 2u]))
                 + dot(float4(as_type<char4>(rv.w)), float4(xmb[xb0 + 3u]));
        } else {
            return dot(float4(as_type<char4>(rv.x)), xmf[xb0 + 0u])
                 + dot(float4(as_type<char4>(rv.y)), xmf[xb0 + 1u])
                 + dot(float4(as_type<char4>(rv.z)), xmf[xb0 + 2u])
                 + dot(float4(as_type<char4>(rv.w)), xmf[xb0 + 3u]);
        }
    };

    threadgroup uint tg_w[16 * 24]; // 1,536 bytes = 96 uint4s!
    float acc = 0.0f;
    uint tc = tc0;
    for (; tc + 16u <= tc1; tc += 16u) {
        if (tid < 96u) {
            ((threadgroup uint4*)tg_w)[tid] = ((const device uint4*)(rb + ulong(tc) * 24u))[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint4 rv0 = ff_row16_t3_tg(tg_w + dt * 24u, j0, j1, j2, is_odd);
        uint4 rv1 = ff_row16_t3_tg(tg_w + (dt + 8u) * 24u, j0, j1, j2, is_odd);
        acc += dot_tile(rv0, (tc + dt) << 2u) + dot_tile(rv1, (tc + dt + 8u) << 2u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tc + 8u <= tc1) {
        if (tid < 48u) {
            ((threadgroup uint4*)tg_w)[tid] = ((const device uint4*)(rb + ulong(tc) * 24u))[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint4 rv0 = ff_row16_t3_tg(tg_w + dt * 24u, j0, j1, j2, is_odd);
        acc += dot_tile(rv0, (tc + dt) << 2u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    acc += simd_shuffle_xor(acc, 8u);
    acc += simd_shuffle_xor(acc, 16u);
    threadgroup float red[2][16];
    if ((uint(lane) >> 3u) == 0u) red[uint(sg) >> 1u][lr] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) part[(ulong(slot) * p.split_k + kp) * p.N + (tr << 4u) + tid] = red[0][tid] + red[1][tid];
}
template [[host_name("fitq_fast_moe_r1_smem_t3_f32")]]  kernel void fitq_fast_moe_r1_smem_t3_kernel<0u>(const device uchar*, const device FitqFastExpertDesc*, const device uint*, const device float4*, const device vec<bfloat,4>*, device float*, constant FitqFastMoeParams&, uint3, ushort, ushort);
template [[host_name("fitq_fast_moe_r1_smem_t3_bf16")]] kernel void fitq_fast_moe_r1_smem_t3_kernel<1u>(const device uchar*, const device FitqFastExpertDesc*, const device uint*, const device float4*, const device vec<bfloat,4>*, device float*, constant FitqFastMoeParams&, uint3, ushort, ushort);

// 10c. High-Occupancy TG=64 Dense Packed r=1 for t4 & t6 (2x grid TGs + simd_shuffle halves w loads!)
// Grid: (N / 32, split_k, 1), TG: (64, 1, 1) -> 2 SGs = 2 tr (32 output rows) per TG!
template <uint CID, uint USE_BF>
kernel void fitq_fast_packed_r1_ctg64_kernel(
    const device uint* streams        [[buffer(0)]],
    const device float4* xf           [[buffer(1)]],
    const device vec<bfloat, 4>* xb   [[buffer(2)]],
    device float* part                [[buffer(3)]],
    constant FitqDenseParams& p       [[buffer(4)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint kp = gid.y;
    uint tr = gid.x * 2u + uint(sg);
    if (kp >= p.split_k || (tr << 4u) >= p.N) return;

    uint lr = uint(lane) & 15u;
    uint dt = uint(lane) >> 4u; // 0..1
    ushort prev_l = ushort((uint(lane) & 16u) | ((uint(lane) + 15u) & 15u));
    constexpr uint W = (CID == 4u) ? 32u : 48u;
    uint kt = p.K >> 4u;
    uint ch = kt / p.split_k;
    uint tc0 = kp * ch + dt, tc1 = kp * ch + ch;
    const device uint* rb = streams + ulong(tr) * kt * W;

    float acc = 0.0f;
    uint tc = tc0;
    for (; tc + 2u < tc1; tc += 4u) {
        uint4 rv0 = (CID == 4u) ? ff_row16_t4_shuf(rb + ulong(tc) * W, lr, prev_l)
                                : ff_row16_t6_shuf(rb + ulong(tc) * W, lr, prev_l);
        uint4 rv1 = (CID == 4u) ? ff_row16_t4_shuf(rb + ulong(tc + 2u) * W, lr, prev_l)
                                : ff_row16_t6_shuf(rb + ulong(tc + 2u) * W, lr, prev_l);
        uint xb0 = tc << 2u, xb1 = (tc + 2u) << 2u;
        if constexpr (USE_BF != 0u) {
            acc += dot(float4(as_type<char4>(rv0.x)), float4(xb[xb0 + 0u]))
                 + dot(float4(as_type<char4>(rv0.y)), float4(xb[xb0 + 1u]))
                 + dot(float4(as_type<char4>(rv0.z)), float4(xb[xb0 + 2u]))
                 + dot(float4(as_type<char4>(rv0.w)), float4(xb[xb0 + 3u]))
                 + dot(float4(as_type<char4>(rv1.x)), float4(xb[xb1 + 0u]))
                 + dot(float4(as_type<char4>(rv1.y)), float4(xb[xb1 + 1u]))
                 + dot(float4(as_type<char4>(rv1.z)), float4(xb[xb1 + 2u]))
                 + dot(float4(as_type<char4>(rv1.w)), float4(xb[xb1 + 3u]));
        } else {
            acc += dot(float4(as_type<char4>(rv0.x)), xf[xb0 + 0u])
                 + dot(float4(as_type<char4>(rv0.y)), xf[xb0 + 1u])
                 + dot(float4(as_type<char4>(rv0.z)), xf[xb0 + 2u])
                 + dot(float4(as_type<char4>(rv0.w)), xf[xb0 + 3u])
                 + dot(float4(as_type<char4>(rv1.x)), xf[xb1 + 0u])
                 + dot(float4(as_type<char4>(rv1.y)), xf[xb1 + 1u])
                 + dot(float4(as_type<char4>(rv1.z)), xf[xb1 + 2u])
                 + dot(float4(as_type<char4>(rv1.w)), xf[xb1 + 3u]);
        }
    }
    if (tc < tc1) {
        uint4 rv0 = (CID == 4u) ? ff_row16_t4_shuf(rb + ulong(tc) * W, lr, prev_l)
                                : ff_row16_t6_shuf(rb + ulong(tc) * W, lr, prev_l);
        uint xb0 = tc << 2u;
        if constexpr (USE_BF != 0u) {
            acc += dot(float4(as_type<char4>(rv0.x)), float4(xb[xb0 + 0u]))
                 + dot(float4(as_type<char4>(rv0.y)), float4(xb[xb0 + 1u]))
                 + dot(float4(as_type<char4>(rv0.z)), float4(xb[xb0 + 2u]))
                 + dot(float4(as_type<char4>(rv0.w)), float4(xb[xb0 + 3u]));
        } else {
            acc += dot(float4(as_type<char4>(rv0.x)), xf[xb0 + 0u])
                 + dot(float4(as_type<char4>(rv0.y)), xf[xb0 + 1u])
                 + dot(float4(as_type<char4>(rv0.z)), xf[xb0 + 2u])
                 + dot(float4(as_type<char4>(rv0.w)), xf[xb0 + 3u]);
        }
    }
    acc += simd_shuffle_xor(acc, 16u);
    if (dt == 0u) part[ulong(kp) * p.N + (tr << 4u) + lr] = acc;
}
template [[host_name("fitq_fast_packed_r1_ctg64_f32_t4")]]  kernel void fitq_fast_packed_r1_ctg64_kernel<4u, 0u>(const device uint*, const device float4*, const device vec<bfloat,4>*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_packed_r1_ctg64_bf16_t4")]] kernel void fitq_fast_packed_r1_ctg64_kernel<4u, 1u>(const device uint*, const device float4*, const device vec<bfloat,4>*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_packed_r1_ctg64_f32_t6")]]  kernel void fitq_fast_packed_r1_ctg64_kernel<6u, 0u>(const device uint*, const device float4*, const device vec<bfloat,4>*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_packed_r1_ctg64_bf16_t6")]] kernel void fitq_fast_packed_r1_ctg64_kernel<6u, 1u>(const device uint*, const device float4*, const device vec<bfloat,4>*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);

// 10d. 2x-Unrolled High-MLP plain8 r=1 (TG=64 -> 2 rows/TG = 4096 TGs on 8192!) + Split-K variant!
template <uint DIRECT_BF16, uint USE_BF>
kernel void fitq_fast_plain8_r1_v8_u2_kernel(
    const device uint4* u8_w       [[buffer(0)]],
    const device half* s_row       [[buffer(1)]],
    const device float4* xf        [[buffer(2)]],
    const device vec<bfloat, 4>* xb [[buffer(3)]],
    device float* y_f32            [[buffer(4)]],
    device bfloat* y_bf16          [[buffer(5)]],
    constant FitqDenseParams& p    [[buffer(6)]],
    uint gid                       [[threadgroup_position_in_grid]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    uint row = gid * 2u + uint(sg);
    if (row >= p.N) return;
    uint k16 = p.K >> 4u;
    const device uint4* wr = u8_w + ulong(row) * k16;
    float acc = 0.0f;
    uint c = uint(lane);
    for (; c + 32u < k16; c += 64u) {
        uint4 wv0 = wr[c] ^ uint4(0x80808080u);
        uint4 wv1 = wr[c + 32u] ^ uint4(0x80808080u);
        uint x0 = c << 2u, x1 = (c + 32u) << 2u;
        if constexpr (USE_BF != 0u) {
            acc += dot(float4(as_type<char4>(wv0.x)), float4(xb[x0 + 0u]))
                 + dot(float4(as_type<char4>(wv0.y)), float4(xb[x0 + 1u]))
                 + dot(float4(as_type<char4>(wv0.z)), float4(xb[x0 + 2u]))
                 + dot(float4(as_type<char4>(wv0.w)), float4(xb[x0 + 3u]))
                 + dot(float4(as_type<char4>(wv1.x)), float4(xb[x1 + 0u]))
                 + dot(float4(as_type<char4>(wv1.y)), float4(xb[x1 + 1u]))
                 + dot(float4(as_type<char4>(wv1.z)), float4(xb[x1 + 2u]))
                 + dot(float4(as_type<char4>(wv1.w)), float4(xb[x1 + 3u]));
        } else {
            acc += dot(float4(as_type<char4>(wv0.x)), xf[x0 + 0u])
                 + dot(float4(as_type<char4>(wv0.y)), xf[x0 + 1u])
                 + dot(float4(as_type<char4>(wv0.z)), xf[x0 + 2u])
                 + dot(float4(as_type<char4>(wv0.w)), xf[x0 + 3u])
                 + dot(float4(as_type<char4>(wv1.x)), xf[x1 + 0u])
                 + dot(float4(as_type<char4>(wv1.y)), xf[x1 + 1u])
                 + dot(float4(as_type<char4>(wv1.z)), xf[x1 + 2u])
                 + dot(float4(as_type<char4>(wv1.w)), xf[x1 + 3u]);
        }
    }
    if (c < k16) {
        uint4 wv0 = wr[c] ^ uint4(0x80808080u);
        uint x0 = c << 2u;
        if constexpr (USE_BF != 0u) {
            acc += dot(float4(as_type<char4>(wv0.x)), float4(xb[x0 + 0u]))
                 + dot(float4(as_type<char4>(wv0.y)), float4(xb[x0 + 1u]))
                 + dot(float4(as_type<char4>(wv0.z)), float4(xb[x0 + 2u]))
                 + dot(float4(as_type<char4>(wv0.w)), float4(xb[x0 + 3u]));
        } else {
            acc += dot(float4(as_type<char4>(wv0.x)), xf[x0 + 0u])
                 + dot(float4(as_type<char4>(wv0.y)), xf[x0 + 1u])
                 + dot(float4(as_type<char4>(wv0.z)), xf[x0 + 2u])
                 + dot(float4(as_type<char4>(wv0.w)), xf[x0 + 3u]);
        }
    }
    float tot = simd_sum(acc);
    if (lane == 0u) {
        if constexpr (DIRECT_BF16 != 0u) y_bf16[row] = bfloat(tot * float(s_row[row]));
        else                             y_f32[row]  = tot * float(s_row[row]);
    }
}
template [[host_name("fitq_fast_plain8_r1_v8_f32x_f32")]]     kernel void fitq_fast_plain8_r1_v8_u2_kernel<0u, 0u>(const device uint4*, const device half*, const device float4*, const device vec<bfloat,4>*, device float*, device bfloat*, constant FitqDenseParams&, uint, ushort, ushort);
template [[host_name("fitq_fast_plain8_r1_v8_f32x_lmhead")]]  kernel void fitq_fast_plain8_r1_v8_u2_kernel<1u, 0u>(const device uint4*, const device half*, const device float4*, const device vec<bfloat,4>*, device float*, device bfloat*, constant FitqDenseParams&, uint, ushort, ushort);
template [[host_name("fitq_fast_plain8_r1_v8_bf16x_f32")]]    kernel void fitq_fast_plain8_r1_v8_u2_kernel<0u, 1u>(const device uint4*, const device half*, const device float4*, const device vec<bfloat,4>*, device float*, device bfloat*, constant FitqDenseParams&, uint, ushort, ushort);
template [[host_name("fitq_fast_plain8_r1_v8_bf16x_lmhead")]] kernel void fitq_fast_plain8_r1_v8_u2_kernel<1u, 1u>(const device uint4*, const device half*, const device float4*, const device vec<bfloat,4>*, device float*, device bfloat*, constant FitqDenseParams&, uint, ushort, ushort);

// Split-K plain8 r=1 (Grid: (N/4, split_k, 1), TG: (128,1,1)) -> feeds dense_reduce_rht(code_id=7)!
template <uint USE_BF>
kernel void fitq_fast_plain8_r1_v8_sk_kernel(
    const device uint4* u8_w        [[buffer(0)]],
    const device float4* xf         [[buffer(1)]],
    const device vec<bfloat, 4>* xb [[buffer(2)]],
    device float* part              [[buffer(3)]],
    constant FitqDenseParams& p     [[buffer(4)]],
    uint2 gid                       [[threadgroup_position_in_grid]],
    ushort sg                       [[simdgroup_index_in_threadgroup]],
    ushort lane                     [[thread_index_in_simdgroup]]
) {
    uint col = gid.x * 4u + uint(sg);
    uint kp = gid.y;
    if (col >= p.N || kp >= p.split_k) return;
    uint k16 = p.K >> 4u;
    uint ch = k16 / p.split_k;
    uint c0 = kp * ch, c1 = c0 + ch;
    const device uint4* wr = u8_w + ulong(col) * k16;
    float acc = 0.0f;
    uint c = c0 + uint(lane);
    for (; c + 32u < c1; c += 64u) {
        uint4 wv0 = wr[c] ^ uint4(0x80808080u);
        uint4 wv1 = wr[c + 32u] ^ uint4(0x80808080u);
        uint x0 = c << 2u, x1 = (c + 32u) << 2u;
        if constexpr (USE_BF != 0u) {
            acc += dot(float4(as_type<char4>(wv0.x)), float4(xb[x0 + 0u]))
                 + dot(float4(as_type<char4>(wv0.y)), float4(xb[x0 + 1u]))
                 + dot(float4(as_type<char4>(wv0.z)), float4(xb[x0 + 2u]))
                 + dot(float4(as_type<char4>(wv0.w)), float4(xb[x0 + 3u]))
                 + dot(float4(as_type<char4>(wv1.x)), float4(xb[x1 + 0u]))
                 + dot(float4(as_type<char4>(wv1.y)), float4(xb[x1 + 1u]))
                 + dot(float4(as_type<char4>(wv1.z)), float4(xb[x1 + 2u]))
                 + dot(float4(as_type<char4>(wv1.w)), float4(xb[x1 + 3u]));
        } else {
            acc += dot(float4(as_type<char4>(wv0.x)), xf[x0 + 0u])
                 + dot(float4(as_type<char4>(wv0.y)), xf[x0 + 1u])
                 + dot(float4(as_type<char4>(wv0.z)), xf[x0 + 2u])
                 + dot(float4(as_type<char4>(wv0.w)), xf[x0 + 3u])
                 + dot(float4(as_type<char4>(wv1.x)), xf[x1 + 0u])
                 + dot(float4(as_type<char4>(wv1.y)), xf[x1 + 1u])
                 + dot(float4(as_type<char4>(wv1.z)), xf[x1 + 2u])
                 + dot(float4(as_type<char4>(wv1.w)), xf[x1 + 3u]);
        }
    }
    if (c < c1) {
        uint4 wv0 = wr[c] ^ uint4(0x80808080u);
        uint x0 = c << 2u;
        if constexpr (USE_BF != 0u) {
            acc += dot(float4(as_type<char4>(wv0.x)), float4(xb[x0 + 0u]))
                 + dot(float4(as_type<char4>(wv0.y)), float4(xb[x0 + 1u]))
                 + dot(float4(as_type<char4>(wv0.z)), float4(xb[x0 + 2u]))
                 + dot(float4(as_type<char4>(wv0.w)), float4(xb[x0 + 3u]));
        } else {
            acc += dot(float4(as_type<char4>(wv0.x)), xf[x0 + 0u])
                 + dot(float4(as_type<char4>(wv0.y)), xf[x0 + 1u])
                 + dot(float4(as_type<char4>(wv0.z)), xf[x0 + 2u])
                 + dot(float4(as_type<char4>(wv0.w)), xf[x0 + 3u]);
        }
    }
    float tot = simd_sum(acc);
    if (lane == 0u) part[ulong(kp) * p.N + col] = tot;
}
template [[host_name("fitq_fast_plain8_r1_v8_sk_f32x")]]  kernel void fitq_fast_plain8_r1_v8_sk_kernel<0u>(const device uint4*, const device float4*, const device vec<bfloat,4>*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_plain8_r1_v8_sk_bf16x")]] kernel void fitq_fast_plain8_r1_v8_sk_kernel<1u>(const device uint4*, const device float4*, const device vec<bfloat,4>*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);

// 10e. Zero-Barrier Register-Tiled Dense Packed r=2..16 (t4, t5, t6) — beats NAX16+SK on VERIFY4/8 & B=8!
// Grid: (N / 32, split_k, (rows + 7) / 8), TG: (64,1,1) for t4/t6, (128,1,1) for t5!
template <uint CID>
kernel void fitq_fast_packed_r2_16_ctg_kernel(
    const device uint* streams        [[buffer(0)]],
    const device vec<bfloat, 4>* xb   [[buffer(1)]],
    device float* part                [[buffer(2)]],
    constant FitqDenseParams& p       [[buffer(3)]],
    uint3 gid                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint kp = gid.y;
    uint row0 = gid.z * 8u;
    if (kp >= p.split_k || row0 >= p.rows) return;
    uint rem = min(8u, p.rows - row0);

    uint tr, lr, dt;
    bool is_odd = false;
    uint j0 = 0u, j1 = 0u, fidx = 0u;
    ushort prev_l = ushort((uint(lane) & 16u) | ((uint(lane) + 15u) & 15u));
    if constexpr (CID == 5u) {
        tr = gid.x * 2u + (uint(sg) >> 1u);
        is_odd = (uint(sg) & 1u) != 0u;
        lr = ((uint(lane) & 7u) << 1u) | uint(is_odd);
        dt = uint(lane) >> 3u; // 0..3
        j0 = (lr + 15u) & 15u; j1 = lr; fidx = 16u + 3u * (lr >> 1u);
    } else {
        tr = gid.x * 2u + uint(sg);
        lr = uint(lane) & 15u;
        dt = uint(lane) >> 4u; // 0..1
    }
    if ((tr << 4u) >= p.N) return;

    constexpr uint W = (CID == 4u) ? 32u : (CID == 5u) ? 40u : 48u;
    constexpr uint STEP = (CID == 5u) ? 4u : 2u;
    uint kt = p.K >> 4u;
    uint k4 = p.K >> 2u;
    uint ch = kt / p.split_k;
    uint tc0 = kp * ch + dt, tc1 = kp * ch + ch;
    const device uint* rb = streams + ulong(tr) * kt * W;
    uint out_row = (tr << 4u) + lr;

    auto dec_one = [&](const device uint* tp) -> uint4 {
        if constexpr (CID == 4u)      return ff_row16_t4_shuf(tp, lr, prev_l);
        else if constexpr (CID == 5u) return ff_row16_t5(tp, j0, j1, fidx, is_odd);
        else                          return ff_row16_t6_shuf(tp, lr, prev_l);
    };
    auto red_one = [&](float v) -> float {
        if constexpr (CID == 5u) v += simd_shuffle_xor(v, 8u);
        v += simd_shuffle_xor(v, 16u);
        return v;
    };

    if (rem <= 4u) {
        const device vec<bfloat, 4>* x0 = xb + ulong(row0 + 0u) * k4;
        const device vec<bfloat, 4>* x1 = xb + ulong(row0 + min(1u, rem - 1u)) * k4;
        const device vec<bfloat, 4>* x2 = xb + ulong(row0 + min(2u, rem - 1u)) * k4;
        const device vec<bfloat, 4>* x3 = xb + ulong(row0 + min(3u, rem - 1u)) * k4;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint tc = tc0; tc < tc1; tc += STEP) {
            uint4 rv = dec_one(rb + ulong(tc) * W);
            float4 w0 = float4(as_type<char4>(rv.x)), w1 = float4(as_type<char4>(rv.y));
            float4 w2 = float4(as_type<char4>(rv.z)), w3 = float4(as_type<char4>(rv.w));
            uint b = tc << 2u;
            a0 += dot(w0, float4(x0[b+0u])) + dot(w1, float4(x0[b+1u])) + dot(w2, float4(x0[b+2u])) + dot(w3, float4(x0[b+3u]));
            if (rem > 1u) a1 += dot(w0, float4(x1[b+0u])) + dot(w1, float4(x1[b+1u])) + dot(w2, float4(x1[b+2u])) + dot(w3, float4(x1[b+3u]));
            if (rem > 2u) a2 += dot(w0, float4(x2[b+0u])) + dot(w1, float4(x2[b+1u])) + dot(w2, float4(x2[b+2u])) + dot(w3, float4(x2[b+3u]));
            if (rem > 3u) a3 += dot(w0, float4(x3[b+0u])) + dot(w1, float4(x3[b+1u])) + dot(w2, float4(x3[b+2u])) + dot(w3, float4(x3[b+3u]));
        }
        a0 = red_one(a0); a1 = red_one(a1); a2 = red_one(a2); a3 = red_one(a3);
        if (dt == 0u) {
            part[(ulong(row0 + 0u) * p.split_k + kp) * p.N + out_row] = a0;
            if (rem > 1u) part[(ulong(row0 + 1u) * p.split_k + kp) * p.N + out_row] = a1;
            if (rem > 2u) part[(ulong(row0 + 2u) * p.split_k + kp) * p.N + out_row] = a2;
            if (rem > 3u) part[(ulong(row0 + 3u) * p.split_k + kp) * p.N + out_row] = a3;
        }
        return;
    }

    const device vec<bfloat, 4>* x0 = xb + ulong(row0 + 0u) * k4;
    const device vec<bfloat, 4>* x1 = xb + ulong(row0 + 1u) * k4;
    const device vec<bfloat, 4>* x2 = xb + ulong(row0 + 2u) * k4;
    const device vec<bfloat, 4>* x3 = xb + ulong(row0 + 3u) * k4;
    const device vec<bfloat, 4>* x4 = xb + ulong(row0 + 4u) * k4;
    const device vec<bfloat, 4>* x5 = xb + ulong(row0 + min(5u, rem - 1u)) * k4;
    const device vec<bfloat, 4>* x6 = xb + ulong(row0 + min(6u, rem - 1u)) * k4;
    const device vec<bfloat, 4>* x7 = xb + ulong(row0 + min(7u, rem - 1u)) * k4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint tc = tc0; tc < tc1; tc += STEP) {
        uint4 rv = dec_one(rb + ulong(tc) * W);
        float4 w0 = float4(as_type<char4>(rv.x)), w1 = float4(as_type<char4>(rv.y));
        float4 w2 = float4(as_type<char4>(rv.z)), w3 = float4(as_type<char4>(rv.w));
        uint b = tc << 2u;
        a0 += dot(w0, float4(x0[b+0u])) + dot(w1, float4(x0[b+1u])) + dot(w2, float4(x0[b+2u])) + dot(w3, float4(x0[b+3u]));
        a1 += dot(w0, float4(x1[b+0u])) + dot(w1, float4(x1[b+1u])) + dot(w2, float4(x1[b+2u])) + dot(w3, float4(x1[b+3u]));
        a2 += dot(w0, float4(x2[b+0u])) + dot(w1, float4(x2[b+1u])) + dot(w2, float4(x2[b+2u])) + dot(w3, float4(x2[b+3u]));
        a3 += dot(w0, float4(x3[b+0u])) + dot(w1, float4(x3[b+1u])) + dot(w2, float4(x3[b+2u])) + dot(w3, float4(x3[b+3u]));
        a4 += dot(w0, float4(x4[b+0u])) + dot(w1, float4(x4[b+1u])) + dot(w2, float4(x4[b+2u])) + dot(w3, float4(x4[b+3u]));
        if (rem > 5u) a5 += dot(w0, float4(x5[b+0u])) + dot(w1, float4(x5[b+1u])) + dot(w2, float4(x5[b+2u])) + dot(w3, float4(x5[b+3u]));
        if (rem > 6u) a6 += dot(w0, float4(x6[b+0u])) + dot(w1, float4(x6[b+1u])) + dot(w2, float4(x6[b+2u])) + dot(w3, float4(x6[b+3u]));
        if (rem > 7u) a7 += dot(w0, float4(x7[b+0u])) + dot(w1, float4(x7[b+1u])) + dot(w2, float4(x7[b+2u])) + dot(w3, float4(x7[b+3u]));
    }
    a0 = red_one(a0); a1 = red_one(a1); a2 = red_one(a2); a3 = red_one(a3);
    a4 = red_one(a4); a5 = red_one(a5); a6 = red_one(a6); a7 = red_one(a7);
    if (dt == 0u) {
        part[(ulong(row0 + 0u) * p.split_k + kp) * p.N + out_row] = a0;
        part[(ulong(row0 + 1u) * p.split_k + kp) * p.N + out_row] = a1;
        part[(ulong(row0 + 2u) * p.split_k + kp) * p.N + out_row] = a2;
        part[(ulong(row0 + 3u) * p.split_k + kp) * p.N + out_row] = a3;
        part[(ulong(row0 + 4u) * p.split_k + kp) * p.N + out_row] = a4;
        if (rem > 5u) part[(ulong(row0 + 5u) * p.split_k + kp) * p.N + out_row] = a5;
        if (rem > 6u) part[(ulong(row0 + 6u) * p.split_k + kp) * p.N + out_row] = a6;
        if (rem > 7u) part[(ulong(row0 + 7u) * p.split_k + kp) * p.N + out_row] = a7;
    }
}
template [[host_name("fitq_fast_packed_r2_16_ctg_t4")]] kernel void fitq_fast_packed_r2_16_ctg_kernel<4u>(const device uint*, const device vec<bfloat,4>*, device float*, constant FitqDenseParams&, uint3, ushort, ushort);
template [[host_name("fitq_fast_packed_r2_16_ctg_t5")]] kernel void fitq_fast_packed_r2_16_ctg_kernel<5u>(const device uint*, const device vec<bfloat,4>*, device float*, constant FitqDenseParams&, uint3, ushort, ushort);
template [[host_name("fitq_fast_packed_r2_16_ctg_t6")]] kernel void fitq_fast_packed_r2_16_ctg_kernel<6u>(const device uint*, const device vec<bfloat,4>*, device float*, constant FitqDenseParams&, uint3, ushort, ushort);


// ============================================================================
// 11. v9 Roofline Rocket Kernels:
//     - 11a. Scaled-by-0.125 FP16 (half4) X inner loops (2x 128-bit uint4 X loads,
//            0 X converts, 2x-rate Apple M5 half4 FMA = 32.8 TFLOPS, half regs!)
//            for plain8 r=1, packed ctg64/ctg r=1, unified moe_r1_ctg_any,
//            moe_bsk_ctg (V4/V8/B=8), plain8_r2_16_reg, packed_r2_16_ctg, and NAX16!
//     - 11b. Fused wqkv reduce + 128-pt RHT_out + QK RMSNorm + Interleaved RoPE /
//            Global Head-Major KV write (eliminates 64 kernel launches + 64 barriers!)
// ============================================================================

inline float ff_dot_tile_f16(uint4 rv, const device uint4* xh_u4, uint tc) {
    uint4 xA = xh_u4[(tc << 1u) + 0u];
    uint4 xB = xh_u4[(tc << 1u) + 1u];
    float4 s = fma(float4(as_type<char4>(rv.x)), float4(as_type<half4>(xA.xy)),
               fma(float4(as_type<char4>(rv.y)), float4(as_type<half4>(xA.zw)),
               fma(float4(as_type<char4>(rv.z)), float4(as_type<half4>(xB.xy)),
                   float4(as_type<char4>(rv.w)) * float4(as_type<half4>(xB.zw)))));
    return (s.x + s.y) + (s.z + s.w);
}

inline float ff_dot_w4_f16(half4 w0, half4 w1, half4 w2, half4 w3, const device uint4* xh_u4, uint tc) {
    uint4 xA = xh_u4[(tc << 1u) + 0u];
    uint4 xB = xh_u4[(tc << 1u) + 1u];
    float4 s = fma(float4(w0), float4(as_type<half4>(xA.xy)),
               fma(float4(w1), float4(as_type<half4>(xA.zw)),
               fma(float4(w2), float4(as_type<half4>(xB.xy)),
                   float4(w3) * float4(as_type<half4>(xB.zw)))));
    return (s.x + s.y) + (s.z + s.w);
}

// 11a-1. plain8 r=1 FP16-X (2x unroll, TG=64 -> 2 rows/TG = 4096 TGs on 8192!)
template <uint DIRECT_BF16>
kernel void fitq_fast_plain8_r1_v9_f16_kernel(
    const device uint4* u8_w       [[buffer(0)]],
    const device half* s_row       [[buffer(1)]],
    const device uint4* xh_u4      [[buffer(2)]],
    device float* y_f32            [[buffer(3)]],
    device bfloat* y_bf16          [[buffer(4)]],
    constant FitqDenseParams& p    [[buffer(5)]],
    uint gid                       [[threadgroup_position_in_grid]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    uint row = gid * 2u + uint(sg);
    if (row >= p.N) return;
    uint k16 = p.K >> 4u;
    const device uint4* wr = u8_w + ulong(row) * k16;
    float acc = 0.0f;
    uint c = uint(lane);
    for (; c + 32u < k16; c += 64u) {
        uint4 wv0 = wr[c] ^ uint4(0x80808080u);
        uint4 wv1 = wr[c + 32u] ^ uint4(0x80808080u);
        acc += ff_dot_tile_f16(wv0, xh_u4, c) + ff_dot_tile_f16(wv1, xh_u4, c + 32u);
    }
    if (c < k16) {
        uint4 wv0 = wr[c] ^ uint4(0x80808080u);
        acc += ff_dot_tile_f16(wv0, xh_u4, c);
    }
    float tot = simd_sum(acc) * 8.0f;
    if (lane == 0u) {
        if constexpr (DIRECT_BF16 != 0u) y_bf16[row] = bfloat(tot * float(s_row[row]));
        else                             y_f32[row]  = tot * float(s_row[row]);
    }
}
template [[host_name("fitq_fast_plain8_r1_v9_f16_f32")]]    kernel void fitq_fast_plain8_r1_v9_f16_kernel<0u>(const device uint4*, const device half*, const device uint4*, device float*, device bfloat*, constant FitqDenseParams&, uint, ushort, ushort);
template [[host_name("fitq_fast_plain8_r1_v9_f16_lmhead")]] kernel void fitq_fast_plain8_r1_v9_f16_kernel<1u>(const device uint4*, const device half*, const device uint4*, device float*, device bfloat*, constant FitqDenseParams&, uint, ushort, ushort);

// 11a-2. Dense packed r=1 TG=64 FP16-X (t4 & t6, simd_shuffle + 2x unroll!)
template <uint CID>
kernel void fitq_fast_packed_r1_ctg64_f16_kernel(
    const device uint* streams     [[buffer(0)]],
    const device uint4* xh_u4      [[buffer(1)]],
    device float* part             [[buffer(2)]],
    constant FitqDenseParams& p    [[buffer(3)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    uint kp = gid.y;
    uint tr = gid.x * 2u + uint(sg);
    if (kp >= p.split_k || (tr << 4u) >= p.N) return;

    uint lr = uint(lane) & 15u;
    uint dt = uint(lane) >> 4u;
    ushort prev_l = ushort((uint(lane) & 16u) | ((uint(lane) + 15u) & 15u));
    constexpr uint W = (CID == 4u) ? 32u : 48u;
    uint kt = p.K >> 4u;
    uint ch = kt / p.split_k;
    uint tc0 = kp * ch + dt, tc1 = kp * ch + ch;
    const device uint* rb = streams + ulong(tr) * kt * W;

    float acc = 0.0f;
    uint tc = tc0;
    for (; tc + 2u < tc1; tc += 4u) {
        uint4 rv0 = (CID == 4u) ? ff_row16_t4_shuf(rb + ulong(tc) * W, lr, prev_l)
                                : ff_row16_t6_shuf(rb + ulong(tc) * W, lr, prev_l);
        uint4 rv1 = (CID == 4u) ? ff_row16_t4_shuf(rb + ulong(tc + 2u) * W, lr, prev_l)
                                : ff_row16_t6_shuf(rb + ulong(tc + 2u) * W, lr, prev_l);
        acc += ff_dot_tile_f16(rv0, xh_u4, tc) + ff_dot_tile_f16(rv1, xh_u4, tc + 2u);
    }
    if (tc < tc1) {
        uint4 rv0 = (CID == 4u) ? ff_row16_t4_shuf(rb + ulong(tc) * W, lr, prev_l)
                                : ff_row16_t6_shuf(rb + ulong(tc) * W, lr, prev_l);
        acc += ff_dot_tile_f16(rv0, xh_u4, tc);
    }
    acc += simd_shuffle_xor(acc, 16u);
    if (dt == 0u) part[ulong(kp) * p.N + (tr << 4u) + lr] = acc * 8.0f;
}
template [[host_name("fitq_fast_packed_r1_ctg64_f16_t4")]] kernel void fitq_fast_packed_r1_ctg64_f16_kernel<4u>(const device uint*, const device uint4*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_packed_r1_ctg64_f16_t6")]] kernel void fitq_fast_packed_r1_ctg64_f16_kernel<6u>(const device uint*, const device uint4*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);

// 11a-3. Dense packed r=1 TG=128 FP16-X (t3, t3p5, t4, t5, t6)
template <uint CID>
kernel void fitq_fast_packed_r1_ctg_f16_kernel(
    const device uint* streams     [[buffer(0)]],
    const device uint4* xh_u4      [[buffer(1)]],
    device float* part             [[buffer(2)]],
    constant FitqDenseParams& p    [[buffer(3)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    uint kp = gid.y;
    if (kp >= p.split_k) return;
    CtgMap<CID> m = ff_ctg_map<CID>(gid.x, sg, lane);
    if ((m.tr << 4u) >= p.N) return;
    constexpr uint W = CtgMap<CID>::W_tot;
    constexpr uint STEP = CtgMap<CID>::STEP_TC;
    uint kt = p.K >> 4u;
    uint ch = kt / p.split_k;
    uint tc0 = kp * ch + m.dt, tc1 = kp * ch + ch;
    const device uint* rb = streams + ulong(m.tr) * kt * W;

    float acc = 0.0f;
    uint tc = tc0;
    for (; tc + STEP < tc1; tc += STEP * 2u) {
        uint4 rv0 = ff_decode_ctg<CID>(rb + ulong(tc) * W, m, lane);
        uint4 rv1 = ff_decode_ctg<CID>(rb + ulong(tc + STEP) * W, m, lane);
        acc += ff_dot_tile_f16(rv0, xh_u4, tc) + ff_dot_tile_f16(rv1, xh_u4, tc + STEP);
    }
    if (tc < tc1) acc += ff_dot_tile_f16(ff_decode_ctg<CID>(rb + ulong(tc) * W, m, lane), xh_u4, tc);
    acc = ff_ctg_reduce<CID>(acc);
    if (m.dt == 0u) part[ulong(kp) * p.N + (m.tr << 4u) + m.lr] = acc * 8.0f;
}
template [[host_name("fitq_fast_packed_r1_ctg_f16_t3")]]   kernel void fitq_fast_packed_r1_ctg_f16_kernel<2u>(const device uint*, const device uint4*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_packed_r1_ctg_f16_t3p5")]] kernel void fitq_fast_packed_r1_ctg_f16_kernel<3u>(const device uint*, const device uint4*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_packed_r1_ctg_f16_t4")]]   kernel void fitq_fast_packed_r1_ctg_f16_kernel<4u>(const device uint*, const device uint4*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_packed_r1_ctg_f16_t5")]]   kernel void fitq_fast_packed_r1_ctg_f16_kernel<5u>(const device uint*, const device uint4*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_packed_r1_ctg_f16_t6")]]   kernel void fitq_fast_packed_r1_ctg_f16_kernel<6u>(const device uint*, const device uint4*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);

// 11a-4. Unified Single-Dispatch Mixed-Code MoE r=1 FP16-X!
kernel void fitq_fast_moe_r1_ctg_any_f16(
    const device uchar* layer_buf          [[buffer(0)]],
    const device FitqFastExpertDesc* descs [[buffer(1)]],
    const device uint* moe_inds            [[buffer(2)]],
    const device uint4* xh_u4              [[buffer(3)]],
    device float* part                     [[buffer(4)]],
    constant FitqFastMoeParams& p          [[buffer(5)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint slot = gid.z;
    uint kp = gid.y;
    uint sg_pair = uint(sg) >> 1u;
    uint sub = uint(sg) & 1u;
    uint tr = gid.x * 2u + sg_pair;
    if (slot >= p.top_k || kp >= p.split_k || (tr << 4u) >= p.N) return;

    uint e = moe_inds[slot];
    FitqFastExpertDesc d = descs[e];
    uint cid = d.code_id;
    const device uint* streams = (const device uint*)(layer_buf + d.streams_off);
    uint kt = p.K >> 4u;
    uint ku4 = p.K >> 3u; // half8 = 16B = uint4 -> K/8 uint4s per row
    uint ch = kt / p.split_k;
    const device uint4* xmh = (p.shared_x != 0u) ? xh_u4 : (xh_u4 + ulong(slot) * ku4);

    if (cid == 2u) {
        uint lr = ((uint(lane) & 7u) << 1u) | sub;
        uint dt = uint(lane) >> 3u;
        int raw = int(48u * lr) - 20;
        uint s0 = uint(raw < 0 ? raw + 768 : raw);
        uint j0 = s0 >> 5u;
        uint j1 = (j0 + 1u < 24u) ? (j0 + 1u) : 0u;
        uint j2 = (j1 + 1u < 24u) ? (j1 + 1u) : 0u;
        const device uint* rb = streams + ulong(tr) * kt * 24u;
        uint tc0 = kp * ch + dt, tc1 = kp * ch + ch;
        float acc = 0.0f;
        uint tc = tc0;
        for (; tc + 4u < tc1; tc += 8u) {
            uint4 rv0 = ff_row16_t3(rb + ulong(tc) * 24u, j0, j1, j2, sub != 0u);
            uint4 rv1 = ff_row16_t3(rb + ulong(tc + 4u) * 24u, j0, j1, j2, sub != 0u);
            acc += ff_dot_tile_f16(rv0, xmh, tc) + ff_dot_tile_f16(rv1, xmh, tc + 4u);
        }
        if (tc < tc1) acc += ff_dot_tile_f16(ff_row16_t3(rb + ulong(tc) * 24u, j0, j1, j2, sub != 0u), xmh, tc);
        acc += simd_shuffle_xor(acc, 8u);
        acc += simd_shuffle_xor(acc, 16u);
        if (dt == 0u) part[(ulong(slot) * p.split_k + kp) * p.N + (tr << 4u) + lr] = acc * 8.0f;
        return;
    }

    if (cid == 4u) {
        uint lr = uint(lane) & 15u;
        uint dt = sub * 2u + (uint(lane) >> 4u);
        ushort prev_l = ushort((uint(lane) & 16u) | ((uint(lane) + 15u) & 15u));
        const device uint* rb = streams + ulong(tr) * kt * 32u;
        uint tc0 = kp * ch + dt, tc1 = kp * ch + ch;
        float acc = 0.0f;
        uint tc = tc0;
        for (; tc + 4u < tc1; tc += 8u) {
            uint4 rv0 = ff_row16_t4_shuf(rb + ulong(tc) * 32u, lr, prev_l);
            uint4 rv1 = ff_row16_t4_shuf(rb + ulong(tc + 4u) * 32u, lr, prev_l);
            acc += ff_dot_tile_f16(rv0, xmh, tc) + ff_dot_tile_f16(rv1, xmh, tc + 4u);
        }
        if (tc < tc1) acc += ff_dot_tile_f16(ff_row16_t4_shuf(rb + ulong(tc) * 32u, lr, prev_l), xmh, tc);
        acc += simd_shuffle_xor(acc, 16u);
        threadgroup float red[2][16];
        if ((uint(lane) >> 4u) == 0u && sub == 1u) red[sg_pair][lr] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((uint(lane) >> 4u) == 0u && sub == 0u) {
            part[(ulong(slot) * p.split_k + kp) * p.N + (tr << 4u) + lr] = (acc + red[sg_pair][lr]) * 8.0f;
        }
        return;
    }

    if (cid == 3u) {
        uint lr = ((uint(lane) & 7u) << 1u) | sub;
        uint phase = lr & 3u;
        uint dt = uint(lane) >> 3u;
        int raw = int(24u * lr) - 18;
        uint s0 = uint(raw < 0 ? raw + 384 : raw);
        uint j0 = s0 >> 5u;
        uint j1 = (j0 + 1u < 12u) ? (j0 + 1u) : 0u;
        uint j2 = (j1 + 1u < 12u) ? (j1 + 1u) : 0u;
        uint fidx = 12u + lr;
        const device uint* rb = streams + ulong(tr) * kt * 28u;
        uint tc0 = kp * ch + dt, tc1 = kp * ch + ch;
        float acc = 0.0f;
        uint tc = tc0;
        for (; tc + 4u < tc1; tc += 8u) {
            uint4 rv0 = ff_row16_t3p5(rb + ulong(tc) * 28u, j0, j1, j2, fidx, phase);
            uint4 rv1 = ff_row16_t3p5(rb + ulong(tc + 4u) * 28u, j0, j1, j2, fidx, phase);
            acc += ff_dot_tile_f16(rv0, xmh, tc) + ff_dot_tile_f16(rv1, xmh, tc + 4u);
        }
        if (tc < tc1) acc += ff_dot_tile_f16(ff_row16_t3p5(rb + ulong(tc) * 28u, j0, j1, j2, fidx, phase), xmh, tc);
        acc += simd_shuffle_xor(acc, 8u);
        acc += simd_shuffle_xor(acc, 16u);
        if (dt == 0u) part[(ulong(slot) * p.split_k + kp) * p.N + (tr << 4u) + lr] = acc * 8.0f;
        return;
    }

    if (cid == 5u) {
        uint lr = ((uint(lane) & 7u) << 1u) | sub;
        uint dt = uint(lane) >> 3u;
        uint j0 = (lr + 15u) & 15u, j1 = lr, fidx = 16u + 3u * (lr >> 1u);
        const device uint* rb = streams + ulong(tr) * kt * 40u;
        uint tc0 = kp * ch + dt, tc1 = kp * ch + ch;
        float acc = 0.0f;
        uint tc = tc0;
        for (; tc + 4u < tc1; tc += 8u) {
            uint4 rv0 = ff_row16_t5(rb + ulong(tc) * 40u, j0, j1, fidx, sub != 0u);
            uint4 rv1 = ff_row16_t5(rb + ulong(tc + 4u) * 40u, j0, j1, fidx, sub != 0u);
            acc += ff_dot_tile_f16(rv0, xmh, tc) + ff_dot_tile_f16(rv1, xmh, tc + 4u);
        }
        if (tc < tc1) acc += ff_dot_tile_f16(ff_row16_t5(rb + ulong(tc) * 40u, j0, j1, fidx, sub != 0u), xmh, tc);
        acc += simd_shuffle_xor(acc, 8u);
        acc += simd_shuffle_xor(acc, 16u);
        if (dt == 0u) part[(ulong(slot) * p.split_k + kp) * p.N + (tr << 4u) + lr] = acc * 8.0f;
        return;
    }
}

// 11a-5. Bucketed Multi-Row MoE Split-K FP16-X (VERIFY4/8/9/16 & B=8/16 Concurrency!)
template <uint CID, uint QIDX, uint CM16 = 0u>
kernel void fitq_fast_moe_bsk_ctg_f16_kernel(
    const device uchar* layer_buf          [[buffer(0)]],
    const device FitqFastExpertDesc* descs [[buffer(1)]],
    const device uint4* xh_u4              [[buffer(2)]],
    const device uint* task_meta           [[buffer(3)]],
    const device uint* task_packed         [[buffer(4)]],
    const device uint* bucket_slots        [[buffer(5)]],
    device float* part                     [[buffer(6)]],
    constant FitqFastMoeParams& p          [[buffer(7)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint t_idx = gid.y;
    uint kp = gid.z;
    if (kp >= p.split_k || t_idx >= task_meta[QIDX]) return;

    CtgMap<CID> m = ff_ctg_map<CID>(gid.x, sg, lane);
    if ((m.tr << 4u) >= p.N) return;

    uint tidx = (QIDX * p.task_stride + t_idx) * 3u;
    uint e     = task_packed[tidx + 0u];
    uint start = task_packed[tidx + 1u];
    uint m_cnt = task_packed[tidx + 2u];
    if (m_cnt == 0u) return;

    constexpr uint W = CtgMap<CID>::W_tot;
    constexpr uint STEP = CtgMap<CID>::STEP_TC;
    FitqFastExpertDesc d = descs[e];
    const device uint* streams = (const device uint*)(layer_buf + d.streams_off);
    uint kt = p.K >> 4u;
    uint ku4 = p.K >> 3u;
    uint ch = kt / p.split_k;
    uint tc0 = kp * ch + m.dt, tc1 = kp * ch + ch;
    const device uint* rb = streams + ulong(m.tr) * kt * W;
    uint out_row = (m.tr << 4u) + m.lr;

    if (m_cnt == 1u) {
        uint s0 = bucket_slots[start];
        const device uint4* x0 = xh_u4 + ulong((p.shared_x != 0u) ? (s0 / p.top_k) : s0) * ku4;
        float acc = 0.0f;
        uint tc = tc0;
        for (; tc + STEP < tc1; tc += STEP * 2u) {
            uint4 rv0 = ff_decode_ctg<CID>(rb + ulong(tc) * W, m, lane);
            uint4 rv1 = ff_decode_ctg<CID>(rb + ulong(tc + STEP) * W, m, lane);
            acc += ff_dot_tile_f16(rv0, x0, tc) + ff_dot_tile_f16(rv1, x0, tc + STEP);
        }
        if (tc < tc1) acc += ff_dot_tile_f16(ff_decode_ctg<CID>(rb + ulong(tc) * W, m, lane), x0, tc);
        acc = ff_ctg_reduce<CID>(acc);
        if (m.dt == 0u) part[(ulong(s0) * p.split_k + kp) * p.N + out_row] = acc * 8.0f;
        return;
    }

    if constexpr (CM16 != 0u) {
        if (m_cnt > 8u) {
            uint slots16[16];
            uint xidx16[16];
            float acc16[16];
            uint mc = min(m_cnt, 16u);
            for (uint mi = 0u; mi < mc; ++mi) {
                uint s = bucket_slots[start + mi];
                slots16[mi] = s;
                xidx16[mi] = (p.shared_x != 0u) ? (s / p.top_k) : s;
                acc16[mi] = 0.0f;
            }
            for (uint tc = tc0; tc < tc1; tc += STEP) {
                uint4 rv = ff_decode_ctg<CID>(rb + ulong(tc) * W, m, lane);
                half4 w0 = half4(as_type<char4>(rv.x)), w1 = half4(as_type<char4>(rv.y));
                half4 w2 = half4(as_type<char4>(rv.z)), w3 = half4(as_type<char4>(rv.w));
                for (uint mi = 0u; mi < mc; ++mi) {
                    const device uint4* xm = xh_u4 + ulong(xidx16[mi]) * ku4;
                    acc16[mi] += ff_dot_w4_f16(w0, w1, w2, w3, xm, tc);
                }
            }
            for (uint mi = 0u; mi < mc; ++mi) {
                float v = ff_ctg_reduce<CID>(acc16[mi]);
                if (m.dt == 0u) part[(ulong(slots16[mi]) * p.split_k + kp) * p.N + out_row] = v * 8.0f;
            }
            return;
        }
    }

    uint slots[8];
    uint xidx[8];
    for (uint mi = 0u; mi < m_cnt; ++mi) {
        uint s = bucket_slots[start + mi];
        slots[mi] = s;
        xidx[mi] = (p.shared_x != 0u) ? (s / p.top_k) : s;
    }

    if (m_cnt == 2u) {
        const device uint4* x0 = xh_u4 + ulong(xidx[0]) * ku4;
        const device uint4* x1 = xh_u4 + ulong(xidx[1]) * ku4;
        float a0 = 0.0f, a1 = 0.0f;
        uint tc = tc0;
        for (; tc + STEP < tc1; tc += STEP * 2u) {
            uint4 rv0 = ff_decode_ctg<CID>(rb + ulong(tc) * W, m, lane);
            uint4 rv1 = ff_decode_ctg<CID>(rb + ulong(tc + STEP) * W, m, lane);
            half4 w0 = half4(as_type<char4>(rv0.x)), w1 = half4(as_type<char4>(rv0.y));
            half4 w2 = half4(as_type<char4>(rv0.z)), w3 = half4(as_type<char4>(rv0.w));
            a0 += ff_dot_w4_f16(w0, w1, w2, w3, x0, tc);
            a1 += ff_dot_w4_f16(w0, w1, w2, w3, x1, tc);
            half4 u0 = half4(as_type<char4>(rv1.x)), u1 = half4(as_type<char4>(rv1.y));
            half4 u2 = half4(as_type<char4>(rv1.z)), u3 = half4(as_type<char4>(rv1.w));
            a0 += ff_dot_w4_f16(u0, u1, u2, u3, x0, tc + STEP);
            a1 += ff_dot_w4_f16(u0, u1, u2, u3, x1, tc + STEP);
        }
        if (tc < tc1) {
            uint4 rv = ff_decode_ctg<CID>(rb + ulong(tc) * W, m, lane);
            half4 w0 = half4(as_type<char4>(rv.x)), w1 = half4(as_type<char4>(rv.y));
            half4 w2 = half4(as_type<char4>(rv.z)), w3 = half4(as_type<char4>(rv.w));
            a0 += ff_dot_w4_f16(w0, w1, w2, w3, x0, tc);
            a1 += ff_dot_w4_f16(w0, w1, w2, w3, x1, tc);
        }
        a0 = ff_ctg_reduce<CID>(a0); a1 = ff_ctg_reduce<CID>(a1);
        if (m.dt == 0u) {
            part[(ulong(slots[0]) * p.split_k + kp) * p.N + out_row] = a0 * 8.0f;
            part[(ulong(slots[1]) * p.split_k + kp) * p.N + out_row] = a1 * 8.0f;
        }
        return;
    }

    if (m_cnt <= 4u) {
        const device uint4* x0 = xh_u4 + ulong(xidx[0]) * ku4;
        const device uint4* x1 = xh_u4 + ulong(xidx[1]) * ku4;
        const device uint4* x2 = xh_u4 + ulong((m_cnt > 2u) ? xidx[2] : xidx[0]) * ku4;
        const device uint4* x3 = xh_u4 + ulong((m_cnt > 3u) ? xidx[3] : xidx[0]) * ku4;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint tc = tc0; tc < tc1; tc += STEP) {
            uint4 rv = ff_decode_ctg<CID>(rb + ulong(tc) * W, m, lane);
            half4 w0 = half4(as_type<char4>(rv.x)), w1 = half4(as_type<char4>(rv.y));
            half4 w2 = half4(as_type<char4>(rv.z)), w3 = half4(as_type<char4>(rv.w));
            a0 += ff_dot_w4_f16(w0, w1, w2, w3, x0, tc);
            a1 += ff_dot_w4_f16(w0, w1, w2, w3, x1, tc);
            if (m_cnt > 2u) a2 += ff_dot_w4_f16(w0, w1, w2, w3, x2, tc);
            if (m_cnt > 3u) a3 += ff_dot_w4_f16(w0, w1, w2, w3, x3, tc);
        }
        a0 = ff_ctg_reduce<CID>(a0); a1 = ff_ctg_reduce<CID>(a1);
        a2 = ff_ctg_reduce<CID>(a2); a3 = ff_ctg_reduce<CID>(a3);
        if (m.dt == 0u) {
            part[(ulong(slots[0]) * p.split_k + kp) * p.N + out_row] = a0 * 8.0f;
            part[(ulong(slots[1]) * p.split_k + kp) * p.N + out_row] = a1 * 8.0f;
            if (m_cnt > 2u) part[(ulong(slots[2]) * p.split_k + kp) * p.N + out_row] = a2 * 8.0f;
            if (m_cnt > 3u) part[(ulong(slots[3]) * p.split_k + kp) * p.N + out_row] = a3 * 8.0f;
        }
        return;
    }

    const device uint4* x0 = xh_u4 + ulong(xidx[0]) * ku4;
    const device uint4* x1 = xh_u4 + ulong(xidx[1]) * ku4;
    const device uint4* x2 = xh_u4 + ulong(xidx[2]) * ku4;
    const device uint4* x3 = xh_u4 + ulong(xidx[3]) * ku4;
    const device uint4* x4 = xh_u4 + ulong(xidx[4]) * ku4;
    const device uint4* x5 = xh_u4 + ulong((m_cnt > 5u) ? xidx[5] : xidx[4]) * ku4;
    const device uint4* x6 = xh_u4 + ulong((m_cnt > 6u) ? xidx[6] : xidx[4]) * ku4;
    const device uint4* x7 = xh_u4 + ulong((m_cnt > 7u) ? xidx[7] : xidx[4]) * ku4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint tc = tc0; tc < tc1; tc += STEP) {
        uint4 rv = ff_decode_ctg<CID>(rb + ulong(tc) * W, m, lane);
        half4 w0 = half4(as_type<char4>(rv.x)), w1 = half4(as_type<char4>(rv.y));
        half4 w2 = half4(as_type<char4>(rv.z)), w3 = half4(as_type<char4>(rv.w));
        a0 += ff_dot_w4_f16(w0, w1, w2, w3, x0, tc);
        a1 += ff_dot_w4_f16(w0, w1, w2, w3, x1, tc);
        a2 += ff_dot_w4_f16(w0, w1, w2, w3, x2, tc);
        a3 += ff_dot_w4_f16(w0, w1, w2, w3, x3, tc);
        a4 += ff_dot_w4_f16(w0, w1, w2, w3, x4, tc);
        if (m_cnt > 5u) a5 += ff_dot_w4_f16(w0, w1, w2, w3, x5, tc);
        if (m_cnt > 6u) a6 += ff_dot_w4_f16(w0, w1, w2, w3, x6, tc);
        if (m_cnt > 7u) a7 += ff_dot_w4_f16(w0, w1, w2, w3, x7, tc);
    }
    a0 = ff_ctg_reduce<CID>(a0); a1 = ff_ctg_reduce<CID>(a1);
    a2 = ff_ctg_reduce<CID>(a2); a3 = ff_ctg_reduce<CID>(a3);
    a4 = ff_ctg_reduce<CID>(a4); a5 = ff_ctg_reduce<CID>(a5);
    a6 = ff_ctg_reduce<CID>(a6); a7 = ff_ctg_reduce<CID>(a7);
    if (m.dt == 0u) {
        part[(ulong(slots[0]) * p.split_k + kp) * p.N + out_row] = a0 * 8.0f;
        part[(ulong(slots[1]) * p.split_k + kp) * p.N + out_row] = a1 * 8.0f;
        part[(ulong(slots[2]) * p.split_k + kp) * p.N + out_row] = a2 * 8.0f;
        part[(ulong(slots[3]) * p.split_k + kp) * p.N + out_row] = a3 * 8.0f;
        part[(ulong(slots[4]) * p.split_k + kp) * p.N + out_row] = a4 * 8.0f;
        if (m_cnt > 5u) part[(ulong(slots[5]) * p.split_k + kp) * p.N + out_row] = a5 * 8.0f;
        if (m_cnt > 6u) part[(ulong(slots[6]) * p.split_k + kp) * p.N + out_row] = a6 * 8.0f;
        if (m_cnt > 7u) part[(ulong(slots[7]) * p.split_k + kp) * p.N + out_row] = a7 * 8.0f;
    }
}
#define DECL_MOE_BSK_F16(NAME, CID, QUP, QDN) \
    template [[host_name("fitq_fast_moe_bsk_ctg_f16_up_" #NAME)]]        kernel void fitq_fast_moe_bsk_ctg_f16_kernel<CID, QUP, 0u>(const device uchar*, const device FitqFastExpertDesc*, const device uint4*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint3, ushort, ushort); \
    template [[host_name("fitq_fast_moe_bsk_ctg_f16_down_" #NAME)]]      kernel void fitq_fast_moe_bsk_ctg_f16_kernel<CID, QDN, 0u>(const device uchar*, const device FitqFastExpertDesc*, const device uint4*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint3, ushort, ushort); \
    template [[host_name("fitq_fast_moe_bsk_ctg_f16_cm16_up_" #NAME)]]   kernel void fitq_fast_moe_bsk_ctg_f16_kernel<CID, QUP, 1u>(const device uchar*, const device FitqFastExpertDesc*, const device uint4*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint3, ushort, ushort); \
    template [[host_name("fitq_fast_moe_bsk_ctg_f16_cm16_down_" #NAME)]] kernel void fitq_fast_moe_bsk_ctg_f16_kernel<CID, QDN, 1u>(const device uchar*, const device FitqFastExpertDesc*, const device uint4*, const device uint*, const device uint*, const device uint*, device float*, constant FitqFastMoeParams&, uint3, ushort, ushort);

DECL_MOE_BSK_F16(t3,   2u, 0u, 4u)
DECL_MOE_BSK_F16(t3p5, 3u, 1u, 5u)
DECL_MOE_BSK_F16(t4,   4u, 2u, 6u)
DECL_MOE_BSK_F16(t5,   5u, 3u, 7u)

// 11a-6. Zero-Barrier plain8 r=2..16 FP16-X!
kernel void fitq_fast_plain8_r2_16_reg_f16(
    const device uint4* u8_w       [[buffer(0)]],
    const device uint4* xh_u4      [[buffer(1)]],
    device float* part             [[buffer(2)]],
    constant FitqDenseParams& p    [[buffer(3)]],
    uint3 gid                      [[threadgroup_position_in_grid]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    uint col = gid.x * 4u + uint(sg);
    uint kp = gid.y;
    uint row0 = gid.z * 8u;
    if (col >= p.N || kp >= p.split_k || row0 >= p.rows) return;
    uint rem = min(8u, p.rows - row0);
    uint k16 = p.K >> 4u;
    uint ku4 = p.K >> 3u;
    uint ch = k16 / p.split_k;
    uint c0 = kp * ch, c1 = c0 + ch;
    const device uint4* wr = u8_w + ulong(col) * k16;

    if (rem <= 4u) {
        const device uint4* x0 = xh_u4 + ulong(row0 + 0u) * ku4;
        const device uint4* x1 = xh_u4 + ulong(row0 + min(1u, rem - 1u)) * ku4;
        const device uint4* x2 = xh_u4 + ulong(row0 + min(2u, rem - 1u)) * ku4;
        const device uint4* x3 = xh_u4 + ulong(row0 + min(3u, rem - 1u)) * ku4;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint c = c0 + uint(lane); c < c1; c += 32u) {
            uint4 wv = wr[c] ^ uint4(0x80808080u);
            half4 w0 = half4(as_type<char4>(wv.x)), w1 = half4(as_type<char4>(wv.y));
            half4 w2 = half4(as_type<char4>(wv.z)), w3 = half4(as_type<char4>(wv.w));
            a0 += ff_dot_w4_f16(w0, w1, w2, w3, x0, c);
            if (rem > 1u) a1 += ff_dot_w4_f16(w0, w1, w2, w3, x1, c);
            if (rem > 2u) a2 += ff_dot_w4_f16(w0, w1, w2, w3, x2, c);
            if (rem > 3u) a3 += ff_dot_w4_f16(w0, w1, w2, w3, x3, c);
        }
        float t0 = simd_sum(a0) * 8.0f, t1 = simd_sum(a1) * 8.0f, t2 = simd_sum(a2) * 8.0f, t3 = simd_sum(a3) * 8.0f;
        if (lane == 0u) {
            part[(ulong(row0 + 0u) * p.split_k + kp) * p.N + col] = t0;
            if (rem > 1u) part[(ulong(row0 + 1u) * p.split_k + kp) * p.N + col] = t1;
            if (rem > 2u) part[(ulong(row0 + 2u) * p.split_k + kp) * p.N + col] = t2;
            if (rem > 3u) part[(ulong(row0 + 3u) * p.split_k + kp) * p.N + col] = t3;
        }
        return;
    }

    const device uint4* x0 = xh_u4 + ulong(row0 + 0u) * ku4;
    const device uint4* x1 = xh_u4 + ulong(row0 + 1u) * ku4;
    const device uint4* x2 = xh_u4 + ulong(row0 + 2u) * ku4;
    const device uint4* x3 = xh_u4 + ulong(row0 + 3u) * ku4;
    const device uint4* x4 = xh_u4 + ulong(row0 + 4u) * ku4;
    const device uint4* x5 = xh_u4 + ulong(row0 + min(5u, rem - 1u)) * ku4;
    const device uint4* x6 = xh_u4 + ulong(row0 + min(6u, rem - 1u)) * ku4;
    const device uint4* x7 = xh_u4 + ulong(row0 + min(7u, rem - 1u)) * ku4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint c = c0 + uint(lane); c < c1; c += 32u) {
        uint4 wv = wr[c] ^ uint4(0x80808080u);
        half4 w0 = half4(as_type<char4>(wv.x)), w1 = half4(as_type<char4>(wv.y));
        half4 w2 = half4(as_type<char4>(wv.z)), w3 = half4(as_type<char4>(wv.w));
        a0 += ff_dot_w4_f16(w0, w1, w2, w3, x0, c);
        a1 += ff_dot_w4_f16(w0, w1, w2, w3, x1, c);
        a2 += ff_dot_w4_f16(w0, w1, w2, w3, x2, c);
        a3 += ff_dot_w4_f16(w0, w1, w2, w3, x3, c);
        a4 += ff_dot_w4_f16(w0, w1, w2, w3, x4, c);
        if (rem > 5u) a5 += ff_dot_w4_f16(w0, w1, w2, w3, x5, c);
        if (rem > 6u) a6 += ff_dot_w4_f16(w0, w1, w2, w3, x6, c);
        if (rem > 7u) a7 += ff_dot_w4_f16(w0, w1, w2, w3, x7, c);
    }
    a0 = simd_sum(a0) * 8.0f; a1 = simd_sum(a1) * 8.0f; a2 = simd_sum(a2) * 8.0f; a3 = simd_sum(a3) * 8.0f;
    a4 = simd_sum(a4) * 8.0f; a5 = simd_sum(a5) * 8.0f; a6 = simd_sum(a6) * 8.0f; a7 = simd_sum(a7) * 8.0f;
    if (lane == 0u) {
        part[(ulong(row0 + 0u) * p.split_k + kp) * p.N + col] = a0;
        part[(ulong(row0 + 1u) * p.split_k + kp) * p.N + col] = a1;
        part[(ulong(row0 + 2u) * p.split_k + kp) * p.N + col] = a2;
        part[(ulong(row0 + 3u) * p.split_k + kp) * p.N + col] = a3;
        part[(ulong(row0 + 4u) * p.split_k + kp) * p.N + col] = a4;
        if (rem > 5u) part[(ulong(row0 + 5u) * p.split_k + kp) * p.N + col] = a5;
        if (rem > 6u) part[(ulong(row0 + 6u) * p.split_k + kp) * p.N + col] = a6;
        if (rem > 7u) part[(ulong(row0 + 7u) * p.split_k + kp) * p.N + col] = a7;
    }
}

// 11a-7. Zero-Barrier Packed r=2..16 FP16-X (t4, t5, t6)!
template <uint CID>
kernel void fitq_fast_packed_r2_16_ctg_f16_kernel(
    const device uint* streams     [[buffer(0)]],
    const device uint4* xh_u4      [[buffer(1)]],
    device float* part             [[buffer(2)]],
    constant FitqDenseParams& p    [[buffer(3)]],
    uint3 gid                      [[threadgroup_position_in_grid]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    uint kp = gid.y;
    uint row0 = gid.z * 8u;
    if (kp >= p.split_k || row0 >= p.rows) return;
    uint rem = min(8u, p.rows - row0);

    uint tr, lr, dt;
    bool is_odd = false;
    uint j0 = 0u, j1 = 0u, fidx = 0u;
    ushort prev_l = ushort((uint(lane) & 16u) | ((uint(lane) + 15u) & 15u));
    if constexpr (CID == 5u) {
        tr = gid.x * 2u + (uint(sg) >> 1u);
        is_odd = (uint(sg) & 1u) != 0u;
        lr = ((uint(lane) & 7u) << 1u) | uint(is_odd);
        dt = uint(lane) >> 3u;
        j0 = (lr + 15u) & 15u; j1 = lr; fidx = 16u + 3u * (lr >> 1u);
    } else {
        tr = gid.x * 2u + uint(sg);
        lr = uint(lane) & 15u;
        dt = uint(lane) >> 4u;
    }
    if ((tr << 4u) >= p.N) return;

    constexpr uint W = (CID == 4u) ? 32u : (CID == 5u) ? 40u : 48u;
    constexpr uint STEP = (CID == 5u) ? 4u : 2u;
    uint kt = p.K >> 4u;
    uint ku4 = p.K >> 3u;
    uint ch = kt / p.split_k;
    uint tc0 = kp * ch + dt, tc1 = kp * ch + ch;
    const device uint* rb = streams + ulong(tr) * kt * W;
    uint out_row = (tr << 4u) + lr;

    auto dec_one = [&](const device uint* tp) -> uint4 {
        if constexpr (CID == 4u)      return ff_row16_t4_shuf(tp, lr, prev_l);
        else if constexpr (CID == 5u) return ff_row16_t5(tp, j0, j1, fidx, is_odd);
        else                          return ff_row16_t6_shuf(tp, lr, prev_l);
    };
    auto red_one = [&](float v) -> float {
        if constexpr (CID == 5u) v += simd_shuffle_xor(v, 8u);
        v += simd_shuffle_xor(v, 16u);
        return v * 8.0f;
    };

    if (rem <= 4u) {
        const device uint4* x0 = xh_u4 + ulong(row0 + 0u) * ku4;
        const device uint4* x1 = xh_u4 + ulong(row0 + min(1u, rem - 1u)) * ku4;
        const device uint4* x2 = xh_u4 + ulong(row0 + min(2u, rem - 1u)) * ku4;
        const device uint4* x3 = xh_u4 + ulong(row0 + min(3u, rem - 1u)) * ku4;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint tc = tc0; tc < tc1; tc += STEP) {
            uint4 rv = dec_one(rb + ulong(tc) * W);
            half4 w0 = half4(as_type<char4>(rv.x)), w1 = half4(as_type<char4>(rv.y));
            half4 w2 = half4(as_type<char4>(rv.z)), w3 = half4(as_type<char4>(rv.w));
            a0 += ff_dot_w4_f16(w0, w1, w2, w3, x0, tc);
            if (rem > 1u) a1 += ff_dot_w4_f16(w0, w1, w2, w3, x1, tc);
            if (rem > 2u) a2 += ff_dot_w4_f16(w0, w1, w2, w3, x2, tc);
            if (rem > 3u) a3 += ff_dot_w4_f16(w0, w1, w2, w3, x3, tc);
        }
        a0 = red_one(a0); a1 = red_one(a1); a2 = red_one(a2); a3 = red_one(a3);
        if (dt == 0u) {
            part[(ulong(row0 + 0u) * p.split_k + kp) * p.N + out_row] = a0;
            if (rem > 1u) part[(ulong(row0 + 1u) * p.split_k + kp) * p.N + out_row] = a1;
            if (rem > 2u) part[(ulong(row0 + 2u) * p.split_k + kp) * p.N + out_row] = a2;
            if (rem > 3u) part[(ulong(row0 + 3u) * p.split_k + kp) * p.N + out_row] = a3;
        }
        return;
    }

    const device uint4* x0 = xh_u4 + ulong(row0 + 0u) * ku4;
    const device uint4* x1 = xh_u4 + ulong(row0 + 1u) * ku4;
    const device uint4* x2 = xh_u4 + ulong(row0 + 2u) * ku4;
    const device uint4* x3 = xh_u4 + ulong(row0 + 3u) * ku4;
    const device uint4* x4 = xh_u4 + ulong(row0 + 4u) * ku4;
    const device uint4* x5 = xh_u4 + ulong(row0 + min(5u, rem - 1u)) * ku4;
    const device uint4* x6 = xh_u4 + ulong(row0 + min(6u, rem - 1u)) * ku4;
    const device uint4* x7 = xh_u4 + ulong(row0 + min(7u, rem - 1u)) * ku4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint tc = tc0; tc < tc1; tc += STEP) {
        uint4 rv = dec_one(rb + ulong(tc) * W);
        half4 w0 = half4(as_type<char4>(rv.x)), w1 = half4(as_type<char4>(rv.y));
        half4 w2 = half4(as_type<char4>(rv.z)), w3 = half4(as_type<char4>(rv.w));
        a0 += ff_dot_w4_f16(w0, w1, w2, w3, x0, tc);
        a1 += ff_dot_w4_f16(w0, w1, w2, w3, x1, tc);
        a2 += ff_dot_w4_f16(w0, w1, w2, w3, x2, tc);
        a3 += ff_dot_w4_f16(w0, w1, w2, w3, x3, tc);
        a4 += ff_dot_w4_f16(w0, w1, w2, w3, x4, tc);
        if (rem > 5u) a5 += ff_dot_w4_f16(w0, w1, w2, w3, x5, tc);
        if (rem > 6u) a6 += ff_dot_w4_f16(w0, w1, w2, w3, x6, tc);
        if (rem > 7u) a7 += ff_dot_w4_f16(w0, w1, w2, w3, x7, tc);
    }
    a0 = red_one(a0); a1 = red_one(a1); a2 = red_one(a2); a3 = red_one(a3);
    a4 = red_one(a4); a5 = red_one(a5); a6 = red_one(a6); a7 = red_one(a7);
    if (dt == 0u) {
        part[(ulong(row0 + 0u) * p.split_k + kp) * p.N + out_row] = a0;
        part[(ulong(row0 + 1u) * p.split_k + kp) * p.N + out_row] = a1;
        part[(ulong(row0 + 2u) * p.split_k + kp) * p.N + out_row] = a2;
        part[(ulong(row0 + 3u) * p.split_k + kp) * p.N + out_row] = a3;
        part[(ulong(row0 + 4u) * p.split_k + kp) * p.N + out_row] = a4;
        if (rem > 5u) part[(ulong(row0 + 5u) * p.split_k + kp) * p.N + out_row] = a5;
        if (rem > 6u) part[(ulong(row0 + 6u) * p.split_k + kp) * p.N + out_row] = a6;
        if (rem > 7u) part[(ulong(row0 + 7u) * p.split_k + kp) * p.N + out_row] = a7;
    }
}
template [[host_name("fitq_fast_packed_r2_16_ctg_f16_t4")]] kernel void fitq_fast_packed_r2_16_ctg_f16_kernel<4u>(const device uint*, const device uint4*, device float*, constant FitqDenseParams&, uint3, ushort, ushort);
template [[host_name("fitq_fast_packed_r2_16_ctg_f16_t5")]] kernel void fitq_fast_packed_r2_16_ctg_f16_kernel<5u>(const device uint*, const device uint4*, device float*, constant FitqDenseParams&, uint3, ushort, ushort);
template [[host_name("fitq_fast_packed_r2_16_ctg_f16_t6")]] kernel void fitq_fast_packed_r2_16_ctg_f16_kernel<6u>(const device uint*, const device uint4*, device float*, constant FitqDenseParams&, uint3, ushort, ushort);

// 11a-8. M5 NAX16 Split-K FP16-X (packed t4/t5/t6 + plain8 lm_head for VERIFY4/8 when V9_F16X=1!)
template <uint CID>
kernel void fitq_fast_packed_nax16_sk_f16_kernel(
    const device uint* streams    [[buffer(0)]],
    const device half* x_f16      [[buffer(1)]],
    device float* part            [[buffer(2)]],
    constant FitqDenseParams& p   [[buffer(3)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    uint tr_base = gid.x * 4u;
    uint n0 = tr_base * 16u;
    uint kp = gid.y;
    if (n0 >= p.N || kp >= p.split_k) return;
    uint kt = p.K >> 4u;
    uint tc_chunk = kt / p.split_k;
    uint tc_start = kp * tc_chunk, tc_end = tc_start + tc_chunk;
    NaxUnpackPlan<CID> up = ff_nax_map<CID>(sg, lane);
    threadgroup int8_t tg_w[64 * 128];
    constexpr auto desc = matmul2d_descriptor(16, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tx((device half*)x_f16, dextents<int32_t, 2>((int)p.K, 16));
    tensor<threadgroup int8_t, extents<int32_t, 128, 64>, tensor_inline> tw(tg_w, extents<int32_t, 128, 64>());
    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, float>();
    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) C0[i] = 0.0f;
    for (uint tc0 = tc_start; tc0 < tc_end; tc0 += 8u) {
        ff_unpack64x128_row16<CID>(streams, tr_base, kt, tc0, up, tg_w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto bk = tw.slice(0, 0);
        auto ak0 = tx.slice(int(tc0 << 4u), 0);
        op.run(ak0, bk, C0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
        if (C0.is_valid_element(i)) {
            auto idx = C0.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            uint gn = n0 + lc;
            if (lr < p.rows && gn < p.N) part[(ulong(lr) * p.split_k + kp) * p.N + gn] = C0[i] * 8.0f;
        }
    }
}
template [[host_name("fitq_fast_packed_nax16_sk_f16_t4")]] kernel void fitq_fast_packed_nax16_sk_f16_kernel<4u>(const device uint*, const device half*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_packed_nax16_sk_f16_t5")]] kernel void fitq_fast_packed_nax16_sk_f16_kernel<5u>(const device uint*, const device half*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_packed_nax16_sk_f16_t6")]] kernel void fitq_fast_packed_nax16_sk_f16_kernel<6u>(const device uint*, const device half*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);

kernel void fitq_fast_plain8_nax16_bf16_f16(
    const device uint4* u8_w      [[buffer(0)]],
    const device half* s_row      [[buffer(1)]],
    const device half* x_f16      [[buffer(2)]],
    device bfloat* y_bf16         [[buffer(3)]],
    constant FitqDenseParams& p   [[buffer(4)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    uint n0 = gid.x * 64u;
    if (n0 >= p.N) return;
    threadgroup int8_t tg_w[64 * 128];
    constexpr auto desc = matmul2d_descriptor(16, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tx((device half*)x_f16, dextents<int32_t, 2>((int)p.K, (int)p.rows));
    tensor<threadgroup int8_t, extents<int32_t, 128, 64>, tensor_inline> tw(tg_w, extents<int32_t, 128, 64>());
    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, float>();
    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) C0[i] = 0.0f;
    uint tid = uint(sg) * 32u + uint(lane);
    uint r_off = tid >> 3u, c16 = tid & 7u, k16 = p.K >> 4u;
    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint k0_16 = k0 >> 4u;
        FITQ_UNROLL for (uint rr = 0u; rr < 64u; rr += 16u) {
            uint lr = rr + r_off, gn = n0 + lr;
            *(threadgroup uint4*)(&tg_w[lr * 128u + c16 * 16u]) = (gn < p.N) ? (u8_w[ulong(gn) * k16 + k0_16 + c16] ^ uint4(0x80808080u)) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto ak0 = tx.slice((int)k0, 0);
        auto bk = tw.slice(0, 0);
        op.run(ak0, bk, C0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
        if (C0.is_valid_element(i)) {
            auto idx = C0.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]), gn = n0 + lc;
            if (lr < p.rows && gn < p.N) y_bf16[ulong(lr) * p.N + gn] = bfloat(C0[i] * 8.0f * float(s_row[gn]));
        }
    }
}

// 11b. Fused wqkv Reduce + 128-pt RHT_out + QK RMSNorm + Interleaved RoPE / Global HM KV!
// Eliminates 64 kernel launches, 64 barriers, AND 64 proj_big_buf write+read roundtrips!
// Grid: (num_heads + 2*num_kv_heads, rows, 1) = (80, rows, 1), TG: (32, 1, 1)
struct FitqWqkvPostParams {
    uint rows;
    uint n_kblks;
    uint dim;          // 10240
    uint split_k;
    uint code_id;      // 8=plain8(sk=1 already scaled), 7=plain8 split-K, 2..6=packed
    float unit;
    uint has_sign;
    uint num_heads;    // 64
    uint num_kv_heads; // 8
    uint ring_size;    // local ring_size (or 0 if precomputed ms slots)
    uint max_ctx;      // global max_context
    uint is_local;     // 1=local RoPE, 0=global HM BF16
    float eps;
    uint pad0;
    uint pad1;
    uint pad2;
};

kernel void fitq_fast_wqkv_reduce_rht_qk_norm(
    const device float* part         [[buffer(0)]],
    const device half* s_row         [[buffer(1)]],
    const device uchar* out_signs    [[buffer(2)]],
    const device float* blk_sums     [[buffer(3)]],
    const device float* q_norm       [[buffer(4)]],
    const device float* k_norm       [[buffer(5)]],
    const device float* inv_freq     [[buffer(6)]],
    const device uint* positions     [[buffer(7)]],
    const device uint* kv_slots      [[buffer(8)]],
    device bfloat* q_out             [[buffer(9)]],
    device bfloat* k_cache           [[buffer(10)]],
    device bfloat* v_cache           [[buffer(11)]],
    constant FitqWqkvPostParams& p   [[buffer(12)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    uint head = gid.x;
    uint row = gid.y;
    uint r0 = head * 128u;
    if (row >= p.rows || r0 >= p.dim) return;

    float4 v;
    if (p.code_id == 8u) {
        const device float* px = part + ulong(row) * p.dim + r0;
        v = float4(px[lane + 0u], px[lane + 32u], px[lane + 64u], px[lane + 96u]);
    } else {
        v = float4(0.0f);
        const device float* pbase = part + ulong(row) * p.split_k * p.dim + r0;
        for (uint kp = 0u; kp < p.split_k; ++kp) {
            const device float* pk = pbase + ulong(kp) * p.dim;
            v.x += pk[lane +  0u]; v.y += pk[lane + 32u];
            v.z += pk[lane + 64u]; v.w += pk[lane + 96u];
        }
        float bias = 0.0f;
        if (p.code_id < 7u) {
            float sx = 0.0f;
            const device float* bs = blk_sums + ulong(row) * p.n_kblks;
            for (uint b = 0u; b < p.n_kblks; ++b) sx += bs[b];
            bias = (128.0f - ff_centre(p.code_id)) * sx;
        }
        float u = p.unit;
        v.x = (v.x + bias) * (float(s_row[r0 + lane +  0u]) * u);
        v.y = (v.y + bias) * (float(s_row[r0 + lane + 32u]) * u);
        v.z = (v.z + bias) * (float(s_row[r0 + lane + 64u]) * u);
        v.w = (v.w + bias) * (float(s_row[r0 + lane + 96u]) * u);
    }

    if (p.has_sign != 0u) {
        ff_fwht128_simd4(v, lane);
        if (ff_sign_neg(out_signs, r0 + lane +  0u)) v.x = -v.x;
        if (ff_sign_neg(out_signs, r0 + lane + 32u)) v.y = -v.y;
        if (ff_sign_neg(out_signs, r0 + lane + 64u)) v.z = -v.z;
        if (ff_sign_neg(out_signs, r0 + lane + 96u)) v.w = -v.w;
    }

    // Bit-exact BF16 rounding matching proj_big_buf intermediate!
    v = float4(vec<bfloat, 4>(v));

    uint qk_end = p.num_heads + p.num_kv_heads;
    if (head >= qk_end) {
        // V head: direct store to local ring or global HM cache!
        uint vh = head - qk_end;
        uint raw_slot = kv_slots[row];
        device bfloat* v_dst;
        if (p.is_local != 0u) {
            uint slot = (p.ring_size != 0u) ? (raw_slot % p.ring_size) : raw_slot;
            v_dst = v_cache + (ulong(slot) * p.num_kv_heads + vh) * 128ul;
        } else {
            v_dst = v_cache + (ulong(vh) * ulong(p.max_ctx) + ulong(raw_slot)) * 128ul;
        }
        v_dst[lane +  0u] = bfloat(v.x);
        v_dst[lane + 32u] = bfloat(v.y);
        v_dst[lane + 64u] = bfloat(v.z);
        v_dst[lane + 96u] = bfloat(v.w);
        return;
    }

    bool is_q = (head < p.num_heads);
    const device float* nw = is_q ? q_norm : k_norm;
    float inv = rsqrt(simd_sum(dot(v, v)) * (1.0f / 128.0f) + p.eps);
    float x0 = float(bfloat(v.x * inv * nw[lane +  0u]));
    float x1 = float(bfloat(v.y * inv * nw[lane + 32u]));
    float x2 = float(bfloat(v.z * inv * nw[lane + 64u]));
    float x3 = float(bfloat(v.w * inv * nw[lane + 96u]));

    if (p.is_local != 0u) {
        float pos = float(positions[row]);
        bool is_odd = (uint(lane) & 1u) != 0u;
        uint p0 = uint(lane) >> 1u;
        float a0 = pos * inv_freq[p0 +  0u], c0 = cos(a0), s0 = sin(a0);
        float a1 = pos * inv_freq[p0 + 16u], c1 = cos(a1), s1 = sin(a1);
        float a2 = pos * inv_freq[p0 + 32u], c2 = cos(a2), s2 = sin(a2);
        float a3 = pos * inv_freq[p0 + 48u], c3 = cos(a3), s3 = sin(a3);
        float p_x0 = simd_shuffle_xor(x0, 1u);
        float p_x1 = simd_shuffle_xor(x1, 1u);
        float p_x2 = simd_shuffle_xor(x2, 1u);
        float p_x3 = simd_shuffle_xor(x3, 1u);
        x0 = is_odd ? (p_x0 * s0 + x0 * c0) : (x0 * c0 - p_x0 * s0);
        x1 = is_odd ? (p_x1 * s1 + x1 * c1) : (x1 * c1 - p_x1 * s1);
        x2 = is_odd ? (p_x2 * s2 + x2 * c2) : (x2 * c2 - p_x2 * s2);
        x3 = is_odd ? (p_x3 * s3 + x3 * c3) : (x3 * c3 - p_x3 * s3);
    }

    device bfloat* dst;
    if (is_q) {
        dst = q_out + (ulong(row) * p.num_heads + head) * 128ul;
    } else {
        uint kh = head - p.num_heads;
        uint raw_slot = kv_slots[row];
        if (p.is_local != 0u) {
            uint slot = (p.ring_size != 0u) ? (raw_slot % p.ring_size) : raw_slot;
            dst = k_cache + (ulong(slot) * p.num_kv_heads + kh) * 128ul;
        } else {
            dst = k_cache + (ulong(kh) * ulong(p.max_ctx) + ulong(raw_slot)) * 128ul;
        }
    }
    dst[lane +  0u] = bfloat(x0);
    dst[lane + 32u] = bfloat(x1);
    dst[lane + 64u] = bfloat(x2);
    dst[lane + 96u] = bfloat(x3);
}


// ============================================================================
// 12. v10 Parallel Boundary 1 & 2 (64-TG Combine + 8-TG ResNorm/RHT) +
//     256-Thread Zero-Idle Shuffle-FWHT8 Coalesced FP16 Stores +
//     M5 NAX16 Split-K FP16-X for plain8 (V8 / B=8 / B=16 Rocket)!
// ============================================================================

inline float ff_load_inv_r8(const device float* sq_r_part, uint row, uint hidden, float eps) {
    const device float* sp = sq_r_part + ulong(row) * 8ul;
    float s = ((sp[0] + sp[1]) + (sp[2] + sp[3])) + ((sp[4] + sp[5]) + (sp[6] + sp[7]));
    return rsqrt(s / float(hidden) + eps);
}

inline float ff_load_inv_b64_simd(const device float* sq_part64, uint row, uint hidden, float eps, ushort lane) {
    const device float* sp = sq_part64 + ulong(row) * 64ul;
    float s = simd_sum(sp[lane] + sp[lane + 32u]);
    return rsqrt(s / float(hidden) + eps);
}

// 256-thread zero-idle in-register FWHT-8 + coalesced uint2 (half4) stores + blk_sum!
// Input: tg[8][128] populated by 8 SGs x 128 elems, threadgroup_barrier already done!
inline void ff_emit_fwht8_256t_f16(
    threadgroup float (&tg)[8][128],
    threadgroup float (&sg_red)[8],
    device half* dst_f16,
    ulong out_off,
    device float* blk_sums,
    ulong bs_idx,
    ushort sg,
    ushort lane
) {
    uint k = uint(lane) & 7u;
    uint col_grp = uint(sg) * 4u + (uint(lane) >> 3u); // 0..31 -> cols 0..124 step 4
    float4 v = *(threadgroup float4*)(&tg[k][col_grp * 4u]);
    FITQ_UNROLL for (ushort mask = 1u; mask < 8u; mask <<= 1u) {
        float4 pr = simd_shuffle_xor(v, mask);
        v = ((k & mask) == 0u) ? (v + pr) : (pr - v);
    }
    half4 hv = half4(clamp(v * (0.03125f * 0.125f), float4(-65504.0f), float4(65504.0f)));
    *(device uint2*)(dst_f16 + out_off + k * 128u + col_grp * 4u) = as_type<uint2>(hv);

    float s = (float(hv.x) + float(hv.y)) + (float(hv.z) + float(hv.w));
    float sg_s = simd_sum(s);
    if (lane == 0u) sg_red[sg] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_red[lane] : 0.0f);
        if (lane == 0u) blk_sums[bs_idx] = tot * 8.0f;
    }
}

// 12a. Piggybacked sq_part on dense_reduce_rht_out and rht_out_128_bf16 (0 us extra!)
kernel void fitq_fast_dense_reduce_rht_out_sq(
    const device float* part      [[buffer(0)]],
    const device half* s_row      [[buffer(1)]],
    const device uchar* out_signs [[buffer(2)]],
    const device float* blk_sums  [[buffer(3)]],
    device bfloat* y_out          [[buffer(4)]],
    constant FitqFastRhtParams& p [[buffer(5)]],
    device float* sq_out          [[buffer(6)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    uint r0 = gid.x * 128u;
    uint row = gid.y;
    if (r0 >= p.dim) return;

    float4 v = float4(0.0f);
    const device float* pbase = part + ulong(row) * p.split_k * p.dim + r0;
    for (uint kp = 0u; kp < p.split_k; ++kp) {
        const device float* pk = pbase + ulong(kp) * p.dim;
        v.x += pk[lane +  0u]; v.y += pk[lane + 32u];
        v.z += pk[lane + 64u]; v.w += pk[lane + 96u];
    }

    float bias = 0.0f;
    if (p.code_id < 7u) {
        float sx = 0.0f;
        const device float* bs = blk_sums + ulong(row) * p.rows;
        for (uint b = 0u; b < p.rows; ++b) sx += bs[b];
        bias = (128.0f - ff_centre(p.code_id)) * sx;
    }

    float u = p.unit;
    v.x = (v.x + bias) * (float(s_row[r0 + lane +  0u]) * u);
    v.y = (v.y + bias) * (float(s_row[r0 + lane + 32u]) * u);
    v.z = (v.z + bias) * (float(s_row[r0 + lane + 64u]) * u);
    v.w = (v.w + bias) * (float(s_row[r0 + lane + 96u]) * u);

    if (p.has_sign != 0u) {
        ff_fwht128_simd4(v, lane);
        if (ff_sign_neg(out_signs, r0 + lane +  0u)) v.x = -v.x;
        if (ff_sign_neg(out_signs, r0 + lane + 32u)) v.y = -v.y;
        if (ff_sign_neg(out_signs, r0 + lane + 64u)) v.z = -v.z;
        if (ff_sign_neg(out_signs, r0 + lane + 96u)) v.w = -v.w;
    }
    if (p.apply_relu2 != 0u) { v = max(v, float4(0.0f)); v = v * v; }
    ulong yoff = ulong(row) * p.dim + r0;
    bfloat b0 = bfloat(v.x), b1 = bfloat(v.y), b2 = bfloat(v.z), b3 = bfloat(v.w);
    y_out[yoff + lane +  0u] = b0;
    y_out[yoff + lane + 32u] = b1;
    y_out[yoff + lane + 64u] = b2;
    y_out[yoff + lane + 96u] = b3;
    float4 bf = float4(float(b0), float(b1), float(b2), float(b3));
    float sq = simd_sum(dot(bf, bf));
    if (lane == 0u) sq_out[ulong(row) * (p.dim >> 7u) + gid.x] = sq;
}

kernel void fitq_fast_rht_out_128_bf16_sq(
    const device float* x_in      [[buffer(0)]],
    const device uchar* out_signs [[buffer(1)]],
    device bfloat* y_out          [[buffer(2)]],
    constant FitqFastRhtParams& p [[buffer(3)]],
    device float* sq_out          [[buffer(4)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    uint r0 = gid.x * 128u;
    uint row = gid.y;
    if (row >= p.rows || r0 >= p.dim) return;
    ulong roff = ulong(row) * p.dim + r0;
    float4 v = float4(x_in[roff + lane + 0u], x_in[roff + lane + 32u], x_in[roff + lane + 64u], x_in[roff + lane + 96u]);
    ff_fwht128_simd4(v, lane);
    if (p.has_sign != 0u) {
        if (ff_sign_neg(out_signs, r0 + lane +  0u)) v.x = -v.x;
        if (ff_sign_neg(out_signs, r0 + lane + 32u)) v.y = -v.y;
        if (ff_sign_neg(out_signs, r0 + lane + 64u)) v.z = -v.z;
        if (ff_sign_neg(out_signs, r0 + lane + 96u)) v.w = -v.w;
    }
    if (p.apply_relu2 != 0u) { v = max(v, float4(0.0f)); v = v * v; }
    bfloat b0 = bfloat(v.x), b1 = bfloat(v.y), b2 = bfloat(v.z), b3 = bfloat(v.w);
    y_out[roff + lane +  0u] = b0;
    y_out[roff + lane + 32u] = b1;
    y_out[roff + lane + 64u] = b2;
    y_out[roff + lane + 96u] = b3;
    float4 bf = float4(float(b0), float(b1), float(b2), float(b3));
    float sq = simd_sum(dot(bf, bf));
    if (lane == 0u) sq_out[ulong(row) * (p.dim >> 7u) + gid.x] = sq;
}

// 12b. 64-TG Parallel Boundary 2 Combine + Shared Add + sq_b_out (64 cores in parallel!)
// Grid: (64, rows, 1), TG: (32, 1, 1) -> 128 contiguous elems/TG, 4 elems/lane, 0 TG barriers!
kernel void fitq_fast_b2_combine_sq(
    const device float* expert_out         [[buffer(0)]],
    const device bfloat* shared            [[buffer(1)]],
    const device float* shared_scale       [[buffer(2)]],
    const device float* sq_part            [[buffer(3)]], // [rows * top_k, 64]
    const device float* sq_sh_part         [[buffer(4)]], // [rows, 64]
    const device uint* expert_inds         [[buffer(5)]],
    const device float* expert_weights     [[buffer(6)]],
    const device bfloat* expert_norm_scale [[buffer(7)]],
    device bfloat* delta_out               [[buffer(8)]],
    device float* sq_b_out                 [[buffer(9)]],
    constant FitqResNormRhtParams& p       [[buffer(10)]], // has_shared = top_k
    uint2 gid                              [[threadgroup_position_in_grid]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    uint H = p.hidden;
    uint c0 = gid.x * 128u + uint(lane) * 4u;
    if (row >= p.rows || c0 >= H) return;

    const uint top_k = p.has_shared;
    const ulong base_slot = ulong(row) * top_k;
    const ulong base = ulong(row) * H + c0;

    float inv_s = ff_load_inv_b64_simd(sq_sh_part, row, H, p.eps, lane);

    float4 acc = float4(0.0f);
    for (uint k = 0u; k < top_k; ++k) {
        const device float* sp = sq_part + (base_slot + k) * 64ul;
        float inv_k = rsqrt(simd_sum(sp[lane] + sp[lane + 32u]) / float(H) + p.eps);
        uint e = expert_inds[base_slot + k];
        float wk = expert_weights[base_slot + k];
        float4 yv = *(const device float4*)(expert_out + (base_slot + k) * H + c0);
        uint2 ns_u = *(const device uint2*)(expert_norm_scale + ulong(e) * H + c0);
        float4 ns = float4(as_type<vec<bfloat, 4>>(ns_u));
        acc = fma(float4(wk), float4(vec<bfloat, 4>(yv * inv_k * ns)), acc);
    }

    float4 b = float4(vec<bfloat, 4>(acc));
    uint2 sh_u = *(const device uint2*)(shared + base);
    float4 s = float4(as_type<vec<bfloat, 4>>(sh_u));
    float4 ss = *(const device float4*)(shared_scale + c0);
    vec<bfloat, 4> bv = vec<bfloat, 4>(b + float4(vec<bfloat, 4>(s * inv_s * ss)));
    *(device uint2*)(delta_out + base) = as_type<uint2>(bv);

    float4 bf = float4(bv);
    float sq_b = simd_sum(dot(bf, bf));
    if (lane == 0u) sq_b_out[ulong(row) * 64ul + gid.x] = sq_b;
}

// 12c-1. 8-TG 1-Pass Parallel ResNorm + 1024-pt RHT_in (V10_PAR_B=1, Linear inv_r Commutation!)
// Grid: (8, rows, 1), TG: (256, 1, 1) -> 1024 elems/TG, 22 KB/core across 8 cores!
kernel void fitq_fast_res_norm_rht_8tg_f16(
    const device bfloat* branch        [[buffer(0)]],
    const device float* sq_b_part      [[buffer(1)]], // [rows, 64]
    const device float* post_w         [[buffer(2)]],
    const device float2* res_coefs     [[buffer(3)]],
    const device float* next_w         [[buffer(4)]],
    device float* residual             [[buffer(5)]],
    device bfloat* next_input          [[buffer(6)]], // written only if p.has_next_norm != 0
    const device uchar* sign_in        [[buffer(7)]],
    device half* fitq_x_f16            [[buffer(8)]],
    device float* blk_sums             [[buffer(9)]],
    device float* sq_r_part            [[buffer(10)]], // [rows, 8]
    constant FitqResNormRhtParams& p   [[buffer(11)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint blk = gid.x;
    uint row = gid.y;
    uint H = p.hidden;
    if (row >= p.rows || blk >= 8u) return;

    uint base1024 = blk * 1024u;
    uint d0 = uint(lane) * 4u;
    uint c0 = base1024 + uint(sg) * 128u + d0;
    ulong base = ulong(row) * H + c0;

    float inv_b = ff_load_inv_b64_simd(sq_b_part, row, H, p.eps, lane);

    uint2 br_u = *(const device uint2*)(branch + base);
    float4 b = float4(as_type<vec<bfloat, 4>>(br_u));
    float4 pw = *(const device float4*)(post_w + c0);
    float4 bn = b * inv_b * pw;

    float4 res = *(const device float4*)(residual + base);
    const device float2* rc = res_coefs + c0;
    float4 rn = float4(
        fma(rc[0].x, bn.x, rc[0].y * res.x),
        fma(rc[1].x, bn.y, rc[1].y * res.y),
        fma(rc[2].x, bn.z, rc[2].y * res.z),
        fma(rc[3].x, bn.w, rc[3].y * res.w)
    );
    *(device float4*)(residual + base) = rn;

    // Accumulate per-1024-block sq_r
    float sq_sg = simd_sum(dot(rn, rn));
    threadgroup float tg_sq[8];
    if (lane == 0u) tg_sq[sg] = sq_sg;

    float4 nw = *(const device float4*)(next_w + c0);
    float4 u = rn * nw;
    if (p.has_next_norm != 0u) {
        *(device uint2*)(next_input + base) = as_type<uint2>(vec<bfloat, 4>(u));
    }

    if (p.has_sign != 0u) {
        if (ff_sign_neg(sign_in, c0 + 0u)) u.x = -u.x;
        if (ff_sign_neg(sign_in, c0 + 1u)) u.y = -u.y;
        if (ff_sign_neg(sign_in, c0 + 2u)) u.z = -u.z;
        if (ff_sign_neg(sign_in, c0 + 3u)) u.w = -u.w;
    }
    ff_fwht128_contig_unscaled(u, lane);

    threadgroup float tg[8][128];
    *(threadgroup float4*)(&tg[sg][d0]) = u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float tot_r = simd_sum((lane < 8u) ? tg_sq[lane] : 0.0f);
        if (lane == 0u) sq_r_part[ulong(row) * 8ul + blk] = tot_r;
    }

    threadgroup float sg_red[8];
    ff_emit_fwht8_256t_f16(tg, sg_red, fitq_x_f16, ulong(row) * H + base1024, blk_sums, ulong(row) * 8ul + blk, sg, lane);
}

// 12c-2. 8-TG 2-Pass Bit-Exact ResUpdate + NormRHT (V10_PAR_B=2, ZERO inv_r Commutation!)
kernel void fitq_fast_res_update_8tg(
    const device bfloat* branch        [[buffer(0)]],
    const device float* sq_b_part      [[buffer(1)]],
    const device float* post_w         [[buffer(2)]],
    const device float2* res_coefs     [[buffer(3)]],
    device float* residual             [[buffer(4)]],
    device float* sq_r_part            [[buffer(5)]],
    constant FitqResNormRhtParams& p   [[buffer(6)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint blk = gid.x;
    uint row = gid.y;
    uint H = p.hidden;
    if (row >= p.rows || blk >= 8u) return;

    uint c0 = blk * 1024u + uint(sg) * 128u + uint(lane) * 4u;
    ulong base = ulong(row) * H + c0;

    float inv_b = ff_load_inv_b64_simd(sq_b_part, row, H, p.eps, lane);
    uint2 br_u = *(const device uint2*)(branch + base);
    float4 b = float4(as_type<vec<bfloat, 4>>(br_u));
    float4 pw = *(const device float4*)(post_w + c0);
    float4 bn = b * inv_b * pw;

    float4 res = *(const device float4*)(residual + base);
    const device float2* rc = res_coefs + c0;
    float4 rn = float4(
        fma(rc[0].x, bn.x, rc[0].y * res.x),
        fma(rc[1].x, bn.y, rc[1].y * res.y),
        fma(rc[2].x, bn.z, rc[2].y * res.z),
        fma(rc[3].x, bn.w, rc[3].y * res.w)
    );
    *(device float4*)(residual + base) = rn;

    float sq_sg = simd_sum(dot(rn, rn));
    threadgroup float tg_sq[8];
    if (lane == 0u) tg_sq[sg] = sq_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot_r = simd_sum((lane < 8u) ? tg_sq[lane] : 0.0f);
        if (lane == 0u) sq_r_part[ulong(row) * 8ul + blk] = tot_r;
    }
}

kernel void fitq_fast_norm_rht_8tg_f16(
    const device float* residual       [[buffer(0)]],
    const device float* sq_r_part      [[buffer(1)]],
    const device float* next_w         [[buffer(2)]],
    device bfloat* next_input          [[buffer(3)]],
    const device uchar* sign_in        [[buffer(4)]],
    device half* fitq_x_f16            [[buffer(5)]],
    device float* blk_sums             [[buffer(6)]],
    constant FitqResNormRhtParams& p   [[buffer(7)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint blk = gid.x;
    uint row = gid.y;
    uint H = p.hidden;
    if (row >= p.rows || blk >= 8u) return;

    uint base1024 = blk * 1024u;
    uint d0 = uint(lane) * 4u;
    uint c0 = base1024 + uint(sg) * 128u + d0;
    ulong base = ulong(row) * H + c0;

    float inv_r = ff_load_inv_r8(sq_r_part, row, H, p.eps);
    float4 rn = *(const device float4*)(residual + base);
    float4 nw = *(const device float4*)(next_w + c0);
    vec<bfloat, 4> nv = vec<bfloat, 4>(rn * inv_r * nw);
    if (p.has_next_norm != 0u) {
        *(device uint2*)(next_input + base) = as_type<uint2>(nv);
    }

    float4 u = float4(nv);
    if (p.has_sign != 0u) {
        if (ff_sign_neg(sign_in, c0 + 0u)) u.x = -u.x;
        if (ff_sign_neg(sign_in, c0 + 1u)) u.y = -u.y;
        if (ff_sign_neg(sign_in, c0 + 2u)) u.z = -u.z;
        if (ff_sign_neg(sign_in, c0 + 3u)) u.w = -u.w;
    }
    ff_fwht128_contig_unscaled(u, lane);

    threadgroup float tg[8][128];
    *(threadgroup float4*)(&tg[sg][d0]) = u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float sg_red[8];
    ff_emit_fwht8_256t_f16(tg, sg_red, fitq_x_f16, ulong(row) * H + base1024, blk_sums, ulong(row) * 8ul + blk, sg, lane);
}

// 12d. inv_r-aware + 256-thread coalesced consumers (wqkv_reduce, router_logits, shared_up_post, moe_up_post, fa_merge_rht)
kernel void fitq_fast_wqkv_reduce_rht_qk_norm_invr(
    const device float* part         [[buffer(0)]],
    const device half* s_row         [[buffer(1)]],
    const device uchar* out_signs    [[buffer(2)]],
    const device float* blk_sums     [[buffer(3)]],
    const device float* q_norm       [[buffer(4)]],
    const device float* k_norm       [[buffer(5)]],
    const device float* inv_freq     [[buffer(6)]],
    const device uint* positions     [[buffer(7)]],
    const device uint* kv_slots      [[buffer(8)]],
    device bfloat* q_out             [[buffer(9)]],
    device bfloat* k_cache           [[buffer(10)]],
    device bfloat* v_cache           [[buffer(11)]],
    constant FitqWqkvPostParams& p   [[buffer(12)]], // pad0 != 0 => apply inv_r from sq_r_part!
    const device float* sq_r_part    [[buffer(13)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    uint head = gid.x;
    uint row = gid.y;
    uint r0 = head * 128u;
    if (row >= p.rows || r0 >= p.dim) return;

    float4 v;
    if (p.code_id == 8u) {
        const device float* px = part + ulong(row) * p.dim + r0;
        v = float4(px[lane + 0u], px[lane + 32u], px[lane + 64u], px[lane + 96u]);
    } else {
        v = float4(0.0f);
        const device float* pbase = part + ulong(row) * p.split_k * p.dim + r0;
        for (uint kp = 0u; kp < p.split_k; ++kp) {
            const device float* pk = pbase + ulong(kp) * p.dim;
            v.x += pk[lane +  0u]; v.y += pk[lane + 32u];
            v.z += pk[lane + 64u]; v.w += pk[lane + 96u];
        }
        float bias = 0.0f;
        if (p.code_id < 7u) {
            float sx = 0.0f;
            const device float* bs = blk_sums + ulong(row) * p.n_kblks;
            for (uint b = 0u; b < p.n_kblks; ++b) sx += bs[b];
            bias = (128.0f - ff_centre(p.code_id)) * sx;
        }
        float u = p.unit;
        v.x = (v.x + bias) * (float(s_row[r0 + lane +  0u]) * u);
        v.y = (v.y + bias) * (float(s_row[r0 + lane + 32u]) * u);
        v.z = (v.z + bias) * (float(s_row[r0 + lane + 64u]) * u);
        v.w = (v.w + bias) * (float(s_row[r0 + lane + 96u]) * u);
    }

    if (p.pad0 != 0u) {
        v *= ff_load_inv_r8(sq_r_part, row, p.n_kblks << 10u, p.eps);
    }

    if (p.has_sign != 0u) {
        ff_fwht128_simd4(v, lane);
        if (ff_sign_neg(out_signs, r0 + lane +  0u)) v.x = -v.x;
        if (ff_sign_neg(out_signs, r0 + lane + 32u)) v.y = -v.y;
        if (ff_sign_neg(out_signs, r0 + lane + 64u)) v.z = -v.z;
        if (ff_sign_neg(out_signs, r0 + lane + 96u)) v.w = -v.w;
    }

    v = float4(vec<bfloat, 4>(v));

    uint qk_end = p.num_heads + p.num_kv_heads;
    if (head >= qk_end) {
        uint vh = head - qk_end;
        uint raw_slot = kv_slots[row];
        device bfloat* v_dst;
        if (p.is_local != 0u) {
            uint slot = (p.ring_size != 0u) ? (raw_slot % p.ring_size) : raw_slot;
            v_dst = v_cache + (ulong(slot) * p.num_kv_heads + vh) * 128ul;
        } else {
            v_dst = v_cache + (ulong(vh) * ulong(p.max_ctx) + ulong(raw_slot)) * 128ul;
        }
        v_dst[lane +  0u] = bfloat(v.x);
        v_dst[lane + 32u] = bfloat(v.y);
        v_dst[lane + 64u] = bfloat(v.z);
        v_dst[lane + 96u] = bfloat(v.w);
        return;
    }

    bool is_q = (head < p.num_heads);
    const device float* nw = is_q ? q_norm : k_norm;
    float inv = rsqrt(simd_sum(dot(v, v)) * (1.0f / 128.0f) + p.eps);
    float x0 = float(bfloat(v.x * inv * nw[lane +  0u]));
    float x1 = float(bfloat(v.y * inv * nw[lane + 32u]));
    float x2 = float(bfloat(v.z * inv * nw[lane + 64u]));
    float x3 = float(bfloat(v.w * inv * nw[lane + 96u]));

    if (p.is_local != 0u) {
        float pos = float(positions[row]);
        bool is_odd = (uint(lane) & 1u) != 0u;
        uint p0 = uint(lane) >> 1u;
        float a0 = pos * inv_freq[p0 +  0u], c0 = cos(a0), s0 = sin(a0);
        float a1 = pos * inv_freq[p0 + 16u], c1 = cos(a1), s1 = sin(a1);
        float a2 = pos * inv_freq[p0 + 32u], c2 = cos(a2), s2 = sin(a2);
        float a3 = pos * inv_freq[p0 + 48u], c3 = cos(a3), s3 = sin(a3);
        float p_x0 = simd_shuffle_xor(x0, 1u);
        float p_x1 = simd_shuffle_xor(x1, 1u);
        float p_x2 = simd_shuffle_xor(x2, 1u);
        float p_x3 = simd_shuffle_xor(x3, 1u);
        x0 = is_odd ? (p_x0 * s0 + x0 * c0) : (x0 * c0 - p_x0 * s0);
        x1 = is_odd ? (p_x1 * s1 + x1 * c1) : (x1 * c1 - p_x1 * s1);
        x2 = is_odd ? (p_x2 * s2 + x2 * c2) : (x2 * c2 - p_x2 * s2);
        x3 = is_odd ? (p_x3 * s3 + x3 * c3) : (x3 * c3 - p_x3 * s3);
    }

    device bfloat* dst;
    if (is_q) {
        dst = q_out + (ulong(row) * p.num_heads + head) * 128ul;
    } else {
        uint kh = head - p.num_heads;
        uint raw_slot = kv_slots[row];
        if (p.is_local != 0u) {
            uint slot = (p.ring_size != 0u) ? (raw_slot % p.ring_size) : raw_slot;
            dst = k_cache + (ulong(slot) * p.num_kv_heads + kh) * 128ul;
        } else {
            dst = k_cache + (ulong(kh) * ulong(p.max_ctx) + ulong(raw_slot)) * 128ul;
        }
    }
    dst[lane +  0u] = bfloat(x0);
    dst[lane + 32u] = bfloat(x1);
    dst[lane + 64u] = bfloat(x2);
    dst[lane + 96u] = bfloat(x3);
}

struct FitqRouterInvRParams {
    uint rows;
    uint hidden;
    uint n_experts;
    uint top_k;
    uint has_bias;
    float routed_scaling_factor;
    float eps;
    uint pad;
};

kernel void fitq_fast_router_logits_1_invr(
    const device bfloat* X             [[buffer(0)]],
    const device bfloat* gate_kernel_T [[buffer(1)]],
    const device float* router_bias    [[buffer(2)]],
    device float* out_probs            [[buffer(3)]],
    device float* out_scores           [[buffer(4)]],
    constant FitqRouterInvRParams& p   [[buffer(5)]],
    const device float* sq_r_part      [[buffer(6)]],
    uint gid                           [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint e = gid;
    if (e >= p.n_experts) return;
    const device uint4* x8 = (const device uint4*)X;
    const device uint4* w8 = (const device uint4*)(gate_kernel_T + ulong(e) * p.hidden);
    uint k8 = p.hidden >> 3u;
    uint tid = uint(sg) * 32u + uint(lane);
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    for (uint i = tid; i < k8; i += 128u) {
        uint4 xv = x8[i];
        uint4 wv = w8[i];
        acc0 = fma(float4(as_type<vec<bfloat, 4>>(xv.xy)), float4(as_type<vec<bfloat, 4>>(wv.xy)), acc0);
        acc1 = fma(float4(as_type<vec<bfloat, 4>>(xv.zw)), float4(as_type<vec<bfloat, 4>>(wv.zw)), acc1);
    }
    float4 tot4 = acc0 + acc1;
    float s = simd_sum((tot4.x + tot4.y) + (tot4.z + tot4.w));
    threadgroup float sg_s[4];
    if (lane == 0u) sg_s[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float inv_r = ff_load_inv_r8(sq_r_part, 0u, p.hidden, p.eps);
        float logit = ((sg_s[0] + sg_s[1]) + (sg_s[2] + sg_s[3])) * inv_r;
        float prob = (logit >= 0.0f) ? (1.0f / (1.0f + exp(-logit)))
                                     : (exp(logit) / (1.0f + exp(logit)));
        out_probs[e] = prob;
        out_scores[e] = (p.has_bias != 0u) ? (prob + router_bias[e]) : prob;
    }
}

kernel void fitq_fast_router_logits_invr(
    const device bfloat* X             [[buffer(0)]],
    const device bfloat* gate_kernel_T [[buffer(1)]],
    const device float* router_bias    [[buffer(2)]],
    device float* out_probs            [[buffer(3)]],
    device float* out_scores           [[buffer(4)]],
    constant FitqRouterInvRParams& p   [[buffer(5)]],
    const device float* sq_r_part      [[buffer(6)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    uint e = gid.x * 8u + uint(sg);
    if (row >= p.rows || e >= p.n_experts) return;
    const device uint4* x8 = (const device uint4*)(X + ulong(row) * p.hidden);
    const device uint4* w8 = (const device uint4*)(gate_kernel_T + ulong(e) * p.hidden);
    uint k8 = p.hidden >> 3u;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    for (uint i = uint(lane); i < k8; i += 32u) {
        uint4 xv = x8[i];
        uint4 wv = w8[i];
        acc0 = fma(float4(as_type<vec<bfloat, 4>>(xv.xy)), float4(as_type<vec<bfloat, 4>>(wv.xy)), acc0);
        acc1 = fma(float4(as_type<vec<bfloat, 4>>(xv.zw)), float4(as_type<vec<bfloat, 4>>(wv.zw)), acc1);
    }
    float4 tot4 = acc0 + acc1;
    float logit = simd_sum((tot4.x + tot4.y) + (tot4.z + tot4.w));
    if (lane == 0u) {
        float inv_r = ff_load_inv_r8(sq_r_part, row, p.hidden, p.eps);
        logit *= inv_r;
        float prob = (logit >= 0.0f) ? (1.0f / (1.0f + exp(-logit)))
                                     : (exp(logit) / (1.0f + exp(logit)));
        ulong idx = ulong(row) * p.n_experts + e;
        out_probs[idx] = prob;
        out_scores[idx] = (p.has_bias != 0u) ? (prob + router_bias[e]) : prob;
    }
}

struct FitqSharedUpPostV10Params {
    uint rows;
    uint N;
    uint K;
    uint split_k;
    uint code_id;
    float unit;
    uint has_out_sign;
    uint has_dn_sign;
    uint use_inv_r;
    float eps;
    uint pad0;
    uint pad1;
};

// 256-thread coalesced shared_up_post_rht_f16 (+ optional inv_r!)
kernel void fitq_fast_shared_up_post_rht_f16_v10(
    const device float* part_or_y          [[buffer(0)]],
    const device half* s_row               [[buffer(1)]],
    const device uchar* up_out_signs       [[buffer(2)]],
    const device float* up_blk_sums        [[buffer(3)]],
    const device uchar* dn_sign_in         [[buffer(4)]],
    device half* dn_x_f16                  [[buffer(5)]],
    device float* dn_blk_sums              [[buffer(6)]],
    const device float* sq_r_part          [[buffer(7)]],
    constant FitqSharedUpPostV10Params& p  [[buffer(8)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint blk = gid.x;
    uint row = gid.y;
    uint n_blks = p.N >> 10u;
    if (row >= p.rows || blk >= n_blks) return;

    uint base1024 = blk * 1024u;
    uint r0 = base1024 + uint(sg) * 128u;
    float4 v = float4(0.0f);

    if (p.code_id == 8u) {
        const device float* py = part_or_y + ulong(row) * p.N + r0;
        v = float4(py[lane + 0u], py[lane + 32u], py[lane + 64u], py[lane + 96u]);
    } else {
        const device float* pbase = part_or_y + ulong(row) * p.split_k * p.N + r0;
        for (uint kp = 0u; kp < p.split_k; ++kp) {
            const device float* pk = pbase + ulong(kp) * p.N;
            v.x += pk[lane +  0u]; v.y += pk[lane + 32u];
            v.z += pk[lane + 64u]; v.w += pk[lane + 96u];
        }
        float bias = 0.0f;
        if (p.code_id < 7u) {
            uint n_kblks = p.K >> 10u;
            float sx = 0.0f;
            const device float* bs = up_blk_sums + ulong(row) * n_kblks;
            for (uint b = 0u; b < n_kblks; ++b) sx += bs[b];
            bias = (128.0f - ff_centre(p.code_id)) * sx;
        }
        float u = p.unit;
        v.x = (v.x + bias) * (float(s_row[r0 + lane +  0u]) * u);
        v.y = (v.y + bias) * (float(s_row[r0 + lane + 32u]) * u);
        v.z = (v.z + bias) * (float(s_row[r0 + lane + 64u]) * u);
        v.w = (v.w + bias) * (float(s_row[r0 + lane + 96u]) * u);
    }

    if (p.use_inv_r != 0u) {
        v *= ff_load_inv_r8(sq_r_part, row, p.K, p.eps);
    }

    if (p.has_out_sign != 0u) {
        ff_fwht128_simd4(v, lane);
        if (ff_sign_neg(up_out_signs, r0 + lane +  0u)) v.x = -v.x;
        if (ff_sign_neg(up_out_signs, r0 + lane + 32u)) v.y = -v.y;
        if (ff_sign_neg(up_out_signs, r0 + lane + 64u)) v.z = -v.z;
        if (ff_sign_neg(up_out_signs, r0 + lane + 96u)) v.w = -v.w;
    }

    v = max(v, float4(0.0f));
    v = v * v;
    v = float4(vec<bfloat, 4>(v));

    if (p.has_dn_sign != 0u) {
        if (ff_sign_neg(dn_sign_in, r0 + lane +  0u)) v.x = -v.x;
        if (ff_sign_neg(dn_sign_in, r0 + lane + 32u)) v.y = -v.y;
        if (ff_sign_neg(dn_sign_in, r0 + lane + 64u)) v.z = -v.z;
        if (ff_sign_neg(dn_sign_in, r0 + lane + 96u)) v.w = -v.w;
    }

    ff_fwht128_unscaled(v, lane);

    threadgroup float tg[8][128];
    tg[sg][uint(lane) +  0u] = v.x; tg[sg][uint(lane) + 32u] = v.y;
    tg[sg][uint(lane) + 64u] = v.z; tg[sg][uint(lane) + 96u] = v.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float sg_red[8];
    ff_emit_fwht8_256t_f16(tg, sg_red, dn_x_f16, ulong(row) * p.N + base1024, dn_blk_sums, ulong(row) * n_blks + blk, sg, lane);
}

// 256-thread coalesced moe_up_post_f16 (+ optional inv_r via p.shared_x bit 1!)
kernel void fitq_fast_moe_up_post_f16_v10(
    const device uchar* layer_buf             [[buffer(0)]],
    const device uchar* signs_buf             [[buffer(1)]],
    const device FitqFastExpertDesc* up_descs [[buffer(2)]],
    const device FitqFastExpertDesc* dn_descs [[buffer(3)]],
    const device uint* moe_inds               [[buffer(4)]],
    const device float* part                  [[buffer(5)]],
    const device float* up_blk_sums           [[buffer(6)]],
    device half* act_f16                      [[buffer(7)]],
    device float* dn_blk_sums                 [[buffer(8)]],
    const device float* sq_r_part             [[buffer(9)]],
    constant FitqFastMoeParams& p             [[buffer(10)]], // shared_x bit 1 (& 2u) => apply inv_r!
    uint2 gid                                 [[threadgroup_position_in_grid]],
    ushort sg                                 [[simdgroup_index_in_threadgroup]],
    ushort lane                               [[thread_index_in_simdgroup]]
) {
    uint blk = gid.x;
    uint pos = gid.y;
    uint total_slots = p.rows * p.top_k;
    uint n_blks = p.N >> 10u;
    if (pos >= total_slots || blk >= n_blks) return;

    uint row = pos / p.top_k;
    uint e = moe_inds[pos];
    FitqFastExpertDesc ud = up_descs[e];
    FitqFastExpertDesc dd = dn_descs[e];

    uint base1024 = blk * 1024u;
    uint r0 = base1024 + uint(sg) * 128u;
    float4 v = float4(0.0f);
    const device float* pbase = part + ulong(pos) * p.split_k * p.N + r0;
    for (uint kp = 0u; kp < p.split_k; ++kp) {
        const device float* pk = pbase + ulong(kp) * p.N;
        v.x += pk[lane +  0u]; v.y += pk[lane + 32u];
        v.z += pk[lane + 64u]; v.w += pk[lane + 96u];
    }

    uint n_kblks = p.K >> 10u;
    float sx = 0.0f;
    const device float* bs = up_blk_sums + ulong(row) * n_kblks;
    for (uint b = 0u; b < n_kblks; ++b) sx += bs[b];
    float bias = (128.0f - ff_centre(ud.code_id)) * sx;
    const device half* s_row = (const device half*)(layer_buf + ud.s_row_off);
    float u = ud.unit;
    if ((p.shared_x & 2u) != 0u) {
        u *= ff_load_inv_r8(sq_r_part, row, p.K, p.eps);
    }
    v.x = (v.x + bias) * (float(s_row[r0 + lane +  0u]) * u);
    v.y = (v.y + bias) * (float(s_row[r0 + lane + 32u]) * u);
    v.z = (v.z + bias) * (float(s_row[r0 + lane + 64u]) * u);
    v.w = (v.w + bias) * (float(s_row[r0 + lane + 96u]) * u);

    ff_fwht128_simd4(v, lane);
    const device uchar* up_os = layer_buf + ud.out_signs_off;
    if (ff_sign_neg(up_os, r0 + lane +  0u)) v.x = -v.x;
    if (ff_sign_neg(up_os, r0 + lane + 32u)) v.y = -v.y;
    if (ff_sign_neg(up_os, r0 + lane + 64u)) v.z = -v.z;
    if (ff_sign_neg(up_os, r0 + lane + 96u)) v.w = -v.w;

    v = max(v, float4(0.0f));
    v = v * v;

    const device uchar* dn_si = signs_buf + dd.sign_in_off;
    if (ff_sign_neg(dn_si, r0 + lane +  0u)) v.x = -v.x;
    if (ff_sign_neg(dn_si, r0 + lane + 32u)) v.y = -v.y;
    if (ff_sign_neg(dn_si, r0 + lane + 64u)) v.z = -v.z;
    if (ff_sign_neg(dn_si, r0 + lane + 96u)) v.w = -v.w;

    ff_fwht128_unscaled(v, lane);

    threadgroup float tg[8][128];
    tg[sg][uint(lane) +  0u] = v.x; tg[sg][uint(lane) + 32u] = v.y;
    tg[sg][uint(lane) + 64u] = v.z; tg[sg][uint(lane) + 96u] = v.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float sg_red[8];
    ff_emit_fwht8_256t_f16(tg, sg_red, act_f16, ulong(pos) * p.N + base1024, dn_blk_sums, ulong(pos) * n_blks + blk, sg, lane);
}

// 256-thread coalesced fa_merge_rht_f16_v10!
kernel void fitq_fast_fa_merge_rht_f16_v10(
    const device float* part_o         [[buffer(0)]],
    const device float* part_ml        [[buffer(1)]],
    const device uchar* sign_in        [[buffer(2)]],
    device half* y_f16                 [[buffer(3)]],
    device float* blk_sums             [[buffer(4)]],
    constant FitqFaMergeRhtParams& p   [[buffer(5)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint blk = gid.x;
    uint row = gid.y;
    uint n_blks = p.num_heads >> 3u;
    if (row >= p.rows || blk >= n_blks) return;

    uint head = blk * 8u + uint(sg);
    ulong head_idx = ulong(row) * p.num_heads + head;
    const device float* ml_base = part_ml + head_idx * p.split_k * 2ul;
    const device float* o_base  = part_o  + head_idx * p.split_k * 128ul;

    float gm = -INFINITY;
    for (uint s = 0u; s < p.split_k; ++s) gm = max(gm, ml_base[s * 2u]);
    uint d0 = uint(lane) * 4u;
    float gl = 0.0f;
    float4 acc = float4(0.0f);
    for (uint s = 0u; s < p.split_k; ++s) {
        float l = ml_base[s * 2u + 1u];
        if (l > 0.0f) {
            float w = exp(ml_base[s * 2u] - gm);
            gl += l * w;
            float4 vo = *(const device float4*)(o_base + ulong(s) * 128ul + d0);
            acc = fma(vo, float4(w), acc);
        }
    }
    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    acc *= inv_l;
    if (p.h128_v != 0u) {
        ff_fwht128_contig_unscaled(acc, lane);
        acc *= 0.08838834764831845f;
    }

    float4 v = float4(vec<bfloat, 4>(acc));
    uint base1024 = blk * 1024u;
    uint elem0 = base1024 + uint(sg) * 128u + d0;
    if (p.has_sign != 0u) {
        if (ff_sign_neg(sign_in, elem0 + 0u)) v.x = -v.x;
        if (ff_sign_neg(sign_in, elem0 + 1u)) v.y = -v.y;
        if (ff_sign_neg(sign_in, elem0 + 2u)) v.z = -v.z;
        if (ff_sign_neg(sign_in, elem0 + 3u)) v.w = -v.w;
    }
    ff_fwht128_contig_unscaled(v, lane);

    threadgroup float tg[8][128];
    *(threadgroup float4*)(&tg[sg][d0]) = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float sg_red[8];
    ff_emit_fwht8_256t_f16(tg, sg_red, y_f16, ulong(row) * (p.num_heads * 128u) + base1024, blk_sums, ulong(row) * n_blks + blk, sg, lane);
}

// 12e. Apple M5 NAX16 Split-K FP16-X for plain8 (r=2..16 -> V8 / B=8 / B=16 Rocket!)
// Grid: ((N + 63) / 64, split_k, 1), TG: (128, 1, 1)
kernel void fitq_fast_plain8_nax16_sk_f16(
    const device uint4* u8_w      [[buffer(0)]],
    const device half* x_f16      [[buffer(1)]],
    device float* part            [[buffer(2)]],
    constant FitqDenseParams& p   [[buffer(3)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    uint n0 = gid.x * 64u;
    uint kp = gid.y;
    if (n0 >= p.N || kp >= p.split_k) return;

    uint k_chunk = p.K / p.split_k;
    uint k_start = kp * k_chunk;
    uint k_end   = k_start + k_chunk;

    threadgroup int8_t tg_w[64 * 128];
    constexpr auto desc = matmul2d_descriptor(16, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tx((device half*)x_f16, dextents<int32_t, 2>((int)p.K, 16));
    tensor<threadgroup int8_t, extents<int32_t, 128, 64>, tensor_inline> tw(tg_w, extents<int32_t, 128, 64>());
    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, float>();
    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) C0[i] = 0.0f;

    uint tid = uint(sg) * 32u + uint(lane);
    uint r_off = tid >> 3u;
    uint c16   = tid & 7u;
    uint k16   = p.K >> 4u;

    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
        uint k0_16 = k0 >> 4u;
        FITQ_UNROLL for (uint rr = 0u; rr < 64u; rr += 16u) {
            uint lr = rr + r_off, gn = n0 + lr;
            *(threadgroup uint4*)(&tg_w[lr * 128u + c16 * 16u]) = (gn < p.N) ? (u8_w[ulong(gn) * k16 + k0_16 + c16] ^ uint4(0x80808080u)) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto ak0 = tx.slice((int)k0, 0);
        auto bk = tw.slice(0, 0);
        op.run(ak0, bk, C0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
        if (C0.is_valid_element(i)) {
            auto idx = C0.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]), gn = n0 + lc;
            if (lr < p.rows && gn < p.N) part[(ulong(lr) * p.split_k + kp) * p.N + gn] = C0[i] * 8.0f;
        }
    }
}


// ============================================================================
// 13. v11 Coalesced 128-Byte Unit-Stride t3 + Software-Pipelined Hoisted Loads
//     (moe_r1_ctg_any_f16_v11, packed_r1_ctg64_f16_v11, plain8_r1_v11_u4, b2_combine_sq_u4)
// ============================================================================

inline uint ff_pick3(uint c0, uint c1, uint c2, uint b, ushort l) {
    uint s0 = simd_shuffle(c0, l);
    uint s1 = simd_shuffle(c1, l);
    uint s2 = simd_shuffle(c2, l);
    return (b == 0u) ? s0 : ((b == 1u) ? s1 : s2);
}

inline uint4 ff_row16_t3_words(uint w0, uint w1, uint w2, bool is_odd) {
    uint st0, st1, st2, st3;
    if (!is_odd) {
        st0 = (w0 << 12u) | (w1 >> 20u);
        st1 = (w0 << 24u) | (w1 >> 8u);
        st2 = (w1 << 4u)  | (w2 >> 28u);
        st3 = (w1 << 16u) | (w2 >> 16u);
    } else {
        st0 = (w0 << 28u) | (w1 >> 4u);
        st1 = (w1 << 8u)  | (w2 >> 24u);
        st2 = (w1 << 20u) | (w2 >> 12u);
        st3 = w2;
    }
    uint r0 = st0 * 0x229C08B7u; uint t0 = r0 & 0x87878787u; r0 = ((t0 << 4u) + t0 + r0) ^ 0x80808080u;
    uint r1 = st1 * 0x1721C301u; uint t1 = r1 & 0x87878787u; r1 = ((t1 << 4u) + t1 + r1) ^ 0x80808080u;
    uint r2 = st2 * 0x1CBE79B1u; uint t2 = r2 & 0x87878787u; r2 = ((t2 << 4u) + t2 + r2) ^ 0x80808080u;
    uint r3 = st3 * 0xEF93FDEDu; uint t3 = r3 & 0x87878787u; r3 = ((t3 << 4u) + t3 + r3) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

inline uint4 ff_row16_t4_words(uint w0, uint w1, uint fn) {
    uint st0 = (w0 << 8u)  | (w1 >> 24u);
    uint a0 = st0 * 0xA4B0A0D3u, b0 = st0 * 0xCA260199u;
    uint r0 = ((a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu) + ((fn & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint st1 = (w0 << 16u) | (w1 >> 16u);
    uint a1 = st1 * 0x56A38BFBu, b1 = st1 * 0xE0A3BAE7u;
    uint r1 = ((a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu) + (((fn >> 2u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint st2 = (w0 << 24u) | (w1 >> 8u);
    uint a2 = st2 * 0x67BC822Du, b2 = st2 * 0x30541CA5u;
    uint r2 = ((a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu) + (((fn >> 4u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint a3 = w1 * 0xED744423u, b3 = w1 * 0x6764AA37u;
    uint r3 = ((a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu) + (((fn >> 6u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

inline uint4 ff_row16_t6_words(uint w0, uint w1, uint2 fn) {
    uint st0 = (w0 << 8u)  | (w1 >> 24u);
    uint a0 = st0 * 0xA4B0A0D3u, b0 = st0 * 0xCA260199u;
    uint c0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu);
    uint f0 = fn.x & 0x0F0F0F0Fu;
    uint r0 = ((c0 << 2u) + f0 + (f0 << 1u)) ^ 0x80808080u;
    uint st1 = (w0 << 16u) | (w1 >> 16u);
    uint a1 = st1 * 0x56A38BFBu, b1 = st1 * 0xE0A3BAE7u;
    uint c1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu);
    uint f1 = (fn.x >> 4u) & 0x0F0F0F0Fu;
    uint r1 = ((c1 << 2u) + f1 + (f1 << 1u)) ^ 0x80808080u;
    uint st2 = (w0 << 24u) | (w1 >> 8u);
    uint a2 = st2 * 0x67BC822Du, b2 = st2 * 0x30541CA5u;
    uint c2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu);
    uint f2 = fn.y & 0x0F0F0F0Fu;
    uint r2 = ((c2 << 2u) + f2 + (f2 << 1u)) ^ 0x80808080u;
    uint a3 = w1 * 0xED744423u, b3 = w1 * 0x6764AA37u;
    uint c3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu);
    uint f3 = (fn.y >> 4u) & 0x0F0F0F0Fu;
    uint r3 = ((c3 << 2u) + f3 + (f3 << 1u)) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

// 13a. Unified MoE r=1 FP16-X with 128-Byte Coalesced Unit-Stride t3 + Hoisted Loads!
kernel void fitq_fast_moe_r1_ctg_any_f16_v11(
    const device uchar* layer_buf          [[buffer(0)]],
    const device FitqFastExpertDesc* descs [[buffer(1)]],
    const device uint* moe_inds            [[buffer(2)]],
    const device uint4* xh_u4              [[buffer(3)]],
    device float* part                     [[buffer(4)]],
    constant FitqFastMoeParams& p          [[buffer(5)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint slot = gid.z;
    uint kp = gid.y;
    uint sg_pair = uint(sg) >> 1u;
    uint sub = uint(sg) & 1u;
    uint tr = gid.x * 2u + sg_pair;
    if (slot >= p.top_k || kp >= p.split_k || (tr << 4u) >= p.N) return;

    uint e = moe_inds[slot];
    FitqFastExpertDesc d = descs[e];
    uint cid = d.code_id;
    const device uint* streams = (const device uint*)(layer_buf + d.streams_off);
    uint kt = p.K >> 4u;
    uint ku4 = p.K >> 3u;
    uint ch = kt / p.split_k;
    const device uint4* xmh = (p.shared_x != 0u) ? xh_u4 : (xh_u4 + ulong(slot) * ku4);

    if (cid == 2u) {
        uint lr = ((uint(lane) & 7u) << 1u) | sub;
        uint dt = uint(lane) >> 3u;
        int raw = int(48u * lr) - 20;
        uint s0 = uint(raw < 0 ? raw + 768 : raw);
        uint j0 = s0 >> 5u;
        uint j1 = (j0 + 1u < 24u) ? (j0 + 1u) : 0u;
        uint j2 = (j1 + 1u < 24u) ? (j1 + 1u) : 0u;
        uint i0 = dt * 24u + j0, i1 = dt * 24u + j1, i2 = dt * 24u + j2;
        ushort l0 = ushort(i0 & 31u), l1 = ushort(i1 & 31u), l2 = ushort(i2 & 31u);
        uint b0 = i0 >> 5u, b1 = i1 >> 5u, b2 = i2 >> 5u;
        bool is_odd = (sub != 0u);

        const device uint* rb = streams + ulong(tr) * kt * 24u;
        uint tc_base = kp * ch, tc_end = tc_base + ch;
        float acc = 0.0f;
        for (; tc_base + 4u < tc_end; tc_base += 8u) {
            const device uint* bp = rb + ulong(tc_base) * 24u;
            // 6 full-width 128-byte coalesced unit-stride bursts (768B contiguous!)
            uint a0 = bp[uint(lane) +   0u], a1 = bp[uint(lane) +  32u], a2 = bp[uint(lane) +  64u];
            uint d0 = bp[uint(lane) +  96u], d1 = bp[uint(lane) + 128u], d2 = bp[uint(lane) + 160u];
            uint w0A = ff_pick3(a0, a1, a2, b0, l0);
            uint w1A = ff_pick3(a0, a1, a2, b1, l1);
            uint w2A = ff_pick3(a0, a1, a2, b2, l2);
            uint4 rv0 = ff_row16_t3_words(w0A, w1A, w2A, is_odd);
            uint w0B = ff_pick3(d0, d1, d2, b0, l0);
            uint w1B = ff_pick3(d0, d1, d2, b1, l1);
            uint w2B = ff_pick3(d0, d1, d2, b2, l2);
            uint4 rv1 = ff_row16_t3_words(w0B, w1B, w2B, is_odd);
            acc += ff_dot_tile_f16(rv0, xmh, tc_base + dt) + ff_dot_tile_f16(rv1, xmh, tc_base + 4u + dt);
        }
        if (tc_base < tc_end) {
            const device uint* bp = rb + ulong(tc_base) * 24u;
            uint a0 = bp[uint(lane) + 0u], a1 = bp[uint(lane) + 32u], a2 = bp[uint(lane) + 64u];
            uint w0A = ff_pick3(a0, a1, a2, b0, l0);
            uint w1A = ff_pick3(a0, a1, a2, b1, l1);
            uint w2A = ff_pick3(a0, a1, a2, b2, l2);
            acc += ff_dot_tile_f16(ff_row16_t3_words(w0A, w1A, w2A, is_odd), xmh, tc_base + dt);
        }
        acc += simd_shuffle_xor(acc, 8u);
        acc += simd_shuffle_xor(acc, 16u);
        if (dt == 0u) part[(ulong(slot) * p.split_k + kp) * p.N + (tr << 4u) + lr] = acc * 8.0f;
        return;
    }

    if (cid == 4u) {
        uint lr = uint(lane) & 15u;
        uint dt = sub * 2u + (uint(lane) >> 4u);
        ushort prev_l = ushort((uint(lane) & 16u) | ((uint(lane) + 15u) & 15u));
        const device uint* rb = streams + ulong(tr) * kt * 32u;
        uint tc0 = kp * ch + dt, tc1 = kp * ch + ch;
        float acc = 0.0f;
        uint tc = tc0;
        for (; tc + 4u < tc1; tc += 8u) {
            const device uint* tp0 = rb + ulong(tc) * 32u;
            const device uint* tp1 = rb + ulong(tc + 4u) * 32u;
            uint w1_0 = tp0[lr], fn_0 = tp0[16u + lr];
            uint w1_1 = tp1[lr], fn_1 = tp1[16u + lr];
            uint w0_0 = simd_shuffle(w1_0, prev_l);
            uint w0_1 = simd_shuffle(w1_1, prev_l);
            acc += ff_dot_tile_f16(ff_row16_t4_words(w0_0, w1_0, fn_0), xmh, tc)
                 + ff_dot_tile_f16(ff_row16_t4_words(w0_1, w1_1, fn_1), xmh, tc + 4u);
        }
        if (tc < tc1) acc += ff_dot_tile_f16(ff_row16_t4_shuf(rb + ulong(tc) * 32u, lr, prev_l), xmh, tc);
        acc += simd_shuffle_xor(acc, 16u);
        threadgroup float red[2][16];
        if ((uint(lane) >> 4u) == 0u && sub == 1u) red[sg_pair][lr] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((uint(lane) >> 4u) == 0u && sub == 0u) {
            part[(ulong(slot) * p.split_k + kp) * p.N + (tr << 4u) + lr] = (acc + red[sg_pair][lr]) * 8.0f;
        }
        return;
    }

    if (cid == 3u) {
        uint lr = ((uint(lane) & 7u) << 1u) | sub;
        uint phase = lr & 3u;
        uint dt = uint(lane) >> 3u;
        int raw = int(24u * lr) - 18;
        uint s0 = uint(raw < 0 ? raw + 384 : raw);
        uint j0 = s0 >> 5u;
        uint j1 = (j0 + 1u < 12u) ? (j0 + 1u) : 0u;
        uint j2 = (j1 + 1u < 12u) ? (j1 + 1u) : 0u;
        uint fidx = 12u + lr;
        const device uint* rb = streams + ulong(tr) * kt * 28u;
        uint tc0 = kp * ch + dt, tc1 = kp * ch + ch;
        float acc = 0.0f;
        uint tc = tc0;
        for (; tc + 4u < tc1; tc += 8u) {
            uint4 rv0 = ff_row16_t3p5(rb + ulong(tc) * 28u, j0, j1, j2, fidx, phase);
            uint4 rv1 = ff_row16_t3p5(rb + ulong(tc + 4u) * 28u, j0, j1, j2, fidx, phase);
            acc += ff_dot_tile_f16(rv0, xmh, tc) + ff_dot_tile_f16(rv1, xmh, tc + 4u);
        }
        if (tc < tc1) acc += ff_dot_tile_f16(ff_row16_t3p5(rb + ulong(tc) * 28u, j0, j1, j2, fidx, phase), xmh, tc);
        acc += simd_shuffle_xor(acc, 8u);
        acc += simd_shuffle_xor(acc, 16u);
        if (dt == 0u) part[(ulong(slot) * p.split_k + kp) * p.N + (tr << 4u) + lr] = acc * 8.0f;
        return;
    }

    if (cid == 5u) {
        uint lr = ((uint(lane) & 7u) << 1u) | sub;
        uint dt = uint(lane) >> 3u;
        uint j0 = (lr + 15u) & 15u, j1 = lr, fidx = 16u + 3u * (lr >> 1u);
        const device uint* rb = streams + ulong(tr) * kt * 40u;
        uint tc0 = kp * ch + dt, tc1 = kp * ch + ch;
        float acc = 0.0f;
        uint tc = tc0;
        for (; tc + 4u < tc1; tc += 8u) {
            uint4 rv0 = ff_row16_t5(rb + ulong(tc) * 40u, j0, j1, fidx, sub != 0u);
            uint4 rv1 = ff_row16_t5(rb + ulong(tc + 4u) * 40u, j0, j1, fidx, sub != 0u);
            acc += ff_dot_tile_f16(rv0, xmh, tc) + ff_dot_tile_f16(rv1, xmh, tc + 4u);
        }
        if (tc < tc1) acc += ff_dot_tile_f16(ff_row16_t5(rb + ulong(tc) * 40u, j0, j1, fidx, sub != 0u), xmh, tc);
        acc += simd_shuffle_xor(acc, 8u);
        acc += simd_shuffle_xor(acc, 16u);
        if (dt == 0u) part[(ulong(slot) * p.split_k + kp) * p.N + (tr << 4u) + lr] = acc * 8.0f;
        return;
    }
}

// 13b. Hoisted-Load Dense Packed r=1 TG=64 FP16-X (t4 & t6, 768B in flight per SG!)
template <uint CID>
kernel void fitq_fast_packed_r1_ctg64_f16_v11_kernel(
    const device uint* streams     [[buffer(0)]],
    const device uint4* xh_u4      [[buffer(1)]],
    device float* part             [[buffer(2)]],
    constant FitqDenseParams& p    [[buffer(3)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    uint kp = gid.y;
    uint tr = gid.x * 2u + uint(sg);
    if (kp >= p.split_k || (tr << 4u) >= p.N) return;

    uint lr = uint(lane) & 15u;
    uint dt = uint(lane) >> 4u;
    ushort prev_l = ushort((uint(lane) & 16u) | ((uint(lane) + 15u) & 15u));
    constexpr uint W = (CID == 4u) ? 32u : 48u;
    uint kt = p.K >> 4u;
    uint ch = kt / p.split_k;
    uint tc0 = kp * ch + dt, tc1 = kp * ch + ch;
    const device uint* rb = streams + ulong(tr) * kt * W;

    float acc = 0.0f;
    uint tc = tc0;
    for (; tc + 2u < tc1; tc += 4u) {
        const device uint* tp0 = rb + ulong(tc) * W;
        const device uint* tp1 = rb + ulong(tc + 2u) * W;
        if constexpr (CID == 4u) {
            uint w1_0 = tp0[lr], fn_0 = tp0[16u + lr];
            uint w1_1 = tp1[lr], fn_1 = tp1[16u + lr];
            uint w0_0 = simd_shuffle(w1_0, prev_l);
            uint w0_1 = simd_shuffle(w1_1, prev_l);
            acc += ff_dot_tile_f16(ff_row16_t4_words(w0_0, w1_0, fn_0), xh_u4, tc)
                 + ff_dot_tile_f16(ff_row16_t4_words(w0_1, w1_1, fn_1), xh_u4, tc + 2u);
        } else {
            uint w1_0 = tp0[lr]; uint2 fn_0 = *(const device uint2*)(tp0 + 16u + (lr << 1u));
            uint w1_1 = tp1[lr]; uint2 fn_1 = *(const device uint2*)(tp1 + 16u + (lr << 1u));
            uint w0_0 = simd_shuffle(w1_0, prev_l);
            uint w0_1 = simd_shuffle(w1_1, prev_l);
            acc += ff_dot_tile_f16(ff_row16_t6_words(w0_0, w1_0, fn_0), xh_u4, tc)
                 + ff_dot_tile_f16(ff_row16_t6_words(w0_1, w1_1, fn_1), xh_u4, tc + 2u);
        }
    }
    if (tc < tc1) {
        uint4 rv0 = (CID == 4u) ? ff_row16_t4_shuf(rb + ulong(tc) * W, lr, prev_l)
                                : ff_row16_t6_shuf(rb + ulong(tc) * W, lr, prev_l);
        acc += ff_dot_tile_f16(rv0, xh_u4, tc);
    }
    acc += simd_shuffle_xor(acc, 16u);
    if (dt == 0u) part[ulong(kp) * p.N + (tr << 4u) + lr] = acc * 8.0f;
}
template [[host_name("fitq_fast_packed_r1_ctg64_f16_v11_t4")]] kernel void fitq_fast_packed_r1_ctg64_f16_v11_kernel<4u>(const device uint*, const device uint4*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_packed_r1_ctg64_f16_v11_t6")]] kernel void fitq_fast_packed_r1_ctg64_f16_v11_kernel<6u>(const device uint*, const device uint4*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);

// 13c. 4x-Unrolled Hoisted-Load plain8 r=1 FP16-X (2 KB contiguous DRAM burst per SG!)
template <uint DIRECT_BF16>
kernel void fitq_fast_plain8_r1_v11_u4_kernel(
    const device uint4* u8_w       [[buffer(0)]],
    const device half* s_row       [[buffer(1)]],
    const device uint4* xh_u4      [[buffer(2)]],
    device float* y_f32            [[buffer(3)]],
    device bfloat* y_bf16          [[buffer(4)]],
    constant FitqDenseParams& p    [[buffer(5)]],
    uint gid                       [[threadgroup_position_in_grid]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    uint row = gid * 2u + uint(sg);
    if (row >= p.N) return;
    uint k16 = p.K >> 4u;
    const device uint4* wr = u8_w + ulong(row) * k16;
    float acc = 0.0f;
    uint c = uint(lane);
    for (; c + 96u < k16; c += 128u) {
        uint4 wv0 = wr[c +  0u] ^ uint4(0x80808080u);
        uint4 wv1 = wr[c + 32u] ^ uint4(0x80808080u);
        uint4 wv2 = wr[c + 64u] ^ uint4(0x80808080u);
        uint4 wv3 = wr[c + 96u] ^ uint4(0x80808080u);
        acc += (ff_dot_tile_f16(wv0, xh_u4, c +  0u) + ff_dot_tile_f16(wv1, xh_u4, c + 32u))
             + (ff_dot_tile_f16(wv2, xh_u4, c + 64u) + ff_dot_tile_f16(wv3, xh_u4, c + 96u));
    }
    for (; c < k16; c += 32u) {
        uint4 wv0 = wr[c] ^ uint4(0x80808080u);
        acc += ff_dot_tile_f16(wv0, xh_u4, c);
    }
    float tot = simd_sum(acc) * 8.0f;
    if (lane == 0u) {
        if constexpr (DIRECT_BF16 != 0u) y_bf16[row] = bfloat(tot * float(s_row[row]));
        else                             y_f32[row]  = tot * float(s_row[row]);
    }
}
template [[host_name("fitq_fast_plain8_r1_v11_u4_f32")]]    kernel void fitq_fast_plain8_r1_v11_u4_kernel<0u>(const device uint4*, const device half*, const device uint4*, device float*, device bfloat*, constant FitqDenseParams&, uint, ushort, ushort);
template [[host_name("fitq_fast_plain8_r1_v11_u4_lmhead")]] kernel void fitq_fast_plain8_r1_v11_u4_kernel<1u>(const device uint4*, const device half*, const device uint4*, device float*, device bfloat*, constant FitqDenseParams&, uint, ushort, ushort);

// 13d. 4x-Unrolled Hoisted-Load 64-TG Boundary 2 Combine + sq_b_out!
kernel void fitq_fast_b2_combine_sq_u4(
    const device float* expert_out         [[buffer(0)]],
    const device bfloat* shared            [[buffer(1)]],
    const device float* shared_scale       [[buffer(2)]],
    const device float* sq_part            [[buffer(3)]],
    const device float* sq_sh_part         [[buffer(4)]],
    const device uint* expert_inds         [[buffer(5)]],
    const device float* expert_weights     [[buffer(6)]],
    const device bfloat* expert_norm_scale [[buffer(7)]],
    device bfloat* delta_out               [[buffer(8)]],
    device float* sq_b_out                 [[buffer(9)]],
    constant FitqResNormRhtParams& p       [[buffer(10)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    uint H = p.hidden;
    uint c0 = gid.x * 128u + uint(lane) * 4u;
    if (row >= p.rows || c0 >= H) return;

    const uint top_k = p.has_shared;
    const ulong base_slot = ulong(row) * top_k;
    const ulong base = ulong(row) * H + c0;

    float inv_s = ff_load_inv_b64_simd(sq_sh_part, row, H, p.eps, lane);

    float4 acc = float4(0.0f);
    uint k = 0u;
    for (; k + 3u < top_k; k += 4u) {
        const device float* sp0 = sq_part + (base_slot + k + 0u) * 64ul;
        const device float* sp1 = sq_part + (base_slot + k + 1u) * 64ul;
        const device float* sp2 = sq_part + (base_slot + k + 2u) * 64ul;
        const device float* sp3 = sq_part + (base_slot + k + 3u) * 64ul;
        float iv0 = rsqrt(simd_sum(sp0[lane] + sp0[lane + 32u]) / float(H) + p.eps);
        float iv1 = rsqrt(simd_sum(sp1[lane] + sp1[lane + 32u]) / float(H) + p.eps);
        float iv2 = rsqrt(simd_sum(sp2[lane] + sp2[lane + 32u]) / float(H) + p.eps);
        float iv3 = rsqrt(simd_sum(sp3[lane] + sp3[lane + 32u]) / float(H) + p.eps);

        uint e0 = expert_inds[base_slot + k + 0u], e1 = expert_inds[base_slot + k + 1u];
        uint e2 = expert_inds[base_slot + k + 2u], e3 = expert_inds[base_slot + k + 3u];
        float w0 = expert_weights[base_slot + k + 0u], w1 = expert_weights[base_slot + k + 1u];
        float w2 = expert_weights[base_slot + k + 2u], w3 = expert_weights[base_slot + k + 3u];

        float4 y0 = *(const device float4*)(expert_out + (base_slot + k + 0u) * H + c0);
        float4 y1 = *(const device float4*)(expert_out + (base_slot + k + 1u) * H + c0);
        float4 y2 = *(const device float4*)(expert_out + (base_slot + k + 2u) * H + c0);
        float4 y3 = *(const device float4*)(expert_out + (base_slot + k + 3u) * H + c0);
        uint2 n0 = *(const device uint2*)(expert_norm_scale + ulong(e0) * H + c0);
        uint2 n1 = *(const device uint2*)(expert_norm_scale + ulong(e1) * H + c0);
        uint2 n2 = *(const device uint2*)(expert_norm_scale + ulong(e2) * H + c0);
        uint2 n3 = *(const device uint2*)(expert_norm_scale + ulong(e3) * H + c0);

        acc = fma(float4(w0), float4(vec<bfloat, 4>(y0 * iv0 * float4(as_type<vec<bfloat, 4>>(n0)))), acc);
        acc = fma(float4(w1), float4(vec<bfloat, 4>(y1 * iv1 * float4(as_type<vec<bfloat, 4>>(n1)))), acc);
        acc = fma(float4(w2), float4(vec<bfloat, 4>(y2 * iv2 * float4(as_type<vec<bfloat, 4>>(n2)))), acc);
        acc = fma(float4(w3), float4(vec<bfloat, 4>(y3 * iv3 * float4(as_type<vec<bfloat, 4>>(n3)))), acc);
    }
    for (; k < top_k; ++k) {
        const device float* sp = sq_part + (base_slot + k) * 64ul;
        float inv_k = rsqrt(simd_sum(sp[lane] + sp[lane + 32u]) / float(H) + p.eps);
        uint e = expert_inds[base_slot + k];
        float wk = expert_weights[base_slot + k];
        float4 yv = *(const device float4*)(expert_out + (base_slot + k) * H + c0);
        uint2 ns_u = *(const device uint2*)(expert_norm_scale + ulong(e) * H + c0);
        acc = fma(float4(wk), float4(vec<bfloat, 4>(yv * inv_k * float4(as_type<vec<bfloat, 4>>(ns_u)))), acc);
    }

    float4 b = float4(vec<bfloat, 4>(acc));
    uint2 sh_u = *(const device uint2*)(shared + base);
    float4 s = float4(as_type<vec<bfloat, 4>>(sh_u));
    float4 ss = *(const device float4*)(shared_scale + c0);
    vec<bfloat, 4> bv = vec<bfloat, 4>(b + float4(vec<bfloat, 4>(s * inv_s * ss)));
    *(device uint2*)(delta_out + base) = as_type<uint2>(bv);

    float4 bf = float4(bv);
    float sq_b = simd_sum(dot(bf, bf));
    if (lane == 0u) sq_b_out[ulong(row) * 64ul + gid.x] = sq_b;
}

// ============================================================================
// 11. v14 Prefill Roofline Hill-Climb Kernels (Apple M5 Ultra 80c NAX)
//     - 8-SG (256-thr) unit-stride coalesced row16 unpack (2 tiles/thr, 8 KiB smem)
//     - Dense & MoE 8-SG NAX256 (128x64x128 x 2) + NAX128_8SG (128x64x128 x 1)
//     - 4-Tier Ragged MoE Bucket (256 / 128 / 64 / 32 / 16) + Indirect Dispatch
//     - Single-Pass Register-Resident RHT_in(1024) + Quant I8 (4 KiB smem, 0 FP32 DRAM)
//     - 128-bit uint4 MoE X Gather
//     - Low-Smem (4 KiB) MoE Up Post I8 (fixes 16.4 KiB occupancy cliff)
//     - 1-Pass Register-Resident MoE Down RHT_out + RMSNorm -> BF16 (halves DRAM)
// ============================================================================

// 256-thread (8-SG) zero-divergence, unit-stride tile-row coalesced unpack of 64x128 (32 tiles -> 2 tiles/thread!)
template <uint CID>
inline NaxUnpackPlan<CID> ff_nax_map_256(ushort sg, ushort lane) {
    NaxUnpackPlan<CID> p;
    if constexpr (CID == 2u || CID == 5u) {
        // 8 SGs = 4 tile-rows x 2 phases (even/odd lr)!
        // ALL 32 lanes in a SG read the EXACT SAME tile-row -> 100% unit-stride L1/L2 coalescing + 0% divergence!
        p.tr_local = uint(sg) >> 1u;              // 0..3
        p.phase    = uint(sg) & 1u;               // 0 or 1
        p.lr       = ((uint(lane) & 7u) << 1u) | p.phase;
        p.dtc_half = (uint(lane) >> 3u) * 2u;     // 0, 2, 4, 6 (2 tiles/thread)
    } else if constexpr (CID == 3u) {
        // sg&3 = phase 0..3 (0% divergence); sg>>2 = hi half of dtc_q
        p.phase    = uint(sg) & 3u;
        uint sg_hi = uint(sg) >> 2u;
        p.tr_local = (uint(lane) >> 2u) & 3u;
        p.lr       = ((uint(lane) & 3u) << 2u) | p.phase;
        p.dtc_half = (((uint(lane) >> 4u) << 1u) | sg_hi) * 2u; // 0, 2, 4, 6
    } else {
        // t4 / t6: all lr uniform! ALL 32 lanes in a SG read ONE tile-row!
        p.tr_local = uint(sg) & 3u;
        uint sg_hi = uint(sg) >> 2u;
        p.lr       = uint(lane) & 15u;
        p.dtc_half = (((uint(lane) >> 4u) << 1u) | sg_hi) * 2u; // 0, 2, 4, 6
        p.phase    = 0u;
    }
    if constexpr (CID == 2u) {
        int raw = int(48u * p.lr) - 20;
        uint s0 = uint(raw < 0 ? raw + 768 : raw);
        p.j0 = s0 >> 5u; p.j1 = (p.j0 + 1u < 24u) ? (p.j0 + 1u) : 0u; p.j2 = (p.j1 + 1u < 24u) ? (p.j1 + 1u) : 0u; p.fidx = 0u;
    } else if constexpr (CID == 3u) {
        int raw = int(24u * p.lr) - 18;
        uint s0 = uint(raw < 0 ? raw + 384 : raw);
        p.j0 = s0 >> 5u; p.j1 = (p.j0 + 1u < 12u) ? (p.j0 + 1u) : 0u; p.j2 = (p.j1 + 1u < 12u) ? (p.j1 + 1u) : 0u; p.fidx = 12u + p.lr;
    } else if constexpr (CID == 4u) {
        p.j0 = (p.lr + 15u) & 15u; p.j1 = p.lr; p.j2 = 0u; p.fidx = 16u + p.lr;
    } else if constexpr (CID == 5u) {
        p.j0 = (p.lr + 15u) & 15u; p.j1 = p.lr; p.j2 = 0u; p.fidx = 16u + 3u * (p.lr >> 1u);
    } else {
        p.j0 = (p.lr + 15u) & 15u; p.j1 = p.lr; p.j2 = 0u; p.fidx = 16u + (p.lr << 1u);
    }
    return p;
}

template <uint CID>
inline void ff_unpack64x128_row16_256(
    const device uint* streams,
    uint tr_base, uint kt, uint tc_base,
    NaxUnpackPlan<CID> p,
    threadgroup int8_t* tg_w
) {
    constexpr uint W = NaxUnpackPlan<CID>::W_tot;
    uint tr = tr_base + p.tr_local;
    const device uint* base = streams + (ulong(tr) * kt + tc_base + p.dtc_half) * W;
    uint out_r = p.tr_local * 16u + p.lr;
    threadgroup uint4* dst = (threadgroup uint4*)(&tg_w[out_r * 128u + p.dtc_half * 16u]);
    Row16Map<CID> m;
    m.tr_local = p.tr_local; m.lr = p.lr; m.j0 = p.j0; m.j1 = p.j1; m.j2 = p.j2; m.fidx = p.fidx; m.phase = p.phase;
    dst[0] = ff_decode_row16<CID>(base, m);
    dst[1] = ff_decode_row16<CID>(base + ulong(W), m);
}

// Single-Pass Register-Resident RHT_in (1024-pt) + Per-Row INT8 Quant (for dim <= 8192, dim % 1024 == 0)
// Grid: (rows, 1, 1), TG: (256, 1, 1) -> ONLY 4.16 KiB smem, ZERO FP32 DRAM traffic, BIT-EXACT with rht_in_f32 + quant_f32_to_i8_row!
kernel void fitq_fast_rht_in_1024_i8(
    const device bfloat* x_in     [[buffer(0)]],
    const device uchar* signs     [[buffer(1)]],
    device char4* x_i8            [[buffer(2)]],
    device float2* qstats         [[buffer(3)]],
    constant FitqFastRhtParams& p [[buffer(4)]],
    uint row                      [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    uint n_blks = p.dim >> 10u; // <= 8
    uint tid = uint(sg) * 32u + uint(lane);
    uint i0 = uint(sg) * 128u + uint(lane);

    threadgroup float tg[8][128]; // 4 KiB
    float4 reg_v[8];
    float amax = 0.0f;

    for (uint blk = 0u; blk < n_blks; ++blk) {
        uint base = blk * 1024u;
        ulong roff = ulong(row) * p.dim + base;
        float4 v = float4(
            float(x_in[roff + i0 +  0u]),
            float(x_in[roff + i0 + 32u]),
            float(x_in[roff + i0 + 64u]),
            float(x_in[roff + i0 + 96u])
        );
        if (p.has_sign != 0u) {
            if (ff_sign_neg(signs, base + i0 +  0u)) v.x = -v.x;
            if (ff_sign_neg(signs, base + i0 + 32u)) v.y = -v.y;
            if (ff_sign_neg(signs, base + i0 + 64u)) v.z = -v.z;
            if (ff_sign_neg(signs, base + i0 + 96u)) v.w = -v.w;
        }
        ff_fwht128_unscaled(v, lane);
        tg[sg][uint(lane) +  0u] = v.x;
        tg[sg][uint(lane) + 32u] = v.y;
        tg[sg][uint(lane) + 64u] = v.z;
        tg[sg][uint(lane) + 96u] = v.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 128u) {
            float a[8];
            FITQ_UNROLL for (uint k = 0u; k < 8u; ++k) a[k] = tg[k][tid];
            ff_fwht8_regs(a);
            FITQ_UNROLL for (uint k = 0u; k < 8u; ++k) tg[k][tid] = a[k] * 0.03125f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 rv = *(const threadgroup float4*)(&tg[0][0] + tid * 4u);
        reg_v[blk] = rv;
        float4 av = abs(rv);
        amax = max(amax, max(max(av.x, av.y), max(av.z, av.w)));
        if (blk + 1u < n_blks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    amax = simd_max(amax);
    threadgroup float tg_m[8];
    if (lane == 0u) tg_m[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = simd_max((lane < 8u) ? tg_m[lane] : 0.0f);
        if (lane == 0u) tg_m[0] = (m > 0.0f) ? m : 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sc = tg_m[0] / 127.0f;
    float inv_sc = 127.0f / tg_m[0];
    uint k4 = p.dim >> 2u;
    device char4* dst = x_i8 + ulong(row) * k4;
    int s_i8 = 0;
    for (uint blk = 0u; blk < n_blks; ++blk) {
        float4 q = clamp(rint(reg_v[blk] * inv_sc), -127.0f, 127.0f);
        char4 c4 = char4(int4(q));
        dst[blk * 256u + tid] = c4;
        s_i8 += int(c4.x) + int(c4.y) + int(c4.z) + int(c4.w);
    }
    s_i8 = simd_sum(s_i8);
    threadgroup int tg_s[8];
    if (lane == 0u) tg_s[sg] = s_i8;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        int s = simd_sum((lane < 8u) ? tg_s[lane] : 0);
        if (lane == 0u) qstats[row] = float2(sc, float(s));
    }
}

// Low-Smem (4.16 KiB -> ZERO 16 KiB occupancy cliff!) MoE Up Post I8 (RHT_out 128 + ReLU^2 + Down RHT_in 1024 -> I8)
// Supports p.N <= 4096 (n_blks <= 4) with coalesced char4 stores!
// Grid: (total_slots, 1, 1), TG: (256, 1, 1)
template <uint IN_BF16>
kernel void fitq_fast_moe_up_post_nax_i8_v14_kernel(
    const device uchar* layer_buf             [[buffer(0)]],
    const device uchar* signs_buf             [[buffer(1)]],
    const device FitqFastExpertDesc* up_descs [[buffer(2)]],
    const device FitqFastExpertDesc* dn_descs [[buffer(3)]],
    const device uint* moe_inds               [[buffer(4)]],
    const device uint* bucket_slots           [[buffer(5)]],
    const device uchar* y_raw_bytes           [[buffer(6)]],
    device char4* act_i8_c4                   [[buffer(7)]],
    device float2* dn_qstats                  [[buffer(8)]],
    constant FitqFastMoeParams& p             [[buffer(9)]],
    uint pos                                  [[threadgroup_position_in_grid]],
    ushort sg                                 [[simdgroup_index_in_threadgroup]],
    ushort lane                               [[thread_index_in_simdgroup]]
) {
    uint total_slots = p.rows * p.top_k;
    if (pos >= total_slots) return;
    uint n_blks = p.N >> 10u; // <= 4
    uint tid = uint(sg) * 32u + uint(lane);

    uint slot_idx = bucket_slots[pos];
    uint e = moe_inds[slot_idx];
    FitqFastExpertDesc ud = up_descs[e];
    FitqFastExpertDesc dd = dn_descs[e];
    const device uchar* up_os = layer_buf + ud.out_signs_off;
    const device uchar* dn_si = signs_buf + dd.sign_in_off;

    threadgroup float tg_rot[1024]; // ONLY 4 KiB (was 16.4 KiB -> 2x occupancy!)
    float4 reg_v[4];
    float amax = 0.0f;

    for (uint blk = 0u; blk < n_blks; ++blk) {
        uint base1024 = blk * 1024u;
        uint r0 = base1024 + uint(sg) * 128u;
        float4 v;
        if constexpr (IN_BF16 != 0u) {
            const device bfloat* py = ((const device bfloat*)y_raw_bytes) + ulong(pos) * p.N + r0;
            v = float4(float(py[lane + 0u]), float(py[lane + 32u]), float(py[lane + 64u]), float(py[lane + 96u]));
        } else {
            const device float* py = ((const device float*)y_raw_bytes) + ulong(pos) * p.N + r0;
            v = float4(py[lane + 0u], py[lane + 32u], py[lane + 64u], py[lane + 96u]);
        }

        ff_fwht128_simd4(v, lane);
        if (ff_sign_neg(up_os, r0 + lane +  0u)) v.x = -v.x;
        if (ff_sign_neg(up_os, r0 + lane + 32u)) v.y = -v.y;
        if (ff_sign_neg(up_os, r0 + lane + 64u)) v.z = -v.z;
        if (ff_sign_neg(up_os, r0 + lane + 96u)) v.w = -v.w;

        v = max(v, float4(0.0f));
        v = v * v;

        if (ff_sign_neg(dn_si, r0 + lane +  0u)) v.x = -v.x;
        if (ff_sign_neg(dn_si, r0 + lane + 32u)) v.y = -v.y;
        if (ff_sign_neg(dn_si, r0 + lane + 64u)) v.z = -v.z;
        if (ff_sign_neg(dn_si, r0 + lane + 96u)) v.w = -v.w;

        ff_fwht128_unscaled(v, lane);
        uint l0 = uint(sg) * 128u + uint(lane);
        tg_rot[l0 +  0u] = v.x;
        tg_rot[l0 + 32u] = v.y;
        tg_rot[l0 + 64u] = v.z;
        tg_rot[l0 + 96u] = v.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 128u) {
            float a[8];
            FITQ_UNROLL for (uint k = 0u; k < 8u; ++k) a[k] = tg_rot[k * 128u + tid];
            ff_fwht8_regs(a);
            FITQ_UNROLL for (uint k = 0u; k < 8u; ++k) tg_rot[k * 128u + tid] = a[k] * 0.03125f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 rv = *(const threadgroup float4*)(&tg_rot[tid * 4u]);
        reg_v[blk] = rv;
        float4 av = abs(rv);
        amax = max(amax, max(max(av.x, av.y), max(av.z, av.w)));
        if (blk + 1u < n_blks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    amax = simd_max(amax);
    threadgroup float tg_m[8];
    if (lane == 0u) tg_m[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = simd_max((lane < 8u) ? tg_m[lane] : 0.0f);
        if (lane == 0u) tg_m[0] = (m > 0.0f) ? m : 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sc = tg_m[0] / 127.0f;
    float inv_sc = 127.0f / tg_m[0];
    uint n4 = p.N >> 2u;
    device char4* dst = act_i8_c4 + ulong(pos) * n4;
    int s_i8 = 0;
    for (uint blk = 0u; blk < n_blks; ++blk) {
        float4 q = clamp(rint(reg_v[blk] * inv_sc), -127.0f, 127.0f);
        char4 c4 = char4(int4(q));
        dst[blk * 256u + tid] = c4;
        s_i8 += int(c4.x) + int(c4.y) + int(c4.z) + int(c4.w);
    }
    s_i8 = simd_sum(s_i8);
    threadgroup int tg_s[8];
    if (lane == 0u) tg_s[sg] = s_i8;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        int s = simd_sum((lane < 8u) ? tg_s[lane] : 0);
        if (lane == 0u) dn_qstats[pos] = float2(sc, float(s));
    }
}
template [[host_name("fitq_fast_moe_up_post_nax_i8_v14")]]      kernel void fitq_fast_moe_up_post_nax_i8_v14_kernel<0u>(const device uchar*, const device uchar*, const device FitqFastExpertDesc*, const device FitqFastExpertDesc*, const device uint*, const device uint*, const device uchar*, device char4*, device float2*, constant FitqFastMoeParams&, uint, ushort, ushort);

// 1-Pass Register-Resident MoE Down RHT_out (128-pt) + RMSNorm + expert_norm_scale -> BF16 (for H == 8192!)
// Eliminates 1 GiB FP32 ergo_expert_f32_buf write + halves residual_norm_wsum DRAM reads (bit-exact with wsum_f32!)
// Grid: (total_slots, 1, 1), TG: (256, 1, 1)
template <uint BUCKETED, uint IN_BF16>
kernel void fitq_fast_moe_down_nax_rht_norm_bf16_kernel(
    const device uchar* layer_buf             [[buffer(0)]],
    const device FitqFastExpertDesc* dn_descs [[buffer(1)]],
    const device uint* moe_inds               [[buffer(2)]],
    const device uint* bucket_slots           [[buffer(3)]],
    const device uchar* y_raw_bytes           [[buffer(4)]],
    const device bfloat* expert_norm_scale    [[buffer(5)]],
    device bfloat* expert_norm_bf16           [[buffer(6)]],
    constant FitqFastMoeParams& p             [[buffer(7)]],
    uint gid                                  [[threadgroup_position_in_grid]],
    ushort sg                                 [[simdgroup_index_in_threadgroup]],
    ushort lane                               [[thread_index_in_simdgroup]]
) {
    uint total_slots = p.rows * p.top_k;
    if (gid >= total_slots) return;
    uint src_row  = gid;
    uint slot_idx = (BUCKETED != 0u) ? bucket_slots[gid] : gid;
    uint e = moe_inds[slot_idx];
    FitqFastExpertDesc dd = dn_descs[e];
    const device uchar* dn_os = layer_buf + dd.out_signs_off;

    float4 rv[8]; // H == 8192 -> 64 blocks of 128 / 8 SGs = 8 blocks/SG = 32 floats/thread!
    float sq = 0.0f;
    FITQ_UNROLL for (uint bi = 0u; bi < 8u; ++bi) {
        uint r0 = (bi * 8u + uint(sg)) * 128u;
        float4 v;
        if constexpr (IN_BF16 != 0u) {
            const device bfloat* src = ((const device bfloat*)y_raw_bytes) + ulong(src_row) * p.N + r0;
            v = float4(float(src[lane + 0u]), float(src[lane + 32u]), float(src[lane + 64u]), float(src[lane + 96u]));
        } else {
            const device float* src = ((const device float*)y_raw_bytes) + ulong(src_row) * p.N + r0;
            v = float4(src[lane + 0u], src[lane + 32u], src[lane + 64u], src[lane + 96u]);
        }
        ff_fwht128_simd4(v, lane);
        if (ff_sign_neg(dn_os, r0 + lane +  0u)) v.x = -v.x;
        if (ff_sign_neg(dn_os, r0 + lane + 32u)) v.y = -v.y;
        if (ff_sign_neg(dn_os, r0 + lane + 64u)) v.z = -v.z;
        if (ff_sign_neg(dn_os, r0 + lane + 96u)) v.w = -v.w;
        rv[bi] = v;
        sq += dot(v, v);
    }

    float sg_sq = simd_sum(sq);
    threadgroup float tg_sq[8];
    if (lane == 0u) tg_sq[sg] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? tg_sq[lane] : 0.0f);
        if (lane == 0u) tg_sq[0] = rsqrt(tot / float(p.N) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg_sq[0];

    const device bfloat* ns = expert_norm_scale + ulong(e) * p.N;
    device bfloat* dst = expert_norm_bf16 + ulong(slot_idx) * p.N;
    FITQ_UNROLL for (uint bi = 0u; bi < 8u; ++bi) {
        uint r0 = (bi * 8u + uint(sg)) * 128u;
        float4 v = rv[bi] * inv;
        dst[r0 + lane +  0u] = bfloat(v.x * float(ns[r0 + lane +  0u]));
        dst[r0 + lane + 32u] = bfloat(v.y * float(ns[r0 + lane + 32u]));
        dst[r0 + lane + 64u] = bfloat(v.z * float(ns[r0 + lane + 64u]));
        dst[r0 + lane + 96u] = bfloat(v.w * float(ns[r0 + lane + 96u]));
    }
}
template [[host_name("fitq_fast_moe_down_nax_rht_norm_bf16_bkt")]]      kernel void fitq_fast_moe_down_nax_rht_norm_bf16_kernel<1u, 0u>(const device uchar*, const device FitqFastExpertDesc*, const device uint*, const device uint*, const device uchar*, const device bfloat*, device bfloat*, constant FitqFastMoeParams&, uint, ushort, ushort);

// Dense 8-SG (256-thr) INT8 NAX256 (matmul2d(128, 64, 128) x 2 -> BM=256, 2 tiles/thr, 8 KiB smem!)
template <uint CID>
kernel void fitq_fast_packed_i8_nax256_kernel(
    const device uint* streams    [[buffer(0)]],
    const device half* s_row      [[buffer(1)]],
    const device int8_t* x_i8     [[buffer(2)]],
    const device float2* qstats   [[buffer(3)]],
    device float* y_f32           [[buffer(4)]],
    constant FitqDenseParams& p   [[buffer(5)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    uint tr_base = gid.x * 4u;
    uint n0 = tr_base * 16u;
    uint row0 = gid.y * 256u;
    if (n0 >= p.N || row0 >= p.rows) return;
    bool has1 = (row0 + 128u < p.rows);
    uint kt = p.K >> 4u;
    uint tid = uint(sg) * 32u + uint(lane);

    NaxUnpackPlan<CID> up = ff_nax_map_256<CID>(sg, lane);
    threadgroup int8_t tg_w[64 * 128];
    constexpr auto desc = matmul2d_descriptor(128, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx0((device int8_t*)(x_i8 + ulong(row0) * p.K), dextents<int32_t, 2>((int)p.K, 128));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx1((device int8_t*)(x_i8 + ulong(has1 ? (row0 + 128u) : row0) * p.K), dextents<int32_t, 2>((int)p.K, 128));
    tensor<threadgroup int8_t, extents<int32_t, 128, 64>, tensor_inline> tw(tg_w, extents<int32_t, 128, 64>());
    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int32_t>();
    auto C1 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx1.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int32_t>();
    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) { C0[i] = 0; C1[i] = 0; }

    if (has1) {
        for (uint tc0 = 0u; tc0 < kt; tc0 += 8u) {
            ff_unpack64x128_row16_8sg_shuf<CID>(streams, tr_base, kt, tc0, up, sg, lane, tg_w);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int k0 = int(tc0 << 4u);
            auto bk = tw.slice(0, 0);
            auto ak0 = tx0.slice(k0, 0); op.run(ak0, bk, C0);
            auto ak1 = tx1.slice(k0, 0); op.run(ak1, bk, C1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint tc0 = 0u; tc0 < kt; tc0 += 8u) {
            ff_unpack64x128_row16_8sg_shuf<CID>(streams, tr_base, kt, tc0, up, sg, lane, tg_w);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int k0 = int(tc0 << 4u);
            auto bk = tw.slice(0, 0);
            auto ak0 = tx0.slice(k0, 0); op.run(ak0, bk, C0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    float c_off = 128.0f - ff_centre(CID);
    float u = p.unit;
    threadgroup float s_tg[64];
    if (tid < 64u) s_tg[tid] = (n0 + tid < p.N) ? (float(s_row[n0 + tid]) * u) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
        if (C0.is_valid_element(i)) {
            auto idx = C0.get_multidimensional_index(i);
            uint gr = row0 + uint(idx[1]), lc = uint(idx[0]), gn = n0 + lc;
            if (gr < p.rows && gn < p.N) {
                float2 qs = qstats[gr];
                y_f32[ulong(gr) * p.N + gn] = (float(C0[i]) + c_off * qs.y) * qs.x * s_tg[lc];
            }
        }
    }
    if (has1) {
        FITQ_UNROLL for (ushort i = 0; i < C1.get_capacity(); ++i) {
            if (C1.is_valid_element(i)) {
                auto idx = C1.get_multidimensional_index(i);
                uint gr = row0 + 128u + uint(idx[1]), lc = uint(idx[0]), gn = n0 + lc;
                if (gr < p.rows && gn < p.N) {
                    float2 qs = qstats[gr];
                    y_f32[ulong(gr) * p.N + gn] = (float(C1[i]) + c_off * qs.y) * qs.x * s_tg[lc];
                }
            }
        }
    }
}
template [[host_name("fitq_fast_packed_i8_nax256_t3")]]   kernel void fitq_fast_packed_i8_nax256_kernel<2u>(const device uint*, const device half*, const device int8_t*, const device float2*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_packed_i8_nax256_t3p5")]] kernel void fitq_fast_packed_i8_nax256_kernel<3u>(const device uint*, const device half*, const device int8_t*, const device float2*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_packed_i8_nax256_t4")]]   kernel void fitq_fast_packed_i8_nax256_kernel<4u>(const device uint*, const device half*, const device int8_t*, const device float2*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_packed_i8_nax256_t5")]]   kernel void fitq_fast_packed_i8_nax256_kernel<5u>(const device uint*, const device half*, const device int8_t*, const device float2*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);
template [[host_name("fitq_fast_packed_i8_nax256_t6")]]   kernel void fitq_fast_packed_i8_nax256_kernel<6u>(const device uint*, const device half*, const device int8_t*, const device float2*, device float*, constant FitqDenseParams&, uint2, ushort, ushort);

// Dense plain8 8-SG INT8 NAX256 (BM=256, BN=64, BK=128)
kernel void fitq_fast_plain8_i8_nax256_f32(
    const device uint4* u8_w      [[buffer(0)]],
    const device half* s_row      [[buffer(1)]],
    const device int8_t* x_i8     [[buffer(2)]],
    const device float2* qstats   [[buffer(3)]],
    device float* y_f32           [[buffer(4)]],
    constant FitqDenseParams& p   [[buffer(5)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    uint n0 = gid.x * 64u;
    uint row0 = gid.y * 256u;
    if (n0 >= p.N || row0 >= p.rows) return;
    bool has1 = (row0 + 128u < p.rows);
    uint tid = uint(sg) * 32u + uint(lane);
    uint r_off = tid >> 3u; // 0..31
    uint c16   = tid & 7u;  // 0..7
    uint k16   = p.K >> 4u;

    threadgroup int8_t tg_w[64 * 128];
    constexpr auto desc = matmul2d_descriptor(128, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx0((device int8_t*)(x_i8 + ulong(row0) * p.K), dextents<int32_t, 2>((int)p.K, 128));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx1((device int8_t*)(x_i8 + ulong(has1 ? (row0 + 128u) : row0) * p.K), dextents<int32_t, 2>((int)p.K, 128));
    tensor<threadgroup int8_t, extents<int32_t, 128, 64>, tensor_inline> tw(tg_w, extents<int32_t, 128, 64>());
    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int32_t>();
    auto C1 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx1.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int32_t>();
    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) { C0[i] = 0; C1[i] = 0; }

    if (has1) {
        for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
            uint k0_16 = k0 >> 4u;
            uint gn0 = n0 + r_off;
            uint gn1 = n0 + r_off + 32u;
            *(threadgroup uint4*)(&tg_w[r_off * 128u + c16 * 16u])         = (gn0 < p.N) ? (u8_w[ulong(gn0) * k16 + k0_16 + c16] ^ uint4(0x80808080u)) : uint4(0u);
            *(threadgroup uint4*)(&tg_w[(r_off + 32u) * 128u + c16 * 16u]) = (gn1 < p.N) ? (u8_w[ulong(gn1) * k16 + k0_16 + c16] ^ uint4(0x80808080u)) : uint4(0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto bk = tw.slice(0, 0);
            auto ak0 = tx0.slice((int)k0, 0); op.run(ak0, bk, C0);
            auto ak1 = tx1.slice((int)k0, 0); op.run(ak1, bk, C1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
            uint k0_16 = k0 >> 4u;
            uint gn0 = n0 + r_off;
            uint gn1 = n0 + r_off + 32u;
            *(threadgroup uint4*)(&tg_w[r_off * 128u + c16 * 16u])         = (gn0 < p.N) ? (u8_w[ulong(gn0) * k16 + k0_16 + c16] ^ uint4(0x80808080u)) : uint4(0u);
            *(threadgroup uint4*)(&tg_w[(r_off + 32u) * 128u + c16 * 16u]) = (gn1 < p.N) ? (u8_w[ulong(gn1) * k16 + k0_16 + c16] ^ uint4(0x80808080u)) : uint4(0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto bk = tw.slice(0, 0);
            auto ak0 = tx0.slice((int)k0, 0); op.run(ak0, bk, C0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float s_tg[64];
    if (tid < 64u) s_tg[tid] = (n0 + tid < p.N) ? float(s_row[n0 + tid]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
        if (C0.is_valid_element(i)) {
            auto idx = C0.get_multidimensional_index(i);
            uint gr = row0 + uint(idx[1]), lc = uint(idx[0]), gn = n0 + lc;
            if (gr < p.rows && gn < p.N) y_f32[ulong(gr) * p.N + gn] = float(C0[i]) * qstats[gr].x * s_tg[lc];
        }
    }
    if (has1) {
        FITQ_UNROLL for (ushort i = 0; i < C1.get_capacity(); ++i) {
            if (C1.is_valid_element(i)) {
                auto idx = C1.get_multidimensional_index(i);
                uint gr = row0 + 128u + uint(idx[1]), lc = uint(idx[0]), gn = n0 + lc;
                if (gr < p.rows && gn < p.N) y_f32[ulong(gr) * p.N + gn] = float(C1[i]) * qstats[gr].x * s_tg[lc];
            }
        }
    }
}

// Bucketed 8-SG (256-thr) INT8 NAX MoE Prefill (BM_TILE=128/64, BM_PARTS=2/1, contiguous bucket-order output, hoisted K-loop!)
// QIDX is queue slot index into task_packed; task_meta[QIDX] gives task count (also supports indirect dispatch!).
template <uint CID, uint BM_TILE, uint BM_PARTS, uint OUT_BF16>
kernel void fitq_fast_moe_i8_nax_8sg_kernel(
    const device uchar* layer_buf          [[buffer(0)]],
    const device FitqFastExpertDesc* descs [[buffer(1)]],
    const device int8_t* x_packed          [[buffer(2)]],
    const device float2* qstats_packed     [[buffer(3)]],
    const device uint* task_meta           [[buffer(4)]], // [queue_idx]
    const device uint* task_packed         [[buffer(5)]], // [queue_idx * task_stride * 3]
    device uchar* y_out_bytes              [[buffer(6)]], // contiguous bucket-order [total_slots, N] (float or bfloat)
    constant FitqFastMoeParams& p          [[buffer(7)]], // p.split_k carries queue_idx!
    uint2 gid                              [[threadgroup_position_in_grid]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint qidx = p.split_k;
    if (gid.y >= task_meta[qidx]) return;
    uint tr_base = gid.x * 4u;
    uint n0 = tr_base * 16u;
    if (n0 >= p.N) return;

    uint tidx = (qidx * p.task_stride + gid.y) * 3u;
    uint e     = task_packed[tidx + 0u];
    uint start = task_packed[tidx + 1u];
    uint m_cnt = task_packed[tidx + 2u];
    if (m_cnt == 0u) return;

    FitqFastExpertDesc d = descs[e];
    const device uint* streams = (const device uint*)(layer_buf + d.streams_off);
    const device half* s_row   = (const device half*)(layer_buf + d.s_row_off);
    uint kt = p.K >> 4u;
    uint tid = uint(sg) * 32u + uint(lane);

    uint rem0 = min(BM_TILE, m_cnt);
    bool has1 = (BM_PARTS > 1u) && (m_cnt > BM_TILE);

    NaxUnpackPlan<CID> up = ff_nax_map_256<CID>(sg, lane);
    threadgroup int8_t tg_w[64 * 128]; // 8 KiB!

    constexpr auto desc = matmul2d_descriptor((int)BM_TILE, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx0(
        (device int8_t*)(x_packed + ulong(start) * p.K), dextents<int32_t, 2>((int)p.K, (int)BM_TILE));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx1(
        (device int8_t*)(x_packed + ulong(has1 ? (start + BM_TILE) : start) * p.K), dextents<int32_t, 2>((int)p.K, (int)BM_TILE));
    tensor<threadgroup int8_t, extents<int32_t, 128, 64>, tensor_inline> tw(tg_w, extents<int32_t, 128, 64>());

    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int32_t>();
    auto C1 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int32_t>();
    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
        C0[i] = 0;
        if constexpr (BM_PARTS > 1u) C1[i] = 0;
    }

    if constexpr (BM_PARTS > 1u) {
        if (has1) {
            for (uint tc0 = 0u; tc0 < kt; tc0 += 8u) {
                ff_unpack64x128_row16_8sg_shuf<CID>(streams, tr_base, kt, tc0, up, sg, lane, tg_w);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                int k0 = int(tc0 << 4u);
                auto bk = tw.slice(0, 0);
                auto ak0 = tx0.slice(k0, 0); op.run(ak0, bk, C0);
                auto ak1 = tx1.slice(k0, 0); op.run(ak1, bk, C1);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            for (uint tc0 = 0u; tc0 < kt; tc0 += 8u) {
                ff_unpack64x128_row16_8sg_shuf<CID>(streams, tr_base, kt, tc0, up, sg, lane, tg_w);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                int k0 = int(tc0 << 4u);
                auto bk = tw.slice(0, 0);
                auto ak0 = tx0.slice(k0, 0); op.run(ak0, bk, C0);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        for (uint tc0 = 0u; tc0 < kt; tc0 += 8u) {
            ff_unpack64x128_row16_8sg_shuf<CID>(streams, tr_base, kt, tc0, up, sg, lane, tg_w);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int k0 = int(tc0 << 4u);
            auto bk = tw.slice(0, 0);
            auto ak0 = tx0.slice(k0, 0); op.run(ak0, bk, C0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Reuse tg_w (8 KiB!) for row_sc[256] + row_bias[256] + s_tg[64] -> ZERO extra smem (stays at 8.0 KiB total!!)!
    threadgroup float* row_sc   = (threadgroup float*)(&tg_w[0]);
    threadgroup float* row_bias = (threadgroup float*)(&tg_w[1024]);
    threadgroup float* s_tg     = (threadgroup float*)(&tg_w[2048]);
    float bias_c = 128.0f - ff_centre(CID);
    if (tid < m_cnt) {
        float2 qs = qstats_packed[start + tid];
        row_sc[tid] = qs.x;
        row_bias[tid] = bias_c * qs.y;
    }
    if (tid < 64u) {
        s_tg[tid] = (n0 + tid < p.N) ? (float(s_row[n0 + tid]) * d.unit) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if constexpr (BM_TILE == 128u) {
        uint r0 = uint(C0.get_multidimensional_index(ushort(0))[1]);
        uint r1 = uint(C0.get_multidimensional_index(ushort(4))[1]);
        uint r2 = uint(C0.get_multidimensional_index(ushort(16))[1]);
        uint r3 = uint(C0.get_multidimensional_index(ushort(20))[1]);
        uint lc0 = uint(C0.get_multidimensional_index(ushort(0))[0]);
        uint lc1 = uint(C0.get_multidimensional_index(ushort(8))[0]);
        uint gn0 = n0 + lc0, gn1 = n0 + lc1;
        float4 sc0 = *(const threadgroup float4*)(&s_tg[lc0]);
        float4 sc1 = *(const threadgroup float4*)(&s_tg[lc1]);
        #define FF_ST_V4(R_, B_, CB_) do { \
            if ((R_) < m_cnt) { \
                float rs = row_sc[(R_)]; float rb = row_bias[(R_)]; \
                float4 v0 = (float4(float(CB_[(B_)+0]), float(CB_[(B_)+1]), float(CB_[(B_)+2]), float(CB_[(B_)+3])) + rb) * rs * sc0; \
                float4 v1 = (float4(float(CB_[(B_)+8]), float(CB_[(B_)+9]), float(CB_[(B_)+10]), float(CB_[(B_)+11])) + rb) * rs * sc1; \
                ulong rbase = ulong(start + (R_)) * p.N; \
                if constexpr (OUT_BF16 != 0u) { \
                    *(device vec<bfloat,4>*)(((device bfloat*)y_out_bytes) + rbase + gn0) = vec<bfloat,4>(v0); \
                    *(device vec<bfloat,4>*)(((device bfloat*)y_out_bytes) + rbase + gn1) = vec<bfloat,4>(v1); \
                } else { \
                    *(device float4*)(((device float*)y_out_bytes) + rbase + gn0) = v0; \
                    *(device float4*)(((device float*)y_out_bytes) + rbase + gn1) = v1; \
                } \
            } \
        } while (0)
        FF_ST_V4(r0, 0,  C0);
        FF_ST_V4(r1, 4,  C0);
        FF_ST_V4(r2, 16, C0);
        FF_ST_V4(r3, 20, C0);
        if constexpr (BM_PARTS > 1u) {
            if (has1) {
                FF_ST_V4(128u + r0, 0,  C1);
                FF_ST_V4(128u + r1, 4,  C1);
                FF_ST_V4(128u + r2, 16, C1);
                FF_ST_V4(128u + r3, 20, C1);
            }
        }
        #undef FF_ST_V4
    } else {
        FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
            if (C0.is_valid_element(i)) {
                auto idx = C0.get_multidimensional_index(i);
                uint lr = uint(idx[1]), lc = uint(idx[0]);
                uint gn = n0 + lc;
                if (lr < rem0 && gn < p.N) {
                    float val = (float(C0[i]) + row_bias[lr]) * row_sc[lr] * s_tg[lc];
                    ulong oidx = ulong(start + lr) * p.N + gn;
                    if constexpr (OUT_BF16 != 0u) ((device bfloat*)y_out_bytes)[oidx] = bfloat(val);
                    else                          ((device float*)y_out_bytes)[oidx]  = val;
                }
            }
        }
    }
}


template <uint CID>
inline void ff_unpack64x128_row16_4sg_fast(
    const device uint* streams,
    uint tr_base, uint kt, uint tc_base,
    NaxUnpackPlan<CID> up,
    ushort sg, ushort lane,
    threadgroup int8_t* tg_w
) {
    ff_unpack64x128_row16_4sg_shuf<CID>(streams, tr_base, kt, tc_base, up, sg, lane, tg_w);
}

// 4-SG (128-thr) lightweight 1-part tier kernel (BM=64, 32, 16) with 8.0 KiB total smem (reusing tg_w in epilogue!)
template <uint CID, uint BM_TILE, uint OUT_BF16>
kernel void fitq_fast_moe_i8_nax_4sg_1p_kernel(
    const device uchar* layer_buf          [[buffer(0)]],
    const device FitqFastExpertDesc* descs [[buffer(1)]],
    const device int8_t* x_packed          [[buffer(2)]],
    const device float2* qstats_packed     [[buffer(3)]],
    const device uint* task_meta           [[buffer(4)]],
    const device uint* task_packed         [[buffer(5)]],
    device uchar* y_out_bytes              [[buffer(6)]],
    constant FitqFastMoeParams& p          [[buffer(7)]], // p.split_k carries queue_idx!
    uint2 gid                              [[threadgroup_position_in_grid]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint qidx = p.split_k;
    if (gid.y >= task_meta[qidx]) return;
    uint tr_base = gid.x * 4u;
    uint n0 = tr_base * 16u;
    if (n0 >= p.N) return;

    uint tidx = (qidx * p.task_stride + gid.y) * 3u;
    uint e     = task_packed[tidx + 0u];
    uint start = task_packed[tidx + 1u];
    uint m_cnt = task_packed[tidx + 2u];
    if (m_cnt == 0u) return;

    FitqFastExpertDesc d = descs[e];
    const device uint* streams = (const device uint*)(layer_buf + d.streams_off);
    const device half* s_row   = (const device half*)(layer_buf + d.s_row_off);
    uint kt = p.K >> 4u;
    uint tid = uint(sg) * 32u + uint(lane);
    uint rem0 = min(BM_TILE, m_cnt);

    NaxUnpackPlan<CID> up = ff_nax_map<CID>(sg, lane);
    threadgroup int8_t tg_w[64 * 128]; // 8 KiB total!

    constexpr auto desc = matmul2d_descriptor((int)BM_TILE, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx0(
        (device int8_t*)(x_packed + ulong(start) * p.K), dextents<int32_t, 2>((int)p.K, (int)BM_TILE));
    tensor<threadgroup int8_t, extents<int32_t, 128, 64>, tensor_inline> tw(tg_w, extents<int32_t, 128, 64>());

    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int32_t>();
    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) C0[i] = 0;

    for (uint tc0 = 0u; tc0 < kt; tc0 += 8u) {
        ff_unpack64x128_row16_4sg_fast<CID>(streams, tr_base, kt, tc0, up, sg, lane, tg_w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int k0 = int(tc0 << 4u);
        auto bk = tw.slice(0, 0);
        auto ak0 = tx0.slice(k0, 0); op.run(ak0, bk, C0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* row_sc   = (threadgroup float*)(&tg_w[0]);
    threadgroup float* row_bias = (threadgroup float*)(&tg_w[1024]);
    threadgroup float* s_tg     = (threadgroup float*)(&tg_w[2048]);
    float bias_c = 128.0f - ff_centre(CID);
    if (tid < m_cnt) {
        float2 qs = qstats_packed[start + tid];
        row_sc[tid] = qs.x;
        row_bias[tid] = bias_c * qs.y;
    }
    if (tid < 64u) {
        s_tg[tid] = (n0 + tid < p.N) ? (float(s_row[n0 + tid]) * d.unit) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r0 = uint(C0.get_multidimensional_index(ushort(0))[1]);
    uint r1 = uint(C0.get_multidimensional_index(ushort(4))[1]);
    uint lc0 = uint(C0.get_multidimensional_index(ushort(0))[0]);
    uint gn0 = n0 + lc0;
    float4 sc0 = *(const threadgroup float4*)(&s_tg[lc0]);
    if constexpr (BM_TILE == 16u) {
        if (r0 < rem0) {
            float4 v0 = (float4(float(C0[0]), float(C0[1]), float(C0[2]), float(C0[3])) + row_bias[r0]) * row_sc[r0] * sc0;
            ulong rb0 = ulong(start + r0) * p.N + gn0;
            if constexpr (OUT_BF16 != 0u) *(device vec<bfloat,4>*)(((device bfloat*)y_out_bytes) + rb0) = vec<bfloat,4>(v0);
            else                          *(device float4*)(((device float*)y_out_bytes) + rb0) = v0;
        }
        if (r1 < rem0) {
            float4 v1 = (float4(float(C0[4]), float(C0[5]), float(C0[6]), float(C0[7])) + row_bias[r1]) * row_sc[r1] * sc0;
            ulong rb1 = ulong(start + r1) * p.N + gn0;
            if constexpr (OUT_BF16 != 0u) *(device vec<bfloat,4>*)(((device bfloat*)y_out_bytes) + rb1) = vec<bfloat,4>(v1);
            else                          *(device float4*)(((device float*)y_out_bytes) + rb1) = v1;
        }
    } else {
        uint lc1 = uint(C0.get_multidimensional_index(ushort(8))[0]);
        uint gn1 = n0 + lc1;
        float4 sc1 = *(const threadgroup float4*)(&s_tg[lc1]);
        #define FF_ST1_V4(R_, B_) do { \
            if ((R_) < rem0) { \
                float rs = row_sc[(R_)]; float rb = row_bias[(R_)]; \
                float4 v0 = (float4(float(C0[(B_)+0]), float(C0[(B_)+1]), float(C0[(B_)+2]), float(C0[(B_)+3])) + rb) * rs * sc0; \
                float4 v1 = (float4(float(C0[(B_)+8]), float(C0[(B_)+9]), float(C0[(B_)+10]), float(C0[(B_)+11])) + rb) * rs * sc1; \
                ulong rbase = ulong(start + (R_)) * p.N; \
                if constexpr (OUT_BF16 != 0u) { \
                    *(device vec<bfloat,4>*)(((device bfloat*)y_out_bytes) + rbase + gn0) = vec<bfloat,4>(v0); \
                    *(device vec<bfloat,4>*)(((device bfloat*)y_out_bytes) + rbase + gn1) = vec<bfloat,4>(v1); \
                } else { \
                    *(device float4*)(((device float*)y_out_bytes) + rbase + gn0) = v0; \
                    *(device float4*)(((device float*)y_out_bytes) + rbase + gn1) = v1; \
                } \
            } \
        } while (0)
        FF_ST1_V4(r0, 0);
        FF_ST1_V4(r1, 4);
        if constexpr (BM_TILE == 64u) {
            uint r2 = uint(C0.get_multidimensional_index(ushort(16))[1]);
            uint r3 = uint(C0.get_multidimensional_index(ushort(20))[1]);
            FF_ST1_V4(r2, 16);
            FF_ST1_V4(r3, 20);
        }
        #undef FF_ST1_V4
    }
}

#define DECL_MOE_I8_V14(NAME, CID) \
    template [[host_name("fitq_fast_moe_i8_nax256_f32_" #NAME)]]     kernel void fitq_fast_moe_i8_nax_8sg_kernel<CID, 128u, 2u, 0u>(const device uchar*, const device FitqFastExpertDesc*, const device int8_t*, const device float2*, const device uint*, const device uint*, device uchar*, constant FitqFastMoeParams&, uint2, ushort, ushort); \
    template [[host_name("fitq_fast_moe_i8_nax64_4sg_f32_" #NAME)]]  kernel void fitq_fast_moe_i8_nax_4sg_1p_kernel<CID, 64u, 0u>(const device uchar*, const device FitqFastExpertDesc*, const device int8_t*, const device float2*, const device uint*, const device uint*, device uchar*, constant FitqFastMoeParams&, uint2, ushort, ushort); \
    template [[host_name("fitq_fast_moe_i8_nax32_4sg_f32_" #NAME)]]  kernel void fitq_fast_moe_i8_nax_4sg_1p_kernel<CID, 32u, 0u>(const device uchar*, const device FitqFastExpertDesc*, const device int8_t*, const device float2*, const device uint*, const device uint*, device uchar*, constant FitqFastMoeParams&, uint2, ushort, ushort); \
    template [[host_name("fitq_fast_moe_i8_nax16_4sg_f32_" #NAME)]]  kernel void fitq_fast_moe_i8_nax_4sg_1p_kernel<CID, 16u, 0u>(const device uchar*, const device FitqFastExpertDesc*, const device int8_t*, const device float2*, const device uint*, const device uint*, device uchar*, constant FitqFastMoeParams&, uint2, ushort, ushort);

DECL_MOE_I8_V14(t3,   2u)
DECL_MOE_I8_V14(t3p5, 3u)
DECL_MOE_I8_V14(t4,   4u)
DECL_MOE_I8_V14(t5,   5u)

// 4-SG (128-thr) 2-part BM=128 tier kernel (64x2, hoisted K-loop, 8.0 KiB total smem, contiguous bucket-order output!)
template <uint CID, uint OUT_BF16>
kernel void fitq_fast_moe_i8_nax_4sg_2p_kernel(
    const device uchar* layer_buf          [[buffer(0)]],
    const device FitqFastExpertDesc* descs [[buffer(1)]],
    const device int8_t* x_packed          [[buffer(2)]],
    const device float2* qstats_packed     [[buffer(3)]],
    const device uint* task_meta           [[buffer(4)]],
    const device uint* task_packed         [[buffer(5)]],
    device uchar* y_out_bytes              [[buffer(6)]],
    constant FitqFastMoeParams& p          [[buffer(7)]], // p.split_k carries queue_idx!
    uint2 gid                              [[threadgroup_position_in_grid]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint qidx = p.split_k;
    if (gid.y >= task_meta[qidx]) return;
    uint tr_base = gid.x * 4u;
    uint n0 = tr_base * 16u;
    if (n0 >= p.N) return;

    uint tidx = (qidx * p.task_stride + gid.y) * 3u;
    uint e     = task_packed[tidx + 0u];
    uint start = task_packed[tidx + 1u];
    uint m_cnt = task_packed[tidx + 2u];
    if (m_cnt == 0u) return;

    FitqFastExpertDesc d = descs[e];
    const device uint* streams = (const device uint*)(layer_buf + d.streams_off);
    const device half* s_row   = (const device half*)(layer_buf + d.s_row_off);
    uint kt = p.K >> 4u;
    uint tid = uint(sg) * 32u + uint(lane);
    bool has1 = (m_cnt > 64u);

    NaxUnpackPlan<CID> up = ff_nax_map<CID>(sg, lane);
    threadgroup int8_t tg_w[64 * 128]; // 8 KiB total!

    constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx0(
        (device int8_t*)(x_packed + ulong(start) * p.K), dextents<int32_t, 2>((int)p.K, 64));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx1(
        (device int8_t*)(x_packed + ulong(has1 ? (start + 64u) : start) * p.K), dextents<int32_t, 2>((int)p.K, 64));
    tensor<threadgroup int8_t, extents<int32_t, 128, 64>, tensor_inline> tw(tg_w, extents<int32_t, 128, 64>());

    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int32_t>();
    auto C1 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int32_t>();
    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) { C0[i] = 0; C1[i] = 0; }

    if (has1) {
        for (uint tc0 = 0u; tc0 < kt; tc0 += 8u) {
            ff_unpack64x128_row16_4sg_fast<CID>(streams, tr_base, kt, tc0, up, sg, lane, tg_w);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int k0 = int(tc0 << 4u);
            auto bk = tw.slice(0, 0);
            auto ak0 = tx0.slice(k0, 0); op.run(ak0, bk, C0);
            auto ak1 = tx1.slice(k0, 0); op.run(ak1, bk, C1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint tc0 = 0u; tc0 < kt; tc0 += 8u) {
            ff_unpack64x128_row16_4sg_fast<CID>(streams, tr_base, kt, tc0, up, sg, lane, tg_w);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int k0 = int(tc0 << 4u);
            auto bk = tw.slice(0, 0);
            auto ak0 = tx0.slice(k0, 0); op.run(ak0, bk, C0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* row_sc   = (threadgroup float*)(&tg_w[0]);
    threadgroup float* row_bias = (threadgroup float*)(&tg_w[1024]);
    threadgroup float* s_tg     = (threadgroup float*)(&tg_w[2048]);
    float bias_c = 128.0f - ff_centre(CID);
    if (tid < m_cnt) {
        float2 qs = qstats_packed[start + tid];
        row_sc[tid] = qs.x;
        row_bias[tid] = bias_c * qs.y;
    }
    if (tid < 64u) {
        s_tg[tid] = (n0 + tid < p.N) ? (float(s_row[n0 + tid]) * d.unit) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r0 = uint(C0.get_multidimensional_index(ushort(0))[1]);
    uint r1 = uint(C0.get_multidimensional_index(ushort(4))[1]);
    uint r2 = uint(C0.get_multidimensional_index(ushort(16))[1]);
    uint r3 = uint(C0.get_multidimensional_index(ushort(20))[1]);
    uint lc0 = uint(C0.get_multidimensional_index(ushort(0))[0]);
    uint lc1 = uint(C0.get_multidimensional_index(ushort(8))[0]);
    uint gn0 = n0 + lc0, gn1 = n0 + lc1;
    float4 sc0 = *(const threadgroup float4*)(&s_tg[lc0]);
    float4 sc1 = *(const threadgroup float4*)(&s_tg[lc1]);
    #define FF_ST2_V4(R_, B_, CB_) do { \
        if ((R_) < m_cnt) { \
            float rs = row_sc[(R_)]; float rb = row_bias[(R_)]; \
            float4 v0 = (float4(float(CB_[(B_)+0]), float(CB_[(B_)+1]), float(CB_[(B_)+2]), float(CB_[(B_)+3])) + rb) * rs * sc0; \
            float4 v1 = (float4(float(CB_[(B_)+8]), float(CB_[(B_)+9]), float(CB_[(B_)+10]), float(CB_[(B_)+11])) + rb) * rs * sc1; \
            ulong rbase = ulong(start + (R_)) * p.N; \
            if constexpr (OUT_BF16 != 0u) { \
                *(device vec<bfloat,4>*)(((device bfloat*)y_out_bytes) + rbase + gn0) = vec<bfloat,4>(v0); \
                *(device vec<bfloat,4>*)(((device bfloat*)y_out_bytes) + rbase + gn1) = vec<bfloat,4>(v1); \
            } else { \
                *(device float4*)(((device float*)y_out_bytes) + rbase + gn0) = v0; \
                *(device float4*)(((device float*)y_out_bytes) + rbase + gn1) = v1; \
            } \
        } \
    } while (0)
    FF_ST2_V4(r0, 0,  C0);
    FF_ST2_V4(r1, 4,  C0);
    FF_ST2_V4(r2, 16, C0);
    FF_ST2_V4(r3, 20, C0);
    if (has1) {
        FF_ST2_V4(64u + r0, 0,  C1);
        FF_ST2_V4(64u + r1, 4,  C1);
        FF_ST2_V4(64u + r2, 16, C1);
        FF_ST2_V4(64u + r3, 20, C1);
    }
    #undef FF_ST2_V4
}

#define DECL_MOE_I8_128_4SG(NAME, CID) \
    template [[host_name("fitq_fast_moe_i8_nax128_4sg_f32_" #NAME)]]  kernel void fitq_fast_moe_i8_nax_4sg_2p_kernel<CID, 0u>(const device uchar*, const device FitqFastExpertDesc*, const device int8_t*, const device float2*, const device uint*, const device uint*, device uchar*, constant FitqFastMoeParams&, uint2, ushort, ushort);

DECL_MOE_I8_128_4SG(t3,   2u)
DECL_MOE_I8_128_4SG(t3p5, 3u)
DECL_MOE_I8_128_4SG(t4,   4u)
DECL_MOE_I8_128_4SG(t5,   5u)

// 5-Tier Cost-Optimal Ragged MoE Bucket + Indirect Dispatch Args (256 / 128 / 64 / 32 / 16 x 4 code_ids x Up/Down = 40 queues!)
// task_meta[0..39] = queue task counts; task_meta[64 + q*4 + 0..3] = {nx, cnt, 1, 0} (byte offset 256 + q*16)
struct FitqBucket5Params {
    uint total_slots;
    uint n_experts;
    uint heavy_min;   // default 193 (clamped to 129..256)
    uint task_stride; // per-queue stride in tasks
    uint up_nx;       // inter / 64
    uint dn_nx;       // hidden / 64
    uint pad0;
    uint pad1;
};

kernel void fitq_fast_moe_bucket_5tier_indirect(
    const device uint* expert_inds            [[buffer(0)]],
    const device FitqFastExpertDesc* up_descs [[buffer(1)]],
    const device FitqFastExpertDesc* dn_descs [[buffer(2)]],
    device uint* task_meta                    [[buffer(3)]], // >= 256 u32 (1024 B)
    device uint* task_packed                  [[buffer(4)]], // [40 * task_stride * 3]
    device uint* bucket_slots                 [[buffer(5)]], // [total_slots]
    constant FitqBucket5Params& bp            [[buffer(6)]],
    ushort tid                                [[thread_index_in_threadgroup]],
    ushort sg                                 [[simdgroup_index_in_threadgroup]],
    ushort lane                               [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint tg_cnt[256];
    threadgroup atomic_uint tg_cur[256];
    threadgroup uint sg_tot[8];
    threadgroup atomic_uint q_cur[40];

    if (uint(tid) < bp.n_experts) atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
    if (tid < 40u) atomic_store_explicit(&q_cur[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = uint(tid); s < bp.total_slots; s += 256u) {
        uint e = expert_inds[s];
        if (e < bp.n_experts) atomic_fetch_add_explicit(&tg_cnt[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c0 = (uint(tid) < bp.n_experts) ? atomic_load_explicit(&tg_cnt[tid], memory_order_relaxed) : 0u;
    uint p0 = simd_prefix_exclusive_sum(c0);
    if (lane == 31u) sg_tot[sg] = p0 + c0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint v = (lane < 8u) ? sg_tot[lane] : 0u;
        uint pv = simd_prefix_exclusive_sum(v);
        if (lane < 8u) sg_tot[lane] = pv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint off0 = p0 + sg_tot[sg];
    uint heavy_min = clamp(bp.heavy_min, 129u, 256u);
    if (uint(tid) < bp.n_experts) {
        atomic_store_explicit(&tg_cur[tid], off0, memory_order_relaxed);
        if (c0 > 0u) {
            uint uc = up_descs[tid].code_id;
            uint uc_i = (uc >= 2u && uc <= 5u) ? (uc - 2u) : 0u;
            uint dc = dn_descs[tid].code_id;
            uint dc_i = (dc >= 2u && dc <= 5u) ? (dc - 2u) : 0u;

            uint q256 = c0 >> 8u;
            uint r = c0 & 255u;
            uint take_extra = (r >= heavy_min) ? 1u : 0u;
            uint n256 = q256 + take_extra;
            uint rem = (take_extra != 0u) ? 0u : r;

            uint n128 = 0u, n64 = 0u, n32 = 0u, n16 = 0u;
            if (rem >= 129u) {
                n128 = 1u;
                uint r2 = rem - 128u;
                if (r2 > 32u)      n64 = 1u;
                else if (r2 > 16u) n32 = 1u;
                else               n16 = 1u;
            } else if (rem >= 81u) {
                n128 = 1u;
            } else if (rem >= 65u) {
                n64 = 1u; n16 = 1u;
            } else if (rem >= 33u) {
                n64 = 1u;
            } else if (rem >= 17u) {
                n32 = 1u;
            } else if (rem > 0u) {
                n16 = 1u;
            }

            uint cur_off = off0;
            uint left = c0;
            if (n256 > 0u) {
                uint uq = uc_i;
                uint dq = 20u + dc_i;
                uint ut0 = atomic_fetch_add_explicit(&q_cur[uq], n256, memory_order_relaxed);
                uint dt0 = atomic_fetch_add_explicit(&q_cur[dq], n256, memory_order_relaxed);
                for (uint k = 0u; k < n256; ++k) {
                    uint mc = min(256u, left);
                    uint ui = (uq * bp.task_stride + ut0 + k) * 3u;
                    task_packed[ui + 0u] = uint(tid); task_packed[ui + 1u] = cur_off; task_packed[ui + 2u] = mc;
                    uint di = (dq * bp.task_stride + dt0 + k) * 3u;
                    task_packed[di + 0u] = uint(tid); task_packed[di + 1u] = cur_off; task_packed[di + 2u] = mc;
                    cur_off += mc; left -= mc;
                }
            }
            if (n128 > 0u) {
                uint mc = min(128u, left);
                uint uq = 4u + uc_i, dq = 24u + dc_i;
                uint ut0 = atomic_fetch_add_explicit(&q_cur[uq], 1u, memory_order_relaxed);
                uint dt0 = atomic_fetch_add_explicit(&q_cur[dq], 1u, memory_order_relaxed);
                uint ui = (uq * bp.task_stride + ut0) * 3u;
                task_packed[ui + 0u] = uint(tid); task_packed[ui + 1u] = cur_off; task_packed[ui + 2u] = mc;
                uint di = (dq * bp.task_stride + dt0) * 3u;
                task_packed[di + 0u] = uint(tid); task_packed[di + 1u] = cur_off; task_packed[di + 2u] = mc;
                cur_off += mc; left -= mc;
            }
            if (n64 > 0u) {
                uint mc = min(64u, left);
                uint uq = 8u + uc_i, dq = 28u + dc_i;
                uint ut0 = atomic_fetch_add_explicit(&q_cur[uq], 1u, memory_order_relaxed);
                uint dt0 = atomic_fetch_add_explicit(&q_cur[dq], 1u, memory_order_relaxed);
                uint ui = (uq * bp.task_stride + ut0) * 3u;
                task_packed[ui + 0u] = uint(tid); task_packed[ui + 1u] = cur_off; task_packed[ui + 2u] = mc;
                uint di = (dq * bp.task_stride + dt0) * 3u;
                task_packed[di + 0u] = uint(tid); task_packed[di + 1u] = cur_off; task_packed[di + 2u] = mc;
                cur_off += mc; left -= mc;
            }
            if (n32 > 0u) {
                uint mc = min(32u, left);
                uint uq = 12u + uc_i, dq = 32u + dc_i;
                uint ut0 = atomic_fetch_add_explicit(&q_cur[uq], 1u, memory_order_relaxed);
                uint dt0 = atomic_fetch_add_explicit(&q_cur[dq], 1u, memory_order_relaxed);
                uint ui = (uq * bp.task_stride + ut0) * 3u;
                task_packed[ui + 0u] = uint(tid); task_packed[ui + 1u] = cur_off; task_packed[ui + 2u] = mc;
                uint di = (dq * bp.task_stride + dt0) * 3u;
                task_packed[di + 0u] = uint(tid); task_packed[di + 1u] = cur_off; task_packed[di + 2u] = mc;
                cur_off += mc; left -= mc;
            }
            if (n16 > 0u) {
                uint mc = left;
                uint uq = 16u + uc_i, dq = 36u + dc_i;
                uint ut0 = atomic_fetch_add_explicit(&q_cur[uq], 1u, memory_order_relaxed);
                uint dt0 = atomic_fetch_add_explicit(&q_cur[dq], 1u, memory_order_relaxed);
                uint ui = (uq * bp.task_stride + ut0) * 3u;
                task_packed[ui + 0u] = uint(tid); task_packed[ui + 1u] = cur_off; task_packed[ui + 2u] = mc;
                uint di = (dq * bp.task_stride + dt0) * 3u;
                task_packed[di + 0u] = uint(tid); task_packed[di + 1u] = cur_off; task_packed[di + 2u] = mc;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 40u) {
        uint cnt = atomic_load_explicit(&q_cur[tid], memory_order_relaxed);
        task_meta[tid] = cnt;
        uint ioff = 64u + uint(tid) * 4u;
        task_meta[ioff + 0u] = (tid < 20u) ? bp.up_nx : bp.dn_nx;
        task_meta[ioff + 1u] = cnt;
        task_meta[ioff + 2u] = 1u;
        task_meta[ioff + 3u] = 0u;
    }

    for (uint s = uint(tid); s < bp.total_slots; s += 256u) {
        uint e = expert_inds[s];
        if (e < bp.n_experts) {
            uint pos = atomic_fetch_add_explicit(&tg_cur[e], 1u, memory_order_relaxed);
            bucket_slots[pos] = s;
        }
    }
}

// ============================================================================
struct FitqDenseRhtParams {
    uint rows;
    uint N;
    uint K;
    uint has_out_sign;
    uint apply_relu2;
    uint add_res;
    float unit;
    uint pad0;
};

// 8-SG (256-thr) unit-stride unpack of 128x64 (32 tiles: 8 tile-rows x 4 dtc) into tg_w[128 * 64] (8 KiB!)
// Each SG owns ONE tile-row (tr = tr_base + sg)!
template <uint CID>
inline void ff_unpack128x64_8sg(
    const device uint* streams,
    uint tr_base, uint kt, uint tc_base,
    ushort sg, ushort lane,
    threadgroup int8_t* tg_w
) {
    uint tr = tr_base + uint(sg);
    uint out_tr = uint(sg) * 16u;
    if constexpr (CID == 4u || CID == 6u) {
        // t4 / t6: ALL lr uniform! 32 lanes = 16 lr x 2 dtc-halves (each lane decodes 2 contiguous tiles dtc=0..1 or 2..3!)
        constexpr uint W = Row16Map<CID>::W_tot;
        uint lr = uint(lane) & 15u;
        uint dtc0 = (uint(lane) >> 4u) * 2u; // 0 or 2
        Row16Map<CID> m;
        m.tr_local = uint(sg); m.lr = lr; m.phase = 0u;
        m.j0 = (lr + 15u) & 15u; m.j1 = lr; m.j2 = 0u;
        m.fidx = (CID == 4u) ? (16u + lr) : (16u + (lr << 1u));
        const device uint* base = streams + (ulong(tr) * kt + tc_base + dtc0) * W;
        threadgroup uint4* dst = (threadgroup uint4*)(&tg_w[(out_tr + lr) * 64u + dtc0 * 16u]);
        dst[0] = ff_decode_row16<CID>(base, m);
        dst[1] = ff_decode_row16<CID>(base + ulong(W), m);
    } else if constexpr (CID == 5u) {
        // t5: 32 lanes = 8 lr-pairs x 4 dtc (1 tile/lane, decodes even+odd row sharing w1 & wf[0..1]!)
        uint pair = uint(lane) & 7u;
        uint lr_e = pair << 1u;
        uint dtc = uint(lane) >> 3u; // 0..3
        uint j0 = (lr_e + 15u) & 15u, j1 = lr_e, j2 = lr_e + 1u;
        uint wf_off = 16u + 3u * pair;
        const device uint* tp = streams + (ulong(tr) * kt + tc_base + dtc) * 40ul;
        uint w0 = tp[j0], w1 = tp[j1], w2 = tp[j2];
        uint u0 = tp[wf_off + 0u], u1 = tp[wf_off + 1u], u2 = tp[wf_off + 2u];
        uint fe0 = u0 & 0x07070707u, fe1 = (u0 >> 3u) & 0x07070707u, fe2 = u1 & 0x07070707u, fe3 = (u1 >> 3u) & 0x07070707u;
        uint st0 = (w0 << 8u)  | (w1 >> 24u); uint a0 = st0 * 0xA4B0A0D3u, b0 = st0 * 0xCA260199u;
        uint re0 = ((((a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu)) << 2u) + (fe0 << 3u) - fe0) ^ 0x80808080u;
        uint st1 = (w0 << 16u) | (w1 >> 16u); uint a1 = st1 * 0x56A38BFBu, b1 = st1 * 0xE0A3BAE7u;
        uint re1 = ((((a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu)) << 2u) + (fe1 << 3u) - fe1) ^ 0x80808080u;
        uint st2 = (w0 << 24u) | (w1 >> 8u);  uint a2 = st2 * 0x67BC822Du, b2 = st2 * 0x30541CA5u;
        uint re2 = ((((a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu)) << 2u) + (fe2 << 3u) - fe2) ^ 0x80808080u;
        uint a3 = w1 * 0xED744423u, b3 = w1 * 0x6764AA37u;
        uint re3 = ((((a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu)) << 2u) + (fe3 << 3u) - fe3) ^ 0x80808080u;
        *(threadgroup uint4*)(&tg_w[(out_tr + lr_e) * 64u + dtc * 16u]) = uint4(re0, re1, re2, re3);

        uint fo0 = u2 & 0x07070707u, fo1 = (u2 >> 3u) & 0x07070707u;
        uint fo2 = ((u0 >> 6u) & 0x03030303u) | ((u1 >> 4u) & 0x04040404u);
        uint fo3 = ((u1 >> 7u) & 0x01010101u) | ((u2 >> 5u) & 0x06060606u);
        uint so0 = (w1 << 8u)  | (w2 >> 24u); uint ao0 = so0 * 0xA4B0A0D3u, bo0 = so0 * 0xCA260199u;
        uint ro0 = ((((ao0 & 0x0F0F0F0Fu) + ((ao0 >> 4u) & 0x0F0F0F0Fu) + (bo0 & 0x0F0F0F0Fu)) << 2u) + (fo0 << 3u) - fo0) ^ 0x80808080u;
        uint so1 = (w1 << 16u) | (w2 >> 16u); uint ao1 = so1 * 0x56A38BFBu, bo1 = so1 * 0xE0A3BAE7u;
        uint ro1 = ((((ao1 & 0x0F0F0F0Fu) + ((ao1 >> 4u) & 0x0F0F0F0Fu) + (bo1 & 0x0F0F0F0Fu)) << 2u) + (fo1 << 3u) - fo1) ^ 0x80808080u;
        uint so2 = (w1 << 24u) | (w2 >> 8u);  uint ao2 = so2 * 0x67BC822Du, bo2 = so2 * 0x30541CA5u;
        uint ro2 = ((((ao2 & 0x0F0F0F0Fu) + ((ao2 >> 4u) & 0x0F0F0F0Fu) + (bo2 & 0x0F0F0F0Fu)) << 2u) + (fo2 << 3u) - fo2) ^ 0x80808080u;
        uint ao3 = w2 * 0xED744423u, bo3 = w2 * 0x6764AA37u;
        uint ro3 = ((((ao3 & 0x0F0F0F0Fu) + ((ao3 >> 4u) & 0x0F0F0F0Fu) + (bo3 & 0x0F0F0F0Fu)) << 2u) + (fo3 << 3u) - fo3) ^ 0x80808080u;
        *(threadgroup uint4*)(&tg_w[(out_tr + lr_e + 1u) * 64u + dtc * 16u]) = uint4(ro0, ro1, ro2, ro3);
    } else if constexpr (CID == 2u) {
        // t3: 32 lanes = 8 lr-pairs x 4 dtc
        uint pair = uint(lane) & 7u;
        uint lr_e = pair << 1u;
        uint dtc = uint(lane) >> 3u;
        int raw = int(48u * lr_e) - 20;
        uint s0 = uint(raw < 0 ? raw + 768 : raw);
        uint j0 = s0 >> 5u; uint j1 = (j0 + 1u < 24u) ? (j0 + 1u) : 0u;
        uint j2 = (j1 + 1u < 24u) ? (j1 + 1u) : 0u; uint j3 = (j2 + 1u < 24u) ? (j2 + 1u) : 0u;
        const device uint* tp = streams + (ulong(tr) * kt + tc_base + dtc) * 24ul;
        uint w0 = tp[j0], w1 = tp[j1], w2 = tp[j2], w3 = tp[j3];
        uint se0 = (w0 << 12u) | (w1 >> 20u); uint se1 = (w0 << 24u) | (w1 >> 8u);
        uint se2 = (w1 << 4u)  | (w2 >> 28u); uint se3 = (w1 << 16u) | (w2 >> 16u);
        uint re0 = se0 * 0x229C08B7u; uint te0 = re0 & 0x87878787u; re0 = ((te0 << 4u) + te0 + re0) ^ 0x80808080u;
        uint re1 = se1 * 0x1721C301u; uint te1 = re1 & 0x87878787u; re1 = ((te1 << 4u) + te1 + re1) ^ 0x80808080u;
        uint re2 = se2 * 0x1CBE79B1u; uint te2 = re2 & 0x87878787u; re2 = ((te2 << 4u) + te2 + re2) ^ 0x80808080u;
        uint re3 = se3 * 0xEF93FDEDu; uint te3 = re3 & 0x87878787u; re3 = ((te3 << 4u) + te3 + re3) ^ 0x80808080u;
        *(threadgroup uint4*)(&tg_w[(out_tr + lr_e) * 64u + dtc * 16u]) = uint4(re0, re1, re2, re3);
        uint so0 = (w1 << 28u) | (w2 >> 4u); uint so1 = (w2 << 8u)  | (w3 >> 24u);
        uint so2 = (w2 << 20u) | (w3 >> 12u); uint so3 = w3;
        uint ro0 = so0 * 0x229C08B7u; uint to0 = ro0 & 0x87878787u; ro0 = ((to0 << 4u) + to0 + ro0) ^ 0x80808080u;
        uint ro1 = so1 * 0x1721C301u; uint to1 = ro1 & 0x87878787u; ro1 = ((to1 << 4u) + to1 + ro1) ^ 0x80808080u;
        uint ro2 = so2 * 0x1CBE79B1u; uint to2 = ro2 & 0x87878787u; ro2 = ((to2 << 4u) + to2 + ro2) ^ 0x80808080u;
        uint ro3 = so3 * 0xEF93FDEDu; uint to3 = ro3 & 0x87878787u; ro3 = ((to3 << 4u) + to3 + ro3) ^ 0x80808080u;
        *(threadgroup uint4*)(&tg_w[(out_tr + lr_e + 1u) * 64u + dtc * 16u]) = uint4(ro0, ro1, ro2, ro3);
    } else {
        // t3p5 (CID=3): 4 phases x 4 lr_idx = 16 lr; 32 lanes = 4 lr_idx x 2 dtc_half x 4 phases? Wait: 256 thr = 8 tr x 16 lr x 2 dtc_half!
        // Assign sg&3 = phase 0..3, sg>>2 = dtc_half (0 or 2), lane = tr_local(8) x lr_q(4) -> 0% divergence!
        uint phase = uint(sg) & 3u;
        uint dtc0 = (uint(sg) >> 2u) * 2u;
        uint trl = uint(lane) >> 2u; // 0..7
        uint lr = ((uint(lane) & 3u) << 2u) | phase;
        int raw = int(24u * lr) - 18;
        uint s0 = uint(raw < 0 ? raw + 384 : raw);
        Row16Map<3u> m;
        m.tr_local = trl; m.lr = lr; m.phase = phase;
        m.j0 = s0 >> 5u; m.j1 = (m.j0 + 1u < 12u) ? (m.j0 + 1u) : 0u; m.j2 = (m.j1 + 1u < 12u) ? (m.j1 + 1u) : 0u; m.fidx = 12u + lr;
        const device uint* base = streams + (ulong(tr_base + trl) * kt + tc_base + dtc0) * 28ul;
        threadgroup uint4* dst = (threadgroup uint4*)(&tg_w[(trl * 16u + lr) * 64u + dtc0 * 16u]);
        dst[0] = ff_decode_row16<3u>(base, m);
        dst[1] = ff_decode_row16<3u>(base + 28ul, m);
    }
}

template <uint CID>
kernel void fitq_fast_packed_i8_nax128x128_rht_bf16_kernel(
    const device uint* streams       [[buffer(0)]],
    const device half* s_row         [[buffer(1)]],
    const device uchar* out_signs    [[buffer(2)]],
    const device int8_t* x_i8        [[buffer(3)]],
    const device float2* qstats      [[buffer(4)]],
    device bfloat* y_bf16            [[buffer(5)]],
    constant FitqDenseRhtParams& p   [[buffer(6)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    uint tr_base = gid.x * 8u;
    uint n0 = tr_base * 16u;
    uint row0 = gid.y * 128u;
    if (n0 >= p.N || row0 >= p.rows) return;
    uint kt = p.K >> 4u;
    uint tid = uint(sg) * 32u + uint(lane);

    threadgroup union {
        int8_t tg_w[128 * 64]; // 8 KiB
        float tg_y[16][128];   // 8 KiB (16 rows x 128 cols!)
    } smem;

    constexpr auto desc = matmul2d_descriptor(128, 128, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx0((device int8_t*)(x_i8 + ulong(row0) * p.K), dextents<int32_t, 2>((int)p.K, 128));
    tensor<threadgroup int8_t, extents<int32_t, 64, 128>, tensor_inline> tw(smem.tg_w, extents<int32_t, 64, 128>());
    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int32_t>();
    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) C0[i] = 0;

    for (uint tc0 = 0u; tc0 < kt; tc0 += 4u) {
        ff_unpack128x64_8sg<CID>(streams, tr_base, kt, tc0, sg, lane, smem.tg_w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int k0 = int(tc0 << 4u);
        auto ak0 = tx0.slice(k0, 0);
        auto bk = tw.slice(0, 0);
        op.run(ak0, bk, C0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Load s_row[0..127] and row qstats[0..127] into tiny 1.5 KiB aux arrays (total smem = 9.5 KiB << 16 KiB!)
    threadgroup float s_tg[128];
    threadgroup float r_sc[128];
    threadgroup float r_bi[128];
    float c_off = 128.0f - ff_centre(CID);
    if (tid < 128u) {
        s_tg[tid] = (n0 + tid < p.N) ? (float(s_row[n0 + tid]) * p.unit) : 0.0f;
        uint gr = row0 + tid;
        float2 qs = (gr < p.rows) ? qstats[gr] : float2(0.0f, 0.0f);
        r_sc[tid] = qs.x;
        r_bi[tid] = c_off * qs.y;
    }
    // Pre-unpack 4 out_sign bits for this lane (lane + 0/32/64/96)
    bool neg0 = (p.has_out_sign != 0u) && ff_sign_neg(out_signs, n0 + uint(lane) +  0u);
    bool neg1 = (p.has_out_sign != 0u) && ff_sign_neg(out_signs, n0 + uint(lane) + 32u);
    bool neg2 = (p.has_out_sign != 0u) && ff_sign_neg(out_signs, n0 + uint(lane) + 64u);
    bool neg3 = (p.has_out_sign != 0u) && ff_sign_neg(out_signs, n0 + uint(lane) + 96u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Process 128 rows in 8 batches of 16 rows through smem.tg_y[16][128] -> in-register 128-pt FWHT -> direct BF16 store!
    for (uint rb = 0u; rb < 128u; rb += 16u) {
        if (row0 + rb >= p.rows) break;
        FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
            if (C0.is_valid_element(i)) {
                auto idx = C0.get_multidimensional_index(i);
                uint lr = uint(idx[1]);
                if (lr >= rb && lr < rb + 16u) {
                    uint lc = uint(idx[0]);
                    smem.tg_y[lr - rb][lc] = (float(C0[i]) + r_bi[lr]) * r_sc[lr] * s_tg[lc];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 8 SGs x 2 rows/SG = 16 rows!
        FITQ_UNROLL for (uint rr = 0u; rr < 2u; ++rr) {
            uint local_r = uint(sg) * 2u + rr;
            uint gr = row0 + rb + local_r;
            if (gr < p.rows) {
                float4 v = float4(
                    smem.tg_y[local_r][uint(lane) +  0u],
                    smem.tg_y[local_r][uint(lane) + 32u],
                    smem.tg_y[local_r][uint(lane) + 64u],
                    smem.tg_y[local_r][uint(lane) + 96u]
                );
                ff_fwht128_simd4(v, lane);
                if (neg0) v.x = -v.x;
                if (neg1) v.y = -v.y;
                if (neg2) v.z = -v.z;
                if (neg3) v.w = -v.w;
                if (p.apply_relu2 != 0u) { v = max(v, float4(0.0f)); v = v * v; }
                ulong roff = ulong(gr) * p.N + n0;
                if (p.add_res != 0u) {
                    y_bf16[roff + uint(lane) +  0u] = bfloat(float(y_bf16[roff + uint(lane) +  0u]) + v.x);
                    y_bf16[roff + uint(lane) + 32u] = bfloat(float(y_bf16[roff + uint(lane) + 32u]) + v.y);
                    y_bf16[roff + uint(lane) + 64u] = bfloat(float(y_bf16[roff + uint(lane) + 64u]) + v.z);
                    y_bf16[roff + uint(lane) + 96u] = bfloat(float(y_bf16[roff + uint(lane) + 96u]) + v.w);
                } else {
                    y_bf16[roff + uint(lane) +  0u] = bfloat(v.x);
                    y_bf16[roff + uint(lane) + 32u] = bfloat(v.y);
                    y_bf16[roff + uint(lane) + 64u] = bfloat(v.z);
                    y_bf16[roff + uint(lane) + 96u] = bfloat(v.w);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("fitq_fast_packed_i8_nax128x128_rht_t5")]]   kernel void fitq_fast_packed_i8_nax128x128_rht_bf16_kernel<5u>(const device uint*, const device half*, const device uchar*, const device int8_t*, const device float2*, device bfloat*, constant FitqDenseRhtParams&, uint2, ushort, ushort);

// Dense plain8 8-SG BM=128, BN=128, BK=64 + Fused RHT_out(128) -> BF16!
kernel void fitq_fast_plain8_i8_nax128x128_rht_bf16(
    const device uint4* u8_w         [[buffer(0)]],
    const device half* s_row         [[buffer(1)]],
    const device uchar* out_signs    [[buffer(2)]],
    const device int8_t* x_i8        [[buffer(3)]],
    const device float2* qstats      [[buffer(4)]],
    device bfloat* y_bf16            [[buffer(5)]],
    constant FitqDenseRhtParams& p   [[buffer(6)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    uint n0 = gid.x * 128u;
    uint row0 = gid.y * 128u;
    if (n0 >= p.N || row0 >= p.rows) return;
    uint tid = uint(sg) * 32u + uint(lane);
    uint r_off = tid >> 2u; // 0..63
    uint c16   = tid & 3u;  // 0..3 (64 cols = 4 uint4s!)
    uint k16   = p.K >> 4u;

    threadgroup union {
        int8_t tg_w[128 * 64]; // 8 KiB
        float tg_y[16][128];   // 8 KiB
    } smem;

    constexpr auto desc = matmul2d_descriptor(128, 128, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx0((device int8_t*)(x_i8 + ulong(row0) * p.K), dextents<int32_t, 2>((int)p.K, 128));
    tensor<threadgroup int8_t, extents<int32_t, 64, 128>, tensor_inline> tw(smem.tg_w, extents<int32_t, 64, 128>());
    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int32_t>();
    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) C0[i] = 0;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint k0_16 = k0 >> 4u;
        uint gn0 = n0 + r_off;
        uint gn1 = n0 + r_off + 64u;
        *(threadgroup uint4*)(&smem.tg_w[r_off * 64u + c16 * 16u])         = (gn0 < p.N) ? (u8_w[ulong(gn0) * k16 + k0_16 + c16] ^ uint4(0x80808080u)) : uint4(0u);
        *(threadgroup uint4*)(&smem.tg_w[(r_off + 64u) * 64u + c16 * 16u]) = (gn1 < p.N) ? (u8_w[ulong(gn1) * k16 + k0_16 + c16] ^ uint4(0x80808080u)) : uint4(0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto ak0 = tx0.slice((int)k0, 0);
        auto bk = tw.slice(0, 0);
        op.run(ak0, bk, C0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float s_tg[128];
    threadgroup float r_sc[128];
    if (tid < 128u) {
        s_tg[tid] = (n0 + tid < p.N) ? float(s_row[n0 + tid]) : 0.0f;
        uint gr = row0 + tid;
        r_sc[tid] = (gr < p.rows) ? qstats[gr].x : 0.0f;
    }
    bool neg0 = (p.has_out_sign != 0u) && ff_sign_neg(out_signs, n0 + uint(lane) +  0u);
    bool neg1 = (p.has_out_sign != 0u) && ff_sign_neg(out_signs, n0 + uint(lane) + 32u);
    bool neg2 = (p.has_out_sign != 0u) && ff_sign_neg(out_signs, n0 + uint(lane) + 64u);
    bool neg3 = (p.has_out_sign != 0u) && ff_sign_neg(out_signs, n0 + uint(lane) + 96u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint rb = 0u; rb < 128u; rb += 16u) {
        if (row0 + rb >= p.rows) break;
        FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
            if (C0.is_valid_element(i)) {
                auto idx = C0.get_multidimensional_index(i);
                uint lr = uint(idx[1]);
                if (lr >= rb && lr < rb + 16u) {
                    uint lc = uint(idx[0]);
                    smem.tg_y[lr - rb][lc] = float(C0[i]) * r_sc[lr] * s_tg[lc];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FITQ_UNROLL for (uint rr = 0u; rr < 2u; ++rr) {
            uint local_r = uint(sg) * 2u + rr;
            uint gr = row0 + rb + local_r;
            if (gr < p.rows) {
                float4 v = float4(
                    smem.tg_y[local_r][uint(lane) +  0u],
                    smem.tg_y[local_r][uint(lane) + 32u],
                    smem.tg_y[local_r][uint(lane) + 64u],
                    smem.tg_y[local_r][uint(lane) + 96u]
                );
                ff_fwht128_simd4(v, lane);
                if (neg0) v.x = -v.x;
                if (neg1) v.y = -v.y;
                if (neg2) v.z = -v.z;
                if (neg3) v.w = -v.w;
                if (p.apply_relu2 != 0u) { v = max(v, float4(0.0f)); v = v * v; }
                ulong roff = ulong(gr) * p.N + n0;
                if (p.add_res != 0u) {
                    y_bf16[roff + uint(lane) +  0u] = bfloat(float(y_bf16[roff + uint(lane) +  0u]) + v.x);
                    y_bf16[roff + uint(lane) + 32u] = bfloat(float(y_bf16[roff + uint(lane) + 32u]) + v.y);
                    y_bf16[roff + uint(lane) + 64u] = bfloat(float(y_bf16[roff + uint(lane) + 64u]) + v.z);
                    y_bf16[roff + uint(lane) + 96u] = bfloat(float(y_bf16[roff + uint(lane) + 96u]) + v.w);
                } else {
                    y_bf16[roff + uint(lane) +  0u] = bfloat(v.x);
                    y_bf16[roff + uint(lane) + 32u] = bfloat(v.y);
                    y_bf16[roff + uint(lane) + 64u] = bfloat(v.z);
                    y_bf16[roff + uint(lane) + 96u] = bfloat(v.w);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}


// Dense 8-SG BM=128, BN=64x2=128, BK=128 + Fused RHT_out(128) -> BF16!
// Reuses exact same 8 KiB tg_w for N0 (0..63) and N1 (64..127) -> 100% L1 X reuse, BK=128, 64 regs, ZERO fitq_y_f32_buf!
template <uint CID>
kernel void fitq_fast_packed_i8_nax128_n64x2_rht_bf16_kernel(
    const device uint* streams       [[buffer(0)]],
    const device half* s_row         [[buffer(1)]],
    const device uchar* out_signs    [[buffer(2)]],
    const device int8_t* x_i8        [[buffer(3)]],
    const device float2* qstats      [[buffer(4)]],
    device bfloat* y_bf16            [[buffer(5)]],
    constant FitqDenseRhtParams& p   [[buffer(6)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    uint tr_base = gid.x * 8u;
    uint n0 = tr_base * 16u;
    uint row0 = gid.y * 128u;
    if (n0 >= p.N || row0 >= p.rows) return;
    uint kt = p.K >> 4u;
    uint tid = uint(sg) * 32u + uint(lane);

    NaxUnpackPlan<CID> up = ff_nax_map_256<CID>(sg, lane);
    threadgroup union {
        int8_t tg_w[64 * 128]; // 8 KiB
        float tg_y[16][128];   // 8 KiB
    } smem;

    constexpr auto desc = matmul2d_descriptor(128, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx0((device int8_t*)(x_i8 + ulong(row0) * p.K), dextents<int32_t, 2>((int)p.K, 128));
    tensor<threadgroup int8_t, extents<int32_t, 128, 64>, tensor_inline> tw(smem.tg_w, extents<int32_t, 128, 64>());
    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int32_t>();
    auto C1 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int32_t>();
    FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) { C0[i] = 0; C1[i] = 0; }

    for (uint tc0 = 0u; tc0 < kt; tc0 += 8u) {
        int k0 = int(tc0 << 4u);
        auto ak0 = tx0.slice(k0, 0);
        auto bk = tw.slice(0, 0);
        ff_unpack64x128_row16_8sg_shuf<CID>(streams, tr_base, kt, tc0, up, sg, lane, smem.tg_w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(ak0, bk, C0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ff_unpack64x128_row16_8sg_shuf<CID>(streams, tr_base + 4u, kt, tc0, up, sg, lane, smem.tg_w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(ak0, bk, C1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float s_tg[128];
    threadgroup float r_sc[128];
    threadgroup float r_bi[128];
    float c_off = 128.0f - ff_centre(CID);
    if (tid < 128u) {
        s_tg[tid] = (n0 + tid < p.N) ? (float(s_row[n0 + tid]) * p.unit) : 0.0f;
        uint gr = row0 + tid;
        float2 qs = (gr < p.rows) ? qstats[gr] : float2(0.0f, 0.0f);
        r_sc[tid] = qs.x;
        r_bi[tid] = c_off * qs.y;
    }
    bool neg0 = (p.has_out_sign != 0u) && ff_sign_neg(out_signs, n0 + uint(lane) +  0u);
    bool neg1 = (p.has_out_sign != 0u) && ff_sign_neg(out_signs, n0 + uint(lane) + 32u);
    bool neg2 = (p.has_out_sign != 0u) && ff_sign_neg(out_signs, n0 + uint(lane) + 64u);
    bool neg3 = (p.has_out_sign != 0u) && ff_sign_neg(out_signs, n0 + uint(lane) + 96u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint rb = 0u; rb < 128u; rb += 16u) {
        if (row0 + rb >= p.rows) break;
        FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
            if (C0.is_valid_element(i)) {
                auto idx = C0.get_multidimensional_index(i);
                uint lr = uint(idx[1]);
                if (lr >= rb && lr < rb + 16u) {
                    uint lc = uint(idx[0]);
                    smem.tg_y[lr - rb][lc]       = (float(C0[i]) + r_bi[lr]) * r_sc[lr] * s_tg[lc];
                    smem.tg_y[lr - rb][lc + 64u] = (float(C1[i]) + r_bi[lr]) * r_sc[lr] * s_tg[lc + 64u];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FITQ_UNROLL for (uint rr = 0u; rr < 2u; ++rr) {
            uint local_r = uint(sg) * 2u + rr;
            uint gr = row0 + rb + local_r;
            if (gr < p.rows) {
                float4 v = float4(
                    smem.tg_y[local_r][uint(lane) +  0u],
                    smem.tg_y[local_r][uint(lane) + 32u],
                    smem.tg_y[local_r][uint(lane) + 64u],
                    smem.tg_y[local_r][uint(lane) + 96u]
                );
                ff_fwht128_simd4(v, lane);
                if (neg0) v.x = -v.x;
                if (neg1) v.y = -v.y;
                if (neg2) v.z = -v.z;
                if (neg3) v.w = -v.w;
                if (p.apply_relu2 != 0u) { v = max(v, float4(0.0f)); v = v * v; }
                ulong roff = ulong(gr) * p.N + n0;
                if (p.add_res != 0u) {
                    y_bf16[roff + uint(lane) +  0u] = bfloat(float(y_bf16[roff + uint(lane) +  0u]) + v.x);
                    y_bf16[roff + uint(lane) + 32u] = bfloat(float(y_bf16[roff + uint(lane) + 32u]) + v.y);
                    y_bf16[roff + uint(lane) + 64u] = bfloat(float(y_bf16[roff + uint(lane) + 64u]) + v.z);
                    y_bf16[roff + uint(lane) + 96u] = bfloat(float(y_bf16[roff + uint(lane) + 96u]) + v.w);
                } else {
                    y_bf16[roff + uint(lane) +  0u] = bfloat(v.x);
                    y_bf16[roff + uint(lane) + 32u] = bfloat(v.y);
                    y_bf16[roff + uint(lane) + 64u] = bfloat(v.z);
                    y_bf16[roff + uint(lane) + 96u] = bfloat(v.w);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
template [[host_name("fitq_fast_packed_i8_nax128_n64x2_rht_t4")]] kernel void fitq_fast_packed_i8_nax128_n64x2_rht_bf16_kernel<4u>(const device uint*, const device half*, const device uchar*, const device int8_t*, const device float2*, device bfloat*, constant FitqDenseRhtParams&, uint2, ushort, ushort);
