// FITQ 1.0 v4 Shootout Probe:
// 1. plain8_mr_sk (Zero-barrier register-blocked Split-K for r=1..16) vs plain8_nax16_sk (literal 16)
// 2. packed_mr_sk (Zero-divergence Row16 multi-row Split-K) vs packed_nax16_sk (literal 16)
// 3. Apple M5 NAX INT8 x INT8 -> INT32 Prefill Rocket Booster (64x64x128, 64x128x128, 128x64x128)
//    for plain8, t6, and t3, plus accuracy verification on Gaussianized RHT_1024 inputs!

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define P3_UNROLL _Pragma("clang loop unroll(full)")

struct P3Params {
    uint rows;
    uint N;
    uint K;
    uint split_k;
    uint code_id;
    float unit;
    uint pad0;
    uint pad1;
};

inline float p3_centre(uint code_id) {
    if (code_id == 2u) return 32347.0f / 256.0f;
    if (code_id == 6u) return 28800.0f / 256.0f;
    return 128.0f;
}

inline uint4 p3_row16_t3(const device uint* tp, uint j0, uint j1, uint j2, bool is_odd) {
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
    uint r0 = st0 * 0x229C08B7u; r0 = ((r0 & 0x87878787u) * 0x11u + r0) ^ 0x80808080u;
    uint r1 = st1 * 0x1721C301u; r1 = ((r1 & 0x87878787u) * 0x11u + r1) ^ 0x80808080u;
    uint r2 = st2 * 0x1CBE79B1u; r2 = ((r2 & 0x87878787u) * 0x11u + r2) ^ 0x80808080u;
    uint r3 = st3 * 0xEF93FDEDu; r3 = ((r3 & 0x87878787u) * 0x11u + r3) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

inline uint4 p3_row16_t6(const device uint* tp, uint j0, uint j1, uint fidx) {
    uint w0 = tp[j0], w1 = tp[j1];
    uint2 fn = uint2(tp[fidx], tp[fidx + 1u]);
    uint st0 = (w0 << 8u) | (w1 >> 24u);
    uint a0 = st0 * 0xA4B0A0D3u, b0 = st0 * 0xCA260199u;
    uint c0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu);
    uint r0 = ((c0 << 2u) + (fn.x & 0x0F0F0F0Fu) * 3u) ^ 0x80808080u;

    uint st1 = (w0 << 16u) | (w1 >> 16u);
    uint a1 = st1 * 0x56A38BFBu, b1 = st1 * 0xE0A3BAE7u;
    uint c1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu);
    uint r1 = ((c1 << 2u) + ((fn.x >> 4u) & 0x0F0F0F0Fu) * 3u) ^ 0x80808080u;

    uint st2 = (w0 << 24u) | (w1 >> 8u);
    uint a2 = st2 * 0x67BC822Du, b2 = st2 * 0x30541CA5u;
    uint c2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu);
    uint r2 = ((c2 << 2u) + (fn.y & 0x0F0F0F0Fu) * 3u) ^ 0x80808080u;

    uint a3 = w1 * 0xED744423u, b3 = w1 * 0x6764AA37u;
    uint c3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu);
    uint r3 = ((c3 << 2u) + ((fn.y >> 4u) & 0x0F0F0F0Fu) * 3u) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

// ============================================================================
// 1. plain8 Zero-Barrier Register-Blocked Multi-Row Split-K (r = 1..16)
// Grid: (N / 4, split_k, 1), TG: (128, 1, 1) [4 SGs = 4 output rows]
// Each SG reads 512 consecutive weight bytes per step ONCE, dots ALL R rows!
// ============================================================================
template <uint R_BLK>
kernel void p3_plain8_mr_sk_kernel(
    const device uint4* u8_w      [[buffer(0)]],
    const device float4* x4       [[buffer(1)]], // [rows, K/4]
    device float* part            [[buffer(2)]], // [rows, split_k, N]
    constant P3Params& p          [[buffer(3)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    uint row = gid.x * 4u + uint(sg);
    uint kp = gid.y;
    if (row >= p.N || kp >= p.split_k) return;
    uint k16 = p.K >> 4u;
    uint c_chunk = k16 / p.split_k;
    uint c0 = kp * c_chunk;
    uint c1 = c0 + c_chunk;
    uint k4 = p.K >> 2u;
    const device uint4* wr = u8_w + ulong(row) * k16;

    float acc[R_BLK];
    P3_UNROLL for (uint r = 0u; r < R_BLK; ++r) acc[r] = 0.0f;

    for (uint c = c0 + uint(lane); c < c1; c += 32u) {
        uint4 wv = wr[c] ^ uint4(0x80808080u);
        float4 f0 = float4(as_type<char4>(wv.x));
        float4 f1 = float4(as_type<char4>(wv.y));
        float4 f2 = float4(as_type<char4>(wv.z));
        float4 f3 = float4(as_type<char4>(wv.w));
        uint x0 = c << 2u;
        P3_UNROLL for (uint r = 0u; r < R_BLK; ++r) {
            if (r < p.rows) {
                const device float4* xr = x4 + ulong(r) * k4 + x0;
                acc[r] += dot(f0, xr[0]) + dot(f1, xr[1]) + dot(f2, xr[2]) + dot(f3, xr[3]);
            }
        }
    }
    P3_UNROLL for (uint r = 0u; r < R_BLK; ++r) {
        if (r < p.rows) {
            float tot = simd_sum(acc[r]);
            if (lane == 0u) part[(ulong(r) * p.split_k + kp) * p.N + row] = tot;
        }
    }
}

template [[host_name("p3_plain8_mr_sk_r1")]]  kernel void p3_plain8_mr_sk_kernel<1u>(const device uint4*, const device float4*, device float*, constant P3Params&, uint2, ushort, ushort);
template [[host_name("p3_plain8_mr_sk_r4")]]  kernel void p3_plain8_mr_sk_kernel<4u>(const device uint4*, const device float4*, device float*, constant P3Params&, uint2, ushort, ushort);
template [[host_name("p3_plain8_mr_sk_r8")]]  kernel void p3_plain8_mr_sk_kernel<8u>(const device uint4*, const device float4*, device float*, constant P3Params&, uint2, ushort, ushort);
template [[host_name("p3_plain8_mr_sk_r9")]]  kernel void p3_plain8_mr_sk_kernel<9u>(const device uint4*, const device float4*, device float*, constant P3Params&, uint2, ushort, ushort);
template [[host_name("p3_plain8_mr_sk_r16")]] kernel void p3_plain8_mr_sk_kernel<16u>(const device uint4*, const device float4*, device float*, constant P3Params&, uint2, ushort, ushort);

// Also test direct BF16 lm_head for r=9 (no split-k, direct scale + BF16 write!)
template <uint R_BLK>
kernel void p3_plain8_lm_mr_kernel(
    const device uint4* u8_w      [[buffer(0)]],
    const device half* s_row      [[buffer(1)]],
    const device float4* x4       [[buffer(2)]],
    device bfloat* y_bf16         [[buffer(3)]],
    constant P3Params& p          [[buffer(4)]],
    uint gid                      [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    uint row = gid * 4u + uint(sg);
    if (row >= p.N) return;
    uint k16 = p.K >> 4u;
    uint k4 = p.K >> 2u;
    const device uint4* wr = u8_w + ulong(row) * k16;

    float acc[R_BLK];
    P3_UNROLL for (uint r = 0u; r < R_BLK; ++r) acc[r] = 0.0f;
    for (uint c = uint(lane); c < k16; c += 32u) {
        uint4 wv = wr[c] ^ uint4(0x80808080u);
        float4 f0 = float4(as_type<char4>(wv.x));
        float4 f1 = float4(as_type<char4>(wv.y));
        float4 f2 = float4(as_type<char4>(wv.z));
        float4 f3 = float4(as_type<char4>(wv.w));
        uint x0 = c << 2u;
        P3_UNROLL for (uint r = 0u; r < R_BLK; ++r) {
            if (r < p.rows) {
                const device float4* xr = x4 + ulong(r) * k4 + x0;
                acc[r] += dot(f0, xr[0]) + dot(f1, xr[1]) + dot(f2, xr[2]) + dot(f3, xr[3]);
            }
        }
    }
    float sr = float(s_row[row]);
    P3_UNROLL for (uint r = 0u; r < R_BLK; ++r) {
        if (r < p.rows) {
            float tot = simd_sum(acc[r]);
            if (lane == 0u) y_bf16[ulong(r) * p.N + row] = bfloat(tot * sr);
        }
    }
}
template [[host_name("p3_plain8_lm_r9")]] kernel void p3_plain8_lm_mr_kernel<9u>(const device uint4*, const device half*, const device float4*, device bfloat*, constant P3Params&, uint, ushort, ushort);

// plain8 NAX16 Split-K with LITERAL 16 dextents!
kernel void p3_plain8_nax16_sk_lit(
    const device uint4* u8_w      [[buffer(0)]],
    const device bfloat* x_bf16   [[buffer(1)]],
    device float* part            [[buffer(2)]],
    constant P3Params& p          [[buffer(3)]],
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
    P3_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) C0[i] = 0.0f;

    uint tid = uint(sg) * 32u + uint(lane);
    uint r_off = tid >> 3u;
    uint c16   = tid & 7u;
    uint k16   = p.K >> 4u;

    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
        uint k0_16 = k0 >> 4u;
        P3_UNROLL for (uint rr = 0u; rr < 64u; rr += 16u) {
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

    P3_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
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

// ============================================================================
// 2. Packed t6 Zero-Divergence Row16 Multi-Row Split-K vs Literal-16 NAX16_SK
// ============================================================================
template <uint R_BLK>
kernel void p3_packed_t6_mr_sk_kernel(
    const device uint* streams    [[buffer(0)]],
    const device float4* x4       [[buffer(1)]],
    device float* part            [[buffer(2)]],
    constant P3Params& p          [[buffer(3)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    uint tr_local = uint(sg) * 2u + (uint(lane) >> 4u);
    uint lr = uint(lane) & 15u;
    uint j0 = (lr + 15u) & 15u;
    uint j1 = lr;
    uint fidx = 16u + (lr << 1u);
    uint tr = gid.x * 8u + tr_local;
    uint kp = gid.y;
    if ((tr << 4u) >= p.N || kp >= p.split_k) return;
    uint kt = p.K >> 4u;
    uint chunk = kt / p.split_k;
    uint tc0 = kp * chunk, tc1 = tc0 + chunk;
    uint k4 = p.K >> 2u;
    const device uint* rb_ptr = streams + ulong(tr) * kt * 48u;

    float acc[R_BLK];
    P3_UNROLL for (uint r = 0u; r < R_BLK; ++r) acc[r] = 0.0f;

    for (uint tc = tc0; tc < tc1; ++tc) {
        uint4 rv = p3_row16_t6(rb_ptr + ulong(tc) * 48u, j0, j1, fidx);
        float4 f0 = float4(as_type<char4>(rv.x));
        float4 f1 = float4(as_type<char4>(rv.y));
        float4 f2 = float4(as_type<char4>(rv.z));
        float4 f3 = float4(as_type<char4>(rv.w));
        uint xb = tc << 2u;
        P3_UNROLL for (uint r = 0u; r < R_BLK; ++r) {
            if (r < p.rows) {
                const device float4* xr = x4 + ulong(r) * k4 + xb;
                acc[r] += dot(f0, xr[0]) + dot(f1, xr[1]) + dot(f2, xr[2]) + dot(f3, xr[3]);
            }
        }
    }
    uint gn = (tr << 4u) + lr;
    P3_UNROLL for (uint r = 0u; r < R_BLK; ++r) {
        if (r < p.rows) part[(ulong(r) * p.split_k + kp) * p.N + gn] = acc[r];
    }
}
template [[host_name("p3_t6_mr_sk_r4")]] kernel void p3_packed_t6_mr_sk_kernel<4u>(const device uint*, const device float4*, device float*, constant P3Params&, uint2, ushort, ushort);
template [[host_name("p3_t6_mr_sk_r8")]] kernel void p3_packed_t6_mr_sk_kernel<8u>(const device uint*, const device float4*, device float*, constant P3Params&, uint2, ushort, ushort);
template [[host_name("p3_t6_mr_sk_r9")]] kernel void p3_packed_t6_mr_sk_kernel<9u>(const device uint*, const device float4*, device float*, constant P3Params&, uint2, ushort, ushort);

// Literal-16 t6 NAX16_SK
kernel void p3_t6_nax16_sk_lit(
    const device uint* streams    [[buffer(0)]],
    const device bfloat* x_bf16   [[buffer(1)]],
    device float* part            [[buffer(2)]],
    constant P3Params& p          [[buffer(3)]],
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

    uint tid = uint(sg) * 32u + uint(lane);
    uint tr_local = tid >> 5u;
    uint lr = (tid >> 1u) & 15u;
    uint tc_off = tid & 1u;
    uint j0 = (lr + 15u) & 15u;
    uint j1 = lr;
    uint fidx = 16u + (lr << 1u);

    threadgroup int8_t tg_w[64 * 128];
    constexpr auto desc = matmul2d_descriptor(16, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx((device bfloat*)x_bf16, dextents<int32_t, 2>((int)p.K, 16));
    tensor<threadgroup int8_t, extents<int32_t, 128, 64>, tensor_inline> tw(tg_w, extents<int32_t, 128, 64>());
    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, float>();
    P3_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) C0[i] = 0.0f;

    for (uint tc0 = tc_start; tc0 < tc_end; tc0 += 8u) {
        const device uint* rb_ptr = streams + ulong(tr_base + tr_local) * kt * 48u;
        uint row_base = (tr_local * 16u + lr) * 128u;
        P3_UNROLL for (uint s = 0u; s < 4u; ++s) {
            uint dt = s * 2u + tc_off;
            *(threadgroup uint4*)(&tg_w[row_base + dt * 16u]) = p3_row16_t6(rb_ptr + ulong(tc0 + dt) * 48u, j0, j1, fidx);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto bk = tw.slice(0, 0);
        auto ak0 = tx.slice(int(tc0 << 4u), 0);
        op.run(ak0, bk, C0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    P3_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
        if (C0.is_valid_element(i)) {
            auto idx = C0.get_multidimensional_index(i);
            uint lr0 = uint(idx[1]), lc = uint(idx[0]);
            uint gn = n0 + lc;
            if (lr0 < p.rows && gn < p.N) part[(ulong(lr0) * p.split_k + kp) * p.N + gn] = C0[i];
        }
    }
}

// ============================================================================
// 3. Apple M5 NAX INT8 x INT8 -> INT32 Prefill Rocket Booster!
// Compare:
//   (a) plain8 INT8 x INT8 -> INT32 (BM_TILE=64, BM_PARTS=2, BN=64, BK=128)
//   (b) plain8 INT8 x INT8 -> INT32 (BM_TILE=64, BM_PARTS=2, BN=128, BK=128)
//   (c) t6 INT8 x INT8 -> INT32 (BM_TILE=64, BM_PARTS=2, BN=64, BK=128)
//   (d) t3 INT8 x INT8 -> INT32 (BM_TILE=64, BM_PARTS=2, BN=64, BK=128)
//   (e) Quantize FP32 X_rot -> per-row INT8 X_i8 + sx + sum_i8 (1 TG/row!)
// ============================================================================
kernel void p3_quant_f32_to_i8_row(
    const device float4* x_f32    [[buffer(0)]],
    device char4* x_i8            [[buffer(1)]],
    device float* x_scale         [[buffer(2)]],
    device float* x_sum_i8        [[buffer(3)]],
    constant P3Params& p          [[buffer(4)]],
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
        float m = (lane < 8u) ? tg_m[lane] : 0.0f;
        m = simd_max(m);
        if (lane == 0u) tg_m[0] = (m > 0.0f) ? m : 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = tg_m[0] / 127.0f;
    float inv_sc = 127.0f / tg_m[0];
    if (tid == 0u) x_scale[row] = sc;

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
        int s = (lane < 8u) ? tg_s[lane] : 0;
        s = simd_sum(s);
        if (lane == 0u) x_sum_i8[row] = float(s);
    }
}

template <int BM_TILE, int BM_PARTS, int BN_TILE>
kernel void p3_plain8_i8_nax_kernel(
    const device uint4* u8_w      [[buffer(0)]],
    const device half* s_row      [[buffer(1)]],
    const device int8_t* x_i8     [[buffer(2)]],
    const device float* x_scale   [[buffer(3)]],
    device float* y_f32           [[buffer(4)]],
    constant P3Params& p          [[buffer(5)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    constexpr int BK = 128;
    constexpr uint BM = uint(BM_TILE * BM_PARTS);
    uint n0 = gid.x * uint(BN_TILE);
    uint row0 = gid.y * BM;
    if (n0 >= p.N || row0 >= p.rows) return;
    bool has1 = (BM_PARTS > 1) && (row0 + uint(BM_TILE) < p.rows);

    threadgroup int8_t tg_w[BN_TILE * BK];
    constexpr auto desc = matmul2d_descriptor(BM_TILE, BN_TILE, BK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx0((device int8_t*)(x_i8 + ulong(row0) * p.K), dextents<int32_t, 2>((int)p.K, BM_TILE));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx1((device int8_t*)(x_i8 + ulong(has1 ? (row0 + uint(BM_TILE)) : row0) * p.K), dextents<int32_t, 2>((int)p.K, BM_TILE));
    tensor<threadgroup int8_t, extents<int32_t, BK, BN_TILE>, tensor_inline> tw(tg_w, extents<int32_t, BK, BN_TILE>());
    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int32_t>();
    auto C1 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx1.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int32_t>();
    P3_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) C0[i] = 0;
    if (has1) { P3_UNROLL for (ushort i = 0; i < C1.get_capacity(); ++i) C1[i] = 0; }

    uint tid = uint(sg) * 32u + uint(lane);
    uint r_off = tid >> 3u;
    uint c16   = tid & 7u;
    uint k16   = p.K >> 4u;

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint k0_16 = k0 >> 4u;
        P3_UNROLL for (uint rr = 0u; rr < uint(BN_TILE); rr += 16u) {
            uint lr = rr + r_off;
            uint gn = n0 + lr;
            *(threadgroup uint4*)(&tg_w[lr * 128u + c16 * 16u]) = (gn < p.N) ? (u8_w[ulong(gn) * k16 + k0_16 + c16] ^ uint4(0x80808080u)) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto bk = tw.slice(0, 0);
        auto ak0 = tx0.slice((int)k0, 0);
        op.run(ak0, bk, C0);
        if (has1) {
            auto ak1 = tx1.slice((int)k0, 0);
            op.run(ak1, bk, C1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    P3_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
        if (C0.is_valid_element(i)) {
            auto idx = C0.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            uint gr = row0 + lr, gn = n0 + lc;
            if (gr < p.rows && gn < p.N) y_f32[ulong(gr) * p.N + gn] = float(C0[i]) * x_scale[gr] * float(s_row[gn]);
        }
    }
    if (has1) {
        P3_UNROLL for (ushort i = 0; i < C1.get_capacity(); ++i) {
            if (C1.is_valid_element(i)) {
                auto idx = C1.get_multidimensional_index(i);
                uint lr = uint(idx[1]), lc = uint(idx[0]);
                uint gr = row0 + uint(BM_TILE) + lr, gn = n0 + lc;
                if (gr < p.rows && gn < p.N) y_f32[ulong(gr) * p.N + gn] = float(C1[i]) * x_scale[gr] * float(s_row[gn]);
            }
        }
    }
}
template [[host_name("p3_plain8_i8_nax128_n64")]]  kernel void p3_plain8_i8_nax_kernel<64, 2, 64>(const device uint4*, const device half*, const device int8_t*, const device float*, device float*, constant P3Params&, uint2, ushort, ushort);
template [[host_name("p3_plain8_i8_nax128_n128")]] kernel void p3_plain8_i8_nax_kernel<64, 2, 128>(const device uint4*, const device half*, const device int8_t*, const device float*, device float*, constant P3Params&, uint2, ushort, ushort);

// Packed t6 / t3 INT8 x INT8 -> INT32 M5 NAX (BM_TILE=64, BM_PARTS=2, BN=64, BK=128)
template <uint CID, int BN_TILE>
kernel void p3_packed_i8_nax128_kernel(
    const device uint* streams    [[buffer(0)]],
    const device half* s_row      [[buffer(1)]],
    const device int8_t* x_i8     [[buffer(2)]],
    const device float* x_scale   [[buffer(3)]],
    const device float* x_sum_i8  [[buffer(4)]],
    device float* y_f32           [[buffer(5)]],
    constant P3Params& p          [[buffer(6)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    constexpr uint W = (CID == 2u) ? 24u : 48u;
    constexpr int BM_TILE = 64;
    constexpr int BK = 128;
    constexpr uint TR_PER_TG = uint(BN_TILE) / 16u;
    uint tr_base = gid.x * TR_PER_TG;
    uint n0 = tr_base * 16u;
    uint row0 = gid.y * 128u;
    if (n0 >= p.N || row0 >= p.rows) return;
    bool has1 = (row0 + 64u < p.rows);
    uint kt = p.K >> 4u;

    uint tid = uint(sg) * 32u + uint(lane);
    uint tr_local, lr, tc_off, j0, j1, j2 = 0u, fidx = 0u, phase = 0u;
    if constexpr (CID == 2u) {
        tr_local = (uint(sg) >> 1u) * 2u + (uint(lane) >> 4u);
        lr       = (((uint(lane) >> 1u) & 7u) << 1u) | (uint(sg) & 1u);
        tc_off   = uint(lane) & 1u;
        phase    = uint(sg) & 1u;
        int raw = int(48u * lr) - 20;
        uint s0 = uint(raw < 0 ? raw + 768 : raw);
        j0 = s0 >> 5u;
        j1 = (j0 + 1u < 24u) ? (j0 + 1u) : 0u;
        j2 = (j1 + 1u < 24u) ? (j1 + 1u) : 0u;
    } else {
        tr_local = tid >> 5u;
        lr = (tid >> 1u) & 15u;
        tc_off = tid & 1u;
        j0 = (lr + 15u) & 15u;
        j1 = lr;
        fidx = 16u + (lr << 1u);
    }

    threadgroup int8_t tg_w[BN_TILE * BK];
    constexpr auto desc = matmul2d_descriptor(BM_TILE, BN_TILE, BK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx0((device int8_t*)(x_i8 + ulong(row0) * p.K), dextents<int32_t, 2>((int)p.K, BM_TILE));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx1((device int8_t*)(x_i8 + ulong(has1 ? (row0 + 64u) : row0) * p.K), dextents<int32_t, 2>((int)p.K, BM_TILE));
    tensor<threadgroup int8_t, extents<int32_t, BK, BN_TILE>, tensor_inline> tw(tg_w, extents<int32_t, BK, BN_TILE>());
    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int32_t>();
    auto C1 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx1.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int32_t>();
    P3_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) C0[i] = 0;
    if (has1) { P3_UNROLL for (ushort i = 0; i < C1.get_capacity(); ++i) C1[i] = 0; }

    for (uint tc0 = 0u; tc0 < kt; tc0 += 8u) {
        P3_UNROLL for (uint nb = 0u; nb < TR_PER_TG; nb += 4u) {
            uint tr_l = nb + tr_local;
            const device uint* rb_ptr = streams + ulong(tr_base + tr_l) * kt * W;
            uint row_base = (tr_l * 16u + lr) * 128u;
            P3_UNROLL for (uint s = 0u; s < 4u; ++s) {
                uint dt = s * 2u + tc_off;
                uint4 rv;
                if constexpr (CID == 2u) rv = p3_row16_t3(rb_ptr + ulong(tc0 + dt) * 24u, j0, j1, j2, phase != 0u);
                else                     rv = p3_row16_t6(rb_ptr + ulong(tc0 + dt) * 48u, j0, j1, fidx);
                *(threadgroup uint4*)(&tg_w[row_base + dt * 16u]) = rv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto bk = tw.slice(0, 0);
        auto ak0 = tx0.slice(int(tc0 << 4u), 0);
        op.run(ak0, bk, C0);
        if (has1) {
            auto ak1 = tx1.slice(int(tc0 << 4u), 0);
            op.run(ak1, bk, C1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float c_off = 128.0f - p3_centre(CID);
    float u = p.unit;
    P3_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
        if (C0.is_valid_element(i)) {
            auto idx = C0.get_multidimensional_index(i);
            uint gr = row0 + uint(idx[1]), gn = n0 + uint(idx[0]);
            if (gr < p.rows && gn < p.N) {
                y_f32[ulong(gr) * p.N + gn] = (float(C0[i]) + c_off * x_sum_i8[gr]) * x_scale[gr] * (float(s_row[gn]) * u);
            }
        }
    }
    if (has1) {
        P3_UNROLL for (ushort i = 0; i < C1.get_capacity(); ++i) {
            if (C1.is_valid_element(i)) {
                auto idx = C1.get_multidimensional_index(i);
                uint gr = row0 + 64u + uint(idx[1]), gn = n0 + uint(idx[0]);
                if (gr < p.rows && gn < p.N) {
                    y_f32[ulong(gr) * p.N + gn] = (float(C1[i]) + c_off * x_sum_i8[gr]) * x_scale[gr] * (float(s_row[gn]) * u);
                }
            }
        }
    }
}
template [[host_name("p3_t6_i8_nax128_n64")]]  kernel void p3_packed_i8_nax128_kernel<6u, 64>(const device uint*, const device half*, const device int8_t*, const device float*, const device float*, device float*, constant P3Params&, uint2, ushort, ushort);
template [[host_name("p3_t6_i8_nax128_n128")]] kernel void p3_packed_i8_nax128_kernel<6u, 128>(const device uint*, const device half*, const device int8_t*, const device float*, const device float*, device float*, constant P3Params&, uint2, ushort, ushort);
template [[host_name("p3_t3_i8_nax128_n64")]]  kernel void p3_packed_i8_nax128_kernel<2u, 64>(const device uint*, const device half*, const device int8_t*, const device float*, const device float*, device float*, constant P3Params&, uint2, ushort, ushort);
template [[host_name("p3_t3_i8_nax128_n128")]] kernel void p3_packed_i8_nax128_kernel<2u, 128>(const device uint*, const device half*, const device int8_t*, const device float*, const device float*, device float*, constant P3Params&, uint2, ushort, ushort);
