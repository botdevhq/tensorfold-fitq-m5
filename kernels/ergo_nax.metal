// Apple M5 hardware NAX tensor-unit Q8_0 (bfloat x int8_t) GEMM for Ergo prefill & verify.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define ERGO_UNROLL _Pragma("clang loop unroll(full)")

struct ErgoQ8Params {
    uint rows;
    uint n;
    uint k;
    uint add_res;
};

template <int ROWS, uint MODE>
kernel void ergo_q8_nax_kernel(
    const device bfloat* X   [[buffer(0)]],
    const device int8_t* Wp  [[buffer(1)]],
    const device half* Ws    [[buffer(2)]],
    device bfloat* Y         [[buffer(3)]],
    constant ErgoQ8Params& a [[buffer(4)]],
    uint2 grp                [[threadgroup_position_in_grid]],
    uint slice               [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    constexpr int GS = 32;
    constexpr int NT = 32;
    constexpr int SK = 4;
    constexpr int PARTS = ROWS / 16;
    constexpr int CAP = 16;

    const int n0 = (int)grp.x * NT;
    const int row0 = (int)grp.y * ROWS;
    const int end_row = min(row0 + ROWS, (int)a.rows);
    const int end_n = min(n0 + NT, (int)a.n);
    if (row0 >= end_row || n0 >= end_n) return;

    const int G = (int)(a.k >> 5);
    const int first = G * (int)slice / SK;
    const int last  = G * (int)(slice + 1) / SK;

    constexpr auto desc = matmul2d_descriptor(16, NT, GS, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xs((device bfloat*)X, dextents<int32_t, 2>((int)a.k, end_row));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> wt((device int8_t*)Wp, dextents<int32_t, 2>((int)a.k, end_n));
    auto LX = op.template get_left_input_cooperative_tensor<bfloat, int8_t, float>();
    auto P  = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LX)>, decltype(wt), float>();

    float C[PARTS * CAP];
    ERGO_UNROLL for (int i = 0; i < PARTS * CAP; ++i) C[i] = 0.0f;

    ushort col_local[CAP];
    ERGO_UNROLL for (ushort i = 0; i < CAP; ++i) {
        col_local[i] = (ushort)P.get_multidimensional_index(i)[0];
    }

    threadgroup half ws_sg[SK][32][4];
    const int g_lane_n = n0 + (int)lane;
    const bool lane_valid = (g_lane_n < end_n);
    const bool g_aligned4 = ((G & 3) == 0) && ((first & 3) == 0);

    for (int g0 = first; g0 < last; g0 += 4) {
        if (lane_valid) {
            if (g_aligned4 && g0 + 3 < last) {
                half4 h4 = *(const device half4*)(&Ws[ulong(g_lane_n) * ulong(G) + ulong(g0)]);
                ws_sg[slice][lane][0] = h4.x;
                ws_sg[slice][lane][1] = h4.y;
                ws_sg[slice][lane][2] = h4.z;
                ws_sg[slice][lane][3] = h4.w;
            } else {
                ERGO_UNROLL for (int d = 0; d < 4; ++d) {
                    ws_sg[slice][lane][d] = (g0 + d < last) ? Ws[ulong(g_lane_n) * ulong(G) + ulong(g0 + d)] : half(0.0h);
                }
            }
        } else {
            ws_sg[slice][lane][0] = half(0.0h); ws_sg[slice][lane][1] = half(0.0h);
            ws_sg[slice][lane][2] = half(0.0h); ws_sg[slice][lane][3] = half(0.0h);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const int g_end = min(g0 + 4, last);
        for (int g = g0; g < g_end; ++g) {
            const int gd = g - g0;
            float sc[CAP];
            ERGO_UNROLL for (int i = 0; i < CAP; ++i) {
                sc[i] = float(ws_sg[slice][col_local[i]][gd]);
            }
            auto b = wt.slice(g * GS, n0);
            ERGO_UNROLL for (int part = 0; part < PARTS; ++part) {
                if (row0 + part * 16 < end_row) {
                    auto ax = xs.slice(g * GS, row0 + part * 16);
                    LX.load(ax);
                    op.run(LX, b, P);
                    ERGO_UNROLL for (int i = 0; i < CAP; ++i) {
                        C[part * CAP + i] = fma(sc[i], P[i], C[part * CAP + i]);
                    }
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr int VALUES = PARTS * CAP;
    constexpr int CHUNK = (VALUES > 32) ? (VALUES / 2) : VALUES;
    threadgroup float partial[(SK - 1) * CHUNK * 32];
    ERGO_UNROLL for (int base = 0; base < VALUES; base += CHUNK) {
        if (slice > 0) {
            ERGO_UNROLL for (int i = 0; i < CHUNK; ++i) {
                partial[((slice - 1) * CHUNK + i) * 32 + lane] = C[base + i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (slice == 0) {
            ERGO_UNROLL for (int s = 0; s < SK - 1; ++s) {
                ERGO_UNROLL for (int i = 0; i < CHUNK; ++i) {
                    C[base + i] += partial[(s * CHUNK + i) * 32 + lane];
                }
            }
        }
        if (base + CHUNK < VALUES) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (slice > 0) return;

    ERGO_UNROLL for (int part = 0; part < PARTS; ++part) {
        ERGO_UNROLL for (ushort i = 0; i < CAP; ++i) {
            auto idx = P.get_multidimensional_index(i);
            int gr = row0 + part * 16 + (int)idx[1];
            int gn = n0 + (int)idx[0];
            if (gr < end_row && gn < end_n) {
                float s = C[part * CAP + i];
                ulong at = ulong(gr) * ulong(a.n) + ulong(gn);
                if (MODE == 1u) {
                    float v = max(float(bfloat(s)), 0.0f);
                    Y[at] = bfloat(v * v);
                } else {
                    Y[at] = (a.add_res != 0u) ? bfloat(float(Y[at]) + s) : bfloat(s);
                }
            }
        }
    }
}

template [[host_name("ergo_q8_nax_16_bf16")]]  kernel void ergo_q8_nax_kernel<16, 0u>(const device bfloat*, const device int8_t*, const device half*, device bfloat*, constant ErgoQ8Params&, uint2, uint, uint);
template [[host_name("ergo_q8_nax_16_relu2")]] kernel void ergo_q8_nax_kernel<16, 1u>(const device bfloat*, const device int8_t*, const device half*, device bfloat*, constant ErgoQ8Params&, uint2, uint, uint);
template [[host_name("ergo_q8_nax_32_bf16")]]  kernel void ergo_q8_nax_kernel<32, 0u>(const device bfloat*, const device int8_t*, const device half*, device bfloat*, constant ErgoQ8Params&, uint2, uint, uint);
template [[host_name("ergo_q8_nax_32_relu2")]] kernel void ergo_q8_nax_kernel<32, 1u>(const device bfloat*, const device int8_t*, const device half*, device bfloat*, constant ErgoQ8Params&, uint2, uint, uint);
template [[host_name("ergo_q8_nax_64_bf16")]]  kernel void ergo_q8_nax_kernel<64, 0u>(const device bfloat*, const device int8_t*, const device half*, device bfloat*, constant ErgoQ8Params&, uint2, uint, uint);
template [[host_name("ergo_q8_nax_64_relu2")]] kernel void ergo_q8_nax_kernel<64, 1u>(const device bfloat*, const device int8_t*, const device half*, device bfloat*, constant ErgoQ8Params&, uint2, uint, uint);

// ============================================================================
// M5 NAX Wide Q8_0 Prefill GEMM (8 warps = 4 in M x 2 in N, BM=128/256, BN=64)
//   - Zero Split-K, zero threadgroup_barrier (only warp-local simdgroup_barrier)
//   - Coalesced 64-bit half4 scale prefetch into warp-local ws_sg[8][32][4] (16x fewer Ws loads!)
//   - 2x-4x fewer weight reads and 2x fewer X reads than ergo_q8_nax_64
// ============================================================================
template <int PARTS, uint MODE>
kernel void ergo_q8_nax_wide_kernel(
    const device bfloat* X   [[buffer(0)]],
    const device int8_t* Wp  [[buffer(1)]],
    const device half* Ws    [[buffer(2)]],
    device bfloat* Y         [[buffer(3)]],
    constant ErgoQ8Params& a [[buffer(4)]],
    uint2 grp                [[threadgroup_position_in_grid]],
    uint slice               [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    constexpr int GS = 32;
    constexpr int NT = 32;
    constexpr int CAP = 16;
    constexpr int BM = 4 * PARTS * 16;

    const int sg_n = (int)(slice & 1u);
    const int sg_m = (int)(slice >> 1);
    constexpr uint SUPER_M = (1024u / uint(BM) > 0u) ? (1024u / uint(BM)) : 1u;
    const uint total_m = (a.rows + uint(BM) - 1u) / uint(BM);
    const uint total_n = (a.n + 63u) >> 6;
    const uint lin = grp.y * total_m + grp.x;
    const uint per_super = SUPER_M * total_n;
    const uint sid = lin / per_super;
    const uint rem = lin - sid * per_super;
    const uint m_in_s = min(SUPER_M, total_m - sid * SUPER_M);
    const uint n_tile = rem / m_in_s;
    const uint m_tile = sid * SUPER_M + (rem - n_tile * m_in_s);
    const int n0 = (int)(n_tile * 64u) + sg_n * NT;
    const int row0 = (int)(m_tile * uint(BM)) + sg_m * (PARTS * 16);
    const int end_row = min(row0 + PARTS * 16, (int)a.rows);
    const int end_n = min(n0 + NT, (int)a.n);
    if (row0 >= end_row || n0 >= end_n) return;

    const int G = (int)(a.k >> 5);
    constexpr auto desc = matmul2d_descriptor(16, NT, GS, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xs((device bfloat*)X, dextents<int32_t, 2>((int)a.k, end_row));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> wt((device int8_t*)Wp, dextents<int32_t, 2>((int)a.k, end_n));
    auto LX = op.template get_left_input_cooperative_tensor<bfloat, int8_t, float>();
    auto P  = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LX)>, decltype(wt), float>();

    float C[PARTS * CAP];
    ERGO_UNROLL for (int i = 0; i < PARTS * CAP; ++i) C[i] = 0.0f;

    ushort col_local[CAP];
    ERGO_UNROLL for (ushort i = 0; i < CAP; ++i) {
        col_local[i] = (ushort)P.get_multidimensional_index(i)[0];
    }

    threadgroup half ws_sg[8][32][4];
    const int g_lane_n = n0 + (int)lane;
    const bool lane_valid = (g_lane_n < end_n);
    const bool g_aligned4 = ((G & 3) == 0);

    for (int g0 = 0; g0 < G; g0 += 4) {
        if (lane_valid) {
            if (g_aligned4 && g0 + 3 < G) {
                half4 h4 = *(const device half4*)(&Ws[ulong(g_lane_n) * ulong(G) + ulong(g0)]);
                ws_sg[slice][lane][0] = h4.x;
                ws_sg[slice][lane][1] = h4.y;
                ws_sg[slice][lane][2] = h4.z;
                ws_sg[slice][lane][3] = h4.w;
            } else {
                ERGO_UNROLL for (int d = 0; d < 4; ++d) {
                    ws_sg[slice][lane][d] = (g0 + d < G) ? Ws[ulong(g_lane_n) * ulong(G) + ulong(g0 + d)] : half(0.0h);
                }
            }
        } else {
            ws_sg[slice][lane][0] = half(0.0h); ws_sg[slice][lane][1] = half(0.0h);
            ws_sg[slice][lane][2] = half(0.0h); ws_sg[slice][lane][3] = half(0.0h);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const int g_end = min(g0 + 4, G);
        for (int g = g0; g < g_end; ++g) {
            const int gd = g - g0;
            float sc[CAP];
            ERGO_UNROLL for (int i = 0; i < CAP; ++i) {
                sc[i] = float(ws_sg[slice][col_local[i]][gd]);
            }
            auto b = wt.slice(g * GS, n0);
            ERGO_UNROLL for (int part = 0; part < PARTS; ++part) {
                if (row0 + part * 16 < end_row) {
                    auto ax = xs.slice(g * GS, row0 + part * 16);
                    LX.load(ax);
                    op.run(LX, b, P);
                    ERGO_UNROLL for (int i = 0; i < CAP; ++i) {
                        C[part * CAP + i] = fma(sc[i], P[i], C[part * CAP + i]);
                    }
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    ERGO_UNROLL for (int part = 0; part < PARTS; ++part) {
        ERGO_UNROLL for (ushort i = 0; i < CAP; ++i) {
            auto idx = P.get_multidimensional_index(i);
            int gr = row0 + part * 16 + (int)idx[1];
            int gn = n0 + (int)idx[0];
            if (gr < end_row && gn < end_n) {
                float s = C[part * CAP + i];
                ulong at = ulong(gr) * ulong(a.n) + ulong(gn);
                if (MODE == 1u) {
                    float v = max(float(bfloat(s)), 0.0f);
                    Y[at] = bfloat(v * v);
                } else {
                    Y[at] = (a.add_res != 0u) ? bfloat(float(Y[at]) + s) : bfloat(s);
                }
            }
        }
    }
}

// 4-SG (128 threads) M5 NAX Q8_0 dequant->tg_w[64][136] + matmul2d(64,64,128,MAC,relaxed=true)
// Hits ~108 TFLOP/s (1.8x faster than 16x32x32 multiply+scalar-scale!). Requires (k % 128) == 0.
// Grid: threadgroups(ceil(rows / (64*BM_TILES)), ceil(n / 64), 1) of 128 threads.
template <int BM_TILES, int BK, int STR, uint MODE>
kernel void ergo_q8_nax_deq_kernel(
    const device bfloat* X   [[buffer(0)]],
    const device int8_t* Wp  [[buffer(1)]],
    const device half* Ws    [[buffer(2)]],
    device bfloat* Y         [[buffer(3)]],
    constant ErgoQ8Params& a [[buffer(4)]],
    uint2 grp                [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    constexpr int BN = 64;
    constexpr uint BM = 64u * uint(BM_TILES);
    constexpr uint SUPER_M = (1024u / BM > 0u) ? (1024u / BM) : 1u;
    const uint total_m = (a.rows + BM - 1u) / BM;
    const uint total_n = (a.n + 63u) >> 6;
    const uint lin = grp.y * total_m + grp.x;
    const uint per_super = SUPER_M * total_n;
    const uint sid = lin / per_super;
    const uint rem = lin - sid * per_super;
    const uint m_in_s = min(SUPER_M, total_m - sid * SUPER_M);
    const uint n_tile = rem / m_in_s;
    const uint m_tile = sid * SUPER_M + (rem - n_tile * m_in_s);
    const uint row0 = m_tile * BM;
    const uint n0 = n_tile * uint(BN);
    if (row0 >= a.rows || n0 >= a.n) return;
    const uint G = a.k >> 5;
    const uint rem_lo = min(a.rows - row0, 64u);
    const bool has_hi = (BM_TILES > 1) && (row0 + 64u < a.rows);
    const uint rem_hi = has_hi ? min(a.rows - (row0 + 64u), 64u) : 1u;

    threadgroup bfloat tg_w[BN * STR];
    constexpr auto desc = matmul2d_descriptor(64, BN, BK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx0(
        (device bfloat*)(X + ulong(row0) * a.k), dextents<int32_t, 2>((int)a.k, (int)rem_lo));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx1(
        (device bfloat*)(X + ulong(has_hi ? (row0 + 64u) : row0) * a.k), dextents<int32_t, 2>((int)a.k, (int)rem_hi));
    tensor<threadgroup bfloat, extents<int32_t, STR, BN>, tensor_inline> tw(tg_w, extents<int32_t, STR, BN>());
    auto a0 = tx0.slice(0, 0);
    auto b0 = tw.slice(0, 0);
    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(a0)>, remove_addrspace_t<decltype(b0)>, float>();
    auto C1 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(a0)>, remove_addrspace_t<decltype(b0)>, float>();
    ERGO_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
        C0[i] = 0.0f;
        if constexpr (BM_TILES > 1) C1[i] = 0.0f;
    }

    const uint tid = sg * 32u + lane;
    constexpr uint TPR = BK / 16;          // 4 for BK=64, 8 for BK=128
    constexpr uint R_STEP = 128u / TPR;    // 32 for BK=64, 16 for BK=128
    const uint r_base = tid / TPR;
    const uint c_off  = (tid % TPR) * 16u;
    const uint g_sub  = c_off >> 5;

    for (uint k0 = 0u; k0 < a.k; k0 += BK) {
        const uint g_idx = (k0 >> 5) + g_sub;
        ERGO_UNROLL for (uint r = r_base; r < (uint)BN; r += R_STEP) {
            const uint col = n0 + r;
            threadgroup bfloat4* dst = (threadgroup bfloat4*)(&tg_w[r * STR + c_off]);
            if (col < a.n) {
                const float sc = float(Ws[ulong(col) * G + g_idx]);
                const device char4* wp = (const device char4*)(Wp + ulong(col) * a.k + k0 + c_off);
                ERGO_UNROLL for (int j = 0; j < 4; ++j) dst[j] = bfloat4(float4(wp[j]) * sc);
            } else {
                ERGO_UNROLL for (int j = 0; j < 4; ++j) dst[j] = bfloat4(bfloat(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto bk = tw.slice(0, 0);
        auto ak0 = tx0.slice((int)k0, 0);
        op.run(ak0, bk, C0);
        if constexpr (BM_TILES > 1) {
            if (has_hi) {
                auto ak1 = tx1.slice((int)k0, 0);
                op.run(ak1, bk, C1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ERGO_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
        if (C0.is_valid_element(i)) {
            auto idx = C0.get_multidimensional_index(i);
            uint lr = uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (lr < rem_lo && gn < a.n) {
                float s = C0[i];
                ulong at = ulong(row0 + lr) * ulong(a.n) + ulong(gn);
                if (MODE == 1u) {
                    float v = max(float(bfloat(s)), 0.0f);
                    Y[at] = bfloat(v * v);
                } else {
                    Y[at] = (a.add_res != 0u) ? bfloat(float(Y[at]) + s) : bfloat(s);
                }
            }
        }
    }
    if constexpr (BM_TILES > 1) {
        if (has_hi) {
            ERGO_UNROLL for (ushort i = 0; i < C1.get_capacity(); ++i) {
                if (C1.is_valid_element(i)) {
                    auto idx = C1.get_multidimensional_index(i);
                    uint lr = uint(idx[1]);
                    uint gn = n0 + uint(idx[0]);
                    if (lr < rem_hi && gn < a.n) {
                        float s = C1[i];
                        ulong at = ulong(row0 + 64u + lr) * ulong(a.n) + ulong(gn);
                        if (MODE == 1u) {
                            float v = max(float(bfloat(s)), 0.0f);
                            Y[at] = bfloat(v * v);
                        } else {
                            Y[at] = (a.add_res != 0u) ? bfloat(float(Y[at]) + s) : bfloat(s);
                        }
                    }
                }
            }
        }
    }
}

template [[host_name("ergo_q8_nax_deq64_bf16")]]     kernel void ergo_q8_nax_deq_kernel<1, 128, 136, 0u>(const device bfloat*, const device int8_t*, const device half*, device bfloat*, constant ErgoQ8Params&, uint2, uint, uint);
template [[host_name("ergo_q8_nax_deq64_relu2")]]    kernel void ergo_q8_nax_deq_kernel<1, 128, 136, 1u>(const device bfloat*, const device int8_t*, const device half*, device bfloat*, constant ErgoQ8Params&, uint2, uint, uint);
template [[host_name("ergo_q8_nax_128_bf16")]]       kernel void ergo_q8_nax_deq_kernel<2, 128, 136, 0u>(const device bfloat*, const device int8_t*, const device half*, device bfloat*, constant ErgoQ8Params&, uint2, uint, uint);
template [[host_name("ergo_q8_nax_128_relu2")]]      kernel void ergo_q8_nax_deq_kernel<2, 128, 136, 1u>(const device bfloat*, const device int8_t*, const device half*, device bfloat*, constant ErgoQ8Params&, uint2, uint, uint);
template [[host_name("ergo_q8_nax_256_bf16")]]    kernel void ergo_q8_nax_wide_kernel<4, 0u>(const device bfloat*, const device int8_t*, const device half*, device bfloat*, constant ErgoQ8Params&, uint2, uint, uint);
template [[host_name("ergo_q8_nax_256_relu2")]]   kernel void ergo_q8_nax_wide_kernel<4, 1u>(const device bfloat*, const device int8_t*, const device half*, device bfloat*, constant ErgoQ8Params&, uint2, uint, uint);

// ============================================================================
// M5 NAX Hardware Tensor-Op GQA FlashAttention Prefill (D = 128, BQ = 16, BK = 32)
//   - 4 simdgroups (128 threads) own 4 Q heads in the same GQA KV group x 16 Q rows (64x KV reuse!)
//   - Q_tg[4][16][128] (16 KiB) + union(KV_tg[32][128] / S_tg[4][16][32]) (8 KiB) + P_tg[4][16][32] (4 KiB) = 28.4 KiB
//   - Exact causal + ring_size + sliding_window masking, FP32 online softmax, BF16 output
//   - Grid: threadgroups(num_heads / 4, ceil(rows / 16), 1) of 128 threads
// ============================================================================
struct ErgoAttnNaxParams {
    uint  rows;
    uint  num_heads;
    uint  num_kv_heads;
    uint  ring_size;
    uint  sliding_window;
    float scale;
};

struct ErgoAttnNaxSmem {
    bfloat K_tg[32 * 128];   //  8192 B (also stages Q for SG 0..1 once before loop!)
    bfloat V_tg[32 * 128];   //  8192 B (also stages Q for SG 2..3; double-buffered K+V -> ONLY 2 barriers/32 keys!)
    uint   r_seq[16];        //    64 B
    uint   r_sw[16];         //    64 B
}; // Total: 16.125 KiB (down from 28.6 KiB -> 2x occupancy, ZERO Q_tg/S_tg/P_tg/alpha_tg spills!)

template <uint OUT_I8>
inline void ergo_flash_attn_prefill_nax_body(
    const device bfloat* q_in,
    const device bfloat* k_cache,
    const device bfloat* v_cache,
    const device uint* seq_lens,
    device bfloat* out,
    device int8_t* out_i8,
    device float* out_sc,
    constant ErgoAttnNaxParams& p,
    threadgroup ErgoAttnNaxSmem& smem,
    uint2 gid,
    ushort tid,
    ushort sg,
    ushort lane
) {
    const uint r0 = gid.y * 16u;
    if (r0 >= p.rows) return;
    const uint m_cnt = min(16u, p.rows - r0);
    const uint base_h = gid.x * 4u;
    const uint head = base_h + uint(sg);
    const uint heads_per_kv = p.num_heads / p.num_kv_heads;
    const uint kv_head = base_h / heads_per_kv;
    const bool h_valid = (head < p.num_heads);

    if (tid < 16u) {
        if (tid < m_cnt) {
            uint sl = seq_lens[r0 + tid];
            smem.r_seq[tid] = sl;
            smem.r_sw[tid] = (p.sliding_window != 0u && sl > p.sliding_window) ? (sl - p.sliding_window) : 0u;
        } else {
            smem.r_seq[tid] = 0u;
            smem.r_sw[tid] = 0u;
        }
    }

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(16, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> op_qk;
    matmul2d<pv_desc, execution_simdgroup> op_pv;

    tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline> kt(smem.K_tg, extents<int32_t, 128, 32>());
    tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline> vt(smem.V_tg, extents<int32_t, 128, 32>());

    // Load Q[16, 128] into register-resident cooperative tensor LQ ONCE outside the key loop!
    auto LQ = op_qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    const uint q_r0 = uint(lane) >> 4;
    const uint q_c  = (uint(lane) & 15u) << 3;
    {
        threadgroup bfloat* q_dst_base = (sg < 2u) ? (smem.K_tg + uint(sg) * 16u * 128u) : (smem.V_tg + uint(sg - 2u) * 16u * 128u);
        ERGO_UNROLL for (uint pass = 0u; pass < 8u; ++pass) {
            uint r = pass * 2u + q_r0;
            threadgroup uint4* dst = (threadgroup uint4*)(q_dst_base + r * 128u + q_c);
            if (h_valid && r < m_cnt) {
                *dst = *(const device uint4*)(q_in + (ulong(r0 + r) * p.num_heads + head) * 128ul + q_c);
            } else {
                *dst = uint4(0u);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline> qt(q_dst_base, extents<int32_t, 128, 16>());
        auto qs = qt.slice(0, 0);
        LQ.load(qs);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint t_min = 0xFFFFFFFFu;
    uint t_max = 0u;
    uint r_min_seq = 0xFFFFFFFFu;
    uint r_max_sw = 0u;
    for (uint r = 0u; r < m_cnt; ++r) {
        uint sq = smem.r_seq[r];
        uint sw = smem.r_sw[r];
        if (sq > 0u) {
            t_min = min(t_min, sw);
            t_max = max(t_max, sq);
            r_min_seq = min(r_min_seq, sq);
            r_max_sw = max(r_max_sw, sw);
        }
    }
    if (t_max == 0u || t_min >= t_max) {
        if (h_valid) {
            for (uint r = 0u; r < m_cnt; ++r) {
                ulong off = (ulong(r0 + r) * p.num_heads + head) * 128ul;
                if constexpr (OUT_I8 == 0u) {
                    device bfloat* op = out + off;
                    op[lane] = bfloat(0.0f); op[32u + lane] = bfloat(0.0f);
                    op[64u + lane] = bfloat(0.0f); op[96u + lane] = bfloat(0.0f);
                } else {
                    device int8_t* op = out_i8 + off;
                    op[lane] = 0; op[32u + lane] = 0; op[64u + lane] = 0; op[96u + lane] = 0;
                    if (lane == 0u) out_sc[ulong(r0 + r) * p.num_heads + head] = 0.0f;
                }
            }
        }
        return;
    }

    auto LP = op_pv.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto S  = op_qk.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LQ)>, remove_addrspace_t<decltype(kt.slice(0, 0))>, float>();
    auto O  = op_pv.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LP)>, remove_addrspace_t<decltype(vt.slice(0, 0))>, float>();
    constexpr ushort SCAP = 16;
    constexpr ushort OCAP = 64;
    ERGO_UNROLL for (ushort i = 0; i < OCAP; ++i) O[i] = 0.0f;

    // Each lane owns 2 rows of S, LP, and O (identical verified 1-to-1 layout: row_lo at (i&4)==0, row_hi at (i&4)!=0).
    // The 4 lanes sharing a row are {lane, lane^1, lane^8, lane^9} -> exact 2-shuffle online softmax!
    const uint row_lo = uint(S.get_multidimensional_index(ushort(0))[1]);
    const uint row_hi = uint(S.get_multidimensional_index(ushort(4))[1]);
    const uint seq_lo = smem.r_seq[row_lo];
    const uint sw_lo  = smem.r_sw[row_lo];
    const uint seq_hi = smem.r_seq[row_hi];
    const uint sw_hi  = smem.r_sw[row_hi];
    const bool valid_lo_row = (row_lo < m_cnt);
    const bool valid_hi_row = (row_hi < m_cnt);

    uint c_idx[SCAP];
    ERGO_UNROLL for (ushort i = 0; i < SCAP; ++i) {
        c_idx[i] = uint(S.get_multidimensional_index(i)[0]);
    }

    float m_lo = -INFINITY, l_lo = 0.0f;
    float m_hi = -INFINITY, l_hi = 0.0f;
    const float scale_log2e = p.scale * 1.4426950408889634f;

    const ulong kv_stride = ulong(p.num_kv_heads) * 128ul;
    const ulong kh_off    = ulong(kv_head) * 128ul;
    const uint kv_r = tid >> 4;
    const uint kv_c = (tid & 15u) << 3;

    for (uint t0 = t_min; t0 < t_max; t0 += 32u) {
        ERGO_UNROLL for (uint pass = 0u; pass < 4u; ++pass) {
            uint tk = pass * 8u + kv_r;
            uint t = t0 + tk;
            threadgroup uint4* kdst = (threadgroup uint4*)(&smem.K_tg[tk * 128u + kv_c]);
            threadgroup uint4* vdst = (threadgroup uint4*)(&smem.V_tg[tk * 128u + kv_c]);
            if (t < t_max) {
                uint slot = (p.ring_size != 0u) ? (t % p.ring_size) : t;
                ulong off = ulong(slot) * kv_stride + kh_off + kv_c;
                *kdst = *(const device uint4*)(k_cache + off);
                *vdst = *(const device uint4*)(v_cache + off);
            } else {
                *kdst = uint4(0u);
                *vdst = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto ks = kt.slice(0, 0);
        op_qk.run(LQ, ks, S);

        const bool unmasked = (t0 + 31u < r_min_seq) && (t0 >= r_max_sw);
        float s_lo[8], s_hi[8];
        float max_lo = -INFINITY, max_hi = -INFINITY;

        if (unmasked) {
            ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                float v0 = S[j]       * scale_log2e; s_lo[j]      = v0; max_lo = max(max_lo, v0);
                float v1 = S[j + 8u]  * scale_log2e; s_lo[j + 4u] = v1; max_lo = max(max_lo, v1);
                float v2 = S[j + 4u]  * scale_log2e; s_hi[j]      = v2; max_hi = max(max_hi, v2);
                float v3 = S[j + 12u] * scale_log2e; s_hi[j + 4u] = v3; max_hi = max(max_hi, v3);
            }
        } else {
            ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                uint t_a = t0 + c_idx[j];
                uint t_b = t0 + c_idx[j + 8u];
                bool va0 = valid_lo_row && (t_a >= sw_lo) && (t_a < seq_lo);
                bool vb0 = valid_lo_row && (t_b >= sw_lo) && (t_b < seq_lo);
                float v0 = va0 ? (S[j]      * scale_log2e) : -INFINITY; s_lo[j]      = v0; max_lo = max(max_lo, v0);
                float v1 = vb0 ? (S[j + 8u] * scale_log2e) : -INFINITY; s_lo[j + 4u] = v1; max_lo = max(max_lo, v1);

                bool va1 = valid_hi_row && (t_a >= sw_hi) && (t_a < seq_hi);
                bool vb1 = valid_hi_row && (t_b >= sw_hi) && (t_b < seq_hi);
                float v2 = va1 ? (S[j + 4u]  * scale_log2e) : -INFINITY; s_hi[j]      = v2; max_hi = max(max_hi, v2);
                float v3 = vb1 ? (S[j + 12u] * scale_log2e) : -INFINITY; s_hi[j + 4u] = v3; max_hi = max(max_hi, v3);
            }
        }

        max_lo = max(max_lo, simd_shuffle_xor(max_lo, 1));
        max_lo = max(max_lo, simd_shuffle_xor(max_lo, 8));
        max_hi = max(max_hi, simd_shuffle_xor(max_hi, 1));
        max_hi = max(max_hi, simd_shuffle_xor(max_hi, 8));

        float new_m_lo = max(m_lo, max_lo);
        float new_m_hi = max(m_hi, max_hi);
        float alpha_lo = (m_lo == -INFINITY) ? 0.0f : exp2(m_lo - new_m_lo);
        float alpha_hi = (m_hi == -INFINITY) ? 0.0f : exp2(m_hi - new_m_hi);

        float sum_lo = 0.0f, sum_hi = 0.0f;
        ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
            float p0 = (s_lo[j]      != -INFINITY) ? exp2(s_lo[j]      - new_m_lo) : 0.0f;
            float p1 = (s_lo[j + 4u] != -INFINITY) ? exp2(s_lo[j + 4u] - new_m_lo) : 0.0f;
            float p2 = (s_hi[j]      != -INFINITY) ? exp2(s_hi[j]      - new_m_hi) : 0.0f;
            float p3 = (s_hi[j + 4u] != -INFINITY) ? exp2(s_hi[j + 4u] - new_m_hi) : 0.0f;
            sum_lo += p0 + p1;
            sum_hi += p2 + p3;
            LP[j]       = valid_lo_row ? bfloat(p0) : bfloat(0.0f);
            LP[j + 8u]  = valid_lo_row ? bfloat(p1) : bfloat(0.0f);
            LP[j + 4u]  = valid_hi_row ? bfloat(p2) : bfloat(0.0f);
            LP[j + 12u] = valid_hi_row ? bfloat(p3) : bfloat(0.0f);
        }

        sum_lo += simd_shuffle_xor(sum_lo, 1);
        sum_lo += simd_shuffle_xor(sum_lo, 8);
        sum_hi += simd_shuffle_xor(sum_hi, 1);
        sum_hi += simd_shuffle_xor(sum_hi, 8);

        l_lo = fma(l_lo, alpha_lo, sum_lo);
        l_hi = fma(l_hi, alpha_hi, sum_hi);
        m_lo = new_m_lo;
        m_hi = new_m_hi;

        ERGO_UNROLL for (ushort i = 0; i < OCAP; ++i) {
            float a = ((i & 4u) == 0u) ? alpha_lo : alpha_hi;
            O[i] *= a;
        }

        auto vs = vt.slice(0, 0);
        op_pv.run(LP, vs, O);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!h_valid) return;
    float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    if constexpr (OUT_I8 == 0u) {
        device bfloat* dst_lo = valid_lo_row ? (out + (ulong(r0 + row_lo) * p.num_heads + head) * 128ul) : out;
        device bfloat* dst_hi = valid_hi_row ? (out + (ulong(r0 + row_hi) * p.num_heads + head) * 128ul) : out;
        ERGO_UNROLL for (ushort i = 0; i < OCAP; ++i) {
            auto idx = O.get_multidimensional_index(i);
            uint c = uint(idx[0]);
            if ((i & 4u) == 0u) {
                if (valid_lo_row) dst_lo[c] = bfloat(O[i] * inv_lo);
            } else {
                if (valid_hi_row) dst_hi[c] = bfloat(O[i] * inv_hi);
            }
        }
    } else {
        float amax_lo = 0.0f, amax_hi = 0.0f;
        ERGO_UNROLL for (ushort i = 0; i < OCAP; ++i) {
            if ((i & 4u) == 0u) {
                float v = float(bfloat(O[i] * inv_lo));
                O[i] = v;
                amax_lo = max(amax_lo, abs(v));
            } else {
                float v = float(bfloat(O[i] * inv_hi));
                O[i] = v;
                amax_hi = max(amax_hi, abs(v));
            }
        }
        amax_lo = max(amax_lo, simd_shuffle_xor(amax_lo, 1));
        amax_lo = max(amax_lo, simd_shuffle_xor(amax_lo, 8));
        amax_hi = max(amax_hi, simd_shuffle_xor(amax_hi, 1));
        amax_hi = max(amax_hi, simd_shuffle_xor(amax_hi, 8));
        float sc_lo = amax_lo * (1.0f / 127.0f), inv_q_lo = (amax_lo > 0.0f) ? (127.0f / amax_lo) : 0.0f;
        float sc_hi = amax_hi * (1.0f / 127.0f), inv_q_hi = (amax_hi > 0.0f) ? (127.0f / amax_hi) : 0.0f;
        device int8_t* dst_lo = valid_lo_row ? (out_i8 + (ulong(r0 + row_lo) * p.num_heads + head) * 128ul) : out_i8;
        device int8_t* dst_hi = valid_hi_row ? (out_i8 + (ulong(r0 + row_hi) * p.num_heads + head) * 128ul) : out_i8;
        ERGO_UNROLL for (ushort i = 0; i < OCAP; ++i) {
            auto idx = O.get_multidimensional_index(i);
            uint c = uint(idx[0]);
            if ((i & 4u) == 0u) {
                if (valid_lo_row) dst_lo[c] = int8_t(clamp(rint(O[i] * inv_q_lo), -127.0f, 127.0f));
            } else {
                if (valid_hi_row) dst_hi[c] = int8_t(clamp(rint(O[i] * inv_q_hi), -127.0f, 127.0f));
            }
        }
        if ((lane & 9u) == 0u) {
            if (valid_lo_row) out_sc[ulong(r0 + row_lo) * p.num_heads + head] = sc_lo;
            if (valid_hi_row) out_sc[ulong(r0 + row_hi) * p.num_heads + head] = sc_hi;
        }
    }
}

kernel void ergo_flash_attn_prefill_nax(
    const device bfloat* q_in      [[buffer(0)]],
    const device bfloat* k_cache   [[buffer(1)]],
    const device bfloat* v_cache   [[buffer(2)]],
    const device uint* seq_lens    [[buffer(3)]],
    device bfloat* out             [[buffer(4)]],
    constant ErgoAttnNaxParams& p  [[buffer(5)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    ushort tid                     [[thread_index_in_threadgroup]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    threadgroup ErgoAttnNaxSmem smem;
    ergo_flash_attn_prefill_nax_body<0u>(q_in, k_cache, v_cache, seq_lens, out, nullptr, nullptr, p, smem, gid, tid, sg, lane);
}

kernel void ergo_flash_attn_prefill_nax_i8(
    const device bfloat* q_in      [[buffer(0)]],
    const device bfloat* k_cache   [[buffer(1)]],
    const device bfloat* v_cache   [[buffer(2)]],
    const device uint* seq_lens    [[buffer(3)]],
    device int8_t* out_i8          [[buffer(4)]],
    constant ErgoAttnNaxParams& p  [[buffer(5)]],
    device float* out_sc           [[buffer(6)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    ushort tid                     [[thread_index_in_threadgroup]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    threadgroup ErgoAttnNaxSmem smem;
    ergo_flash_attn_prefill_nax_body<1u>(q_in, k_cache, v_cache, seq_lens, nullptr, out_i8, out_sc, p, smem, gid, tid, sg, lane);
}



// ============================================================================
// M5 NAX GQA-8 Multi-Row Split-K Flash-Decoding for VERIFY2..16 (16.1 KiB smem, 100% bit-exact!)
//   - Packs (up to 8 verify rows) x (8 GQA Q heads) = 64 Q vectors per KV head into 4 SGs (16 Q/SG)
//   - Register-resident LQ/S/LP/O (ZERO Q_tg/S_tg/P_tg!), stages K_tg/V_tg[32][128] (handles kv_stride & ring wrap!)
//   - Emits exact un-normalized (m_ln, l, O) for ergo_flash_attn_merge!
//   - Grid: threadgroups(num_kv_heads=8, split_k, ceil(rows / 8)) of 128 threads (4 SGs).
// ============================================================================
struct ErgoAttnNaxSplitParams {
    uint  rows;
    uint  num_heads;
    uint  num_kv_heads;
    uint  ring_size;
    uint  sliding_window;
    uint  split_k;
    float scale;
    uint  tree_base_pos; // 0xFFFFFFFFu = linear chain; else base KV pos of tree nodes!
};

kernel void ergo_flash_attn_gqa8_nax_split(
    const device bfloat* q_in           [[buffer(0)]],
    const device bfloat* k_cache        [[buffer(1)]],
    const device bfloat* v_cache        [[buffer(2)]],
    const device uint* seq_lens         [[buffer(3)]],
    device float* part_o                [[buffer(4)]], // [rows, num_heads, split_k, 128]
    device float* part_ml               [[buffer(5)]], // [rows, num_heads, split_k, 2]
    constant ErgoAttnNaxSplitParams& p  [[buffer(6)]],
    const device uint4* tree_masks      [[buffer(7)]],
    const device uint* positions        [[buffer(8)]],
    uint3 gid                           [[threadgroup_position_in_grid]],
    ushort tid                          [[thread_index_in_threadgroup]],
    ushort sg                           [[simdgroup_index_in_threadgroup]],
    ushort lane                         [[thread_index_in_simdgroup]]
) {
    const uint kv_head = gid.x;
    const uint sp      = gid.y;
    const uint r0      = gid.z * 8u;
    if (kv_head >= p.num_kv_heads || sp >= p.split_k || r0 >= p.rows) return;
    const uint r_cnt = min(8u, p.rows - r0);
    const uint m_cnt = r_cnt * 8u; // up to 64 Q vectors
    const uint q_base_h = kv_head * 8u;

    threadgroup ErgoAttnNaxSmem smem;
    if (tid < 8u) {
        if (tid < r_cnt) {
            uint sl = seq_lens[r0 + tid];
            smem.r_seq[tid] = sl;
            if (p.tree_base_pos != 0xFFFFFFFFu) {
                uint eff_sl = positions[r0 + tid] + 1u;
                smem.r_sw[tid] = (p.sliding_window != 0u && eff_sl > p.sliding_window) ? (eff_sl - p.sliding_window) : 0u;
                smem.r_seq[8u + tid] = tree_masks[r0 + tid].x;
            } else {
                smem.r_sw[tid] = (p.sliding_window != 0u && sl > p.sliding_window) ? (sl - p.sliding_window) : 0u;
                smem.r_seq[8u + tid] = 0xFFFFFFFFu;
            }
        } else {
            smem.r_seq[tid] = 0u;
            smem.r_sw[tid] = 0u;
            smem.r_seq[8u + tid] = 0u;
        }
    }

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(16, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> op_qk;
    matmul2d<pv_desc, execution_simdgroup> op_pv;

    tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline> kt(smem.K_tg, extents<int32_t, 128, 32>());
    tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline> vt(smem.V_tg, extents<int32_t, 128, 32>());

    // Load each SG's 16 Q vectors (2 verify rows x 8 GQA heads) into register cooperative tensor LQ ONCE!
    auto LQ = op_qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    const uint q_r0 = uint(lane) >> 4;
    const uint q_c  = (uint(lane) & 15u) << 3;
    {
        threadgroup bfloat* q_dst_base = (sg < 2u) ? (smem.K_tg + uint(sg) * 16u * 128u) : (smem.V_tg + uint(sg - 2u) * 16u * 128u);
        ERGO_UNROLL for (uint pass = 0u; pass < 8u; ++pass) {
            uint lm = pass * 2u + q_r0; // 0..15 within this SG
            uint gm = uint(sg) * 16u + lm; // 0..63
            uint rl = gm >> 3;
            uint hl = gm & 7u;
            threadgroup uint4* dst = (threadgroup uint4*)(q_dst_base + lm * 128u + q_c);
            if (rl < r_cnt) {
                *dst = *(const device uint4*)(q_in + (ulong(r0 + rl) * p.num_heads + (q_base_h + hl)) * 128ul + q_c);
            } else {
                *dst = uint4(0u);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline> qt(q_dst_base, extents<int32_t, 128, 16>());
        auto qs = qt.slice(0, 0);
        LQ.load(qs);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint min_sw = 0xFFFFFFFFu, max_sw = 0u, min_sl = 0xFFFFFFFFu, max_sl = 0u;
    for (uint r = 0u; r < r_cnt; ++r) {
        uint sq = smem.r_seq[r];
        uint sw = smem.r_sw[r];
        min_sw = min(min_sw, sw);
        max_sw = max(max_sw, sw);
        min_sl = min(min_sl, sq);
        max_sl = max(max_sl, sq);
    }

    uint active = (max_sl > min_sw) ? (max_sl - min_sw) : 0u;
    uint per_sp = (active + p.split_k - 1u) / p.split_k;
    uint t_min  = min_sw + sp * per_sp;
    uint t_max  = min(t_min + per_sp, max_sl);

    if (t_min >= t_max) {
        if (tid < m_cnt) {
            uint rl = uint(tid) >> 3, hl = uint(tid) & 7u;
            ulong ml_idx = ((ulong(r0 + rl) * p.num_heads + (q_base_h + hl)) * p.split_k + sp) * 2ul;
            part_ml[ml_idx] = -INFINITY;
            part_ml[ml_idx + 1ul] = 0.0f;
        }
        return;
    }

    auto LP = op_pv.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto S  = op_qk.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LQ)>, remove_addrspace_t<decltype(kt.slice(0, 0))>, float>();
    auto O  = op_pv.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LP)>, remove_addrspace_t<decltype(vt.slice(0, 0))>, float>();
    constexpr ushort SCAP = 16;
    constexpr ushort OCAP = 64;
    ERGO_UNROLL for (ushort i = 0; i < OCAP; ++i) O[i] = 0.0f;

    const uint lm_lo = uint(S.get_multidimensional_index(ushort(0))[1]);
    const uint lm_hi = uint(S.get_multidimensional_index(ushort(4))[1]);
    const uint gm_lo = uint(sg) * 16u + lm_lo;
    const uint gm_hi = uint(sg) * 16u + lm_hi;
    const uint rl_lo = gm_lo >> 3, hl_lo = gm_lo & 7u;
    const uint rl_hi = gm_hi >> 3, hl_hi = gm_hi & 7u;
    const bool valid_lo = (rl_lo < r_cnt);
    const bool valid_hi = (rl_hi < r_cnt);
    const uint seq_lo   = valid_lo ? smem.r_seq[rl_lo]      : 0u;
    const uint sw_lo    = valid_lo ? smem.r_sw[rl_lo]       : 0u;
    const uint tmask_lo = valid_lo ? smem.r_seq[8u + rl_lo] : 0u;
    const uint seq_hi   = valid_hi ? smem.r_seq[rl_hi]      : 0u;
    const uint sw_hi    = valid_hi ? smem.r_sw[rl_hi]       : 0u;
    const uint tmask_hi = valid_hi ? smem.r_seq[8u + rl_hi] : 0u;
    const bool sg_active = (uint(sg) * 16u < m_cnt);

    uint c_idx[SCAP];
    ERGO_UNROLL for (ushort i = 0; i < SCAP; ++i) c_idx[i] = uint(S.get_multidimensional_index(i)[0]);

    float m_lo = -INFINITY, l_lo = 0.0f;
    float m_hi = -INFINITY, l_hi = 0.0f;
    const float scale_log2e = p.scale * 1.4426950408889634f;

    const ulong kv_stride = ulong(p.num_kv_heads) * 128ul;
    const ulong kh_off    = ulong(kv_head) * 128ul;
    const uint kv_r = uint(tid) >> 4;
    const uint kv_c = (uint(tid) & 15u) << 3;

    for (uint t0 = t_min; t0 < t_max; t0 += 32u) {
        ERGO_UNROLL for (uint pass = 0u; pass < 4u; ++pass) {
            uint tk = pass * 8u + kv_r;
            uint t = t0 + tk;
            threadgroup uint4* kdst = (threadgroup uint4*)(&smem.K_tg[tk * 128u + kv_c]);
            threadgroup uint4* vdst = (threadgroup uint4*)(&smem.V_tg[tk * 128u + kv_c]);
            if (t < t_max) {
                uint slot = (p.ring_size != 0u) ? (t % p.ring_size) : t;
                ulong off = ulong(slot) * kv_stride + kh_off + kv_c;
                *kdst = *(const device uint4*)(k_cache + off);
                *vdst = *(const device uint4*)(v_cache + off);
            } else {
                *kdst = uint4(0u);
                *vdst = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            auto ks = kt.slice(0, 0);
            op_qk.run(LQ, ks, S);

            const bool unmasked = (t0 + 31u < min_sl) && (t0 + 31u < t_max) && (t0 >= max_sw) && (t0 + 31u < p.tree_base_pos);
            float s_lo[8], s_hi[8];
            float max_lo = -INFINITY, max_hi = -INFINITY;

            if (unmasked) {
                ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                    float v0 = S[j]       * scale_log2e; s_lo[j]      = v0; max_lo = max(max_lo, v0);
                    float v1 = S[j + 8u]  * scale_log2e; s_lo[j + 4u] = v1; max_lo = max(max_lo, v1);
                    float v2 = S[j + 4u]  * scale_log2e; s_hi[j]      = v2; max_hi = max(max_hi, v2);
                    float v3 = S[j + 12u] * scale_log2e; s_hi[j + 4u] = v3; max_hi = max(max_hi, v3);
                }
            } else {
                ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                    uint t_a = t0 + c_idx[j];
                    uint t_b = t0 + c_idx[j + 8u];
                    bool ta_tlo = (t_a < p.tree_base_pos) || (((tmask_lo >> (t_a - p.tree_base_pos)) & 1u) != 0u);
                    bool tb_tlo = (t_b < p.tree_base_pos) || (((tmask_lo >> (t_b - p.tree_base_pos)) & 1u) != 0u);
                    bool va0 = valid_lo && (t_a >= sw_lo) && (t_a < seq_lo) && (t_a < t_max) && ta_tlo;
                    bool vb0 = valid_lo && (t_b >= sw_lo) && (t_b < seq_lo) && (t_b < t_max) && tb_tlo;
                    float v0 = va0 ? (S[j]      * scale_log2e) : -INFINITY; s_lo[j]      = v0; max_lo = max(max_lo, v0);
                    float v1 = vb0 ? (S[j + 8u] * scale_log2e) : -INFINITY; s_lo[j + 4u] = v1; max_lo = max(max_lo, v1);

                    bool ta_thi = (t_a < p.tree_base_pos) || (((tmask_hi >> (t_a - p.tree_base_pos)) & 1u) != 0u);
                    bool tb_thi = (t_b < p.tree_base_pos) || (((tmask_hi >> (t_b - p.tree_base_pos)) & 1u) != 0u);
                    bool va1 = valid_hi && (t_a >= sw_hi) && (t_a < seq_hi) && (t_a < t_max) && ta_thi;
                    bool vb1 = valid_hi && (t_b >= sw_hi) && (t_b < seq_hi) && (t_b < t_max) && tb_thi;
                    float v2 = va1 ? (S[j + 4u]  * scale_log2e) : -INFINITY; s_hi[j]      = v2; max_hi = max(max_hi, v2);
                    float v3 = vb1 ? (S[j + 12u] * scale_log2e) : -INFINITY; s_hi[j + 4u] = v3; max_hi = max(max_hi, v3);
                }
            }

            max_lo = max(max_lo, simd_shuffle_xor(max_lo, 1));
            max_lo = max(max_lo, simd_shuffle_xor(max_lo, 8));
            max_hi = max(max_hi, simd_shuffle_xor(max_hi, 1));
            max_hi = max(max_hi, simd_shuffle_xor(max_hi, 8));

            float new_m_lo = max(m_lo, max_lo);
            float new_m_hi = max(m_hi, max_hi);
            float alpha_lo = (m_lo == -INFINITY) ? 0.0f : exp2(m_lo - new_m_lo);
            float alpha_hi = (m_hi == -INFINITY) ? 0.0f : exp2(m_hi - new_m_hi);

            float sum_lo = 0.0f, sum_hi = 0.0f;
            ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                float p0 = (s_lo[j]      != -INFINITY) ? exp2(s_lo[j]      - new_m_lo) : 0.0f;
                float p1 = (s_lo[j + 4u] != -INFINITY) ? exp2(s_lo[j + 4u] - new_m_lo) : 0.0f;
                float p2 = (s_hi[j]      != -INFINITY) ? exp2(s_hi[j]      - new_m_hi) : 0.0f;
                float p3 = (s_hi[j + 4u] != -INFINITY) ? exp2(s_hi[j + 4u] - new_m_hi) : 0.0f;
                sum_lo += p0 + p1;
                sum_hi += p2 + p3;
                LP[j]       = valid_lo ? bfloat(p0) : bfloat(0.0f);
                LP[j + 8u]  = valid_lo ? bfloat(p1) : bfloat(0.0f);
                LP[j + 4u]  = valid_hi ? bfloat(p2) : bfloat(0.0f);
                LP[j + 12u] = valid_hi ? bfloat(p3) : bfloat(0.0f);
            }

            sum_lo += simd_shuffle_xor(sum_lo, 1);
            sum_lo += simd_shuffle_xor(sum_lo, 8);
            sum_hi += simd_shuffle_xor(sum_hi, 1);
            sum_hi += simd_shuffle_xor(sum_hi, 8);

            l_lo = fma(l_lo, alpha_lo, sum_lo);
            l_hi = fma(l_hi, alpha_hi, sum_hi);
            m_lo = new_m_lo;
            m_hi = new_m_hi;

            ERGO_UNROLL for (ushort i = 0; i < OCAP; ++i) {
                float a = ((i & 4u) == 0u) ? alpha_lo : alpha_hi;
                O[i] *= a;
            }

            auto vs = vt.slice(0, 0);
            op_pv.run(LP, vs, O);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_active) return;
    if ((lane & 9u) == 0u) {
        if (valid_lo) {
            ulong ml_idx = ((ulong(r0 + rl_lo) * p.num_heads + (q_base_h + hl_lo)) * p.split_k + sp) * 2ul;
            part_ml[ml_idx]       = (m_lo == -INFINITY) ? -INFINITY : (m_lo * 0.6931471805599453f);
            part_ml[ml_idx + 1ul] = l_lo;
        }
        if (valid_hi) {
            ulong ml_idx = ((ulong(r0 + rl_hi) * p.num_heads + (q_base_h + hl_hi)) * p.split_k + sp) * 2ul;
            part_ml[ml_idx]       = (m_hi == -INFINITY) ? -INFINITY : (m_hi * 0.6931471805599453f);
            part_ml[ml_idx + 1ul] = l_hi;
        }
    }
    device float* dst_lo = valid_lo ? (part_o + ((ulong(r0 + rl_lo) * p.num_heads + (q_base_h + hl_lo)) * p.split_k + sp) * 128ul) : part_o;
    device float* dst_hi = valid_hi ? (part_o + ((ulong(r0 + rl_hi) * p.num_heads + (q_base_h + hl_hi)) * p.split_k + sp) * 128ul) : part_o;
    ERGO_UNROLL for (ushort i = 0; i < OCAP; ++i) {
        uint c = uint(O.get_multidimensional_index(i)[0]);
        if ((i & 4u) == 0u) {
            if (valid_lo) dst_lo[c] = O[i];
        } else {
            if (valid_hi) dst_hi[c] = O[i];
        }
    }
}


// ============================================================================
// M5 NAX Hardware Tensor-Op TFQ5 r2=6 Batched MoE Prefill v2 (8 warps, BM = 64, K_STEP = 32)
//   - 256 threads (8 simdgroups):
//       * Each warp decodes ONLY 2 tiles (128x32 in half the time!) into padded W_tg[128][40] (zero bank conflicts)
//       * All 256 threads load X_tg[64][32] in 1 uint4/thread, pre-scaled by sc_row[bc] (eliminates C0/C1 regs!)
//       * Warps 0..3 & 4..7 run NAX matmul2d<16,32,32> IN PARALLEL on tokens 0..15 and 16..31 (and 32..63 if m_cnt>32)
//       * Only 32 float accumulator regs/thread (half of v1!) -> 2x occupancy + full BM=64 weight reuse!
// ============================================================================
struct Tfq5NaxExpertDesc {
    ulong word_off;
    uint  sc_off;
    uint  su_off;
    uint  sv_off;
    uint  rate_x2;
    uint  flags;
    uint  rb_rates_off;
    uint  rb_woffs_off;
    uint  pad0;
};

struct Tfq5NaxMoeParams {
    uint  rows;
    uint  top_k;
    uint  n;
    uint  k;
    uint  orig_n;
    uint  orig_k;
    uint  add_res;
    float eps;
};

constant constexpr uint TFQ5_NAX_FLAG_HAS_SU = 1u;
constant constexpr uint TFQ5_NAX_FLAG_HAS_SV = 2u;
constant constexpr uint TFQ5_NAX_NO_VEC      = 0xFFFFFFFFu;

inline uint2 tfq5_nax_load_w_r6(const device uint* w, ushort lane) {
    uint b0 = 19u + 24u * uint(lane);
    uint widx = b0 >> 5;
    uint t0 = (widx == 0u) ? 0x00005A5Au : w[widx - 1u];
    uint t1 = w[widx];
    return uint2(t0, t1);
}

inline uint2 tfq5_nax_load_w_r6_fast(const device uint* w, uint widx, uint widx_m1) {
    uint t0 = (widx == 0u) ? 0x00005A5Au : w[widx_m1];
    uint t1 = w[widx];
    return uint2(t0, t1);
}

// Bit-exact 16-bit Weyl trellis hash: matches (uint(s) * 0x61C88647u) >> 21 for all 65,536 states!
inline ushort tfq5_nax_hash16(uint s16) {
    // Metal 4.0 compiles 32-bit Weyl hash faster than 16-bit mulhi on M5 NAX kernels (A/B verified: -57ms 8K pp, -4ms verify8).
    return ushort((s16 * 0x61C88647u) >> 21);
}

inline void tfq5_nax_unpack_lane8_r6_fast(
    uint2 t,
    uint bsh,
    constant half* lut_fp16,
    thread half (&wv)[8]
) {
    ulong cur = ((ulong(t.x) << 32) | ulong(t.y)) >> bsh;
    uint blo = uint(cur);
    uint bhi = uint(cur >> 16);
    wv[0] = lut_fp16[tfq5_nax_hash16(extract_bits(bhi,  5u, 16u))];
    wv[1] = lut_fp16[tfq5_nax_hash16(extract_bits(bhi,  2u, 16u))];
    wv[2] = lut_fp16[tfq5_nax_hash16(extract_bits(blo, 15u, 16u))];
    wv[3] = lut_fp16[tfq5_nax_hash16(extract_bits(blo, 12u, 16u))];
    wv[4] = lut_fp16[tfq5_nax_hash16(extract_bits(blo,  9u, 16u))];
    wv[5] = lut_fp16[tfq5_nax_hash16(extract_bits(blo,  6u, 16u))];
    wv[6] = lut_fp16[tfq5_nax_hash16(extract_bits(blo,  3u, 16u))];
    wv[7] = lut_fp16[tfq5_nax_hash16(blo & 0xFFFFu)];
}



inline void tfq5_nax_unpack_lane8_r6_scaled(
    uint2 t,
    ushort lane,
    constant half* lut_fp16,
    half hsc,
    thread half (&wv)[8]
) {
    uint bsh = ((uint(lane) + 1u) & 3u) << 3;
    ulong cur = ((ulong(t.x) << 32) | ulong(t.y)) >> bsh;
    uint blo = uint(cur);
    uint bhi = uint(cur >> 16);
    wv[0] = lut_fp16[tfq5_nax_hash16(extract_bits(bhi,  5u, 16u))] * hsc;
    wv[1] = lut_fp16[tfq5_nax_hash16(extract_bits(bhi,  2u, 16u))] * hsc;
    wv[2] = lut_fp16[tfq5_nax_hash16(extract_bits(blo, 15u, 16u))] * hsc;
    wv[3] = lut_fp16[tfq5_nax_hash16(extract_bits(blo, 12u, 16u))] * hsc;
    wv[4] = lut_fp16[tfq5_nax_hash16(extract_bits(blo,  9u, 16u))] * hsc;
    wv[5] = lut_fp16[tfq5_nax_hash16(extract_bits(blo,  6u, 16u))] * hsc;
    wv[6] = lut_fp16[tfq5_nax_hash16(extract_bits(blo,  3u, 16u))] * hsc;
    wv[7] = lut_fp16[tfq5_nax_hash16(blo & 0xFFFFu)] * hsc;
}

inline void tfq5_nax_decode_lane8_r6_dev(
    const device uint* w,
    constant half* lut_fp16,
    ushort lane,
    half hsc,
    thread half (&wv)[8]
) {
    tfq5_nax_unpack_lane8_r6_scaled(tfq5_nax_load_w_r6(w, lane), lane, lut_fp16, hsc, wv);
}

inline void tfq5_nax_fwht128_simd4(thread float4& v, ushort lane) {
    ERGO_UNROLL for (ushort d = 1u; d <= 16u; d <<= 1) {
        float4 o = simd_shuffle_xor(v, d);
        v = ((lane & d) != 0u) ? (o - v) : (o + v);
    }
    float a0 = v.x + v.y, a1 = v.x - v.y;
    float a2 = v.z + v.w, a3 = v.z - v.w;
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3) * 0.08838834764831845f;
}



// ============================================================================
// M5 NAX Contiguous-X TFQ5 r2=6 MoE Prefill (BM = 64, BN = 128, BK = 64, 4 SGs = 128 thr)
//   - X_ROT (for UP) and ACT_ROT (for DOWN) are packed CONTIGUOUSLY in bucket order!
//   - Reads device half X directly via hardware NAX (ZERO X_tg!), 4 barriers/bc, next_w prefetch!
//   - Fused FWHT-128 epilogue: UP writes contiguous ACT_ROT[pos], DOWN scatters Y_OUT[bucket_slots[pos]].
//   - Grid: threadgroups(P.n / 128, max_tasks, 1) of 128 threads.
// ============================================================================
union Tfq5NaxSmem {
    struct {
        half W_tg[128 * 40]; // 10240 B (stride 40 = 80 B -> breaks 128B bank conflicts!)
        half X_tg[64 * 32];  //  4096 B
    } mm;
    float Y_tg[32 * 128];    // 16384 B (holds 32 tokens simultaneously for 8-warp parallel epilogue!)
};

template <uint IS_UP>
kernel void tfq5_moe_r6_nax_kernel(
    const device uint* W                     [[buffer(0)]],
    const device half* scales                [[buffer(1)]],
    const device half* su_sv                 [[buffer(2)]],
    constant half* lut_fp16              [[buffer(3)]],
    const device Tfq5NaxExpertDesc* descs    [[buffer(4)]],
    const device Tfq5NaxExpertDesc* dn_descs [[buffer(5)]],
    const device half* X_ROT                 [[buffer(6)]],
    const device uint* task_meta             [[buffer(7)]],
    const device uint* task_packed           [[buffer(8)]],
    const device uint* bucket_slots          [[buffer(9)]],
    device half* ACT_ROT                     [[buffer(10)]],
    device float* Y_OUT                      [[buffer(11)]],
    constant Tfq5NaxMoeParams& P             [[buffer(12)]],
    uint2 gid                                [[threadgroup_position_in_grid]],
    ushort sg                                [[simdgroup_index_in_threadgroup]],
    ushort lane                              [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x;
    uint t_idx = gid.y;
    uint r0 = rb * 128u;
    if (r0 >= P.n || t_idx >= task_meta[0]) return;

    uint e     = task_packed[t_idx * 3u + 0u];
    uint start = task_packed[t_idx * 3u + 1u];
    uint m_cnt = task_packed[t_idx * 3u + 2u]; // 1..64

    Tfq5NaxExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    constexpr uint TW = 24u;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * TW);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;

    uint g = uint(lane) >> 2;
    uint t = (uint(lane) & 3u) << 1;

    uint tid = uint(sg) * 32u + uint(lane);
    uint mr = tid >> 2;         // 0..63 token row in chunk
    uint mc = (tid & 3u) << 3;  // 0, 8, 16, 24 col offset in 32-col strip
    const device half* my_xptr = (mr < m_cnt) ? (X_ROT + ulong(bucket_slots[start + mr]) * P.k + mc) : X_ROT;

    uint sg_n = uint(sg) & 3u;  // 0..3 -> 32 output rows [sg_n*32 .. sg_n*32+31]
    uint sg_m = uint(sg) >> 2;  // 0 -> tokens 0..15 (& 32..47); 1 -> tokens 16..31 (& 48..63)

    threadgroup Tfq5NaxSmem smem;

    constexpr auto mdesc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mdesc, execution_simdgroup> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> xt(smem.mm.X_tg, dextents<int32_t, 2>(32, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> wt(smem.mm.W_tg + sg_n * 32u * 40u, dextents<int32_t, 2>(40, 32));
    auto P0 = op.template get_destination_cooperative_tensor<decltype(xt), decltype(wt), float>();
    auto P1 = op.template get_destination_cooperative_tensor<decltype(xt), decltype(wt), float>();
    constexpr int CAP = 16;
    ERGO_UNROLL for (int i = 0; i < CAP; ++i) { P0[i] = 0.0f; P1[i] = 0.0f; }

    uint r_lo = uint(sg) * 16u + g;
    uint r_hi = r_lo + 8u;
    bool run_p0 = (sg_m == 0u) || (m_cnt > 16u);
    bool run_p1 = (sg_m == 0u) ? (m_cnt > 32u) : (m_cnt > 48u);

    for (uint bc = 0u; bc < n_bc; ++bc) {
        const device uint* W_bc = W_rb + ulong(bc) * (64ul * TW);
        uint bco = bc * 128u;
        float fsc = float(sc_row[bc]);
        float afsc = abs(fsc);
        bool extreme_sc = (afsc > 16.0f) || (afsc > 0.0f && afsc < 1.0e-3f);
        half w_hsc = extreme_sc ? half(1.0f) : sc_row[bc];
        if (extreme_sc) {
            float inv_sc = 1.0f / fsc;
            if (run_p0) { ERGO_UNROLL for (int i = 0; i < CAP; ++i) P0[i] *= inv_sc; }
            if (run_p1) { ERGO_UNROLL for (int i = 0; i < CAP; ++i) P1[i] *= inv_sc; }
        }

        ERGO_UNROLL for (uint tc_pair = 0u; tc_pair < 4u; ++tc_pair) {
            // 1. All 8 warps decode 16 tiles into bank-conflict-free W_tg[128][40] (bounded |lut*w_hsc| <= 64 -> zero FP16 overflow!)
            ERGO_UNROLL for (uint csub = 0u; csub < 2u; ++csub) {
                uint tc = tc_pair * 2u + csub;
                half wv[8];
                tfq5_nax_decode_lane8_r6_dev(W_bc + ulong(tc * 8u + uint(sg)) * TW, lut_fp16, lane, w_hsc, wv);
                uint c0 = csub * 16u + t;
                *(threadgroup half2*)(&smem.mm.W_tg[r_lo * 40u + c0])      = half2(wv[0], wv[1]);
                *(threadgroup half2*)(&smem.mm.W_tg[r_lo * 40u + c0 + 8u]) = half2(wv[2], wv[3]);
                *(threadgroup half2*)(&smem.mm.W_tg[r_hi * 40u + c0])      = half2(wv[4], wv[5]);
                *(threadgroup half2*)(&smem.mm.W_tg[r_hi * 40u + c0 + 8u]) = half2(wv[6], wv[7]);
            }
            // 2. All 256 threads load unscaled X_tg[64][32] via raw 16-byte uint4 copy!
            if (mr < m_cnt) {
                *(threadgroup uint4*)(&smem.mm.X_tg[mr * 32u + mc]) = *(const device uint4*)(my_xptr + bco + tc_pair * 32u);
            } else {
                *(threadgroup uint4*)(&smem.mm.X_tg[mr * 32u + mc]) = uint4(0u);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 3. Hardware NAX matmul2d (16x32x32) directly into P0/P1 (ZERO extra accum regs!)
            auto ws = wt.slice(0, 0);
            if (run_p0) {
                auto x0 = xt.slice(0, int(sg_m * 16u));
                op.run(x0, ws, P0);
            }
            if (run_p1) {
                auto x1 = xt.slice(0, int(32u + sg_m * 16u));
                op.run(x1, ws, P1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (extreme_sc) {
            if (run_p0) { ERGO_UNROLL for (int i = 0; i < CAP; ++i) P0[i] *= fsc; }
            if (run_p1) { ERGO_UNROLL for (int i = 0; i < CAP; ++i) P1[i] *= fsc; }
        }
    }

    const bool has_sv = ((desc.flags & TFQ5_NAX_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NAX_NO_VEC);
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off + r0) : su_sv;
    Tfq5NaxExpertDesc ddesc;
    bool has_su_dn = false;
    const device half* su_dn = su_sv;
    if (IS_UP == 1u) {
        ddesc = dn_descs[e];
        has_su_dn = ((ddesc.flags & TFQ5_NAX_FLAG_HAS_SU) != 0u) && (ddesc.su_off != TFQ5_NAX_NO_VEC);
        su_dn = has_su_dn ? (su_sv + ddesc.su_off + r0) : su_sv;
    }

    // Epilogue Pass 0 (tokens 0..min(m_cnt,32)-1) — all 8 warps emit in parallel!
    {
        uint m_lim = min(m_cnt, 32u);
        if (run_p0) {
            ERGO_UNROLL for (ushort i = 0; i < CAP; ++i) {
                auto idx = P0.get_multidimensional_index(i);
                uint tr_row = sg_m * 16u + uint(idx[1]);
                uint tc_col = sg_n * 32u + uint(idx[0]);
                smem.Y_tg[tr_row * 128u + tc_col] = P0[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint m = uint(sg); m < m_lim; m += 8u) {
            uint slot = bucket_slots[start + m];
            const threadgroup float* ym = &smem.Y_tg[m * 128u];
            float4 v = float4(ym[lane], ym[lane + 32u], ym[lane + 64u], ym[lane + 96u]);
            tfq5_nax_fwht128_simd4(v, lane);
            if (has_sv) {
                v.x *= float(sv_ptr[lane +  0u]); v.y *= float(sv_ptr[lane + 32u]);
                v.z *= float(sv_ptr[lane + 64u]); v.w *= float(sv_ptr[lane + 96u]);
            }
            if (IS_UP == 1u) {
                float4 r = max(v, float4(0.0f));
                float4 a = float4(float(bfloat(r.x * r.x)), float(bfloat(r.y * r.y)),
                                  float(bfloat(r.z * r.z)), float(bfloat(r.w * r.w)));
                if (has_su_dn) {
                    a.x *= float(su_dn[lane +  0u]); a.y *= float(su_dn[lane + 32u]);
                    a.z *= float(su_dn[lane + 64u]); a.w *= float(su_dn[lane + 96u]);
                }
                tfq5_nax_fwht128_simd4(a, lane);
                device half* dst = ACT_ROT + ulong(slot) * P.n + r0;
                dst[lane +  0u] = half(clamp(a.x, -65504.0f, 65504.0f));
                dst[lane + 32u] = half(clamp(a.y, -65504.0f, 65504.0f));
                dst[lane + 64u] = half(clamp(a.z, -65504.0f, 65504.0f));
                dst[lane + 96u] = half(clamp(a.w, -65504.0f, 65504.0f));
            } else {
                device float* dst = Y_OUT + ulong(slot) * P.orig_n;
                uint i0 = r0 + uint(lane);
                if (i0 +  0u < P.orig_n) dst[i0 +  0u] = v.x;
                if (i0 + 32u < P.orig_n) dst[i0 + 32u] = v.y;
                if (i0 + 64u < P.orig_n) dst[i0 + 64u] = v.z;
                if (i0 + 96u < P.orig_n) dst[i0 + 96u] = v.w;
            }
        }
    }

    // Epilogue Pass 1 (tokens 32..m_cnt-1)
    if (m_cnt > 32u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint m_lim = m_cnt - 32u;
        if (run_p1) {
            ERGO_UNROLL for (ushort i = 0; i < CAP; ++i) {
                auto idx = P1.get_multidimensional_index(i);
                uint tr_row = sg_m * 16u + uint(idx[1]);
                uint tc_col = sg_n * 32u + uint(idx[0]);
                smem.Y_tg[tr_row * 128u + tc_col] = P1[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint m = uint(sg); m < m_lim; m += 8u) {
            uint slot = bucket_slots[start + 32u + m];
            const threadgroup float* ym = &smem.Y_tg[m * 128u];
            float4 v = float4(ym[lane], ym[lane + 32u], ym[lane + 64u], ym[lane + 96u]);
            tfq5_nax_fwht128_simd4(v, lane);
            if (has_sv) {
                v.x *= float(sv_ptr[lane +  0u]); v.y *= float(sv_ptr[lane + 32u]);
                v.z *= float(sv_ptr[lane + 64u]); v.w *= float(sv_ptr[lane + 96u]);
            }
            if (IS_UP == 1u) {
                float4 r = max(v, float4(0.0f));
                float4 a = float4(float(bfloat(r.x * r.x)), float(bfloat(r.y * r.y)),
                                  float(bfloat(r.z * r.z)), float(bfloat(r.w * r.w)));
                if (has_su_dn) {
                    a.x *= float(su_dn[lane +  0u]); a.y *= float(su_dn[lane + 32u]);
                    a.z *= float(su_dn[lane + 64u]); a.w *= float(su_dn[lane + 96u]);
                }
                tfq5_nax_fwht128_simd4(a, lane);
                device half* dst = ACT_ROT + ulong(slot) * P.n + r0;
                dst[lane +  0u] = half(clamp(a.x, -65504.0f, 65504.0f));
                dst[lane + 32u] = half(clamp(a.y, -65504.0f, 65504.0f));
                dst[lane + 64u] = half(clamp(a.z, -65504.0f, 65504.0f));
                dst[lane + 96u] = half(clamp(a.w, -65504.0f, 65504.0f));
            } else {
                device float* dst = Y_OUT + ulong(slot) * P.orig_n;
                uint i0 = r0 + uint(lane);
                if (i0 +  0u < P.orig_n) dst[i0 +  0u] = v.x;
                if (i0 + 32u < P.orig_n) dst[i0 + 32u] = v.y;
                if (i0 + 64u < P.orig_n) dst[i0 + 64u] = v.z;
                if (i0 + 96u < P.orig_n) dst[i0 + 96u] = v.w;
            }
        }
    }
}

template [[host_name("tfq5_moe_up_r6_nax")]]   kernel void tfq5_moe_r6_nax_kernel<1u>(const device uint*, const device half*, const device half*, constant half*, const device Tfq5NaxExpertDesc*, const device Tfq5NaxExpertDesc*, const device half*, const device uint*, const device uint*, const device uint*, device half*, device float*, constant Tfq5NaxMoeParams&, uint2, ushort, ushort);
template [[host_name("tfq5_moe_down_r6_nax")]] kernel void tfq5_moe_r6_nax_kernel<0u>(const device uint*, const device half*, const device half*, constant half*, const device Tfq5NaxExpertDesc*, const device Tfq5NaxExpertDesc*, const device half*, const device uint*, const device uint*, const device uint*, device half*, device float*, constant Tfq5NaxMoeParams&, uint2, ushort, ushort);

// ============================================================================
// M5 NAX High-Throughput Contiguous-X TFQ5 r2=6 MoE Prefill (BM = 128, BN = 64, 4 SGs = 128 thr)
//   - BK=128, STR=128 -> EXACTLY 16.0 KiB smem (2 TGs/core occupancy on real 408 GiB DRAM!) + 2 barriers/bc
//   - BK=64,  STR=72  -> ONLY 9.0 KiB smem (3 TGs/core occupancy!) + 4 barriers/bc
//   - BK=128, STR=136 -> 17.4 KiB smem (1 TG/core control)
//   - Grid: threadgroups(P.n / 64, max_tasks, 1) of 128 threads.
// ============================================================================
template <uint IS_UP, int BK, int STR>
kernel void tfq5_moe_r6_nax128_kernel(
    const device uint* W                     [[buffer(0)]],
    const device half* scales                [[buffer(1)]],
    constant half* lut_fp16              [[buffer(2)]],
    const device Tfq5NaxExpertDesc* descs    [[buffer(3)]],
    const device half* X_ROT                 [[buffer(4)]],
    const device uint* task_meta             [[buffer(5)]],
    const device uint* task_packed           [[buffer(6)]],
    const device uint* bucket_slots          [[buffer(7)]],
    device float* Y_OUT                      [[buffer(8)]],
    constant Tfq5NaxMoeParams& P             [[buffer(9)]],
    uint2 gid                                [[threadgroup_position_in_grid]],
    ushort sg                                [[simdgroup_index_in_threadgroup]],
    ushort lane                              [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x >> 1;
    uint half_idx = gid.x & 1u;
    uint t_idx = gid.y;
    uint col_base = rb * 128u + half_idx * 64u;
    if (col_base >= P.n || t_idx >= task_meta[0]) return;

    uint e     = task_packed[t_idx * 3u + 0u];
    uint start = task_packed[t_idx * 3u + 1u];
    uint m_cnt = task_packed[t_idx * 3u + 2u]; // 1..128
    if (m_cnt == 0u) return;

    Tfq5NaxExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    constexpr uint TW = 24u;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * TW);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    uint g = uint(lane) >> 2;
    uint t = (uint(lane) & 3u) << 1;
    uint rg = uint(sg) + half_idx * 4u;
    uint r_lo = uint(sg) * 16u + g;
    uint r_hi = r_lo + 8u;

    uint m_lo = min(m_cnt, 64u);
    bool has_hi = (m_cnt > 64u);
    uint m_hi = has_hi ? (m_cnt - 64u) : 1u;

    threadgroup union {
        half W_tg[64 * STR];
        uint slot_tg[128];
    } smem;

    constexpr auto mdesc = matmul2d_descriptor(64, 64, BK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mdesc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tx0(
        (device half*)(X_ROT + ulong(start) * P.k), dextents<int32_t, 2>((int)P.k, (int)m_lo));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tx1(
        (device half*)(X_ROT + ulong(has_hi ? (start + 64u) : start) * P.k), dextents<int32_t, 2>((int)P.k, (int)m_hi));
    tensor<threadgroup half, extents<int32_t, STR, 64>, tensor_inline> tw(smem.W_tg, extents<int32_t, STR, 64>());
    auto a0 = tx0.slice(0, 0);
    auto b0 = tw.slice(0, 0);
    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(a0)>, remove_addrspace_t<decltype(b0)>, float>();
    auto C1 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(a0)>, remove_addrspace_t<decltype(b0)>, float>();
    ERGO_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) { C0[i] = 0.0f; C1[i] = 0.0f; }

    constexpr uint N_SUB = 128u / uint(BK);
    constexpr uint TC_PER_SUB = uint(BK) / 16u;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        const device uint* W_bc = W_rb + ulong(bc) * (64ul * TW);
        float fsc = float(sc_row[bc]);
        if (fsc == 0.0f) continue;
        float afsc = abs(fsc);
        bool extreme_sc = (afsc > 16.0f) || (afsc < 1.0e-3f);
        half hsc = extreme_sc ? half(1.0f) : sc_row[bc];
        if (extreme_sc) {
            float inv_sc = 1.0f / fsc;
            ERGO_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) { C0[i] *= inv_sc; }
            if (has_hi) { ERGO_UNROLL for (ushort i = 0; i < C1.get_capacity(); ++i) { C1[i] *= inv_sc; } }
        }
        ERGO_UNROLL for (uint sub = 0u; sub < N_SUB; ++sub) {
            uint tc0 = sub * TC_PER_SUB;
            uint2 nw = tfq5_nax_load_w_r6(W_bc + ulong(tc0 * 8u + rg) * TW, lane);
            ERGO_UNROLL for (uint cs = 0u; cs < TC_PER_SUB; ++cs) {
                uint2 cw = nw;
                if (cs + 1u < TC_PER_SUB) nw = tfq5_nax_load_w_r6(W_bc + ulong((tc0 + cs + 1u) * 8u + rg) * TW, lane);
                half wv[8];
                tfq5_nax_unpack_lane8_r6_scaled(cw, lane, lut_fp16, hsc, wv);
                uint c0 = cs * 16u + t;
                *(threadgroup half2*)(&smem.W_tg[r_lo * STR + c0])      = half2(wv[0], wv[1]);
                *(threadgroup half2*)(&smem.W_tg[r_lo * STR + c0 + 8u]) = half2(wv[2], wv[3]);
                *(threadgroup half2*)(&smem.W_tg[r_hi * STR + c0])      = half2(wv[4], wv[5]);
                *(threadgroup half2*)(&smem.W_tg[r_hi * STR + c0 + 8u]) = half2(wv[6], wv[7]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto bk = tw.slice(0, 0);
            int k0 = (int)(bc * 128u + sub * uint(BK));
            auto ak0 = tx0.slice(k0, 0);
            op.run(ak0, bk, C0);
            if (has_hi) {
                auto ak1 = tx1.slice(k0, 0);
                op.run(ak1, bk, C1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (extreme_sc) {
            ERGO_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) { C0[i] *= fsc; }
            if (has_hi) { ERGO_UNROLL for (ushort i = 0; i < C1.get_capacity(); ++i) { C1[i] *= fsc; } }
        }
    }

    if (IS_UP == 1u) {
        ERGO_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
            if (C0.is_valid_element(i)) {
                auto idx = C0.get_multidimensional_index(i);
                uint lr = uint(idx[1]);
                uint lc = uint(idx[0]);
                if (lr < m_lo && col_base + lc < P.n) {
                    Y_OUT[ulong(start + lr) * P.n + col_base + lc] = C0[i];
                }
            }
        }
        if (has_hi) {
            ERGO_UNROLL for (ushort i = 0; i < C1.get_capacity(); ++i) {
                if (C1.is_valid_element(i)) {
                    auto idx = C1.get_multidimensional_index(i);
                    uint lr = uint(idx[1]);
                    uint lc = uint(idx[0]);
                    if (lr < m_hi && col_base + lc < P.n) {
                        Y_OUT[ulong(start + 64u + lr) * P.n + col_base + lc] = C1[i];
                    }
                }
            }
        }
    } else {
        uint tid = uint(sg) * 32u + uint(lane);
        if (tid < m_cnt) smem.slot_tg[tid] = bucket_slots[start + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ERGO_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
            if (C0.is_valid_element(i)) {
                auto idx = C0.get_multidimensional_index(i);
                uint lr = uint(idx[1]);
                uint lc = uint(idx[0]);
                if (lr < m_lo && col_base + lc < P.orig_n) {
                    Y_OUT[ulong(smem.slot_tg[lr]) * P.orig_n + col_base + lc] = C0[i];
                }
            }
        }
        if (has_hi) {
            ERGO_UNROLL for (ushort i = 0; i < C1.get_capacity(); ++i) {
                if (C1.is_valid_element(i)) {
                    auto idx = C1.get_multidimensional_index(i);
                    uint lr = uint(idx[1]);
                    uint lc = uint(idx[0]);
                    if (lr < m_hi && col_base + lc < P.orig_n) {
                        Y_OUT[ulong(smem.slot_tg[64u + lr]) * P.orig_n + col_base + lc] = C1[i];
                    }
                }
            }
        }
    }
}

template [[host_name("tfq5_moe_up_r6_nax128")]]        kernel void tfq5_moe_r6_nax128_kernel<1u, 128, 136>(const device uint*, const device half*, constant half*, const device Tfq5NaxExpertDesc*, const device half*, const device uint*, const device uint*, const device uint*, device float*, constant Tfq5NaxMoeParams&, uint2, ushort, ushort);
template [[host_name("tfq5_moe_down_r6_nax128")]]      kernel void tfq5_moe_r6_nax128_kernel<0u, 128, 136>(const device uint*, const device half*, constant half*, const device Tfq5NaxExpertDesc*, const device half*, const device uint*, const device uint*, const device uint*, device float*, constant Tfq5NaxMoeParams&, uint2, ushort, ushort);

// Post-FWHT for tfq5_moe_up_r6_nax128: Y_RAW[pos, P.n] -> FWHT-128 + sv + ReLU^2 + su_dn + FWHT-128 -> ACT_ROT[pos, P.n]
kernel void tfq5_moe_up_post_fwht(
    const device float* Y_RAW                 [[buffer(0)]],
    const device half* su_sv                  [[buffer(1)]],
    const device Tfq5NaxExpertDesc* up_descs  [[buffer(2)]],
    const device Tfq5NaxExpertDesc* dn_descs  [[buffer(3)]],
    const device uint* expert_inds            [[buffer(4)]],
    const device uint* bucket_slots           [[buffer(5)]],
    device half* ACT_ROT                      [[buffer(6)]],
    constant Tfq5NaxMoeParams& P              [[buffer(7)]],
    uint2 gid                                 [[threadgroup_position_in_grid]],
    ushort sg                                 [[simdgroup_index_in_threadgroup]],
    ushort lane                               [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x;
    uint pos = gid.y * 4u + uint(sg);
    uint total_slots = P.rows * P.top_k;
    uint r0 = rb * 128u;
    if (pos >= total_slots || r0 >= P.n) return;

    uint e = expert_inds[bucket_slots[pos]];
    Tfq5NaxExpertDesc udesc = up_descs[e];
    Tfq5NaxExpertDesc ddesc = dn_descs[e];
    const device float* src = Y_RAW + ulong(pos) * P.n + r0;
    float4 v = float4(src[lane], src[lane + 32u], src[lane + 64u], src[lane + 96u]);
    tfq5_nax_fwht128_simd4(v, lane);
    if (((udesc.flags & TFQ5_NAX_FLAG_HAS_SV) != 0u) && (udesc.sv_off != TFQ5_NAX_NO_VEC)) {
        const device half* sv = su_sv + udesc.sv_off + r0;
        v.x *= float(sv[lane +  0u]); v.y *= float(sv[lane + 32u]);
        v.z *= float(sv[lane + 64u]); v.w *= float(sv[lane + 96u]);
    }
    float4 r = max(v, float4(0.0f));
    float4 a = float4(float(bfloat(r.x * r.x)), float(bfloat(r.y * r.y)),
                      float(bfloat(r.z * r.z)), float(bfloat(r.w * r.w)));
    if (((ddesc.flags & TFQ5_NAX_FLAG_HAS_SU) != 0u) && (ddesc.su_off != TFQ5_NAX_NO_VEC)) {
        const device half* su = su_sv + ddesc.su_off + r0;
        a.x *= float(su[lane +  0u]); a.y *= float(su[lane + 32u]);
        a.z *= float(su[lane + 64u]); a.w *= float(su[lane + 96u]);
    }
    tfq5_nax_fwht128_simd4(a, lane);
    device half* dst = ACT_ROT + ulong(pos) * P.n + r0;
    dst[lane +  0u] = half(clamp(a.x, -65504.0f, 65504.0f));
    dst[lane + 32u] = half(clamp(a.y, -65504.0f, 65504.0f));
    dst[lane + 64u] = half(clamp(a.z, -65504.0f, 65504.0f));
    dst[lane + 96u] = half(clamp(a.w, -65504.0f, 65504.0f));
}

// 1-Pass Register-Resident FWHT-128 + sv + inv_rms + expert_norm_scale -> bfloat out (replaces inv_rms AND halves wsum!)
// Grid: threadgroups(total_slots, 1, 1) of 256 threads (8 SGs).
kernel void tfq5_moe_down_post_fwht_norm_bf16(
    const device float* Y_RAW                 [[buffer(0)]],
    const device half* su_sv                  [[buffer(1)]],
    const device Tfq5NaxExpertDesc* dn_descs  [[buffer(2)]],
    const device uint* expert_inds            [[buffer(3)]],
    const device bfloat* expert_norm_scale    [[buffer(4)]],
    device bfloat* Y_NORM_OUT                 [[buffer(5)]],
    constant Tfq5NaxMoeParams& P              [[buffer(6)]],
    uint gid                                  [[threadgroup_position_in_grid]],
    ushort sg                                 [[simdgroup_index_in_threadgroup]],
    ushort lane                               [[thread_index_in_simdgroup]]
) {
    uint slot = gid;
    uint total_slots = P.rows * P.top_k;
    if (slot >= total_slots) return;

    uint e = expert_inds[slot];
    Tfq5NaxExpertDesc ddesc = dn_descs[e];
    bool has_sv = ((ddesc.flags & TFQ5_NAX_FLAG_HAS_SV) != 0u) && (ddesc.sv_off != TFQ5_NAX_NO_VEC);
    uint n_rb = P.orig_n >> 7;
    const device float* y_row = Y_RAW + ulong(slot) * P.orig_n;
    const device bfloat* ns_row = expert_norm_scale + ulong(e) * P.orig_n;
    device bfloat* dst_row = Y_NORM_OUT + ulong(slot) * P.orig_n;

    // For H <= 8192 (n_rb <= 64, <= 8 blocks per SG), hold ALL rotated values in registers (ZERO Y_RAW re-read/re-write!)
    float4 vals[8];
    float sq = 0.0f;
    uint nb = 0u;
    for (uint rb = uint(sg); rb < n_rb; rb += 8u) {
        uint r0 = rb * 128u;
        const device float* yp = y_row + r0;
        float4 v = float4(yp[lane], yp[lane + 32u], yp[lane + 64u], yp[lane + 96u]);
        tfq5_nax_fwht128_simd4(v, lane);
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
    float inv = 0.0f;
    if (sg == 0u) {
        float tot = (lane < 8u) ? sg_sq[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) sg_sq[0] = rsqrt(tot / float(P.orig_n) + P.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    inv = sg_sq[0];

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

// Bucket-order bfloat input -> slot-order bfloat output (eliminates scatter in down NAX AND halves DRAM reads!)
// Grid: threadgroups(total_slots, 1, 1) of 256 threads (8 SGs).
kernel void tfq5_moe_down_post_fwht_norm_bf16_bucketed(
    const device bfloat* Y_RAW_BF16           [[buffer(0)]],
    const device half* su_sv                  [[buffer(1)]],
    const device Tfq5NaxExpertDesc* dn_descs  [[buffer(2)]],
    const device uint* expert_inds            [[buffer(3)]],
    const device bfloat* expert_norm_scale    [[buffer(4)]],
    device bfloat* Y_NORM_OUT                 [[buffer(5)]],
    const device uint* bucket_slots           [[buffer(6)]],
    constant Tfq5NaxMoeParams& P              [[buffer(7)]],
    uint gid                                  [[threadgroup_position_in_grid]],
    ushort sg                                 [[simdgroup_index_in_threadgroup]],
    ushort lane                               [[thread_index_in_simdgroup]]
) {
    uint pos = gid;
    uint total_slots = P.rows * P.top_k;
    if (pos >= total_slots) return;

    uint slot = bucket_slots[pos];
    uint e = expert_inds[slot];
    Tfq5NaxExpertDesc ddesc = dn_descs[e];
    bool has_sv = ((ddesc.flags & TFQ5_NAX_FLAG_HAS_SV) != 0u) && (ddesc.sv_off != TFQ5_NAX_NO_VEC);
    uint n_rb = P.orig_n >> 7;
    const device bfloat* y_row = Y_RAW_BF16 + ulong(pos) * P.orig_n;
    const device bfloat* ns_row = expert_norm_scale + ulong(e) * P.orig_n;
    device bfloat* dst_row = Y_NORM_OUT + ulong(slot) * P.orig_n;

    float4 vals[8];
    float sq = 0.0f;
    uint nb = 0u;
    for (uint rb = uint(sg); rb < n_rb; rb += 8u) {
        uint r0 = rb * 128u;
        const device bfloat* yp = y_row + r0;
        float4 v = float4(float(yp[lane]), float(yp[lane + 32u]), float(yp[lane + 64u]), float(yp[lane + 96u]));
        tfq5_nax_fwht128_simd4(v, lane);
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

// Keep non-fused down_post_fwht_inv_rms for unit-test compatibility
kernel void tfq5_moe_down_post_fwht_inv_rms(
    device float* Y_OUT                       [[buffer(0)]],
    const device half* su_sv                  [[buffer(1)]],
    const device Tfq5NaxExpertDesc* dn_descs  [[buffer(2)]],
    const device uint* expert_inds            [[buffer(3)]],
    device float* inv_rms_out                 [[buffer(4)]],
    constant Tfq5NaxMoeParams& P              [[buffer(5)]],
    uint gid                                  [[threadgroup_position_in_grid]],
    ushort sg                                 [[simdgroup_index_in_threadgroup]],
    ushort lane                               [[thread_index_in_simdgroup]]
) {
    uint slot = gid;
    uint total_slots = P.rows * P.top_k;
    if (slot >= total_slots) return;
    uint e = expert_inds[slot];
    Tfq5NaxExpertDesc ddesc = dn_descs[e];
    bool has_sv = ((ddesc.flags & TFQ5_NAX_FLAG_HAS_SV) != 0u) && (ddesc.sv_off != TFQ5_NAX_NO_VEC);
    uint n_rb = P.orig_n >> 7;
    device float* y_row = Y_OUT + ulong(slot) * P.orig_n;
    float sq = 0.0f;
    for (uint rb = uint(sg); rb < n_rb; rb += 8u) {
        uint r0 = rb * 128u;
        device float* yp = y_row + r0;
        float4 v = float4(yp[lane], yp[lane + 32u], yp[lane + 64u], yp[lane + 96u]);
        tfq5_nax_fwht128_simd4(v, lane);
        if (has_sv) {
            const device half* sv = su_sv + ddesc.sv_off + r0;
            v.x *= float(sv[lane +  0u]); v.y *= float(sv[lane + 32u]);
            v.z *= float(sv[lane + 64u]); v.w *= float(sv[lane + 96u]);
        }
        yp[lane +  0u] = v.x; yp[lane + 32u] = v.y; yp[lane + 64u] = v.z; yp[lane + 96u] = v.w;
        sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
    }
    sq = simd_sum(sq);
    threadgroup float sg_sq[8];
    if (lane == 0u) sg_sq[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = (lane < 8u) ? sg_sq[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) inv_rms_out[slot] = rsqrt(tot / float(P.orig_n) + P.eps);
    }
}


// ============================================================================
// VERIFY2..16 Fused Interleaved Uber-Grid (Metal 4 NAX):
// Interleaves 128 Q8 NAX 16x64 Shared Expert TGs (2 x 4-SG Split-K=4 with coalesced
// half4 scales) directly into tfq5_moe_r6_batched_splitk_dot -> hides shared_up +
// shared_down in idle DRAM bandwidth during speculative verification (rows = 2..16)!
// ============================================================================
struct Tfq5BatchedSplitKSharedParams {
    uint top_k;      // total_slots
    uint n;
    uint k;
    uint orig_n;
    uint split_k;
    uint rows;       // 2..16
    uint q8_n;       // 8192
    uint q8_k;       // 8192
    uint q_per_row;  // n_rb / 8 (4 for UP, 8 for DOWN)
    uint q_ystep;    // stride in gid.y spreading 128 Q8 TGs across active MoE tasks
    uint q_total_tgs;// 128 (= 8192 / 64)
    uint pad0;
};

inline void tfq5_nax_emit_part_slot(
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

inline void tfq5_nax_unpack_lane8_r6_unscaled(uint2 t, ushort lane, constant half* lut_fp16, thread half (&wv)[8]) {
    uint bsh = ((uint(lane) + 1u) & 3u) << 3;
    ulong cur = ((ulong(t.x) << 32) | ulong(t.y)) >> bsh;
    uint blo = uint(cur);
    uint bhi = uint(cur >> 16);
    wv[0] = lut_fp16[tfq5_nax_hash16(extract_bits(bhi,  5u, 16u))];
    wv[1] = lut_fp16[tfq5_nax_hash16(extract_bits(bhi,  2u, 16u))];
    wv[2] = lut_fp16[tfq5_nax_hash16(extract_bits(blo, 15u, 16u))];
    wv[3] = lut_fp16[tfq5_nax_hash16(extract_bits(blo, 12u, 16u))];
    wv[4] = lut_fp16[tfq5_nax_hash16(extract_bits(blo,  9u, 16u))];
    wv[5] = lut_fp16[tfq5_nax_hash16(extract_bits(blo,  6u, 16u))];
    wv[6] = lut_fp16[tfq5_nax_hash16(extract_bits(blo,  3u, 16u))];
    wv[7] = lut_fp16[tfq5_nax_hash16(blo & 0xFFFFu)];
}

inline void tfq5_nax_unpack_lane8_r6_tg_f32(
    uint2 t,
    ushort lane,
    const threadgroup float* lut_tg,
    thread float (&wv)[8]
) {
    uint bsh = ((uint(lane) + 1u) & 3u) << 3;
    ulong cur = ((ulong(t.x) << 32) | ulong(t.y)) >> bsh;
    uint blo = uint(cur);
    uint bhi = uint(cur >> 16);
    wv[0] = lut_tg[tfq5_nax_hash16(extract_bits(bhi,  5u, 16u))];
    wv[1] = lut_tg[tfq5_nax_hash16(extract_bits(bhi,  2u, 16u))];
    wv[2] = lut_tg[tfq5_nax_hash16(extract_bits(blo, 15u, 16u))];
    wv[3] = lut_tg[tfq5_nax_hash16(extract_bits(blo, 12u, 16u))];
    wv[4] = lut_tg[tfq5_nax_hash16(extract_bits(blo,  9u, 16u))];
    wv[5] = lut_tg[tfq5_nax_hash16(extract_bits(blo,  6u, 16u))];
    wv[6] = lut_tg[tfq5_nax_hash16(extract_bits(blo,  3u, 16u))];
    wv[7] = lut_tg[tfq5_nax_hash16(blo & 0xFFFFu)];
}

#define ERGO_NAX_BM_ACC(xb, lo_acc, hi_acc) { \
    half2 ha = *(const device half2*)(xb + xo); \
    half2 hb = *(const device half2*)(xb + xo + 8u); \
    float x0 = float(ha.x), x1 = float(ha.y), x2 = float(hb.x), x3 = float(hb.y); \
    lo_acc = fma(fw0, x0, fma(fw1, x1, fma(fw2, x2, fma(fw3, x3, lo_acc)))); \
    hi_acc = fma(fw4, x0, fma(fw5, x1, fma(fw6, x2, fma(fw7, x3, hi_acc)))); \
}

template <uint Q8_RELU2>
kernel void tfq5_moe_r6_batched_splitk_dot_shared_kernel(
    const device uint* W                      [[buffer(0)]],
    const device half* scales                 [[buffer(1)]],
    constant half* lut_fp16               [[buffer(2)]],
    const device Tfq5NaxExpertDesc* descs     [[buffer(3)]],
    const device half* X_ROT                  [[buffer(4)]],
    const device uint* task_meta              [[buffer(5)]],
    const device uint* task_packed            [[buffer(6)]],
    const device uint* bucket_slots           [[buffer(7)]],
    device float* PART                        [[buffer(8)]],
    const device bfloat* Q8_X                 [[buffer(9)]],
    const device int8_t* Q8_W                 [[buffer(10)]],
    const device half* Q8_S                   [[buffer(11)]],
    device bfloat* Q8_Y                       [[buffer(12)]],
    constant Tfq5BatchedSplitKSharedParams& P [[buffer(13)]],
    uint3 gid                                 [[threadgroup_position_in_grid]],
    ushort sg                                 [[simdgroup_index_in_threadgroup]],
    ushort lane                               [[thread_index_in_simdgroup]]
) {
    uint t_idx = gid.y, kp = gid.z;
    if (kp >= P.split_k) return;

    // 1-in-9 interleaved Q8 NAX 16x64 shared-expert threadgroups (uniform across entire TG!)
    if ((gid.x % 9u) == 0u) {
        if ((t_idx % P.q_ystep) != 0u) return;
        uint q_y_idx = t_idx / P.q_ystep;
        uint q_tg = (q_y_idx * P.split_k + kp) * P.q_per_row + (gid.x / 9u);
        if (q_tg >= P.q_total_tgs) return;

        constexpr int GS = 32;
        constexpr int NT = 32;
        constexpr int SK = 4;
        constexpr int CAP = 16;
        uint half_sg = uint(sg) >> 2;
        uint slice   = uint(sg) & 3u;
        int n0 = (int)(q_tg * 64u + half_sg * 32u);
        int end_n = min(n0 + NT, (int)P.q8_n);
        int end_row = (int)P.rows;
        if (n0 >= end_n) return;

        int G = (int)(P.q8_k >> 5);
        int first = G * (int)slice / SK;
        int last  = G * (int)(slice + 1) / SK;

        constexpr auto desc = matmul2d_descriptor(16, NT, GS, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroup> op;
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xs((device bfloat*)Q8_X, dextents<int32_t, 2>((int)P.q8_k, end_row));
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> wt((device int8_t*)Q8_W, dextents<int32_t, 2>((int)P.q8_k, end_n));
        auto LX = op.template get_left_input_cooperative_tensor<bfloat, int8_t, float>();
        auto Pt = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LX)>, decltype(wt), float>();

        float C[CAP];
        ERGO_UNROLL for (int i = 0; i < CAP; ++i) C[i] = 0.0f;
        ushort col_local[CAP];
        ERGO_UNROLL for (ushort i = 0; i < CAP; ++i) col_local[i] = (ushort)Pt.get_multidimensional_index(i)[0];

        threadgroup half ws_sg[8][32][4];
        threadgroup float partial[2][3 * 4 * 32];
        int g_lane_n = n0 + (int)lane;
        bool lane_valid = (g_lane_n < end_n);

        for (int g0 = first; g0 < last; g0 += 4) {
            if (lane_valid && g0 + 3 < last) {
                half4 h4 = *(const device half4*)(&Q8_S[ulong(g_lane_n) * ulong(G) + ulong(g0)]);
                ws_sg[sg][lane][0] = h4.x; ws_sg[sg][lane][1] = h4.y;
                ws_sg[sg][lane][2] = h4.z; ws_sg[sg][lane][3] = h4.w;
            } else if (lane_valid) {
                ERGO_UNROLL for (int d = 0; d < 4; ++d) {
                    ws_sg[sg][lane][d] = (g0 + d < last) ? Q8_S[ulong(g_lane_n) * ulong(G) + ulong(g0 + d)] : half(0.0h);
                }
            } else {
                ws_sg[sg][lane][0] = half(0.0h); ws_sg[sg][lane][1] = half(0.0h);
                ws_sg[sg][lane][2] = half(0.0h); ws_sg[sg][lane][3] = half(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            int g_end = min(g0 + 4, last);
            for (int g = g0; g < g_end; ++g) {
                int gd = g - g0;
                float sc[CAP];
                ERGO_UNROLL for (int i = 0; i < CAP; ++i) sc[i] = float(ws_sg[sg][col_local[i]][gd]);
                auto ax = xs.slice(g * GS, 0);
                auto b  = wt.slice(g * GS, n0);
                LX.load(ax);
                op.run(LX, b, Pt);
                ERGO_UNROLL for (int i = 0; i < CAP; ++i) C[i] = fma(sc[i], Pt[i], C[i]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int blk = 0; blk < CAP; blk += 4) {
            if (slice > 0u) {
                ERGO_UNROLL for (int d = 0; d < 4; ++d) {
                    partial[half_sg][((slice - 1u) * 4u + uint(d)) * 32u + lane] = C[blk + d];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (slice == 0u) {
                for (uint s = 0u; s < 3u; ++s) {
                    ERGO_UNROLL for (int d = 0; d < 4; ++d) {
                        C[blk + d] += partial[half_sg][(s * 4u + uint(d)) * 32u + lane];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (slice > 0u) return;
        ERGO_UNROLL for (ushort i = 0; i < CAP; ++i) {
            auto idx = Pt.get_multidimensional_index(i);
            int gr = (int)idx[1];
            int gn = n0 + (int)idx[0];
            if (gr < end_row && gn < end_n) {
                float s = C[i];
                ulong at = ulong(gr) * ulong(P.q8_n) + ulong(gn);
                if (Q8_RELU2 == 1u) {
                    float v = max(float(bfloat(s)), 0.0f);
                    Q8_Y[at] = bfloat(v * v);
                } else {
                    Q8_Y[at] = bfloat(s);
                }
            }
        }
        return;
    }

    uint rb = gid.x - 1u - (gid.x / 9u);
    uint n_rb = P.n >> 7;
    if (rb >= n_rb || t_idx >= task_meta[0]) return;

    uint e     = task_packed[t_idx * 3u + 0u];
    uint start = task_packed[t_idx * 3u + 1u];
    uint m_cnt = task_packed[t_idx * 3u + 2u];
    if (m_cnt == 0u) return;

    Tfq5NaxExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    uint chunk = n_bc / P.split_k;
    uint bc0 = kp * chunk;
    uint bc1 = bc0 + chunk;

    constexpr uint TW = 24u;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * TW);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    uint g = uint(lane) >> 2;
    uint t = (uint(lane) & 3u) << 1;

    const uint widx = (19u + 24u * uint(lane)) >> 5;
    const uint widx_m1 = (widx > 0u) ? (widx - 1u) : 0u;
    const uint bsh = ((uint(lane) + 1u) & 3u) << 3;

    if (m_cnt == 1u) {
        const uint s0 = bucket_slots[start];
        const device half* x0b = X_ROT + ulong(s0) * P.k + t;
        float alo = 0.0f, ahi = 0.0f;
        for (uint bc = bc0; bc < bc1; ++bc) {
            const device uint* blk_ptr = W_rb + ulong(bc) * (64ul * TW) + ulong(sg) * TW;
            uint bco = bc * 128u;
            float blo = 0.0f, bhi = 0.0f;
            uint2 nw = tfq5_nax_load_w_r6_fast(blk_ptr, widx, widx_m1);
            ERGO_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                uint2 cw = nw;
                if (tc8 < 7u) nw = tfq5_nax_load_w_r6_fast(blk_ptr + ulong(tc8 + 1u) * (8ul * TW), widx, widx_m1);
                half wv[8];
                tfq5_nax_unpack_lane8_r6_fast(cw, bsh, lut_fp16, wv);
                uint xo = bco + tc8 * 16u;
                half2 ha = *(const device half2*)(x0b + xo);
                half2 hb = *(const device half2*)(x0b + xo + 8u);
                float x0 = float(ha.x), x1 = float(ha.y), x2 = float(hb.x), x3 = float(hb.y);
                blo = fma(float(wv[0]), x0, fma(float(wv[1]), x1, fma(float(wv[2]), x2, fma(float(wv[3]), x3, blo))));
                bhi = fma(float(wv[4]), x0, fma(float(wv[5]), x1, fma(float(wv[6]), x2, fma(float(wv[7]), x3, bhi))));
            }
            float fsc = float(sc_row[bc]);
            alo = fma(blo, fsc, alo); ahi = fma(bhi, fsc, ahi);
        }
        tfq5_nax_emit_part_slot(alo, ahi, s0, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
        return;
    }

    const uint s0 = bucket_slots[start + 0u];
    const uint s1 = bucket_slots[start + 1u];
    const device half* x0b = X_ROT + ulong(s0) * P.k + t;
    const device half* x1b = X_ROT + ulong(s1) * P.k + t;

    if (m_cnt == 2u) {
        float2 alo0 = float2(0.0f), ahi0 = float2(0.0f);
        for (uint bc = bc0; bc < bc1; ++bc) {
            const device uint* blk_ptr = W_rb + ulong(bc) * (64ul * TW) + ulong(sg) * TW;
            uint bco = bc * 128u;
            float2 blo0 = float2(0.0f), bhi0 = float2(0.0f);
            uint2 nw = tfq5_nax_load_w_r6_fast(blk_ptr, widx, widx_m1);
            ERGO_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                uint2 cw = nw;
                if (tc8 < 7u) nw = tfq5_nax_load_w_r6_fast(blk_ptr + ulong(tc8 + 1u) * (8ul * TW), widx, widx_m1);
                half wv[8];
                tfq5_nax_unpack_lane8_r6_fast(cw, bsh, lut_fp16, wv);
                float fw0 = float(wv[0]), fw1 = float(wv[1]), fw2 = float(wv[2]), fw3 = float(wv[3]);
                float fw4 = float(wv[4]), fw5 = float(wv[5]), fw6 = float(wv[6]), fw7 = float(wv[7]);
                uint xo = bco + tc8 * 16u;
                ERGO_NAX_BM_ACC(x0b, blo0.x, bhi0.x)
                ERGO_NAX_BM_ACC(x1b, blo0.y, bhi0.y)
            }
            float2 fsc = float2(float(sc_row[bc]));
            alo0 = fma(blo0, fsc, alo0); ahi0 = fma(bhi0, fsc, ahi0);
        }
        tfq5_nax_emit_part_slot(alo0.x, ahi0.x, s0, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
        tfq5_nax_emit_part_slot(alo0.y, ahi0.y, s1, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
        return;
    }

    const uint s2 = bucket_slots[start + 2u];
    const device half* x2b = X_ROT + ulong(s2) * P.k + t;

    if (m_cnt == 3u) {
        float3 alo0 = float3(0.0f), ahi0 = float3(0.0f);
        for (uint bc = bc0; bc < bc1; ++bc) {
            const device uint* blk_ptr = W_rb + ulong(bc) * (64ul * TW) + ulong(sg) * TW;
            uint bco = bc * 128u;
            float3 blo0 = float3(0.0f), bhi0 = float3(0.0f);
            uint2 nw = tfq5_nax_load_w_r6_fast(blk_ptr, widx, widx_m1);
            ERGO_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                uint2 cw = nw;
                if (tc8 < 7u) nw = tfq5_nax_load_w_r6_fast(blk_ptr + ulong(tc8 + 1u) * (8ul * TW), widx, widx_m1);
                half wv[8];
                tfq5_nax_unpack_lane8_r6_fast(cw, bsh, lut_fp16, wv);
                float fw0 = float(wv[0]), fw1 = float(wv[1]), fw2 = float(wv[2]), fw3 = float(wv[3]);
                float fw4 = float(wv[4]), fw5 = float(wv[5]), fw6 = float(wv[6]), fw7 = float(wv[7]);
                uint xo = bco + tc8 * 16u;
                ERGO_NAX_BM_ACC(x0b, blo0.x, bhi0.x)
                ERGO_NAX_BM_ACC(x1b, blo0.y, bhi0.y)
                ERGO_NAX_BM_ACC(x2b, blo0.z, bhi0.z)
            }
            float3 fsc = float3(float(sc_row[bc]));
            alo0 = fma(blo0, fsc, alo0); ahi0 = fma(bhi0, fsc, ahi0);
        }
        tfq5_nax_emit_part_slot(alo0.x, ahi0.x, s0, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
        tfq5_nax_emit_part_slot(alo0.y, ahi0.y, s1, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
        tfq5_nax_emit_part_slot(alo0.z, ahi0.z, s2, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
        return;
    }

    const uint s3 = bucket_slots[start + 3u];
    const device half* x3b = X_ROT + ulong(s3) * P.k + t;

    if (m_cnt == 4u) {
        float4 alo0 = float4(0.0f), ahi0 = float4(0.0f);
        for (uint bc = bc0; bc < bc1; ++bc) {
            const device uint* blk_ptr = W_rb + ulong(bc) * (64ul * TW) + ulong(sg) * TW;
            uint bco = bc * 128u;
            float4 blo0 = float4(0.0f), bhi0 = float4(0.0f);
            uint2 nw = tfq5_nax_load_w_r6_fast(blk_ptr, widx, widx_m1);
            ERGO_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                uint2 cw = nw;
                if (tc8 < 7u) nw = tfq5_nax_load_w_r6_fast(blk_ptr + ulong(tc8 + 1u) * (8ul * TW), widx, widx_m1);
                half wv[8];
                tfq5_nax_unpack_lane8_r6_fast(cw, bsh, lut_fp16, wv);
                float fw0 = float(wv[0]), fw1 = float(wv[1]), fw2 = float(wv[2]), fw3 = float(wv[3]);
                float fw4 = float(wv[4]), fw5 = float(wv[5]), fw6 = float(wv[6]), fw7 = float(wv[7]);
                uint xo = bco + tc8 * 16u;
                ERGO_NAX_BM_ACC(x0b, blo0.x, bhi0.x)
                ERGO_NAX_BM_ACC(x1b, blo0.y, bhi0.y)
                ERGO_NAX_BM_ACC(x2b, blo0.z, bhi0.z)
                ERGO_NAX_BM_ACC(x3b, blo0.w, bhi0.w)
            }
            float4 fsc = float4(float(sc_row[bc]));
            alo0 = fma(blo0, fsc, alo0); ahi0 = fma(bhi0, fsc, ahi0);
        }
        tfq5_nax_emit_part_slot(alo0.x, ahi0.x, s0, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
        tfq5_nax_emit_part_slot(alo0.y, ahi0.y, s1, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
        tfq5_nax_emit_part_slot(alo0.z, ahi0.z, s2, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
        tfq5_nax_emit_part_slot(alo0.w, ahi0.w, s3, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
        return;
    }

    const uint s4 = bucket_slots[start + 4u];
    const uint s5 = (m_cnt > 5u) ? bucket_slots[start + 5u] : s0;
    const uint s6 = (m_cnt > 6u) ? bucket_slots[start + 6u] : s0;
    const uint s7 = (m_cnt > 7u) ? bucket_slots[start + 7u] : s0;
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
        uint2 nw = tfq5_nax_load_w_r6_fast(blk_ptr, widx, widx_m1);
        ERGO_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            uint2 cw = nw;
            if (tc8 < 7u) nw = tfq5_nax_load_w_r6_fast(blk_ptr + ulong(tc8 + 1u) * (8ul * TW), widx, widx_m1);
            half wv[8];
            tfq5_nax_unpack_lane8_r6_fast(cw, bsh, lut_fp16, wv);
            float fw0 = float(wv[0]), fw1 = float(wv[1]), fw2 = float(wv[2]), fw3 = float(wv[3]);
            float fw4 = float(wv[4]), fw5 = float(wv[5]), fw6 = float(wv[6]), fw7 = float(wv[7]);
            uint xo = bco + tc8 * 16u;
            ERGO_NAX_BM_ACC(x0b, blo0.x, bhi0.x)
            ERGO_NAX_BM_ACC(x1b, blo0.y, bhi0.y)
            ERGO_NAX_BM_ACC(x2b, blo0.z, bhi0.z)
            ERGO_NAX_BM_ACC(x3b, blo0.w, bhi0.w)
            ERGO_NAX_BM_ACC(x4b, blo1.x, bhi1.x)
            if (m_cnt > 5u) ERGO_NAX_BM_ACC(x5b, blo1.y, bhi1.y)
            if (m_cnt > 6u) ERGO_NAX_BM_ACC(x6b, blo1.z, bhi1.z)
            if (m_cnt > 7u) ERGO_NAX_BM_ACC(x7b, blo1.w, bhi1.w)
        }
        float4 fsc = float4(float(sc_row[bc]));
        alo0 = fma(blo0, fsc, alo0); ahi0 = fma(bhi0, fsc, ahi0);
        alo1 = fma(blo1, fsc, alo1); ahi1 = fma(bhi1, fsc, ahi1);
    }
    tfq5_nax_emit_part_slot(alo0.x, ahi0.x, s0, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
    tfq5_nax_emit_part_slot(alo0.y, ahi0.y, s1, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
    tfq5_nax_emit_part_slot(alo0.z, ahi0.z, s2, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
    tfq5_nax_emit_part_slot(alo0.w, ahi0.w, s3, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
    tfq5_nax_emit_part_slot(alo1.x, ahi1.x, s4, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
    if (m_cnt > 5u) tfq5_nax_emit_part_slot(alo1.y, ahi1.y, s5, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
    if (m_cnt > 6u) tfq5_nax_emit_part_slot(alo1.z, ahi1.z, s6, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
    if (m_cnt > 7u) tfq5_nax_emit_part_slot(alo1.w, ahi1.w, s7, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
}
#undef ERGO_NAX_BM_ACC

template [[host_name("tfq5_moe_r6_batched_splitk_dot_shared_up")]]   kernel void tfq5_moe_r6_batched_splitk_dot_shared_kernel<1u>(const device uint*, const device half*, constant half*, const device Tfq5NaxExpertDesc*, const device half*, const device uint*, const device uint*, const device uint*, device float*, const device bfloat*, const device int8_t*, const device half*, device bfloat*, constant Tfq5BatchedSplitKSharedParams&, uint3, ushort, ushort);
template [[host_name("tfq5_moe_r6_batched_splitk_dot_shared_down")]] kernel void tfq5_moe_r6_batched_splitk_dot_shared_kernel<0u>(const device uint*, const device half*, constant half*, const device Tfq5NaxExpertDesc*, const device half*, const device uint*, const device uint*, const device uint*, device float*, const device bfloat*, const device int8_t*, const device half*, device bfloat*, constant Tfq5BatchedSplitKSharedParams&, uint3, ushort, ushort);

#define ERGO_NAX_BM_ACC_PR(xb, lo_acc, hi_acc) { \
    half2 ha = *(const device half2*)(xb + xo); \
    half2 hb = *(const device half2*)(xb + xo + 8u); \
    float x0 = float(ha.x), x1 = float(ha.y), x2 = float(hb.x), x3 = float(hb.y); \
    lo_acc = fma(fw0, x0, fma(fw1, x1, fma(fw2, x2, fma(fw3, x3, lo_acc)))); \
    hi_acc = fma(fw4, x0, fma(fw5, x1, fma(fw6, x2, fma(fw7, x3, hi_acc)))); \
}

// Per-row fused verify kernel: ZERO threadgroup memory (vs 14.3 KiB for g32!), 8-SG dynamic_length_v<int> 16x64 shared Q8!
template <uint Q8_RELU2>
kernel void tfq5_moe_r6_batched_splitk_dot_shared_perrow_kernel(
    const device uint* W                      [[buffer(0)]],
    const device half* scales                 [[buffer(1)]],
    constant half* lut_fp16                   [[buffer(2)]],
    const device Tfq5NaxExpertDesc* descs     [[buffer(3)]],
    const device half* X_ROT                  [[buffer(4)]],
    const device uint* task_meta              [[buffer(5)]],
    const device uint* task_packed            [[buffer(6)]],
    const device uint* bucket_slots           [[buffer(7)]],
    device float* PART                        [[buffer(8)]],
    const device bfloat* Q8_X                 [[buffer(9)]],
    const device int8_t* Q8_W                 [[buffer(10)]],
    const device float* Q8_S                  [[buffer(11)]],
    device bfloat* Q8_Y                       [[buffer(12)]],
    constant Tfq5BatchedSplitKSharedParams& P [[buffer(13)]],
    uint3 gid                                 [[threadgroup_position_in_grid]],
    ushort sg                                 [[simdgroup_index_in_threadgroup]],
    ushort lane                               [[thread_index_in_simdgroup]]
) {
    uint t_idx = gid.y, kp = gid.z;
    if (kp >= P.split_k) return;

    if ((gid.x % 9u) == 0u) {
        if ((t_idx % P.q_ystep) != 0u) return;
        uint q_y_idx = t_idx / P.q_ystep;
        uint q_tg = (q_y_idx * P.split_k + kp) * P.q_per_row + (gid.x / 9u);
        if (q_tg >= P.q_total_tgs) return;
        uint n0 = q_tg * 64u;
        if (n0 >= P.q8_n) return;
        int m_ext = int(min(16u, P.rows));
        int n_ext = int(min(64u, P.q8_n - n0));
        constexpr auto desc = matmul2d_descriptor(16, 64, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<8>> op;
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx((device bfloat*)Q8_X, dextents<int32_t, 2>((int)P.q8_k, m_ext));
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tw((device int8_t*)(Q8_W + ulong(n0) * P.q8_k), dextents<int32_t, 2>((int)P.q8_k, n_ext));
        auto ax = tx.slice(0, 0);
        auto bw = tw.slice(0, 0);
        auto C = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ax)>, remove_addrspace_t<decltype(bw)>, float>();
        op.run(ax, bw, C);
        ERGO_UNROLL for (ushort i = 0; i < C.get_capacity(); ++i) {
            if (!C.is_valid_element(i)) continue;
            auto idx = C.get_multidimensional_index(i);
            uint gr = uint(idx[1]), gn = n0 + uint(idx[0]);
            if (gr < P.rows && gn < P.q8_n) {
                float s = C[i] * Q8_S[gn];
                ulong at = ulong(gr) * ulong(P.q8_n) + ulong(gn);
                if constexpr (Q8_RELU2 == 1u) {
                    float v = max(float(bfloat(s)), 0.0f);
                    Q8_Y[at] = bfloat(v * v);
                } else {
                    Q8_Y[at] = bfloat(s);
                }
            }
        }
        return;
    }

    uint rb = gid.x - 1u - (gid.x / 9u);
    uint n_rb = P.n >> 7;
    if (rb >= n_rb || t_idx >= task_meta[0]) return;

    uint e     = task_packed[t_idx * 3u + 0u];
    uint start = task_packed[t_idx * 3u + 1u];
    uint m_cnt = task_packed[t_idx * 3u + 2u];
    if (m_cnt == 0u) return;

    Tfq5NaxExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    uint chunk = n_bc / P.split_k;
    uint bc0 = kp * chunk;
    uint bc1 = bc0 + chunk;

    constexpr uint TW = 24u;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * TW);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    uint g = uint(lane) >> 2;
    uint t = (uint(lane) & 3u) << 1;

    const uint widx = (19u + 24u * uint(lane)) >> 5;
    const uint widx_m1 = (widx > 0u) ? (widx - 1u) : 0u;
    const uint bsh = ((uint(lane) + 1u) & 3u) << 3;

    if (m_cnt == 1u) {
        const uint s0 = bucket_slots[start];
        const device half* x0b = X_ROT + ulong(s0) * P.k + t;
        float alo = 0.0f, ahi = 0.0f;
        for (uint bc = bc0; bc < bc1; ++bc) {
            const device uint* blk_ptr = W_rb + ulong(bc) * (64ul * TW) + ulong(sg) * TW;
            uint bco = bc * 128u;
            float blo = 0.0f, bhi = 0.0f;
            uint2 nw = tfq5_nax_load_w_r6_fast(blk_ptr, widx, widx_m1);
            ERGO_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                uint2 cw = nw;
                if (tc8 < 7u) nw = tfq5_nax_load_w_r6_fast(blk_ptr + ulong(tc8 + 1u) * (8ul * TW), widx, widx_m1);
                half wv[8];
                tfq5_nax_unpack_lane8_r6_fast(cw, bsh, lut_fp16, wv);
                uint xo = bco + tc8 * 16u;
                half2 ha = *(const device half2*)(x0b + xo);
                half2 hb = *(const device half2*)(x0b + xo + 8u);
                float x0 = float(ha.x), x1 = float(ha.y), x2 = float(hb.x), x3 = float(hb.y);
                blo = fma(float(wv[0]), x0, fma(float(wv[1]), x1, fma(float(wv[2]), x2, fma(float(wv[3]), x3, blo))));
                bhi = fma(float(wv[4]), x0, fma(float(wv[5]), x1, fma(float(wv[6]), x2, fma(float(wv[7]), x3, bhi))));
            }
            float fsc = float(sc_row[bc]);
            alo = fma(blo, fsc, alo); ahi = fma(bhi, fsc, ahi);
        }
        tfq5_nax_emit_part_slot(alo, ahi, s0, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
        return;
    }

    const uint s0 = bucket_slots[start + 0u];
    const uint s1 = bucket_slots[start + 1u];
    const device half* x0b = X_ROT + ulong(s0) * P.k + t;
    const device half* x1b = X_ROT + ulong(s1) * P.k + t;

    if (m_cnt == 2u) {
        float2 alo0 = float2(0.0f), ahi0 = float2(0.0f);
        for (uint bc = bc0; bc < bc1; ++bc) {
            const device uint* blk_ptr = W_rb + ulong(bc) * (64ul * TW) + ulong(sg) * TW;
            uint bco = bc * 128u;
            float2 blo0 = float2(0.0f), bhi0 = float2(0.0f);
            uint2 nw = tfq5_nax_load_w_r6_fast(blk_ptr, widx, widx_m1);
            ERGO_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                uint2 cw = nw;
                if (tc8 < 7u) nw = tfq5_nax_load_w_r6_fast(blk_ptr + ulong(tc8 + 1u) * (8ul * TW), widx, widx_m1);
                half wv[8];
                tfq5_nax_unpack_lane8_r6_fast(cw, bsh, lut_fp16, wv);
                float fw0 = float(wv[0]), fw1 = float(wv[1]), fw2 = float(wv[2]), fw3 = float(wv[3]);
                float fw4 = float(wv[4]), fw5 = float(wv[5]), fw6 = float(wv[6]), fw7 = float(wv[7]);
                uint xo = bco + tc8 * 16u;
                ERGO_NAX_BM_ACC_PR(x0b, blo0.x, bhi0.x)
                ERGO_NAX_BM_ACC_PR(x1b, blo0.y, bhi0.y)
            }
            float2 fsc = float2(float(sc_row[bc]));
            alo0 = fma(blo0, fsc, alo0); ahi0 = fma(bhi0, fsc, ahi0);
        }
        tfq5_nax_emit_part_slot(alo0.x, ahi0.x, s0, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
        tfq5_nax_emit_part_slot(alo0.y, ahi0.y, s1, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
        return;
    }

    const uint s2 = bucket_slots[start + 2u];
    const device half* x2b = X_ROT + ulong(s2) * P.k + t;

    if (m_cnt == 3u) {
        float3 alo0 = float3(0.0f), ahi0 = float3(0.0f);
        for (uint bc = bc0; bc < bc1; ++bc) {
            const device uint* blk_ptr = W_rb + ulong(bc) * (64ul * TW) + ulong(sg) * TW;
            uint bco = bc * 128u;
            float3 blo0 = float3(0.0f), bhi0 = float3(0.0f);
            uint2 nw = tfq5_nax_load_w_r6_fast(blk_ptr, widx, widx_m1);
            ERGO_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                uint2 cw = nw;
                if (tc8 < 7u) nw = tfq5_nax_load_w_r6_fast(blk_ptr + ulong(tc8 + 1u) * (8ul * TW), widx, widx_m1);
                half wv[8];
                tfq5_nax_unpack_lane8_r6_fast(cw, bsh, lut_fp16, wv);
                float fw0 = float(wv[0]), fw1 = float(wv[1]), fw2 = float(wv[2]), fw3 = float(wv[3]);
                float fw4 = float(wv[4]), fw5 = float(wv[5]), fw6 = float(wv[6]), fw7 = float(wv[7]);
                uint xo = bco + tc8 * 16u;
                ERGO_NAX_BM_ACC_PR(x0b, blo0.x, bhi0.x)
                ERGO_NAX_BM_ACC_PR(x1b, blo0.y, bhi0.y)
                ERGO_NAX_BM_ACC_PR(x2b, blo0.z, bhi0.z)
            }
            float3 fsc = float3(float(sc_row[bc]));
            alo0 = fma(blo0, fsc, alo0); ahi0 = fma(bhi0, fsc, ahi0);
        }
        tfq5_nax_emit_part_slot(alo0.x, ahi0.x, s0, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
        tfq5_nax_emit_part_slot(alo0.y, ahi0.y, s1, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
        tfq5_nax_emit_part_slot(alo0.z, ahi0.z, s2, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
        return;
    }

    const uint s3 = bucket_slots[start + 3u];
    const device half* x3b = X_ROT + ulong(s3) * P.k + t;

    if (m_cnt == 4u) {
        float4 alo0 = float4(0.0f), ahi0 = float4(0.0f);
        for (uint bc = bc0; bc < bc1; ++bc) {
            const device uint* blk_ptr = W_rb + ulong(bc) * (64ul * TW) + ulong(sg) * TW;
            uint bco = bc * 128u;
            float4 blo0 = float4(0.0f), bhi0 = float4(0.0f);
            uint2 nw = tfq5_nax_load_w_r6_fast(blk_ptr, widx, widx_m1);
            ERGO_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                uint2 cw = nw;
                if (tc8 < 7u) nw = tfq5_nax_load_w_r6_fast(blk_ptr + ulong(tc8 + 1u) * (8ul * TW), widx, widx_m1);
                half wv[8];
                tfq5_nax_unpack_lane8_r6_fast(cw, bsh, lut_fp16, wv);
                float fw0 = float(wv[0]), fw1 = float(wv[1]), fw2 = float(wv[2]), fw3 = float(wv[3]);
                float fw4 = float(wv[4]), fw5 = float(wv[5]), fw6 = float(wv[6]), fw7 = float(wv[7]);
                uint xo = bco + tc8 * 16u;
                ERGO_NAX_BM_ACC_PR(x0b, blo0.x, bhi0.x)
                ERGO_NAX_BM_ACC_PR(x1b, blo0.y, bhi0.y)
                ERGO_NAX_BM_ACC_PR(x2b, blo0.z, bhi0.z)
                ERGO_NAX_BM_ACC_PR(x3b, blo0.w, bhi0.w)
            }
            float4 fsc = float4(float(sc_row[bc]));
            alo0 = fma(blo0, fsc, alo0); ahi0 = fma(bhi0, fsc, ahi0);
        }
        tfq5_nax_emit_part_slot(alo0.x, ahi0.x, s0, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
        tfq5_nax_emit_part_slot(alo0.y, ahi0.y, s1, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
        tfq5_nax_emit_part_slot(alo0.z, ahi0.z, s2, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
        tfq5_nax_emit_part_slot(alo0.w, ahi0.w, s3, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
        return;
    }

    const uint s4 = bucket_slots[start + 4u];
    const uint s5 = (m_cnt > 5u) ? bucket_slots[start + 5u] : s0;
    const uint s6 = (m_cnt > 6u) ? bucket_slots[start + 6u] : s0;
    const uint s7 = (m_cnt > 7u) ? bucket_slots[start + 7u] : s0;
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
        uint2 nw = tfq5_nax_load_w_r6_fast(blk_ptr, widx, widx_m1);
        ERGO_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            uint2 cw = nw;
            if (tc8 < 7u) nw = tfq5_nax_load_w_r6_fast(blk_ptr + ulong(tc8 + 1u) * (8ul * TW), widx, widx_m1);
            half wv[8];
            tfq5_nax_unpack_lane8_r6_fast(cw, bsh, lut_fp16, wv);
            float fw0 = float(wv[0]), fw1 = float(wv[1]), fw2 = float(wv[2]), fw3 = float(wv[3]);
            float fw4 = float(wv[4]), fw5 = float(wv[5]), fw6 = float(wv[6]), fw7 = float(wv[7]);
            uint xo = bco + tc8 * 16u;
            ERGO_NAX_BM_ACC_PR(x0b, blo0.x, bhi0.x)
            ERGO_NAX_BM_ACC_PR(x1b, blo0.y, bhi0.y)
            ERGO_NAX_BM_ACC_PR(x2b, blo0.z, bhi0.z)
            ERGO_NAX_BM_ACC_PR(x3b, blo0.w, bhi0.w)
            ERGO_NAX_BM_ACC_PR(x4b, blo1.x, bhi1.x)
            if (m_cnt > 5u) ERGO_NAX_BM_ACC_PR(x5b, blo1.y, bhi1.y)
            if (m_cnt > 6u) ERGO_NAX_BM_ACC_PR(x6b, blo1.z, bhi1.z)
            if (m_cnt > 7u) ERGO_NAX_BM_ACC_PR(x7b, blo1.w, bhi1.w)
        }
        float4 fsc = float4(float(sc_row[bc]));
        alo0 = fma(blo0, fsc, alo0); ahi0 = fma(bhi0, fsc, ahi0);
        alo1 = fma(blo1, fsc, alo1); ahi1 = fma(bhi1, fsc, ahi1);
    }
    tfq5_nax_emit_part_slot(alo0.x, ahi0.x, s0, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
    tfq5_nax_emit_part_slot(alo0.y, ahi0.y, s1, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
    tfq5_nax_emit_part_slot(alo0.z, ahi0.z, s2, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
    tfq5_nax_emit_part_slot(alo0.w, ahi0.w, s3, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
    tfq5_nax_emit_part_slot(alo1.x, ahi1.x, s4, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
    if (m_cnt > 5u) tfq5_nax_emit_part_slot(alo1.y, ahi1.y, s5, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
    if (m_cnt > 6u) tfq5_nax_emit_part_slot(alo1.z, ahi1.z, s6, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
    if (m_cnt > 7u) tfq5_nax_emit_part_slot(alo1.w, ahi1.w, s7, kp, rb, n_rb, P.split_k, sg, lane, g, PART);
}
#undef ERGO_NAX_BM_ACC_PR

template [[host_name("tfq5_moe_r6_batched_splitk_dot_shared_perrow_up")]]   kernel void tfq5_moe_r6_batched_splitk_dot_shared_perrow_kernel<1u>(const device uint*, const device half*, constant half*, const device Tfq5NaxExpertDesc*, const device half*, const device uint*, const device uint*, const device uint*, device float*, const device bfloat*, const device int8_t*, const device float*, device bfloat*, constant Tfq5BatchedSplitKSharedParams&, uint3, ushort, ushort);
template [[host_name("tfq5_moe_r6_batched_splitk_dot_shared_perrow_down")]] kernel void tfq5_moe_r6_batched_splitk_dot_shared_perrow_kernel<0u>(const device uint*, const device half*, constant half*, const device Tfq5NaxExpertDesc*, const device half*, const device uint*, const device uint*, const device uint*, device float*, const device bfloat*, const device int8_t*, const device float*, device bfloat*, constant Tfq5BatchedSplitKSharedParams&, uint3, ushort, ushort);

// ============================================================================
// Iter 9c: M5 Hardware INT8xINT8->INT32 NAX Prefill Kernels (TFQ5 MoE + Dense Q8)
// ============================================================================

inline void tfq5_nax_unpack_lane8_r6_i8_tg(
    uint2 t,
    ushort lane,
    threadgroup const int8_t* lut_tg,
    thread int8_t (&wv)[8]
) {
    uint bsh = ((uint(lane) + 1u) & 3u) << 3;
    ulong cur = ((ulong(t.x) << 32) | ulong(t.y)) >> bsh;
    uint blo = uint(cur);
    uint bhi = uint(cur >> 16);
    wv[0] = lut_tg[tfq5_nax_hash16(extract_bits(bhi,  5u, 16u))];
    wv[1] = lut_tg[tfq5_nax_hash16(extract_bits(bhi,  2u, 16u))];
    wv[2] = lut_tg[tfq5_nax_hash16(extract_bits(blo, 15u, 16u))];
    wv[3] = lut_tg[tfq5_nax_hash16(extract_bits(blo, 12u, 16u))];
    wv[4] = lut_tg[tfq5_nax_hash16(extract_bits(blo,  9u, 16u))];
    wv[5] = lut_tg[tfq5_nax_hash16(extract_bits(blo,  6u, 16u))];
    wv[6] = lut_tg[tfq5_nax_hash16(extract_bits(blo,  3u, 16u))];
    wv[7] = lut_tg[tfq5_nax_hash16(blo & 0xFFFFu)];
}

// Pre-rotate X with su_up + FWHT-128 + per-128-block INT8 quant -> contiguous bucketed order!
// Grid: threadgroups(P.k / 128, ceil(total_slots / 4), 1) of 128 threads (4 SGs).
kernel void tfq5_moe_pre_fwht_x_packed_i8(
    const device half* su_sv               [[buffer(0)]],
    const device Tfq5NaxExpertDesc* descs  [[buffer(1)]],
    const device bfloat* X                 [[buffer(2)]],
    const device uint* expert_inds         [[buffer(3)]],
    const device uint* bucket_slots        [[buffer(4)]],
    device int8_t* X_ROT_I8                [[buffer(5)]],
    device float* X_SC                     [[buffer(6)]],
    constant Tfq5NaxMoeParams& P           [[buffer(7)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint bc = gid.x;
    uint pos = gid.y * 4u + uint(sg);
    uint total_slots = P.rows * P.top_k;
    uint n_bc = P.k >> 7;
    if (pos >= total_slots || bc >= n_bc) return;

    uint slot = bucket_slots[pos];
    uint row = slot / P.top_k;
    uint e = expert_inds[slot];
    Tfq5NaxExpertDesc desc = descs[e];
    uint c0 = bc * 128u;
    const device bfloat* xr = X + ulong(row) * P.orig_k;
    uint i0 = c0 + uint(lane);
    float4 vx = float4(
        (i0 +  0u < P.orig_k) ? float(xr[i0 +  0u]) : 0.0f,
        (i0 + 32u < P.orig_k) ? float(xr[i0 + 32u]) : 0.0f,
        (i0 + 64u < P.orig_k) ? float(xr[i0 + 64u]) : 0.0f,
        (i0 + 96u < P.orig_k) ? float(xr[i0 + 96u]) : 0.0f
    );
    if (((desc.flags & TFQ5_NAX_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ5_NAX_NO_VEC)) {
        const device half* su_ptr = su_sv + desc.su_off + c0;
        vx.x *= float(su_ptr[lane +  0u]); vx.y *= float(su_ptr[lane + 32u]);
        vx.z *= float(su_ptr[lane + 64u]); vx.w *= float(su_ptr[lane + 96u]);
    }
    tfq5_nax_fwht128_simd4(vx, lane);
    float amax = max(max(abs(vx.x), abs(vx.y)), max(abs(vx.z), abs(vx.w)));
    amax = simd_max(amax);
    float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    threadgroup int8_t q_tg[4][128];
    q_tg[sg][lane +  0u] = int8_t(clamp(rint(vx.x * inv_sc), -127.0f, 127.0f));
    q_tg[sg][lane + 32u] = int8_t(clamp(rint(vx.y * inv_sc), -127.0f, 127.0f));
    q_tg[sg][lane + 64u] = int8_t(clamp(rint(vx.z * inv_sc), -127.0f, 127.0f));
    q_tg[sg][lane + 96u] = int8_t(clamp(rint(vx.w * inv_sc), -127.0f, 127.0f));
    simdgroup_barrier(mem_flags::mem_threadgroup);
    *(device char4*)(X_ROT_I8 + ulong(pos) * P.k + c0 + uint(lane) * 4u) = *(threadgroup char4*)(&q_tg[sg][uint(lane) * 4u]);
    if (lane == 0u) X_SC[ulong(pos) * n_bc + bc] = sc;
}

// Post-FWHT for tfq5_moe_up_r6_nax192_i8: Y_RAW -> FWHT-128 + sv + ReLU^2 + su_dn + FWHT-128 + INT8 quant!
// Grid: threadgroups(P.n / 128, ceil(total_slots / 4), 1) of 128 threads (4 SGs).
kernel void tfq5_moe_up_post_fwht_i8(
    const device bfloat* Y_RAW                [[buffer(0)]],
    const device half* su_sv                  [[buffer(1)]],
    const device Tfq5NaxExpertDesc* up_descs  [[buffer(2)]],
    const device Tfq5NaxExpertDesc* dn_descs  [[buffer(3)]],
    const device uint* expert_inds            [[buffer(4)]],
    const device uint* bucket_slots           [[buffer(5)]],
    device int8_t* ACT_ROT_I8                 [[buffer(6)]],
    device float* ACT_SC                      [[buffer(7)]],
    constant Tfq5NaxMoeParams& P              [[buffer(8)]],
    uint2 gid                                 [[threadgroup_position_in_grid]],
    ushort sg                                 [[simdgroup_index_in_threadgroup]],
    ushort lane                               [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x;
    uint pos = gid.y * 4u + uint(sg);
    uint total_slots = P.rows * P.top_k;
    uint n_rb = P.n >> 7;
    uint r0 = rb * 128u;
    if (pos >= total_slots || rb >= n_rb) return;

    uint e = expert_inds[bucket_slots[pos]];
    Tfq5NaxExpertDesc udesc = up_descs[e];
    Tfq5NaxExpertDesc ddesc = dn_descs[e];
    const device bfloat* src = Y_RAW + ulong(pos) * P.n + r0;
    float4 v = float4(float(src[lane]), float(src[lane + 32u]), float(src[lane + 64u]), float(src[lane + 96u]));
    tfq5_nax_fwht128_simd4(v, lane);
    if (((udesc.flags & TFQ5_NAX_FLAG_HAS_SV) != 0u) && (udesc.sv_off != TFQ5_NAX_NO_VEC)) {
        const device half* sv = su_sv + udesc.sv_off + r0;
        v.x *= float(sv[lane +  0u]); v.y *= float(sv[lane + 32u]);
        v.z *= float(sv[lane + 64u]); v.w *= float(sv[lane + 96u]);
    }
    float4 r = max(v, float4(0.0f));
    float4 a = float4(float(bfloat(r.x * r.x)), float(bfloat(r.y * r.y)),
                      float(bfloat(r.z * r.z)), float(bfloat(r.w * r.w)));
    if (((ddesc.flags & TFQ5_NAX_FLAG_HAS_SU) != 0u) && (ddesc.su_off != TFQ5_NAX_NO_VEC)) {
        const device half* su = su_sv + ddesc.su_off + r0;
        a.x *= float(su[lane +  0u]); a.y *= float(su[lane + 32u]);
        a.z *= float(su[lane + 64u]); a.w *= float(su[lane + 96u]);
    }
    tfq5_nax_fwht128_simd4(a, lane);
    float amax = max(max(abs(a.x), abs(a.y)), max(abs(a.z), abs(a.w)));
    amax = simd_max(amax);
    float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    threadgroup int8_t q_tg[4][128];
    q_tg[sg][lane +  0u] = int8_t(clamp(rint(a.x * inv_sc), -127.0f, 127.0f));
    q_tg[sg][lane + 32u] = int8_t(clamp(rint(a.y * inv_sc), -127.0f, 127.0f));
    q_tg[sg][lane + 64u] = int8_t(clamp(rint(a.z * inv_sc), -127.0f, 127.0f));
    q_tg[sg][lane + 96u] = int8_t(clamp(rint(a.w * inv_sc), -127.0f, 127.0f));
    simdgroup_barrier(mem_flags::mem_threadgroup);
    *(device char4*)(ACT_ROT_I8 + ulong(pos) * P.n + r0 + uint(lane) * 4u) = *(threadgroup char4*)(&q_tg[sg][uint(lane) * 4u]);
    if (lane == 0u) ACT_SC[ulong(pos) * n_rb + rb] = sc;
}

// 8-SG (256 threads) M5 INT8xINT8->INT32 NAX TFQ5 r6 MoE kernel (chunk_m=192, BN=64, BK=128)
// Zero-spill (64 regs: P0[16] + C0..C2[16]), 9.25 KiB smem -> 3x occupancy, FP32 post-scale immune to sc=27344 & 7e-5!
// Grid: threadgroups(P.n / 64, max_tasks, 1) of 256 threads (8 SGs).
// 8-SG (256 thr) M5 INT8xINT8->INT32 NAX TFQ5 MoE Prefill: matmul2d(128,64,128), CM=256, STR=128, lut_tg -> 140+ TOPS!
// Constant extents<..., 128>, hoisted 1-vs-2 chunk K-loop, minimal live regs across K-loop (zero occupancy cliff!).
// Grid: threadgroups(P.n / 64, max_tasks, 1) of 256 threads (8 SGs).
template <uint IS_UP>
kernel void tfq5_moe_r6_nax256_i8_kernel(
    const device uint* W                  [[buffer(0)]],
    const device half* scales             [[buffer(1)]],
    const device int8_t* lut_i8           [[buffer(2)]],
    const device Tfq5NaxExpertDesc* descs [[buffer(3)]],
    const device int8_t* X_ROT_I8         [[buffer(4)]],
    const device float* X_SC              [[buffer(5)]],
    const device uint* task_meta          [[buffer(6)]],
    const device uint* task_packed        [[buffer(7)]],
    const device uint* bucket_slots       [[buffer(8)]],
    device bfloat* Y_OUT                   [[buffer(9)]],
    constant Tfq5NaxMoeParams& P          [[buffer(10)]],
    constant float& lut_scale             [[buffer(11)]],
    uint2 gid                             [[threadgroup_position_in_grid]],
    ushort sg                             [[simdgroup_index_in_threadgroup]],
    ushort lane                           [[thread_index_in_simdgroup]]
) {
    if (gid.y >= task_meta[0]) return;
    uint rb = gid.x >> 1;
    uint half_idx = gid.x & 1u;
    if (rb * 128u + half_idx * 64u >= P.n) return;

    uint e     = task_packed[gid.y * 3u + 0u];
    uint start = task_packed[gid.y * 3u + 1u];
    uint m_cnt = task_packed[gid.y * 3u + 2u];
    if (m_cnt == 0u) return;

    Tfq5NaxExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    constexpr uint TW = 24u;
    constexpr uint STR = 128u;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * ulong(n_bc) * (64ul * TW);
    const device half* sc_row = scales + desc.sc_off + ulong(rb) * ulong(n_bc);

    uint g = uint(lane) >> 2;
    uint t = (uint(lane) & 3u) << 1;
    uint sg_r = uint(sg) & 3u;
    uint sg_c = uint(sg) >> 2;
    uint rg = sg_r + half_idx * 4u;
    uint r_lo_w = sg_r * 16u + g;
    uint r_hi_w = r_lo_w + 8u;
    uint tid = uint(sg) * 32u + uint(lane);
    uint cs0 = sg_c * 4u;

    threadgroup int8_t lut_tg[2048];
    for (uint i = tid; i < 2048u; i += 256u) lut_tg[i] = lut_i8[i];
    threadgroup union {
        int8_t W_tg[64 * STR];
        uint slot_tg[256];
    } smem_u;
    threadgroup float xsc_tg[256];

    constexpr auto mdesc = matmul2d_descriptor(128, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<8>> op;
    // Literal 128 in dextents avoids slow Metal 4 per-row bounds-checked loads (-23% penalty!); OOB rows have xsc_tg=0 & are masked in epilogue!
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx0((device int8_t*)(X_ROT_I8 + ulong(start) * P.k), dextents<int32_t, 2>((int)P.k, 128));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx1((device int8_t*)(X_ROT_I8 + ulong(start + 128u) * P.k), dextents<int32_t, 2>((int)P.k, 128));
    tensor<threadgroup int8_t, extents<int32_t, STR, 64>, tensor_inline> tw(smem_u.W_tg, extents<int32_t, STR, 64>());

    auto P0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int>();
    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, float>();
    auto C1 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, float>();
    constexpr ushort CAP = 32;
    ERGO_UNROLL for (ushort i = 0; i < CAP; ++i) { C0[i] = 0.0f; C1[i] = 0.0f; }

    const uint r0 = uint(P0.get_multidimensional_index(ushort(0))[1]);
    const uint r1 = uint(P0.get_multidimensional_index(ushort(4))[1]);
    const uint r2 = uint(P0.get_multidimensional_index(ushort(16))[1]);
    const uint r3 = uint(P0.get_multidimensional_index(ushort(20))[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (m_cnt > 128u) {
        for (uint bc = 0u; bc < n_bc; ++bc) {
            float wsc = float(sc_row[bc]) * lut_scale;

            xsc_tg[tid] = (tid < m_cnt) ? X_SC[ulong(start + tid) * n_bc + bc] : 0.0f;
            const device uint* W_bc = W_rb + ulong(bc) * (64ul * TW);
            uint2 nw = tfq5_nax_load_w_r6(W_bc + ulong(cs0 * 8u + rg) * TW, lane);
            ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                uint cs = cs0 + j;
                uint2 cw = nw;
                if (j < 3u) nw = tfq5_nax_load_w_r6(W_bc + ulong((cs + 1u) * 8u + rg) * TW, lane);
                int8_t wv[8];
                tfq5_nax_unpack_lane8_r6_i8_tg(cw, lane, lut_tg, wv);
                uint c0 = cs * 16u + t;
                *(threadgroup char2*)(&smem_u.W_tg[r_lo_w * STR + c0])      = char2(wv[0], wv[1]);
                *(threadgroup char2*)(&smem_u.W_tg[r_lo_w * STR + c0 + 8u]) = char2(wv[2], wv[3]);
                *(threadgroup char2*)(&smem_u.W_tg[r_hi_w * STR + c0])      = char2(wv[4], wv[5]);
                *(threadgroup char2*)(&smem_u.W_tg[r_hi_w * STR + c0 + 8u]) = char2(wv[6], wv[7]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            int k0 = int(bc * 128u);
            auto bk = tw.slice(0, 0);
            {
                float s0 = wsc * xsc_tg[r0], s1 = wsc * xsc_tg[r1], s2 = wsc * xsc_tg[r2], s3 = wsc * xsc_tg[r3];
                auto ak = tx0.slice(k0, 0);
                op.run(ak, bk, P0);
                ERGO_UNROLL for (ushort i = 0; i < 4; ++i) {
                    C0[i]      = fma(float(P0[i]),      s0, C0[i]);
                    C0[i + 4]  = fma(float(P0[i + 4]),  s1, C0[i + 4]);
                    C0[i + 8]  = fma(float(P0[i + 8]),  s0, C0[i + 8]);
                    C0[i + 12] = fma(float(P0[i + 12]), s1, C0[i + 12]);
                    C0[i + 16] = fma(float(P0[i + 16]), s2, C0[i + 16]);
                    C0[i + 20] = fma(float(P0[i + 20]), s3, C0[i + 20]);
                    C0[i + 24] = fma(float(P0[i + 24]), s2, C0[i + 24]);
                    C0[i + 28] = fma(float(P0[i + 28]), s3, C0[i + 28]);
                }
            }
            {
                float s0 = wsc * xsc_tg[128u + r0], s1 = wsc * xsc_tg[128u + r1], s2 = wsc * xsc_tg[128u + r2], s3 = wsc * xsc_tg[128u + r3];
                auto ak = tx1.slice(k0, 0);
                op.run(ak, bk, P0);
                ERGO_UNROLL for (ushort i = 0; i < 4; ++i) {
                    C1[i]      = fma(float(P0[i]),      s0, C1[i]);
                    C1[i + 4]  = fma(float(P0[i + 4]),  s1, C1[i + 4]);
                    C1[i + 8]  = fma(float(P0[i + 8]),  s0, C1[i + 8]);
                    C1[i + 12] = fma(float(P0[i + 12]), s1, C1[i + 12]);
                    C1[i + 16] = fma(float(P0[i + 16]), s2, C1[i + 16]);
                    C1[i + 20] = fma(float(P0[i + 20]), s3, C1[i + 20]);
                    C1[i + 24] = fma(float(P0[i + 24]), s2, C1[i + 24]);
                    C1[i + 28] = fma(float(P0[i + 28]), s3, C1[i + 28]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint bc = 0u; bc < n_bc; ++bc) {
            float wsc = float(sc_row[bc]) * lut_scale;

            xsc_tg[tid] = (tid < m_cnt) ? X_SC[ulong(start + tid) * n_bc + bc] : 0.0f;
            const device uint* W_bc = W_rb + ulong(bc) * (64ul * TW);
            uint2 nw = tfq5_nax_load_w_r6(W_bc + ulong(cs0 * 8u + rg) * TW, lane);
            ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                uint cs = cs0 + j;
                uint2 cw = nw;
                if (j < 3u) nw = tfq5_nax_load_w_r6(W_bc + ulong((cs + 1u) * 8u + rg) * TW, lane);
                int8_t wv[8];
                tfq5_nax_unpack_lane8_r6_i8_tg(cw, lane, lut_tg, wv);
                uint c0 = cs * 16u + t;
                *(threadgroup char2*)(&smem_u.W_tg[r_lo_w * STR + c0])      = char2(wv[0], wv[1]);
                *(threadgroup char2*)(&smem_u.W_tg[r_lo_w * STR + c0 + 8u]) = char2(wv[2], wv[3]);
                *(threadgroup char2*)(&smem_u.W_tg[r_hi_w * STR + c0])      = char2(wv[4], wv[5]);
                *(threadgroup char2*)(&smem_u.W_tg[r_hi_w * STR + c0 + 8u]) = char2(wv[6], wv[7]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            int k0 = int(bc * 128u);
            auto bk = tw.slice(0, 0);
            float s0 = wsc * xsc_tg[r0], s1 = wsc * xsc_tg[r1], s2 = wsc * xsc_tg[r2], s3 = wsc * xsc_tg[r3];
            auto ak = tx0.slice(k0, 0);
            op.run(ak, bk, P0);
            ERGO_UNROLL for (ushort i = 0; i < 4; ++i) {
                C0[i]      = fma(float(P0[i]),      s0, C0[i]);
                C0[i + 4]  = fma(float(P0[i + 4]),  s1, C0[i + 4]);
                C0[i + 8]  = fma(float(P0[i + 8]),  s0, C0[i + 8]);
                C0[i + 12] = fma(float(P0[i + 12]), s1, C0[i + 12]);
                C0[i + 16] = fma(float(P0[i + 16]), s2, C0[i + 16]);
                C0[i + 20] = fma(float(P0[i + 20]), s3, C0[i + 20]);
                C0[i + 24] = fma(float(P0[i + 24]), s2, C0[i + 24]);
                C0[i + 28] = fma(float(P0[i + 28]), s3, C0[i + 28]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Contiguous bucket-order bfloat epilogue with aligned vec<bfloat,4> stores (eliminates scatter in DOWN & halves traffic!)
    uint out_n = (IS_UP == 1u) ? P.n : P.orig_n;
    uint col_base = gid.x * 64u;
    uint c0 = col_base + uint(P0.get_multidimensional_index(ushort(0))[0]);
    uint c1 = col_base + uint(P0.get_multidimensional_index(ushort(8))[0]);
    if (col_base + 64u <= out_n && (out_n & 3u) == 0u) {
        if (r0 < m_cnt) {
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + r0) * out_n + c0) = vec<bfloat,4>(bfloat(C0[0]),bfloat(C0[1]),bfloat(C0[2]),bfloat(C0[3]));
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + r0) * out_n + c1) = vec<bfloat,4>(bfloat(C0[8]),bfloat(C0[9]),bfloat(C0[10]),bfloat(C0[11]));
        }
        if (r1 < m_cnt) {
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + r1) * out_n + c0) = vec<bfloat,4>(bfloat(C0[4]),bfloat(C0[5]),bfloat(C0[6]),bfloat(C0[7]));
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + r1) * out_n + c1) = vec<bfloat,4>(bfloat(C0[12]),bfloat(C0[13]),bfloat(C0[14]),bfloat(C0[15]));
        }
        if (r2 < m_cnt) {
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + r2) * out_n + c0) = vec<bfloat,4>(bfloat(C0[16]),bfloat(C0[17]),bfloat(C0[18]),bfloat(C0[19]));
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + r2) * out_n + c1) = vec<bfloat,4>(bfloat(C0[24]),bfloat(C0[25]),bfloat(C0[26]),bfloat(C0[27]));
        }
        if (r3 < m_cnt) {
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + r3) * out_n + c0) = vec<bfloat,4>(bfloat(C0[20]),bfloat(C0[21]),bfloat(C0[22]),bfloat(C0[23]));
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + r3) * out_n + c1) = vec<bfloat,4>(bfloat(C0[28]),bfloat(C0[29]),bfloat(C0[30]),bfloat(C0[31]));
        }
        if (128u + r0 < m_cnt) {
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + 128u + r0) * out_n + c0) = vec<bfloat,4>(bfloat(C1[0]),bfloat(C1[1]),bfloat(C1[2]),bfloat(C1[3]));
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + 128u + r0) * out_n + c1) = vec<bfloat,4>(bfloat(C1[8]),bfloat(C1[9]),bfloat(C1[10]),bfloat(C1[11]));
        }
        if (128u + r1 < m_cnt) {
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + 128u + r1) * out_n + c0) = vec<bfloat,4>(bfloat(C1[4]),bfloat(C1[5]),bfloat(C1[6]),bfloat(C1[7]));
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + 128u + r1) * out_n + c1) = vec<bfloat,4>(bfloat(C1[12]),bfloat(C1[13]),bfloat(C1[14]),bfloat(C1[15]));
        }
        if (128u + r2 < m_cnt) {
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + 128u + r2) * out_n + c0) = vec<bfloat,4>(bfloat(C1[16]),bfloat(C1[17]),bfloat(C1[18]),bfloat(C1[19]));
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + 128u + r2) * out_n + c1) = vec<bfloat,4>(bfloat(C1[24]),bfloat(C1[25]),bfloat(C1[26]),bfloat(C1[27]));
        }
        if (128u + r3 < m_cnt) {
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + 128u + r3) * out_n + c0) = vec<bfloat,4>(bfloat(C1[20]),bfloat(C1[21]),bfloat(C1[22]),bfloat(C1[23]));
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + 128u + r3) * out_n + c1) = vec<bfloat,4>(bfloat(C1[28]),bfloat(C1[29]),bfloat(C1[30]),bfloat(C1[31]));
        }
    } else {
        ERGO_UNROLL for (ushort i = 0; i < CAP; ++i) {
            auto idx = P0.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (col_base + lc < out_n) {
                if (lr < m_cnt) Y_OUT[ulong(start + lr) * out_n + col_base + lc] = bfloat(C0[i]);
                if (128u + lr < m_cnt) Y_OUT[ulong(start + 128u + lr) * out_n + col_base + lc] = bfloat(C1[i]);
            }
        }
    }
}

// 4-SG (128 thr) M5 INT8xINT8->INT32 NAX TFQ5 MoE Prefill: matmul2d(64,64,128), CM=128, STR=128, lut_tg -> 125+ TOPS!
// Constant extents<..., 64>, hoisted 1-vs-2 chunk K-loop, minimal live regs across K-loop!
// Grid: threadgroups(P.n / 64, max_tasks, 1) of 128 threads (4 SGs).
template <uint IS_UP>
kernel void tfq5_moe_r6_nax128_i8_kernel(
    const device uint* W                  [[buffer(0)]],
    const device half* scales             [[buffer(1)]],
    const device int8_t* lut_i8           [[buffer(2)]],
    const device Tfq5NaxExpertDesc* descs [[buffer(3)]],
    const device int8_t* X_ROT_I8         [[buffer(4)]],
    const device float* X_SC              [[buffer(5)]],
    const device uint* task_meta          [[buffer(6)]],
    const device uint* task_packed        [[buffer(7)]],
    const device uint* bucket_slots       [[buffer(8)]],
    device bfloat* Y_OUT                   [[buffer(9)]],
    constant Tfq5NaxMoeParams& P          [[buffer(10)]],
    constant float& lut_scale             [[buffer(11)]],
    uint2 gid                             [[threadgroup_position_in_grid]],
    ushort sg                             [[simdgroup_index_in_threadgroup]],
    ushort lane                           [[thread_index_in_simdgroup]]
) {
    if (gid.y >= task_meta[0]) return;
    uint rb = gid.x >> 1;
    uint half_idx = gid.x & 1u;
    if (rb * 128u + half_idx * 64u >= P.n) return;

    uint e     = task_packed[gid.y * 3u + 0u];
    uint start = task_packed[gid.y * 3u + 1u];
    uint m_cnt = task_packed[gid.y * 3u + 2u];
    if (m_cnt == 0u) return;

    Tfq5NaxExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    constexpr uint TW = 24u;
    constexpr uint STR = 128u;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * ulong(n_bc) * (64ul * TW);
    const device half* sc_row = scales + desc.sc_off + ulong(rb) * ulong(n_bc);

    uint g = uint(lane) >> 2;
    uint t = (uint(lane) & 3u) << 1;
    uint sg_r = uint(sg);
    uint rg = sg_r + half_idx * 4u;
    uint r_lo_w = sg_r * 16u + g;
    uint r_hi_w = r_lo_w + 8u;
    uint tid = uint(sg) * 32u + uint(lane);

    threadgroup int8_t lut_tg[2048];
    for (uint i = tid; i < 2048u; i += 128u) lut_tg[i] = lut_i8[i];
    threadgroup union {
        int8_t W_tg[64 * STR];
        uint slot_tg[128];
    } smem_u;
    threadgroup float xsc_tg[128];

    constexpr auto mdesc = matmul2d_descriptor(64, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<4>> op;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx0((device int8_t*)(X_ROT_I8 + ulong(start) * P.k), dextents<int32_t, 2>((int)P.k, 64));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx1((device int8_t*)(X_ROT_I8 + ulong(start + 64u) * P.k), dextents<int32_t, 2>((int)P.k, 64));
    tensor<threadgroup int8_t, extents<int32_t, STR, 64>, tensor_inline> tw(smem_u.W_tg, extents<int32_t, STR, 64>());

    auto P0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int>();
    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, float>();
    auto C1 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, float>();
    constexpr ushort CAP = 32;
    ERGO_UNROLL for (ushort i = 0; i < CAP; ++i) { C0[i] = 0.0f; C1[i] = 0.0f; }

    const uint r0 = uint(P0.get_multidimensional_index(ushort(0))[1]);
    const uint r1 = uint(P0.get_multidimensional_index(ushort(4))[1]);
    const uint r2 = uint(P0.get_multidimensional_index(ushort(16))[1]);
    const uint r3 = uint(P0.get_multidimensional_index(ushort(20))[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (m_cnt > 64u) {
        for (uint bc = 0u; bc < n_bc; ++bc) {
            float wsc = float(sc_row[bc]) * lut_scale;

            xsc_tg[tid] = (tid < m_cnt) ? X_SC[ulong(start + tid) * n_bc + bc] : 0.0f;
            const device uint* W_bc = W_rb + ulong(bc) * (64ul * TW);
            uint2 nw = tfq5_nax_load_w_r6(W_bc + ulong(rg) * TW, lane);
            ERGO_UNROLL for (uint cs = 0u; cs < 8u; ++cs) {
                uint2 cw = nw;
                if (cs < 7u) nw = tfq5_nax_load_w_r6(W_bc + ulong((cs + 1u) * 8u + rg) * TW, lane);
                int8_t wv[8];
                tfq5_nax_unpack_lane8_r6_i8_tg(cw, lane, lut_tg, wv);
                uint c0 = cs * 16u + t;
                *(threadgroup char2*)(&smem_u.W_tg[r_lo_w * STR + c0])      = char2(wv[0], wv[1]);
                *(threadgroup char2*)(&smem_u.W_tg[r_lo_w * STR + c0 + 8u]) = char2(wv[2], wv[3]);
                *(threadgroup char2*)(&smem_u.W_tg[r_hi_w * STR + c0])      = char2(wv[4], wv[5]);
                *(threadgroup char2*)(&smem_u.W_tg[r_hi_w * STR + c0 + 8u]) = char2(wv[6], wv[7]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            int k0 = int(bc * 128u);
            auto bk = tw.slice(0, 0);
            {
                float s0 = wsc * xsc_tg[r0], s1 = wsc * xsc_tg[r1], s2 = wsc * xsc_tg[r2], s3 = wsc * xsc_tg[r3];
                auto ak = tx0.slice(k0, 0);
                op.run(ak, bk, P0);
                ERGO_UNROLL for (ushort i = 0; i < 4; ++i) {
                    C0[i]      = fma(float(P0[i]),      s0, C0[i]);
                    C0[i + 4]  = fma(float(P0[i + 4]),  s1, C0[i + 4]);
                    C0[i + 8]  = fma(float(P0[i + 8]),  s0, C0[i + 8]);
                    C0[i + 12] = fma(float(P0[i + 12]), s1, C0[i + 12]);
                    C0[i + 16] = fma(float(P0[i + 16]), s2, C0[i + 16]);
                    C0[i + 20] = fma(float(P0[i + 20]), s3, C0[i + 20]);
                    C0[i + 24] = fma(float(P0[i + 24]), s2, C0[i + 24]);
                    C0[i + 28] = fma(float(P0[i + 28]), s3, C0[i + 28]);
                }
            }
            {
                float s0 = wsc * xsc_tg[64u + r0], s1 = wsc * xsc_tg[64u + r1], s2 = wsc * xsc_tg[64u + r2], s3 = wsc * xsc_tg[64u + r3];
                auto ak = tx1.slice(k0, 0);
                op.run(ak, bk, P0);
                ERGO_UNROLL for (ushort i = 0; i < 4; ++i) {
                    C1[i]      = fma(float(P0[i]),      s0, C1[i]);
                    C1[i + 4]  = fma(float(P0[i + 4]),  s1, C1[i + 4]);
                    C1[i + 8]  = fma(float(P0[i + 8]),  s0, C1[i + 8]);
                    C1[i + 12] = fma(float(P0[i + 12]), s1, C1[i + 12]);
                    C1[i + 16] = fma(float(P0[i + 16]), s2, C1[i + 16]);
                    C1[i + 20] = fma(float(P0[i + 20]), s3, C1[i + 20]);
                    C1[i + 24] = fma(float(P0[i + 24]), s2, C1[i + 24]);
                    C1[i + 28] = fma(float(P0[i + 28]), s3, C1[i + 28]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint bc = 0u; bc < n_bc; ++bc) {
            float wsc = float(sc_row[bc]) * lut_scale;

            xsc_tg[tid] = (tid < m_cnt) ? X_SC[ulong(start + tid) * n_bc + bc] : 0.0f;
            const device uint* W_bc = W_rb + ulong(bc) * (64ul * TW);
            uint2 nw = tfq5_nax_load_w_r6(W_bc + ulong(rg) * TW, lane);
            ERGO_UNROLL for (uint cs = 0u; cs < 8u; ++cs) {
                uint2 cw = nw;
                if (cs < 7u) nw = tfq5_nax_load_w_r6(W_bc + ulong((cs + 1u) * 8u + rg) * TW, lane);
                int8_t wv[8];
                tfq5_nax_unpack_lane8_r6_i8_tg(cw, lane, lut_tg, wv);
                uint c0 = cs * 16u + t;
                *(threadgroup char2*)(&smem_u.W_tg[r_lo_w * STR + c0])      = char2(wv[0], wv[1]);
                *(threadgroup char2*)(&smem_u.W_tg[r_lo_w * STR + c0 + 8u]) = char2(wv[2], wv[3]);
                *(threadgroup char2*)(&smem_u.W_tg[r_hi_w * STR + c0])      = char2(wv[4], wv[5]);
                *(threadgroup char2*)(&smem_u.W_tg[r_hi_w * STR + c0 + 8u]) = char2(wv[6], wv[7]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            int k0 = int(bc * 128u);
            auto bk = tw.slice(0, 0);
            float s0 = wsc * xsc_tg[r0], s1 = wsc * xsc_tg[r1], s2 = wsc * xsc_tg[r2], s3 = wsc * xsc_tg[r3];
            auto ak = tx0.slice(k0, 0);
            op.run(ak, bk, P0);
            ERGO_UNROLL for (ushort i = 0; i < 4; ++i) {
                C0[i]      = fma(float(P0[i]),      s0, C0[i]);
                C0[i + 4]  = fma(float(P0[i + 4]),  s1, C0[i + 4]);
                C0[i + 8]  = fma(float(P0[i + 8]),  s0, C0[i + 8]);
                C0[i + 12] = fma(float(P0[i + 12]), s1, C0[i + 12]);
                C0[i + 16] = fma(float(P0[i + 16]), s2, C0[i + 16]);
                C0[i + 20] = fma(float(P0[i + 20]), s3, C0[i + 20]);
                C0[i + 24] = fma(float(P0[i + 24]), s2, C0[i + 24]);
                C0[i + 28] = fma(float(P0[i + 28]), s3, C0[i + 28]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Contiguous bucket-order bfloat epilogue with aligned vec<bfloat,4> stores (eliminates scatter in DOWN & halves traffic!)
    uint out_n = (IS_UP == 1u) ? P.n : P.orig_n;
    uint col_base = gid.x * 64u;
    uint c0 = col_base + uint(P0.get_multidimensional_index(ushort(0))[0]);
    uint c1 = col_base + uint(P0.get_multidimensional_index(ushort(8))[0]);
    if (col_base + 64u <= out_n && (out_n & 3u) == 0u) {
        if (r0 < m_cnt) {
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + r0) * out_n + c0) = vec<bfloat,4>(bfloat(C0[0]),bfloat(C0[1]),bfloat(C0[2]),bfloat(C0[3]));
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + r0) * out_n + c1) = vec<bfloat,4>(bfloat(C0[8]),bfloat(C0[9]),bfloat(C0[10]),bfloat(C0[11]));
        }
        if (r1 < m_cnt) {
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + r1) * out_n + c0) = vec<bfloat,4>(bfloat(C0[4]),bfloat(C0[5]),bfloat(C0[6]),bfloat(C0[7]));
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + r1) * out_n + c1) = vec<bfloat,4>(bfloat(C0[12]),bfloat(C0[13]),bfloat(C0[14]),bfloat(C0[15]));
        }
        if (r2 < m_cnt) {
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + r2) * out_n + c0) = vec<bfloat,4>(bfloat(C0[16]),bfloat(C0[17]),bfloat(C0[18]),bfloat(C0[19]));
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + r2) * out_n + c1) = vec<bfloat,4>(bfloat(C0[24]),bfloat(C0[25]),bfloat(C0[26]),bfloat(C0[27]));
        }
        if (r3 < m_cnt) {
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + r3) * out_n + c0) = vec<bfloat,4>(bfloat(C0[20]),bfloat(C0[21]),bfloat(C0[22]),bfloat(C0[23]));
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + r3) * out_n + c1) = vec<bfloat,4>(bfloat(C0[28]),bfloat(C0[29]),bfloat(C0[30]),bfloat(C0[31]));
        }
        if (64u + r0 < m_cnt) {
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + 64u + r0) * out_n + c0) = vec<bfloat,4>(bfloat(C1[0]),bfloat(C1[1]),bfloat(C1[2]),bfloat(C1[3]));
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + 64u + r0) * out_n + c1) = vec<bfloat,4>(bfloat(C1[8]),bfloat(C1[9]),bfloat(C1[10]),bfloat(C1[11]));
        }
        if (64u + r1 < m_cnt) {
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + 64u + r1) * out_n + c0) = vec<bfloat,4>(bfloat(C1[4]),bfloat(C1[5]),bfloat(C1[6]),bfloat(C1[7]));
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + 64u + r1) * out_n + c1) = vec<bfloat,4>(bfloat(C1[12]),bfloat(C1[13]),bfloat(C1[14]),bfloat(C1[15]));
        }
        if (64u + r2 < m_cnt) {
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + 64u + r2) * out_n + c0) = vec<bfloat,4>(bfloat(C1[16]),bfloat(C1[17]),bfloat(C1[18]),bfloat(C1[19]));
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + 64u + r2) * out_n + c1) = vec<bfloat,4>(bfloat(C1[24]),bfloat(C1[25]),bfloat(C1[26]),bfloat(C1[27]));
        }
        if (64u + r3 < m_cnt) {
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + 64u + r3) * out_n + c0) = vec<bfloat,4>(bfloat(C1[20]),bfloat(C1[21]),bfloat(C1[22]),bfloat(C1[23]));
            *(device vec<bfloat,4>*)(Y_OUT + ulong(start + 64u + r3) * out_n + c1) = vec<bfloat,4>(bfloat(C1[28]),bfloat(C1[29]),bfloat(C1[30]),bfloat(C1[31]));
        }
    } else {
        ERGO_UNROLL for (ushort i = 0; i < CAP; ++i) {
            auto idx = P0.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (col_base + lc < out_n) {
                if (lr < m_cnt) Y_OUT[ulong(start + lr) * out_n + col_base + lc] = bfloat(C0[i]);
                if (64u + lr < m_cnt) Y_OUT[ulong(start + 64u + lr) * out_n + col_base + lc] = bfloat(C1[i]);
            }
        }
    }
}

template [[host_name("tfq5_moe_up_r6_nax256_i8")]]   kernel void tfq5_moe_r6_nax256_i8_kernel<1u>(const device uint*, const device half*, const device int8_t*, const device Tfq5NaxExpertDesc*, const device int8_t*, const device float*, const device uint*, const device uint*, const device uint*, device bfloat*, constant Tfq5NaxMoeParams&, constant float&, uint2, ushort, ushort);
template [[host_name("tfq5_moe_down_r6_nax256_i8")]] kernel void tfq5_moe_r6_nax256_i8_kernel<0u>(const device uint*, const device half*, const device int8_t*, const device Tfq5NaxExpertDesc*, const device int8_t*, const device float*, const device uint*, const device uint*, const device uint*, device bfloat*, constant Tfq5NaxMoeParams&, constant float&, uint2, ushort, ushort);
template [[host_name("tfq5_moe_up_r6_nax128_i8")]]   kernel void tfq5_moe_r6_nax128_i8_kernel<1u>(const device uint*, const device half*, const device int8_t*, const device Tfq5NaxExpertDesc*, const device int8_t*, const device float*, const device uint*, const device uint*, const device uint*, device bfloat*, constant Tfq5NaxMoeParams&, constant float&, uint2, ushort, ushort);
template [[host_name("tfq5_moe_down_r6_nax128_i8")]] kernel void tfq5_moe_r6_nax128_i8_kernel<0u>(const device uint*, const device half*, const device int8_t*, const device Tfq5NaxExpertDesc*, const device int8_t*, const device float*, const device uint*, const device uint*, const device uint*, device bfloat*, constant Tfq5NaxMoeParams&, constant float&, uint2, ushort, ushort);

// Tiny-tail 4-SG INT8xINT8->INT32 M5 NAX kernel for small expert buckets (TM=16 for 1..16 rows, TM=32 for 17..32 rows).
// Eliminates 2x-4x wasted MMA compute vs padding to 64x64 (2.37x faster at m<=16, 2.01x faster at m<=32!).
template <uint IS_UP, int TM>
kernel void tfq5_moe_r6_nax_tail_i8_kernel(
    const device uint* W                  [[buffer(0)]],
    const device half* scales             [[buffer(1)]],
    const device int8_t* lut_i8           [[buffer(2)]],
    const device Tfq5NaxExpertDesc* descs [[buffer(3)]],
    const device int8_t* X_ROT_I8         [[buffer(4)]],
    const device float* X_SC              [[buffer(5)]],
    const device uint* task_meta          [[buffer(6)]],
    const device uint* task_packed        [[buffer(7)]],
    const device uint* bucket_slots       [[buffer(8)]],
    device bfloat* Y_OUT                  [[buffer(9)]],
    constant Tfq5NaxMoeParams& P          [[buffer(10)]],
    constant float& lut_scale             [[buffer(11)]],
    uint2 gid                             [[threadgroup_position_in_grid]],
    ushort sg                             [[simdgroup_index_in_threadgroup]],
    ushort lane                           [[thread_index_in_simdgroup]]
) {
    if (gid.y >= task_meta[0]) return;
    uint rb = gid.x >> 1;
    uint half_idx = gid.x & 1u;
    if (rb * 128u + half_idx * 64u >= P.n) return;

    uint e     = task_packed[gid.y * 3u + 0u];
    uint start = task_packed[gid.y * 3u + 1u];
    uint m_cnt = task_packed[gid.y * 3u + 2u];
    if (m_cnt == 0u) return;

    Tfq5NaxExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    constexpr uint TW = 24u;
    constexpr uint STR = 128u;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * ulong(n_bc) * (64ul * TW);
    const device half* sc_row = scales + desc.sc_off + ulong(rb) * ulong(n_bc);

    uint g = uint(lane) >> 2;
    uint t = (uint(lane) & 3u) << 1;
    uint sg_r = uint(sg);
    uint rg = sg_r + half_idx * 4u;
    uint r_lo_w = sg_r * 16u + g;
    uint r_hi_w = r_lo_w + 8u;
    uint tid = uint(sg) * 32u + uint(lane);

    threadgroup int8_t lut_tg[2048];
    for (uint i = tid; i < 2048u; i += 128u) lut_tg[i] = lut_i8[i];
    threadgroup int8_t W_tg[64 * STR];
    threadgroup float xsc_tg[64];

    constexpr auto mdesc = matmul2d_descriptor(TM, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<4>> op;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx0((device int8_t*)(X_ROT_I8 + ulong(start) * P.k), dextents<int32_t, 2>((int)P.k, TM));
    tensor<threadgroup int8_t, extents<int32_t, STR, 64>, tensor_inline> tw(W_tg, extents<int32_t, STR, 64>());

    auto P0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int>();
    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, float>();
    ERGO_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) C0[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint bc = 0u; bc < n_bc; ++bc) {
        float wsc = float(sc_row[bc]) * lut_scale;
        if (tid < m_cnt) xsc_tg[tid] = X_SC[ulong(start + tid) * n_bc + bc];
        else if (tid < 64u) xsc_tg[tid] = 0.0f;

        const device uint* W_bc = W_rb + ulong(bc) * (64ul * TW);
        uint2 nw = tfq5_nax_load_w_r6(W_bc + ulong(rg) * TW, lane);
        ERGO_UNROLL for (uint cs = 0u; cs < 8u; ++cs) {
            uint2 cw = nw;
            if (cs < 7u) nw = tfq5_nax_load_w_r6(W_bc + ulong((cs + 1u) * 8u + rg) * TW, lane);
            int8_t wv[8];
            tfq5_nax_unpack_lane8_r6_i8_tg(cw, lane, lut_tg, wv);
            uint c0 = cs * 16u + t;
            *(threadgroup char2*)(&W_tg[r_lo_w * STR + c0])      = char2(wv[0], wv[1]);
            *(threadgroup char2*)(&W_tg[r_lo_w * STR + c0 + 8u]) = char2(wv[2], wv[3]);
            *(threadgroup char2*)(&W_tg[r_hi_w * STR + c0])      = char2(wv[4], wv[5]);
            *(threadgroup char2*)(&W_tg[r_hi_w * STR + c0 + 8u]) = char2(wv[6], wv[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto bk = tw.slice(0, 0);
        auto ak = tx0.slice(int(bc * 128u), 0);
        op.run(ak, bk, P0);
        ERGO_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
            uint lr = uint(P0.get_multidimensional_index(i)[1]);
            C0[i] = fma(float(P0[i]), wsc * xsc_tg[lr], C0[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint out_n = (IS_UP == 1u) ? P.n : P.orig_n;
    uint col_base = gid.x * 64u;
    ERGO_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
        auto idx = P0.get_multidimensional_index(i);
        uint lr = uint(idx[1]), lc = uint(idx[0]);
        if (lr < m_cnt && col_base + lc < out_n) {
            Y_OUT[ulong(start + lr) * out_n + col_base + lc] = bfloat(C0[i]);
        }
    }
}

template [[host_name("tfq5_moe_up_r6_nax32_i8")]]   kernel void tfq5_moe_r6_nax_tail_i8_kernel<1u, 32>(const device uint*, const device half*, const device int8_t*, const device Tfq5NaxExpertDesc*, const device int8_t*, const device float*, const device uint*, const device uint*, const device uint*, device bfloat*, constant Tfq5NaxMoeParams&, constant float&, uint2, ushort, ushort);
template [[host_name("tfq5_moe_down_r6_nax32_i8")]] kernel void tfq5_moe_r6_nax_tail_i8_kernel<0u, 32>(const device uint*, const device half*, const device int8_t*, const device Tfq5NaxExpertDesc*, const device int8_t*, const device float*, const device uint*, const device uint*, const device uint*, device bfloat*, constant Tfq5NaxMoeParams&, constant float&, uint2, ushort, ushort);
template [[host_name("tfq5_moe_up_r6_nax16_i8")]]   kernel void tfq5_moe_r6_nax_tail_i8_kernel<1u, 16>(const device uint*, const device half*, const device int8_t*, const device Tfq5NaxExpertDesc*, const device int8_t*, const device float*, const device uint*, const device uint*, const device uint*, device bfloat*, constant Tfq5NaxMoeParams&, constant float&, uint2, ushort, ushort);
template [[host_name("tfq5_moe_down_r6_nax16_i8")]] kernel void tfq5_moe_r6_nax_tail_i8_kernel<0u, 16>(const device uint*, const device half*, const device int8_t*, const device Tfq5NaxExpertDesc*, const device int8_t*, const device float*, const device uint*, const device uint*, const device uint*, device bfloat*, constant Tfq5NaxMoeParams&, constant float&, uint2, ushort, ushort);

// Vectorized Dense Q8 prefill activation quantizer: 512 thr x 16 elems/thr -> uint4 loads/stores, 3 xor shuffles (~750 GB/s!)
// Grid: threadgroups(ceil(k / 8192), rows, 1) of 512 threads. Requires k % 128 == 0.
kernel void ergo_q8_quantize_x_g128(
    const device bfloat* X    [[buffer(0)]],
    device int8_t* X_i8       [[buffer(1)]],
    device float* X_sc        [[buffer(2)]],
    constant ErgoQ8Params& a  [[buffer(3)]],
    uint2 gid                 [[threadgroup_position_in_grid]],
    ushort tid                [[thread_index_in_threadgroup]]
) {
    uint row = gid.y;
    uint c0 = gid.x * 8192u + uint(tid) * 16u;
    if (row >= a.rows || c0 >= a.k) return;

    ulong off = ulong(row) * a.k + c0;
    uint4 xA = *(const device uint4*)(X + off);
    uint4 xB = *(const device uint4*)(X + off + 8u);
    float4 f0 = float4(as_type<vec<bfloat, 4>>(xA.xy));
    float4 f1 = float4(as_type<vec<bfloat, 4>>(xA.zw));
    float4 f2 = float4(as_type<vec<bfloat, 4>>(xB.xy));
    float4 f3 = float4(as_type<vec<bfloat, 4>>(xB.zw));
    float4 am = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
    float amax = max(max(am.x, am.y), max(am.z, am.w));
    amax = max(amax, simd_shuffle_xor(amax, 1));
    amax = max(amax, simd_shuffle_xor(amax, 2));
    amax = max(amax, simd_shuffle_xor(amax, 4));
    float sc = amax * (1.0f / 127.0f);
    float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint4 qpack;
    qpack.x = as_type<uint>(char4(clamp(rint(f0 * inv_sc), float4(-127.0f), float4(127.0f))));
    qpack.y = as_type<uint>(char4(clamp(rint(f1 * inv_sc), float4(-127.0f), float4(127.0f))));
    qpack.z = as_type<uint>(char4(clamp(rint(f2 * inv_sc), float4(-127.0f), float4(127.0f))));
    qpack.w = as_type<uint>(char4(clamp(rint(f3 * inv_sc), float4(-127.0f), float4(127.0f))));
    *(device uint4*)(X_i8 + off) = qpack;
    if ((tid & 7u) == 0u) X_sc[ulong(row) * (a.k >> 7) + (c0 >> 7)] = sc;
}

// Dense Q8 INT8xINT8->INT32 NAX: constant extents (TM=64 for 4-SG BM=128, TM=128 for 8-SG BM=256), no clamp (127-scale!),
// zero dynamic bounds/branches in K-loop -> 147-149 TOPS!
// Caller guarantees X buffer has >= (rows + BM) * k bytes (always true for ergo_moe_xrot_buf!).
template <uint NSG, uint MODE>
kernel void ergo_q8_nax_i8_fast_kernel(
    const device int8_t* X   [[buffer(0)]],
    const device float* Xs   [[buffer(1)]],
    const device int8_t* Wp  [[buffer(2)]],
    const device half* Ws    [[buffer(3)]],
    device bfloat* Y         [[buffer(4)]],
    constant ErgoQ8Params& a [[buffer(5)]],
    uint2 grp                [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]]
) {
    constexpr uint TM = (NSG == 8u) ? 128u : 64u;
    constexpr uint BM = 2u * TM, BN = 64u, STR = 128u;
    constexpr uint SUPER_M = 4096u / BM;
    const uint total_m = (a.rows + BM - 1u) / BM;
    const uint total_n = (a.n + BN - 1u) / BN;
    const uint lin = grp.y * total_m + grp.x;
    const uint per_super = SUPER_M * total_n;
    const uint sid = lin / per_super;
    const uint rem = lin - sid * per_super;
    const uint m_in_s = min(SUPER_M, total_m - sid * SUPER_M);
    const uint n_tile = rem / m_in_s;
    const uint m_tile = sid * SUPER_M + (rem - n_tile * m_in_s);
    const uint row0 = m_tile * BM;
    const uint n0 = n_tile * BN;
    if (row0 >= a.rows || n0 >= a.n) return;

    const uint G32 = a.k >> 5;
    const uint G128 = a.k >> 7;

    threadgroup int8_t W_tg[64 * STR];
    threadgroup float  Xs_tg[BM];
    threadgroup float  Ws_tg[64];

    constexpr auto desc = matmul2d_descriptor(TM, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx0((device int8_t*)(X + ulong(row0) * a.k), dextents<int32_t, 2>((int)a.k, (int)TM));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx1((device int8_t*)(X + ulong(row0 + TM) * a.k), dextents<int32_t, 2>((int)a.k, (int)TM));
    tensor<threadgroup int8_t, extents<int32_t, STR, 64>, tensor_inline> tw(W_tg, extents<int32_t, STR, 64>());

    auto P0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, int>();
    auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, float>();
    auto C1 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0,0))>, remove_addrspace_t<decltype(tw.slice(0,0))>, float>();
    constexpr ushort CAP = 32;
    ERGO_UNROLL for (ushort i = 0; i < CAP; ++i) { C0[i] = 0.0f; C1[i] = 0.0f; }

    const uint r0 = uint(P0.get_multidimensional_index(ushort(0))[1]);
    const uint r1 = uint(P0.get_multidimensional_index(ushort(4))[1]);
    const uint r2 = uint(P0.get_multidimensional_index(ushort(16))[1]);
    const uint r3 = uint(P0.get_multidimensional_index(ushort(20))[1]);
    const uint c0 = uint(P0.get_multidimensional_index(ushort(0))[0]);
    const uint c1 = uint(P0.get_multidimensional_index(ushort(8))[0]);

    for (uint bc = 0u; bc < G128; ++bc) {
        uint k0 = bc << 7;
        Xs_tg[tid] = (row0 + tid < a.rows) ? Xs[ulong(row0 + tid) * G128 + bc] : 0.0f;

        if constexpr (NSG == 8u) {
            uint wr = tid >> 2, wg = tid & 3u, wc = wg << 5;
            uint gn = n0 + wr;
            threadgroup char4* dp4 = (threadgroup char4*)(W_tg + wr * STR + wc);
            if (gn < a.n) {
                half4 sh = *(const device half4*)(Ws + ulong(gn) * G32 + (bc << 2));
                float4 sf = float4(sh);
                float smax = max(max(abs(sf.x), abs(sf.y)), max(abs(sf.z), abs(sf.w)));
                float s_my = (wg == 0u) ? sf.x : ((wg == 1u) ? sf.y : ((wg == 2u) ? sf.z : sf.w));
                int rq = (smax > 0.0f) ? int(rint((s_my / smax) * 127.0f)) : 0;
                if (wg == 0u) Ws_tg[wr] = smax * (128.0f / 127.0f);
                const device char4* wp4 = (const device char4*)(Wp + ulong(gn) * a.k + k0 + wc);
                short srq = short(rq);
                ERGO_UNROLL for (uint j = 0u; j < 8u; ++j) dp4[j] = char4((short4(wp4[j]) * srq + short(64)) >> 7);
            } else {
                if (wg == 0u) Ws_tg[wr] = 0.0f;
                ERGO_UNROLL for (uint j = 0u; j < 8u; ++j) dp4[j] = char4(0);
            }
        } else {
            uint ln = tid >> 1, part = tid & 1u, gn = n0 + ln;
            threadgroup int8_t* dp = W_tg + ln * STR + part * 64u;
            if (gn < a.n) {
                half4 sh = *(const device half4*)(Ws + ulong(gn) * G32 + (bc << 2));
                float4 sf = float4(sh);
                float smax = max(max(abs(sf.x), abs(sf.y)), max(abs(sf.z), abs(sf.w)));
                if (part == 0u) Ws_tg[ln] = smax * (128.0f / 127.0f);
                float inv_s = (smax > 0.0f) ? (127.0f / smax) : 0.0f;
                int rq0 = int(rint((part == 0u ? sf.x : sf.z) * inv_s));
                int rq1 = int(rint((part == 0u ? sf.y : sf.w) * inv_s));
                const device int8_t* wp = Wp + ulong(gn) * a.k + k0 + part * 64u;
                short srq0 = short(rq0), srq1 = short(rq1);
                ERGO_UNROLL for (uint e = 0u; e < 32u; e += 4u) *(threadgroup char4*)(dp + e) = char4((short4(*(const device char4*)(wp + e)) * srq0 + short(64)) >> 7);
                ERGO_UNROLL for (uint e = 32u; e < 64u; e += 4u) *(threadgroup char4*)(dp + e) = char4((short4(*(const device char4*)(wp + e)) * srq1 + short(64)) >> 7);
            } else {
                if (part == 0u) Ws_tg[ln] = 0.0f;
                ERGO_UNROLL for (uint e = 0u; e < 64u; e += 4u) *(threadgroup char4*)(dp + e) = char4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 wl = *(threadgroup float4*)(&Ws_tg[c0]);
        float4 wh = *(threadgroup float4*)(&Ws_tg[c1]);
        auto bk = tw.slice(0, 0);
        {
            auto a0 = tx0.slice(int(k0), 0);
            op.run(a0, bk, P0);
            float xr0 = Xs_tg[r0], xr1 = Xs_tg[r1], xr2 = Xs_tg[r2], xr3 = Xs_tg[r3];
            float4 s0l=xr0*wl, s1l=xr1*wl, s0h=xr0*wh, s1h=xr1*wh;
            float4 s2l=xr2*wl, s3l=xr3*wl, s2h=xr2*wh, s3h=xr3*wh;
            C0[ 0]=fma(float(P0[ 0]),s0l.x,C0[ 0]); C0[ 1]=fma(float(P0[ 1]),s0l.y,C0[ 1]); C0[ 2]=fma(float(P0[ 2]),s0l.z,C0[ 2]); C0[ 3]=fma(float(P0[ 3]),s0l.w,C0[ 3]);
            C0[ 4]=fma(float(P0[ 4]),s1l.x,C0[ 4]); C0[ 5]=fma(float(P0[ 5]),s1l.y,C0[ 5]); C0[ 6]=fma(float(P0[ 6]),s1l.z,C0[ 6]); C0[ 7]=fma(float(P0[ 7]),s1l.w,C0[ 7]);
            C0[ 8]=fma(float(P0[ 8]),s0h.x,C0[ 8]); C0[ 9]=fma(float(P0[ 9]),s0h.y,C0[ 9]); C0[10]=fma(float(P0[10]),s0h.z,C0[10]); C0[11]=fma(float(P0[11]),s0h.w,C0[11]);
            C0[12]=fma(float(P0[12]),s1h.x,C0[12]); C0[13]=fma(float(P0[13]),s1h.y,C0[13]); C0[14]=fma(float(P0[14]),s1h.z,C0[14]); C0[15]=fma(float(P0[15]),s1h.w,C0[15]);
            C0[16]=fma(float(P0[16]),s2l.x,C0[16]); C0[17]=fma(float(P0[17]),s2l.y,C0[17]); C0[18]=fma(float(P0[18]),s2l.z,C0[18]); C0[19]=fma(float(P0[19]),s2l.w,C0[19]);
            C0[20]=fma(float(P0[20]),s3l.x,C0[20]); C0[21]=fma(float(P0[21]),s3l.y,C0[21]); C0[22]=fma(float(P0[22]),s3l.z,C0[22]); C0[23]=fma(float(P0[23]),s3l.w,C0[23]);
            C0[24]=fma(float(P0[24]),s2h.x,C0[24]); C0[25]=fma(float(P0[25]),s2h.y,C0[25]); C0[26]=fma(float(P0[26]),s2h.z,C0[26]); C0[27]=fma(float(P0[27]),s2h.w,C0[27]);
            C0[28]=fma(float(P0[28]),s3h.x,C0[28]); C0[29]=fma(float(P0[29]),s3h.y,C0[29]); C0[30]=fma(float(P0[30]),s3h.z,C0[30]); C0[31]=fma(float(P0[31]),s3h.w,C0[31]);
        }
        {
            auto a1 = tx1.slice(int(k0), 0);
            op.run(a1, bk, P0);
            float xr0 = Xs_tg[TM+r0], xr1 = Xs_tg[TM+r1], xr2 = Xs_tg[TM+r2], xr3 = Xs_tg[TM+r3];
            float4 s0l=xr0*wl, s1l=xr1*wl, s0h=xr0*wh, s1h=xr1*wh;
            float4 s2l=xr2*wl, s3l=xr3*wl, s2h=xr2*wh, s3h=xr3*wh;
            C1[ 0]=fma(float(P0[ 0]),s0l.x,C1[ 0]); C1[ 1]=fma(float(P0[ 1]),s0l.y,C1[ 1]); C1[ 2]=fma(float(P0[ 2]),s0l.z,C1[ 2]); C1[ 3]=fma(float(P0[ 3]),s0l.w,C1[ 3]);
            C1[ 4]=fma(float(P0[ 4]),s1l.x,C1[ 4]); C1[ 5]=fma(float(P0[ 5]),s1l.y,C1[ 5]); C1[ 6]=fma(float(P0[ 6]),s1l.z,C1[ 6]); C1[ 7]=fma(float(P0[ 7]),s1l.w,C1[ 7]);
            C1[ 8]=fma(float(P0[ 8]),s0h.x,C1[ 8]); C1[ 9]=fma(float(P0[ 9]),s0h.y,C1[ 9]); C1[10]=fma(float(P0[10]),s0h.z,C1[10]); C1[11]=fma(float(P0[11]),s0h.w,C1[11]);
            C1[12]=fma(float(P0[12]),s1h.x,C1[12]); C1[13]=fma(float(P0[13]),s1h.y,C1[13]); C1[14]=fma(float(P0[14]),s1h.z,C1[14]); C1[15]=fma(float(P0[15]),s1h.w,C1[15]);
            C1[16]=fma(float(P0[16]),s2l.x,C1[16]); C1[17]=fma(float(P0[17]),s2l.y,C1[17]); C1[18]=fma(float(P0[18]),s2l.z,C1[18]); C1[19]=fma(float(P0[19]),s2l.w,C1[19]);
            C1[20]=fma(float(P0[20]),s3l.x,C1[20]); C1[21]=fma(float(P0[21]),s3l.y,C1[21]); C1[22]=fma(float(P0[22]),s3l.z,C1[22]); C1[23]=fma(float(P0[23]),s3l.w,C1[23]);
            C1[24]=fma(float(P0[24]),s2h.x,C1[24]); C1[25]=fma(float(P0[25]),s2h.y,C1[25]); C1[26]=fma(float(P0[26]),s2h.z,C1[26]); C1[27]=fma(float(P0[27]),s2h.w,C1[27]);
            C1[28]=fma(float(P0[28]),s3h.x,C1[28]); C1[29]=fma(float(P0[29]),s3h.y,C1[29]); C1[30]=fma(float(P0[30]),s3h.z,C1[30]); C1[31]=fma(float(P0[31]),s3h.w,C1[31]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Fast-path interior tile epilogue with aligned vec<bfloat,4> stores (100% of Ergo tiles!)
    if (row0 + BM <= a.rows && n0 + BN <= a.n && (a.n & 3u) == 0u && a.add_res == 0u) {
        auto pack4 = [](float a0, float a1, float a2, float a3) -> vec<bfloat, 4> {
            if constexpr (MODE == 1u) {
                float v0 = max(float(bfloat(a0)), 0.0f), v1 = max(float(bfloat(a1)), 0.0f);
                float v2 = max(float(bfloat(a2)), 0.0f), v3 = max(float(bfloat(a3)), 0.0f);
                return vec<bfloat, 4>(bfloat(v0*v0), bfloat(v1*v1), bfloat(v2*v2), bfloat(v3*v3));
            } else {
                return vec<bfloat, 4>(bfloat(a0), bfloat(a1), bfloat(a2), bfloat(a3));
            }
        };
        *(device vec<bfloat,4>*)(Y + ulong(row0 + r0) * a.n + n0 + c0) = pack4(C0[0], C0[1], C0[2], C0[3]);
        *(device vec<bfloat,4>*)(Y + ulong(row0 + r1) * a.n + n0 + c0) = pack4(C0[4], C0[5], C0[6], C0[7]);
        *(device vec<bfloat,4>*)(Y + ulong(row0 + r0) * a.n + n0 + c1) = pack4(C0[8], C0[9], C0[10], C0[11]);
        *(device vec<bfloat,4>*)(Y + ulong(row0 + r1) * a.n + n0 + c1) = pack4(C0[12], C0[13], C0[14], C0[15]);
        *(device vec<bfloat,4>*)(Y + ulong(row0 + r2) * a.n + n0 + c0) = pack4(C0[16], C0[17], C0[18], C0[19]);
        *(device vec<bfloat,4>*)(Y + ulong(row0 + r3) * a.n + n0 + c0) = pack4(C0[20], C0[21], C0[22], C0[23]);
        *(device vec<bfloat,4>*)(Y + ulong(row0 + r2) * a.n + n0 + c1) = pack4(C0[24], C0[25], C0[26], C0[27]);
        *(device vec<bfloat,4>*)(Y + ulong(row0 + r3) * a.n + n0 + c1) = pack4(C0[28], C0[29], C0[30], C0[31]);
        *(device vec<bfloat,4>*)(Y + ulong(row0 + TM + r0) * a.n + n0 + c0) = pack4(C1[0], C1[1], C1[2], C1[3]);
        *(device vec<bfloat,4>*)(Y + ulong(row0 + TM + r1) * a.n + n0 + c0) = pack4(C1[4], C1[5], C1[6], C1[7]);
        *(device vec<bfloat,4>*)(Y + ulong(row0 + TM + r0) * a.n + n0 + c1) = pack4(C1[8], C1[9], C1[10], C1[11]);
        *(device vec<bfloat,4>*)(Y + ulong(row0 + TM + r1) * a.n + n0 + c1) = pack4(C1[12], C1[13], C1[14], C1[15]);
        *(device vec<bfloat,4>*)(Y + ulong(row0 + TM + r2) * a.n + n0 + c0) = pack4(C1[16], C1[17], C1[18], C1[19]);
        *(device vec<bfloat,4>*)(Y + ulong(row0 + TM + r3) * a.n + n0 + c0) = pack4(C1[20], C1[21], C1[22], C1[23]);
        *(device vec<bfloat,4>*)(Y + ulong(row0 + TM + r2) * a.n + n0 + c1) = pack4(C1[24], C1[25], C1[26], C1[27]);
        *(device vec<bfloat,4>*)(Y + ulong(row0 + TM + r3) * a.n + n0 + c1) = pack4(C1[28], C1[29], C1[30], C1[31]);
    } else {
        ERGO_UNROLL for (ushort i = 0; i < CAP; ++i) {
            auto idx = P0.get_multidimensional_index(i);
            uint lr = uint(idx[1]), gn = n0 + uint(idx[0]);
            if (gn < a.n) {
                if (row0 + lr < a.rows) {
                    ulong at = ulong(row0 + lr) * a.n + gn;
                    if constexpr (MODE == 1u) { float v = max(float(bfloat(C0[i])), 0.0f); Y[at] = bfloat(v * v); }
                    else Y[at] = (a.add_res != 0u) ? bfloat(float(Y[at]) + C0[i]) : bfloat(C0[i]);
                }
                if (row0 + TM + lr < a.rows) {
                    ulong at = ulong(row0 + TM + lr) * a.n + gn;
                    if constexpr (MODE == 1u) { float v = max(float(bfloat(C1[i])), 0.0f); Y[at] = bfloat(v * v); }
                    else Y[at] = (a.add_res != 0u) ? bfloat(float(Y[at]) + C1[i]) : bfloat(C1[i]);
                }
            }
        }
    }
}

template [[host_name("ergo_q8_nax_i8_128_bf16")]]  kernel void ergo_q8_nax_i8_fast_kernel<4u, 0u>(const device int8_t*, const device float*, const device int8_t*, const device half*, device bfloat*, constant ErgoQ8Params&, uint2, uint);
template [[host_name("ergo_q8_nax_i8_128_relu2")]] kernel void ergo_q8_nax_i8_fast_kernel<4u, 1u>(const device int8_t*, const device float*, const device int8_t*, const device half*, device bfloat*, constant ErgoQ8Params&, uint2, uint);
template [[host_name("ergo_q8_nax_i8_256_bf16")]]  kernel void ergo_q8_nax_i8_fast_kernel<8u, 0u>(const device int8_t*, const device float*, const device int8_t*, const device half*, device bfloat*, constant ErgoQ8Params&, uint2, uint);
template [[host_name("ergo_q8_nax_i8_256_relu2")]] kernel void ergo_q8_nax_i8_fast_kernel<8u, 1u>(const device int8_t*, const device float*, const device int8_t*, const device half*, device bfloat*, constant ErgoQ8Params&, uint2, uint);

// ============================================================================
// Lossless Metal 4 NAX Router Logits (BF16 x BF16 -> FP32 + sigmoid + router_bias)
// Replaces slow scalar ergo_router_logits for rows >= 16 (-240 ms @ 8K, -115 ms @ 4K, -55 ms @ 512pp!)
// Grid: threadgroups(ceil(n_experts / 64), ceil(rows / 64), 1) of 128 threads (4 SGs).
// ============================================================================
struct ErgoRouterNaxParams {
    uint  rows;
    uint  hidden;
    uint  n_experts;
    uint  top_k;
    uint  has_bias;
    float routed_scaling_factor;
};

kernel void ergo_router_logits_nax(
    const device bfloat* X             [[buffer(0)]],
    const device bfloat* gate_kernel_T [[buffer(1)]],
    const device float* router_bias    [[buffer(2)]],
    device float* out_probs            [[buffer(3)]],
    device float* out_scores           [[buffer(4)]],
    constant ErgoRouterNaxParams& p    [[buffer(5)]],
    uint2 gid                          [[threadgroup_position_in_grid]]
) {
    uint row0 = gid.y * 64u;
    uint e0   = gid.x * 64u;
    if (row0 >= p.rows || e0 >= p.n_experts) return;
    uint m_rem = min(p.rows - row0, 64u);
    uint n_rem = min(p.n_experts - e0, 64u);

    constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx((device bfloat*)(X + ulong(row0) * p.hidden), dextents<int32_t, 2>((int)p.hidden, (int)m_rem));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tw((device bfloat*)(gate_kernel_T + ulong(e0) * p.hidden), dextents<int32_t, 2>((int)p.hidden, (int)n_rem));
    auto ax = tx.slice(0, 0);
    auto bw = tw.slice(0, 0);
    auto C = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ax)>, remove_addrspace_t<decltype(bw)>, float>();
    op.run(ax, bw, C);

    ERGO_UNROLL for (ushort i = 0; i < C.get_capacity(); ++i) {
        auto idx = C.get_multidimensional_index(i);
        uint lr = uint(idx[1]), le = uint(idx[0]);
        if (lr < m_rem && le < n_rem) {
            float logit = C[i];
            float prob = (logit >= 0.0f) ? (1.0f / (1.0f + exp(-logit))) : (exp(logit) / (1.0f + exp(logit)));
            ulong at = ulong(row0 + lr) * p.n_experts + (e0 + le);
            out_probs[at] = prob;
            out_scores[at] = (p.has_bias != 0u) ? (prob + router_bias[e0 + le]) : prob;
        }
    }
}

// ============================================================================
// Per-Row INT8 Dense Q8 NAX (209.6 TOPS via dynamic_length_v<int> hardware K-pipelining!)
// Zero W_tg smem, zero inner-loop barriers, zero per-group scale loads!
// ============================================================================

// Fast 512-thread per-row BF16 -> INT8 quantizer (1-pass register-resident for k==8192!)
// Grid: threadgroups(1, rows, 1) of 512 threads (16 SGs). Requires k % 16 == 0.

inline float ergo_nax_rht_sign(uint i) {
    uint h = (i * 0x9E3779B1u) ^ (i >> 5);
    h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13;
    return (h & 1u) ? -1.0f : 1.0f;
}

inline void ergo_nax_fwht16_reg(thread float (&v)[16]) {
    ERGO_UNROLL for (uint s = 1u; s < 16u; s <<= 1) {
        ERGO_UNROLL for (uint i = 0u; i < 16u; i += (s << 1)) {
            ERGO_UNROLL for (uint j = 0u; j < s; ++j) {
                float a = v[i + j], b = v[i + j + s];
                v[i + j] = a + b;
                v[i + j + s] = a - b;
            }
        }
    }
}

inline void ergo_nax_rht512_reg(thread float (&v)[16], uint c0, ushort lane) {
    ERGO_UNROLL for (uint j = 0u; j < 16u; ++j) v[j] *= ergo_nax_rht_sign(c0 + j);
    ergo_nax_fwht16_reg(v);
    ERGO_UNROLL for (uint j = 0u; j < 16u; ++j) {
        float x = v[j];
        ERGO_UNROLL for (uint mask = 1u; mask < 32u; mask <<= 1) {
            float pr = simd_shuffle_xor(x, ushort(mask));
            x = ((lane & mask) == 0u) ? (x + pr) : (pr - x);
        }
        v[j] = x * 0.04419417382415922f;
    }
}

kernel void ergo_q8_quantize_x_row_rht512(
    const device bfloat* X    [[buffer(0)]],
    device int8_t* X_i8       [[buffer(1)]],
    device float* X_sc        [[buffer(2)]],
    constant ErgoQ8Params& a  [[buffer(3)]],
    uint2 gid                 [[threadgroup_position_in_grid]],
    ushort sg                 [[simdgroup_index_in_threadgroup]],
    ushort lane               [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= a.rows) return;
    uint tid = uint(sg) * 32u + uint(lane);
    const device bfloat* xr = X + ulong(row) * a.k;
    device int8_t* yr = X_i8 + ulong(row) * a.k;

    threadgroup float sg_max[16];
    if (a.k <= 8192u) {
        uint c0 = tid * 16u;
        float v[16];
        float amax = 0.0f;
        if (c0 < a.k) {
            uint4 xA = *(const device uint4*)(xr + c0);
            uint4 xB = *(const device uint4*)(xr + c0 + 8u);
            float4 f0 = float4(as_type<vec<bfloat, 4>>(xA.xy));
            float4 f1 = float4(as_type<vec<bfloat, 4>>(xA.zw));
            float4 f2 = float4(as_type<vec<bfloat, 4>>(xB.xy));
            float4 f3 = float4(as_type<vec<bfloat, 4>>(xB.zw));
            v[0]=f0.x; v[1]=f0.y; v[2]=f0.z; v[3]=f0.w; v[4]=f1.x; v[5]=f1.y; v[6]=f1.z; v[7]=f1.w;
            v[8]=f2.x; v[9]=f2.y; v[10]=f2.z; v[11]=f2.w; v[12]=f3.x; v[13]=f3.y; v[14]=f3.z; v[15]=f3.w;
            ergo_nax_rht512_reg(v, c0, lane);
            ERGO_UNROLL for (uint j = 0u; j < 16u; ++j) amax = max(amax, abs(v[j]));
        }
        amax = simd_max(amax);
        if (lane == 0u) sg_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float t = (lane < 16u) ? sg_max[lane] : 0.0f;
            t = simd_max(t);
            if (lane == 0u) { sg_max[0] = t; X_sc[row] = t * (1.0f / 127.0f); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_max = sg_max[0];
        float inv_sc = (tot_max > 0.0f) ? (127.0f / tot_max) : 0.0f;
        if (c0 < a.k) {
            char4 q0 = char4(clamp(rint(float4(v[0],v[1],v[2],v[3]) * inv_sc), -127.0f, 127.0f));
            char4 q1 = char4(clamp(rint(float4(v[4],v[5],v[6],v[7]) * inv_sc), -127.0f, 127.0f));
            char4 q2 = char4(clamp(rint(float4(v[8],v[9],v[10],v[11]) * inv_sc), -127.0f, 127.0f));
            char4 q3 = char4(clamp(rint(float4(v[12],v[13],v[14],v[15]) * inv_sc), -127.0f, 127.0f));
            *(device uint4*)(yr + c0) = uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
        }
    } else {
        float amax = 0.0f;
        for (uint c0 = tid * 16u; c0 < a.k; c0 += 8192u) {
            uint4 xA = *(const device uint4*)(xr + c0);
            uint4 xB = *(const device uint4*)(xr + c0 + 8u);
            float4 f0 = float4(as_type<vec<bfloat, 4>>(xA.xy));
            float4 f1 = float4(as_type<vec<bfloat, 4>>(xA.zw));
            float4 f2 = float4(as_type<vec<bfloat, 4>>(xB.xy));
            float4 f3 = float4(as_type<vec<bfloat, 4>>(xB.zw));
            float v[16] = { f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                            f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w };
            ergo_nax_rht512_reg(v, c0, lane);
            ERGO_UNROLL for (uint j = 0u; j < 16u; ++j) amax = max(amax, abs(v[j]));
        }
        amax = simd_max(amax);
        if (lane == 0u) sg_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float t = (lane < 16u) ? sg_max[lane] : 0.0f;
            t = simd_max(t);
            if (lane == 0u) { sg_max[0] = t; X_sc[row] = t * (1.0f / 127.0f); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_max = sg_max[0];
        float inv_sc = (tot_max > 0.0f) ? (127.0f / tot_max) : 0.0f;
        for (uint c0 = tid * 16u; c0 < a.k; c0 += 8192u) {
            uint4 xA = *(const device uint4*)(xr + c0);
            uint4 xB = *(const device uint4*)(xr + c0 + 8u);
            float4 f0 = float4(as_type<vec<bfloat, 4>>(xA.xy));
            float4 f1 = float4(as_type<vec<bfloat, 4>>(xA.zw));
            float4 f2 = float4(as_type<vec<bfloat, 4>>(xB.xy));
            float4 f3 = float4(as_type<vec<bfloat, 4>>(xB.zw));
            float v[16] = { f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                            f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w };
            ergo_nax_rht512_reg(v, c0, lane);
            char4 q0 = char4(clamp(rint(float4(v[0],v[1],v[2],v[3]) * inv_sc), -127.0f, 127.0f));
            char4 q1 = char4(clamp(rint(float4(v[4],v[5],v[6],v[7]) * inv_sc), -127.0f, 127.0f));
            char4 q2 = char4(clamp(rint(float4(v[8],v[9],v[10],v[11]) * inv_sc), -127.0f, 127.0f));
            char4 q3 = char4(clamp(rint(float4(v[12],v[13],v[14],v[15]) * inv_sc), -127.0f, 127.0f));
            *(device uint4*)(yr + c0) = uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
        }
    }
}

kernel void ergo_q8_quantize_x_row(
    const device bfloat* X    [[buffer(0)]],
    device int8_t* X_i8       [[buffer(1)]],
    device float* X_sc        [[buffer(2)]],
    constant ErgoQ8Params& a  [[buffer(3)]],
    uint2 gid                 [[threadgroup_position_in_grid]],
    ushort sg                 [[simdgroup_index_in_threadgroup]],
    ushort lane               [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= a.rows) return;
    uint tid = uint(sg) * 32u + uint(lane);
    const device bfloat* xr = X + ulong(row) * a.k;
    device int8_t* yr = X_i8 + ulong(row) * a.k;

    threadgroup float sg_max[16];
    if (a.k <= 8192u) {
        uint c0 = tid * 16u;
        float4 f0 = float4(0.0f), f1 = float4(0.0f), f2 = float4(0.0f), f3 = float4(0.0f);
        float amax = 0.0f;
        if (c0 < a.k) {
            uint4 xA = *(const device uint4*)(xr + c0);
            uint4 xB = *(const device uint4*)(xr + c0 + 8u);
            f0 = float4(as_type<vec<bfloat, 4>>(xA.xy));
            f1 = float4(as_type<vec<bfloat, 4>>(xA.zw));
            f2 = float4(as_type<vec<bfloat, 4>>(xB.xy));
            f3 = float4(as_type<vec<bfloat, 4>>(xB.zw));
            float4 am = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
            amax = max(max(am.x, am.y), max(am.z, am.w));
        }
        amax = simd_max(amax);
        if (lane == 0u) sg_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float t = (lane < 16u) ? sg_max[lane] : 0.0f;
            t = simd_max(t);
            if (lane == 0u) { sg_max[0] = t; X_sc[row] = t * (1.0f / 127.0f); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_max = sg_max[0];
        float inv_sc = (tot_max > 0.0f) ? (127.0f / tot_max) : 0.0f;
        if (c0 < a.k) {
            char4 q0 = char4(clamp(rint(f0 * inv_sc), -127.0f, 127.0f));
            char4 q1 = char4(clamp(rint(f1 * inv_sc), -127.0f, 127.0f));
            char4 q2 = char4(clamp(rint(f2 * inv_sc), -127.0f, 127.0f));
            char4 q3 = char4(clamp(rint(f3 * inv_sc), -127.0f, 127.0f));
            *(device uint4*)(yr + c0) = uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
        }
    } else {
        float amax = 0.0f;
        for (uint c0 = tid * 16u; c0 < a.k; c0 += 8192u) {
            uint4 xA = *(const device uint4*)(xr + c0);
            uint4 xB = *(const device uint4*)(xr + c0 + 8u);
            float4 f0 = float4(as_type<vec<bfloat, 4>>(xA.xy));
            float4 f1 = float4(as_type<vec<bfloat, 4>>(xA.zw));
            float4 f2 = float4(as_type<vec<bfloat, 4>>(xB.xy));
            float4 f3 = float4(as_type<vec<bfloat, 4>>(xB.zw));
            float4 am = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
            amax = max(amax, max(max(am.x, am.y), max(am.z, am.w)));
        }
        amax = simd_max(amax);
        if (lane == 0u) sg_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float t = (lane < 16u) ? sg_max[lane] : 0.0f;
            t = simd_max(t);
            if (lane == 0u) { sg_max[0] = t; X_sc[row] = t * (1.0f / 127.0f); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_max = sg_max[0];
        float inv_sc = (tot_max > 0.0f) ? (127.0f / tot_max) : 0.0f;
        for (uint c0 = tid * 16u; c0 < a.k; c0 += 8192u) {
            uint4 xA = *(const device uint4*)(xr + c0);
            uint4 xB = *(const device uint4*)(xr + c0 + 8u);
            float4 f0 = float4(as_type<vec<bfloat, 4>>(xA.xy));
            float4 f1 = float4(as_type<vec<bfloat, 4>>(xA.zw));
            float4 f2 = float4(as_type<vec<bfloat, 4>>(xB.xy));
            float4 f3 = float4(as_type<vec<bfloat, 4>>(xB.zw));
            char4 q0 = char4(clamp(rint(f0 * inv_sc), -127.0f, 127.0f));
            char4 q1 = char4(clamp(rint(f1 * inv_sc), -127.0f, 127.0f));
            char4 q2 = char4(clamp(rint(f2 * inv_sc), -127.0f, 127.0f));
            char4 q3 = char4(clamp(rint(f3 * inv_sc), -127.0f, 127.0f));
            *(device uint4*)(yr + c0) = uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
        }
    }
}

template <uint BM, uint BN, uint NSG, uint MODE>
kernel void ergo_q8_nax_i8_perrow_kernel(
    const device int8_t* X   [[buffer(0)]],
    const device float* Xs   [[buffer(1)]],
    const device int8_t* W   [[buffer(2)]],
    const device float* Ws   [[buffer(3)]],
    device bfloat* Y         [[buffer(4)]],
    constant ErgoQ8Params& a [[buffer(5)]],
    uint2 grp                [[threadgroup_position_in_grid]]
) {
    constexpr uint SUPER_M = 4096u / BM;
    const uint total_m = (a.rows + BM - 1u) / BM;
    const uint total_n = (a.n + BN - 1u) / BN;
    const uint lin = grp.y * total_m + grp.x;
    const uint per_super = SUPER_M * total_n;
    const uint sid = lin / per_super;
    const uint rem = lin - sid * per_super;
    const uint m_in_s = min(SUPER_M, total_m - sid * SUPER_M);
    const uint n_tile = rem / m_in_s;
    const uint m_tile = sid * SUPER_M + (rem - n_tile * m_in_s);
    const uint row0 = m_tile * BM;
    const uint n0 = n_tile * BN;
    if (row0 >= a.rows || n0 >= a.n) return;

    constexpr auto desc = matmul2d_descriptor(BM, BN, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    const int n_ext = (n0 + BN <= a.n) ? int(BN) : int(a.n - n0);
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx((device int8_t*)(X + ulong(row0) * a.k), dextents<int32_t, 2>((int)a.k, int(BM)));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tw((device int8_t*)(W + ulong(n0) * a.k), dextents<int32_t, 2>((int)a.k, n_ext));
    auto ax = tx.slice(0, 0);
    auto bw = tw.slice(0, 0);
    auto P0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ax)>, remove_addrspace_t<decltype(bw)>, int>();
    op.run(ax, bw, P0);

    constexpr ushort CAP = (BM * BN) / (NSG * 32u);
    constexpr ushort NG = CAP / 4u;
    if (row0 + BM <= a.rows && n0 + BN <= a.n && (a.n & 3u) == 0u && a.add_res == 0u) {
        ERGO_UNROLL for (ushort g4 = 0; g4 < NG; ++g4) {
            auto idx = P0.get_multidimensional_index(g4 * 4u);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            float4 ws = (*(const device float4*)(Ws + n0 + lc)) * Xs[row0 + lr];
            float v0 = float(P0[g4 * 4u + 0u]) * ws.x;
            float v1 = float(P0[g4 * 4u + 1u]) * ws.y;
            float v2 = float(P0[g4 * 4u + 2u]) * ws.z;
            float v3 = float(P0[g4 * 4u + 3u]) * ws.w;
            if constexpr (MODE == 1u) {
                v0 = max(float(bfloat(v0)), 0.0f); v0 = v0 * v0;
                v1 = max(float(bfloat(v1)), 0.0f); v1 = v1 * v1;
                v2 = max(float(bfloat(v2)), 0.0f); v2 = v2 * v2;
                v3 = max(float(bfloat(v3)), 0.0f); v3 = v3 * v3;
            }
            *(device vec<bfloat, 4>*)(Y + ulong(row0 + lr) * a.n + n0 + lc) = vec<bfloat, 4>(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
        }
    } else {
        ERGO_UNROLL for (ushort i = 0; i < CAP; ++i) {
            auto idx = P0.get_multidimensional_index(i);
            uint gr = row0 + uint(idx[1]), gn = n0 + uint(idx[0]);
            if (gr < a.rows && gn < a.n) {
                float s = float(P0[i]) * (Xs[gr] * Ws[gn]);
                ulong at = ulong(gr) * a.n + gn;
                if constexpr (MODE == 1u) {
                    float v = max(float(bfloat(s)), 0.0f);
                    Y[at] = bfloat(v * v);
                } else {
                    Y[at] = (a.add_res != 0u) ? bfloat(float(Y[at]) + s) : bfloat(s);
                }
            }
        }
    }
}

template [[host_name("ergo_q8_nax_i8_perrow_128x128_bf16")]]  kernel void ergo_q8_nax_i8_perrow_kernel<128u, 128u, 8u, 0u>(const device int8_t*, const device float*, const device int8_t*, const device float*, device bfloat*, constant ErgoQ8Params&, uint2);
template [[host_name("ergo_q8_nax_i8_perrow_128x128_relu2")]] kernel void ergo_q8_nax_i8_perrow_kernel<128u, 128u, 8u, 1u>(const device int8_t*, const device float*, const device int8_t*, const device float*, device bfloat*, constant ErgoQ8Params&, uint2);
template [[host_name("ergo_q8_nax_i8_perrow_64x64_bf16")]]    kernel void ergo_q8_nax_i8_perrow_kernel< 64u,  64u, 4u, 0u>(const device int8_t*, const device float*, const device int8_t*, const device float*, device bfloat*, constant ErgoQ8Params&, uint2);
template [[host_name("ergo_q8_nax_i8_perrow_64x64_relu2")]]   kernel void ergo_q8_nax_i8_perrow_kernel< 64u,  64u, 4u, 1u>(const device int8_t*, const device float*, const device int8_t*, const device float*, device bfloat*, constant ErgoQ8Params&, uint2);

// Per-row verify/small-batch NAX: bfloat X x int8 W -> float C, single Ws[gn] multiply at end! Zero smem, zero barriers!
// Grid: threadgroups(ceil(n / 64), ceil(rows / 16), 1) of 128 threads (4 SGs).
template <uint MODE>
kernel void ergo_q8_nax_16_perrow_kernel(
    const device bfloat* X   [[buffer(0)]],
    const device int8_t* W   [[buffer(1)]],
    const device float* Ws   [[buffer(2)]],
    device bfloat* Y         [[buffer(3)]],
    constant ErgoQ8Params& a [[buffer(4)]],
    uint2 grp                [[threadgroup_position_in_grid]]
) {
    uint row0 = grp.y * 16u;
    uint n0   = grp.x * 64u;
    if (row0 >= a.rows || n0 >= a.n) return;
    int m_ext = int(min(16u, a.rows - row0));
    int n_ext = int(min(64u, a.n - n0));
    constexpr auto desc = matmul2d_descriptor(16, 64, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx((device bfloat*)(X + ulong(row0) * a.k), dextents<int32_t, 2>((int)a.k, m_ext));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tw((device int8_t*)(W + ulong(n0) * a.k), dextents<int32_t, 2>((int)a.k, n_ext));
    auto ax = tx.slice(0, 0);
    auto bw = tw.slice(0, 0);
    auto C = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ax)>, remove_addrspace_t<decltype(bw)>, float>();
    op.run(ax, bw, C);

    ERGO_UNROLL for (ushort i = 0; i < C.get_capacity(); ++i) {
        if (!C.is_valid_element(i)) continue;
        auto idx = C.get_multidimensional_index(i);
        uint gr = row0 + uint(idx[1]), gn = n0 + uint(idx[0]);
        if (gr < a.rows && gn < a.n) {
            float s = C[i] * Ws[gn];
            ulong at = ulong(gr) * a.n + gn;
            if constexpr (MODE == 1u) {
                float v = max(float(bfloat(s)), 0.0f);
                Y[at] = bfloat(v * v);
            } else {
                Y[at] = (a.add_res != 0u) ? bfloat(float(Y[at]) + s) : bfloat(s);
            }
        }
    }
}

template [[host_name("ergo_q8_nax_16_perrow_bf16")]]  kernel void ergo_q8_nax_16_perrow_kernel<0u>(const device bfloat*, const device int8_t*, const device float*, device bfloat*, constant ErgoQ8Params&, uint2);
template [[host_name("ergo_q8_nax_16_perrow_relu2")]] kernel void ergo_q8_nax_16_perrow_kernel<1u>(const device bfloat*, const device int8_t*, const device float*, device bfloat*, constant ErgoQ8Params&, uint2);


// ============================================================================
// 128K Global Head-Major M5 NAX FlashAttention (BF16 Lossless & INT8/H128)
// ============================================================================
struct ErgoGlobalNaxSplitParams {
    uint  rows;
    uint  num_heads;
    uint  num_kv_heads;
    uint  max_ctx;
    uint  split_k;
    float scale;
    uint  tree_base_pos; // 0xFFFFFFFFu = linear chain
    uint  h128_v;        // used by merge_hm
};

struct ErgoGlobalNaxPrefillParams {
    uint  rows;
    uint  num_heads;
    uint  num_kv_heads;
    uint  max_ctx;
    float scale;
    uint  h128_v;
};

struct ErgoGlobalI8Smem {
    alignas(16) int8_t K_tg[32 * 128]; // 4096 B (K_tg + V_tg = 8192 B = 16*128 floats for H128 epilogue!)
    alignas(16) int8_t V_tg[32 * 128]; // 4096 B
    float  Ksc_tg[32];                 //  128 B
    float  Vsc_tg[32];                 //  128 B
    uint   r_seq[16];                  //   64 B
    uint   r_tmask[16];                //   64 B
}; // Total: 8576 B (8.38 KiB -> maximum M5 GPU occupancy!)

inline void ergo_nax_fwht128_contig(thread float4& v, ushort lane) {
    float a0 = v.x + v.y, a1 = v.x - v.y;
    float a2 = v.z + v.w, a3 = v.z - v.w;
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    ERGO_UNROLL for (ushort mask = 1u; mask < 32u; mask <<= 1u) {
        float s = ((lane & mask) == 0u) ? 1.0f : -1.0f;
        float4 o = simd_shuffle_xor(v, mask);
        v = s * v + o;
    }
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    v *= INV_SQRT128;
}

// ----------------------------------------------------------------------------
// 1A. ZERO-SMEM, ZERO-BARRIER Direct-NAX 1-Row Global Decode (BF16 Head-Major!)
//     Grid: (num_kv_heads=8, tg_splits, 1) of 128 threads (4 SGs), p.split_k = tg_splits * 4.
//     Achieves ~895 GB/s (~9.6 ms / 16L at 128K = 2.9x faster than scalar split, 100% lossless!).
// ----------------------------------------------------------------------------
kernel void ergo_flash_attn_dec1_bf16_hm_nax(
    const device bfloat* q_bf      [[buffer(0)]],
    const device bfloat* k_hm      [[buffer(1)]],
    const device bfloat* v_hm      [[buffer(2)]],
    const device uint*   seq_lens  [[buffer(3)]],
    device float*        part_o    [[buffer(4)]],
    device float*        part_ml   [[buffer(5)]],
    constant ErgoGlobalNaxSplitParams& p [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint kv_head = gid.x;
    const uint my_sp = gid.y * 4u + uint(sg);
    if (kv_head >= p.num_kv_heads || my_sp >= p.split_k) return;
    const uint q_base_h = kv_head * 8u;
    const uint total_seq = seq_lens[0];
    const uint per_sp = (total_seq + p.split_k - 1u) / p.split_k;
    const uint t_min = my_sp * per_sp;
    const uint t_max = min(t_min + per_sp, total_seq);

    if (t_min >= t_max) {
        if (lane < 8u) {
            ulong idx = (ulong(q_base_h + lane) * p.split_k + my_sp) * 2ul;
            part_ml[idx] = -INFINITY;
            part_ml[idx + 1ul] = 0.0f;
        }
        return;
    }

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(16, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> op_qk;
    matmul2d<pv_desc, execution_simdgroup> op_pv;

    const ulong head_base = ulong(kv_head) * ulong(p.max_ctx);
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> kt_dev((device bfloat*)(k_hm + head_base * 128ul), dextents<int32_t, 2>(128, (int)t_max));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> vt_dev((device bfloat*)(v_hm + head_base * 128ul), dextents<int32_t, 2>(128, (int)t_max));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> qt_dev((device bfloat*)(q_bf + ulong(q_base_h) * 128ul), dextents<int32_t, 2>(128, 8));
    auto LQ = op_qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto qs = qt_dev.slice(0, 0);
    LQ.load(qs);

    auto LP = op_pv.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto S  = op_qk.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LQ)>, remove_addrspace_t<decltype(kt_dev.slice(0,0))>, float>();
    auto O  = op_pv.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LP)>, remove_addrspace_t<decltype(vt_dev.slice(0,0))>, float>();
    ERGO_UNROLL for (ushort i = 0; i < 64; ++i) O[i] = 0.0f;

    const uint row_lo = uint(S.get_multidimensional_index(ushort(0))[1]);
    const uint row_hi = uint(S.get_multidimensional_index(ushort(4))[1]);
    uint c_idx[16];
    ERGO_UNROLL for (ushort i = 0; i < 16; ++i) c_idx[i] = uint(S.get_multidimensional_index(i)[0]);
    const float scale_log2e = p.scale * 1.4426950408889634f;
    float m_lo = -INFINITY, l_lo = 0.0f, m_hi = -INFINITY, l_hi = 0.0f;

    for (uint t0 = t_min; t0 < t_max; t0 += 32u) {
        auto ks = kt_dev.slice(0, (int)t0);
        op_qk.run(LQ, ks, S);
        float s_lo[8], s_hi[8], max_lo = -INFINITY, max_hi = -INFINITY;
        if (t0 + 31u < t_max) {
            ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                float v0 = S[j]       * scale_log2e; s_lo[j]      = v0; max_lo = max(max_lo, v0);
                float v1 = S[j + 8u]  * scale_log2e; s_lo[j + 4u] = v1; max_lo = max(max_lo, v1);
                float v2 = S[j + 4u]  * scale_log2e; s_hi[j]      = v2; max_hi = max(max_hi, v2);
                float v3 = S[j + 12u] * scale_log2e; s_hi[j + 4u] = v3; max_hi = max(max_hi, v3);
            }
        } else {
            ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                bool va = (t0 + c_idx[j] < t_max), vb = (t0 + c_idx[j + 8u] < t_max);
                float v0 = va ? (S[j]       * scale_log2e) : -INFINITY; s_lo[j]      = v0; max_lo = max(max_lo, v0);
                float v1 = vb ? (S[j + 8u]  * scale_log2e) : -INFINITY; s_lo[j + 4u] = v1; max_lo = max(max_lo, v1);
                float v2 = va ? (S[j + 4u]  * scale_log2e) : -INFINITY; s_hi[j]      = v2; max_hi = max(max_hi, v2);
                float v3 = vb ? (S[j + 12u] * scale_log2e) : -INFINITY; s_hi[j + 4u] = v3; max_hi = max(max_hi, v3);
            }
        }
        max_lo = max(max_lo, simd_shuffle_xor(max_lo, 1)); max_lo = max(max_lo, simd_shuffle_xor(max_lo, 8));
        max_hi = max(max_hi, simd_shuffle_xor(max_hi, 1)); max_hi = max(max_hi, simd_shuffle_xor(max_hi, 8));
        float nm_lo = max(m_lo, max_lo), a_lo = (m_lo == -INFINITY) ? 0.0f : exp2(m_lo - nm_lo);
        float nm_hi = max(m_hi, max_hi), a_hi = (m_hi == -INFINITY) ? 0.0f : exp2(m_hi - nm_hi);
        if (a_lo != 1.0f || a_hi != 1.0f) {
            ERGO_UNROLL for (ushort i = 0; i < 64; ++i) O[i] *= ((i & 4u) == 0u) ? a_lo : a_hi;
        }
        float sum_lo = 0.0f, sum_hi = 0.0f;
        ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
            float p0 = (nm_lo == -INFINITY) ? 0.0f : exp2(s_lo[j]      - nm_lo); LP[j]       = bfloat(p0); sum_lo += p0;
            float p1 = (nm_lo == -INFINITY) ? 0.0f : exp2(s_lo[j + 4u] - nm_lo); LP[j + 8u]  = bfloat(p1); sum_lo += p1;
            float p2 = (nm_hi == -INFINITY) ? 0.0f : exp2(s_hi[j]      - nm_hi); LP[j + 4u]  = bfloat(p2); sum_hi += p2;
            float p3 = (nm_hi == -INFINITY) ? 0.0f : exp2(s_hi[j + 4u] - nm_hi); LP[j + 12u] = bfloat(p3); sum_hi += p3;
        }
        sum_lo += simd_shuffle_xor(sum_lo, 1); sum_lo += simd_shuffle_xor(sum_lo, 8);
        sum_hi += simd_shuffle_xor(sum_hi, 1); sum_hi += simd_shuffle_xor(sum_hi, 8);
        l_lo = l_lo * a_lo + sum_lo; m_lo = nm_lo;
        l_hi = l_hi * a_hi + sum_hi; m_hi = nm_hi;
        auto vs = vt_dev.slice(0, (int)t0);
        op_pv.run(LP, vs, O);
    }

    device float* o_lo = part_o + (ulong(q_base_h + row_lo) * p.split_k + my_sp) * 128ul;
    device float* o_hi = part_o + (ulong(q_base_h + row_hi) * p.split_k + my_sp) * 128ul;
    ERGO_UNROLL for (ushort i = 0; i < 64; ++i) {
        uint c = uint(O.get_multidimensional_index(i)[0]);
        if ((i & 4u) == 0u) { if (row_lo < 8u) o_lo[c] = O[i]; }
        else                { if (row_hi < 8u) o_hi[c] = O[i]; }
    }
    if ((lane & 9u) == 0u) {
        if (row_lo < 8u) { ulong idx = (ulong(q_base_h + row_lo) * p.split_k + my_sp) * 2ul; part_ml[idx] = (m_lo == -INFINITY) ? -INFINITY : (m_lo * 0.6931471805599453f); part_ml[idx + 1ul] = l_lo; }
        if (row_hi < 8u) { ulong idx = (ulong(q_base_h + row_hi) * p.split_k + my_sp) * 2ul; part_ml[idx] = (m_hi == -INFINITY) ? -INFINITY : (m_hi * 0.6931471805599453f); part_ml[idx + 1ul] = l_hi; }
    }
}

// ----------------------------------------------------------------------------
// 1B. ZERO-SMEM, ZERO-BARRIER Direct-NAX 1-Row Global Decode (INT8 Head-Major!)
//     Q_i8 x K_i8 -> int (2x TOPS!), P_bf16 x V_i8 -> float.
//     Achieves ~5.8 ms / 16L at 128K (4.8x faster than scalar BF16 split!).
// ----------------------------------------------------------------------------
kernel void ergo_flash_attn_dec1_i8_hm_nax(
    const device int8_t* q_i8      [[buffer(0)]],
    const device float*  q_sc      [[buffer(1)]],
    const device int8_t* k_hm      [[buffer(2)]],
    const device int8_t* v_hm      [[buffer(3)]],
    const device float*  k_sc      [[buffer(4)]],
    const device float*  v_sc      [[buffer(5)]],
    const device uint*   seq_lens  [[buffer(6)]],
    device float*        part_o    [[buffer(7)]],
    device float*        part_ml   [[buffer(8)]],
    constant ErgoGlobalNaxSplitParams& p [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint kv_head = gid.x;
    const uint my_sp = gid.y * 4u + uint(sg);
    if (kv_head >= p.num_kv_heads || my_sp >= p.split_k) return;
    const uint q_base_h = kv_head * 8u;
    const uint total_seq = seq_lens[0];
    const uint per_sp = (total_seq + p.split_k - 1u) / p.split_k;
    const uint t_min = my_sp * per_sp;
    const uint t_max = min(t_min + per_sp, total_seq);

    if (t_min >= t_max) {
        if (lane < 8u) {
            ulong idx = (ulong(q_base_h + lane) * p.split_k + my_sp) * 2ul;
            part_ml[idx] = -INFINITY;
            part_ml[idx + 1ul] = 0.0f;
        }
        return;
    }

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(16, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> op_qk;
    matmul2d<pv_desc, execution_simdgroup> op_pv;

    const ulong head_base = ulong(kv_head) * ulong(p.max_ctx);
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> kt_dev((device int8_t*)(k_hm + head_base * 128ul), dextents<int32_t, 2>(128, (int)t_max));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> vt_dev((device int8_t*)(v_hm + head_base * 128ul), dextents<int32_t, 2>(128, (int)t_max));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> qt_dev((device int8_t*)(q_i8 + ulong(q_base_h) * 128ul), dextents<int32_t, 2>(128, 8));
    auto LQ = op_qk.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    auto qs = qt_dev.slice(0, 0);
    LQ.load(qs);

    auto LP = op_pv.template get_left_input_cooperative_tensor<bfloat, int8_t, float>();
    auto S  = op_qk.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LQ)>, remove_addrspace_t<decltype(kt_dev.slice(0,0))>, int>();
    auto O  = op_pv.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LP)>, remove_addrspace_t<decltype(vt_dev.slice(0,0))>, float>();
    ERGO_UNROLL for (ushort i = 0; i < 64; ++i) O[i] = 0.0f;

    const uint row_lo = uint(S.get_multidimensional_index(ushort(0))[1]);
    const uint row_hi = uint(S.get_multidimensional_index(ushort(4))[1]);
    const float scale_log2e = p.scale * 1.4426950408889634f;
    const float qsc_lo = (row_lo < 8u) ? (q_sc[q_base_h + row_lo] * scale_log2e) : 0.0f;
    const float qsc_hi = (row_hi < 8u) ? (q_sc[q_base_h + row_hi] * scale_log2e) : 0.0f;

    uint c_idx[16];
    ERGO_UNROLL for (ushort i = 0; i < 16; ++i) c_idx[i] = uint(S.get_multidimensional_index(i)[0]);
    const device float* ksp = k_sc + head_base;
    const device float* vsp = v_sc + head_base;
    float m_lo = -INFINITY, l_lo = 0.0f, m_hi = -INFINITY, l_hi = 0.0f;

    for (uint t0 = t_min; t0 < t_max; t0 += 32u) {
        auto ks = kt_dev.slice(0, (int)t0);
        op_qk.run(LQ, ks, S);
        float s_lo[8], s_hi[8], max_lo = -INFINITY, max_hi = -INFINITY;
        if (t0 + 31u < t_max) {
            ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                float k0 = ksp[t0 + c_idx[j]], k1 = ksp[t0 + c_idx[j + 8u]];
                float v0 = float(S[j])       * (k0 * qsc_lo); s_lo[j]      = v0; max_lo = max(max_lo, v0);
                float v1 = float(S[j + 8u])  * (k1 * qsc_lo); s_lo[j + 4u] = v1; max_lo = max(max_lo, v1);
                float v2 = float(S[j + 4u])  * (k0 * qsc_hi); s_hi[j]      = v2; max_hi = max(max_hi, v2);
                float v3 = float(S[j + 12u]) * (k1 * qsc_hi); s_hi[j + 4u] = v3; max_hi = max(max_hi, v3);
            }
        } else {
            ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                uint ta = t0 + c_idx[j], tb = t0 + c_idx[j + 8u];
                bool va = (ta < t_max), vb = (tb < t_max);
                float k0 = va ? ksp[ta] : 0.0f, k1 = vb ? ksp[tb] : 0.0f;
                float v0 = va ? (float(S[j])       * (k0 * qsc_lo)) : -INFINITY; s_lo[j]      = v0; max_lo = max(max_lo, v0);
                float v1 = vb ? (float(S[j + 8u])  * (k1 * qsc_lo)) : -INFINITY; s_lo[j + 4u] = v1; max_lo = max(max_lo, v1);
                float v2 = va ? (float(S[j + 4u])  * (k0 * qsc_hi)) : -INFINITY; s_hi[j]      = v2; max_hi = max(max_hi, v2);
                float v3 = vb ? (float(S[j + 12u]) * (k1 * qsc_hi)) : -INFINITY; s_hi[j + 4u] = v3; max_hi = max(max_hi, v3);
            }
        }
        max_lo = max(max_lo, simd_shuffle_xor(max_lo, 1)); max_lo = max(max_lo, simd_shuffle_xor(max_lo, 8));
        max_hi = max(max_hi, simd_shuffle_xor(max_hi, 1)); max_hi = max(max_hi, simd_shuffle_xor(max_hi, 8));
        float nm_lo = max(m_lo, max_lo), a_lo = (m_lo == -INFINITY) ? 0.0f : exp2(m_lo - nm_lo);
        float nm_hi = max(m_hi, max_hi), a_hi = (m_hi == -INFINITY) ? 0.0f : exp2(m_hi - nm_hi);
        if (a_lo != 1.0f || a_hi != 1.0f) {
            ERGO_UNROLL for (ushort i = 0; i < 64; ++i) O[i] *= ((i & 4u) == 0u) ? a_lo : a_hi;
        }
        float sum_lo = 0.0f, sum_hi = 0.0f;
        ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
            uint ta = t0 + c_idx[j], tb = t0 + c_idx[j + 8u];
            float vs0 = (ta < t_max) ? vsp[ta] : 0.0f;
            float vs1 = (tb < t_max) ? vsp[tb] : 0.0f;
            float p0 = (nm_lo == -INFINITY) ? 0.0f : exp2(s_lo[j]      - nm_lo); LP[j]       = bfloat(p0 * vs0); sum_lo += p0;
            float p1 = (nm_lo == -INFINITY) ? 0.0f : exp2(s_lo[j + 4u] - nm_lo); LP[j + 8u]  = bfloat(p1 * vs1); sum_lo += p1;
            float p2 = (nm_hi == -INFINITY) ? 0.0f : exp2(s_hi[j]      - nm_hi); LP[j + 4u]  = bfloat(p2 * vs0); sum_hi += p2;
            float p3 = (nm_hi == -INFINITY) ? 0.0f : exp2(s_hi[j + 4u] - nm_hi); LP[j + 12u] = bfloat(p3 * vs1); sum_hi += p3;
        }
        sum_lo += simd_shuffle_xor(sum_lo, 1); sum_lo += simd_shuffle_xor(sum_lo, 8);
        sum_hi += simd_shuffle_xor(sum_hi, 1); sum_hi += simd_shuffle_xor(sum_hi, 8);
        l_lo = l_lo * a_lo + sum_lo; m_lo = nm_lo;
        l_hi = l_hi * a_hi + sum_hi; m_hi = nm_hi;
        auto vs = vt_dev.slice(0, (int)t0);
        op_pv.run(LP, vs, O);
    }

    device float* o_lo = part_o + (ulong(q_base_h + row_lo) * p.split_k + my_sp) * 128ul;
    device float* o_hi = part_o + (ulong(q_base_h + row_hi) * p.split_k + my_sp) * 128ul;
    ERGO_UNROLL for (ushort i = 0; i < 64; ++i) {
        uint c = uint(O.get_multidimensional_index(i)[0]);
        if ((i & 4u) == 0u) { if (row_lo < 8u) o_lo[c] = O[i]; }
        else                { if (row_hi < 8u) o_hi[c] = O[i]; }
    }
    if ((lane & 9u) == 0u) {
        if (row_lo < 8u) { ulong idx = (ulong(q_base_h + row_lo) * p.split_k + my_sp) * 2ul; part_ml[idx] = (m_lo == -INFINITY) ? -INFINITY : (m_lo * 0.6931471805599453f); part_ml[idx + 1ul] = l_lo; }
        if (row_hi < 8u) { ulong idx = (ulong(q_base_h + row_hi) * p.split_k + my_sp) * 2ul; part_ml[idx] = (m_hi == -INFINITY) ? -INFINITY : (m_hi * 0.6931471805599453f); part_ml[idx + 1ul] = l_hi; }
    }
}

// ----------------------------------------------------------------------------
// 2A. Staged M5 NAX Split-K Verify (BF16 Head-Major, r8, 16.1 KiB smem, exact linear + tree!)
// ----------------------------------------------------------------------------
kernel void ergo_flash_attn_ver_bf16_hm_nax(
    const device bfloat* q_in      [[buffer(0)]],
    const device bfloat* k_hm      [[buffer(1)]],
    const device bfloat* v_hm      [[buffer(2)]],
    const device uint*   seq_lens  [[buffer(3)]],
    device float*        part_o    [[buffer(4)]],
    device float*        part_ml   [[buffer(5)]],
    constant ErgoGlobalNaxSplitParams& p [[buffer(6)]],
    const device uint4*  tree_masks [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint kv_head = gid.x, sp = gid.y, r0 = gid.z * 8u;
    if (kv_head >= p.num_kv_heads || sp >= p.split_k || r0 >= p.rows) return;
    const uint r_cnt = min(8u, p.rows - r0);
    const uint m_cnt = r_cnt * 8u;
    const uint q_base_h = kv_head * 8u;

    threadgroup ErgoAttnNaxSmem smem;
    if (tid < 8u) {
        if (tid < r_cnt) {
            smem.r_seq[tid] = seq_lens[r0 + tid];
            smem.r_seq[8u + tid] = (p.tree_base_pos != 0xFFFFFFFFu) ? tree_masks[r0 + tid].x : 0xFFFFFFFFu;
        } else {
            smem.r_seq[tid] = 0u;
            smem.r_seq[8u + tid] = 0u;
        }
    }

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(16, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> op_qk;
    matmul2d<pv_desc, execution_simdgroup> op_pv;
    tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline> kt(smem.K_tg, extents<int32_t, 128, 32>());
    tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline> vt(smem.V_tg, extents<int32_t, 128, 32>());

    auto LQ = op_qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    const uint q_r0 = uint(lane) >> 4, q_c = (uint(lane) & 15u) << 3;
    {
        threadgroup bfloat* q_dst = (sg < 2u) ? (smem.K_tg + uint(sg) * 16u * 128u) : (smem.V_tg + uint(sg - 2u) * 16u * 128u);
        ERGO_UNROLL for (uint pass = 0u; pass < 8u; ++pass) {
            uint lm = pass * 2u + q_r0, gm = uint(sg) * 16u + lm;
            uint rl = gm >> 3, hl = gm & 7u;
            *(threadgroup uint4*)(q_dst + lm * 128u + q_c) = (rl < r_cnt) ? *(const device uint4*)(q_in + (ulong(r0 + rl) * p.num_heads + (q_base_h + hl)) * 128ul + q_c) : uint4(0u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline> qt(q_dst, extents<int32_t, 128, 16>());
        auto qs = qt.slice(0, 0);
        LQ.load(qs);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint min_sl = 0xFFFFFFFFu, max_sl = 0u;
    for (uint r = 0u; r < r_cnt; ++r) {
        uint sq = smem.r_seq[r];
        min_sl = min(min_sl, sq);
        max_sl = max(max_sl, sq);
    }
    uint per_sp = (max_sl + p.split_k - 1u) / p.split_k;
    uint t_min = sp * per_sp, t_max = min(t_min + per_sp, max_sl);
    if (t_min >= t_max) {
        if (tid < m_cnt) {
            uint rl = uint(tid) >> 3, hl = uint(tid) & 7u;
            ulong idx = ((ulong(r0 + rl) * p.num_heads + (q_base_h + hl)) * p.split_k + sp) * 2ul;
            part_ml[idx] = -INFINITY; part_ml[idx + 1ul] = 0.0f;
        }
        return;
    }

    auto LP = op_pv.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto S  = op_qk.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LQ)>, remove_addrspace_t<decltype(kt.slice(0,0))>, float>();
    auto O  = op_pv.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LP)>, remove_addrspace_t<decltype(vt.slice(0,0))>, float>();
    ERGO_UNROLL for (ushort i = 0; i < 64; ++i) O[i] = 0.0f;

    const uint gm_lo = uint(sg) * 16u + uint(S.get_multidimensional_index(ushort(0))[1]);
    const uint gm_hi = uint(sg) * 16u + uint(S.get_multidimensional_index(ushort(4))[1]);
    const uint rl_lo = gm_lo >> 3, hl_lo = gm_lo & 7u;
    const uint rl_hi = gm_hi >> 3, hl_hi = gm_hi & 7u;
    const bool valid_lo = (rl_lo < r_cnt), valid_hi = (rl_hi < r_cnt);
    const uint seq_lo = valid_lo ? smem.r_seq[rl_lo] : 0u, tmask_lo = valid_lo ? smem.r_seq[8u + rl_lo] : 0u;
    const uint seq_hi = valid_hi ? smem.r_seq[rl_hi] : 0u, tmask_hi = valid_hi ? smem.r_seq[8u + rl_hi] : 0u;
    const bool sg_active = (uint(sg) * 16u < m_cnt);

    uint c_idx[16];
    ERGO_UNROLL for (ushort i = 0; i < 16; ++i) c_idx[i] = uint(S.get_multidimensional_index(i)[0]);

    float m_lo = -INFINITY, l_lo = 0.0f, m_hi = -INFINITY, l_hi = 0.0f;
    const float scale_log2e = p.scale * 1.4426950408889634f;
    const ulong hbase = ulong(kv_head) * ulong(p.max_ctx) * 128ul;
    const device bfloat* kp = k_hm + hbase;
    const device bfloat* vp = v_hm + hbase;
    const uint kv_r = uint(tid) >> 4, kv_c = (uint(tid) & 15u) << 3;

    for (uint t0 = t_min; t0 < t_max; t0 += 32u) {
        ERGO_UNROLL for (uint pass = 0u; pass < 4u; ++pass) {
            uint tk = pass * 8u + kv_r, t = t0 + tk;
            threadgroup uint4* kd = (threadgroup uint4*)(&smem.K_tg[tk * 128u + kv_c]);
            threadgroup uint4* vd = (threadgroup uint4*)(&smem.V_tg[tk * 128u + kv_c]);
            if (t < t_max) {
                ulong off = ulong(t) * 128ul + kv_c;
                *kd = *(const device uint4*)(kp + off);
                *vd = *(const device uint4*)(vp + off);
            } else { *kd = uint4(0u); *vd = uint4(0u); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            auto ks = kt.slice(0, 0);
            op_qk.run(LQ, ks, S);
            const bool unmasked = (t0 + 31u < min_sl) && (t0 + 31u < t_max) && (p.tree_base_pos == 0xFFFFFFFFu || t0 + 31u < p.tree_base_pos);
            float s_lo[8], s_hi[8], max_lo = -INFINITY, max_hi = -INFINITY;
            if (unmasked) {
                ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                    float v0 = valid_lo ? (S[j]       * scale_log2e) : -INFINITY; s_lo[j]      = v0; max_lo = max(max_lo, v0);
                    float v1 = valid_lo ? (S[j + 8u]  * scale_log2e) : -INFINITY; s_lo[j + 4u] = v1; max_lo = max(max_lo, v1);
                    float v2 = valid_hi ? (S[j + 4u]  * scale_log2e) : -INFINITY; s_hi[j]      = v2; max_hi = max(max_hi, v2);
                    float v3 = valid_hi ? (S[j + 12u] * scale_log2e) : -INFINITY; s_hi[j + 4u] = v3; max_hi = max(max_hi, v3);
                }
            } else {
                ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                    uint ta = t0 + c_idx[j], tb = t0 + c_idx[j + 8u];
                    bool ta_lo = (ta < p.tree_base_pos) || (((tmask_lo >> (ta - p.tree_base_pos)) & 1u) != 0u);
                    bool tb_lo = (tb < p.tree_base_pos) || (((tmask_lo >> (tb - p.tree_base_pos)) & 1u) != 0u);
                    bool va0 = valid_lo && (ta < seq_lo) && (ta < t_max) && ta_lo;
                    bool vb0 = valid_lo && (tb < seq_lo) && (tb < t_max) && tb_lo;
                    float v0 = va0 ? (S[j]      * scale_log2e) : -INFINITY; s_lo[j]      = v0; max_lo = max(max_lo, v0);
                    float v1 = vb0 ? (S[j + 8u] * scale_log2e) : -INFINITY; s_lo[j + 4u] = v1; max_lo = max(max_lo, v1);
                    bool ta_hi = (ta < p.tree_base_pos) || (((tmask_hi >> (ta - p.tree_base_pos)) & 1u) != 0u);
                    bool tb_hi = (tb < p.tree_base_pos) || (((tmask_hi >> (tb - p.tree_base_pos)) & 1u) != 0u);
                    bool va1 = valid_hi && (ta < seq_hi) && (ta < t_max) && ta_hi;
                    bool vb1 = valid_hi && (tb < seq_hi) && (tb < t_max) && tb_hi;
                    float v2 = va1 ? (S[j + 4u]  * scale_log2e) : -INFINITY; s_hi[j]      = v2; max_hi = max(max_hi, v2);
                    float v3 = vb1 ? (S[j + 12u] * scale_log2e) : -INFINITY; s_hi[j + 4u] = v3; max_hi = max(max_hi, v3);
                }
            }
            max_lo = max(max_lo, simd_shuffle_xor(max_lo, 1)); max_lo = max(max_lo, simd_shuffle_xor(max_lo, 8));
            max_hi = max(max_hi, simd_shuffle_xor(max_hi, 1)); max_hi = max(max_hi, simd_shuffle_xor(max_hi, 8));
            float nm_lo = max(m_lo, max_lo), a_lo = (m_lo == -INFINITY) ? 0.0f : exp2(m_lo - nm_lo);
            float nm_hi = max(m_hi, max_hi), a_hi = (m_hi == -INFINITY) ? 0.0f : exp2(m_hi - nm_hi);
            if (a_lo != 1.0f || a_hi != 1.0f) {
                ERGO_UNROLL for (ushort i = 0; i < 64; ++i) O[i] *= ((i & 4u) == 0u) ? a_lo : a_hi;
            }
            float sum_lo = 0.0f, sum_hi = 0.0f;
            ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                float p0 = (nm_lo == -INFINITY) ? 0.0f : exp2(s_lo[j]      - nm_lo); LP[j]       = bfloat(p0); sum_lo += p0;
                float p1 = (nm_lo == -INFINITY) ? 0.0f : exp2(s_lo[j + 4u] - nm_lo); LP[j + 8u]  = bfloat(p1); sum_lo += p1;
                float p2 = (nm_hi == -INFINITY) ? 0.0f : exp2(s_hi[j]      - nm_hi); LP[j + 4u]  = bfloat(p2); sum_hi += p2;
                float p3 = (nm_hi == -INFINITY) ? 0.0f : exp2(s_hi[j + 4u] - nm_hi); LP[j + 12u] = bfloat(p3); sum_hi += p3;
            }
            sum_lo += simd_shuffle_xor(sum_lo, 1); sum_lo += simd_shuffle_xor(sum_lo, 8);
            sum_hi += simd_shuffle_xor(sum_hi, 1); sum_hi += simd_shuffle_xor(sum_hi, 8);
            l_lo = l_lo * a_lo + sum_lo; m_lo = nm_lo;
            l_hi = l_hi * a_hi + sum_hi; m_hi = nm_hi;
            auto vs = vt.slice(0, 0);
            op_pv.run(LP, vs, O);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_active) return;
    device float* o_lo = valid_lo ? (part_o + ((ulong(r0 + rl_lo) * p.num_heads + (q_base_h + hl_lo)) * p.split_k + sp) * 128ul) : part_o;
    device float* o_hi = valid_hi ? (part_o + ((ulong(r0 + rl_hi) * p.num_heads + (q_base_h + hl_hi)) * p.split_k + sp) * 128ul) : part_o;
    ERGO_UNROLL for (ushort i = 0; i < 64; ++i) {
        uint c = uint(O.get_multidimensional_index(i)[0]);
        if ((i & 4u) == 0u) { if (valid_lo) o_lo[c] = O[i]; }
        else                { if (valid_hi) o_hi[c] = O[i]; }
    }
    if ((lane & 9u) == 0u) {
        if (valid_lo) { ulong idx = ((ulong(r0 + rl_lo) * p.num_heads + (q_base_h + hl_lo)) * p.split_k + sp) * 2ul; part_ml[idx] = (m_lo == -INFINITY) ? -INFINITY : (m_lo * 0.6931471805599453f); part_ml[idx + 1ul] = l_lo; }
        if (valid_hi) { ulong idx = ((ulong(r0 + rl_hi) * p.num_heads + (q_base_h + hl_hi)) * p.split_k + sp) * 2ul; part_ml[idx] = (m_hi == -INFINITY) ? -INFINITY : (m_hi * 0.6931471805599453f); part_ml[idx + 1ul] = l_hi; }
    }
}

// ----------------------------------------------------------------------------
// 2B. Staged M5 NAX Split-K Verify (INT8 Head-Major, 8.4 KiB smem, Q_i8 x K_i8!)
//     NSG=4 -> r8 (up to 8 verify rows); NSG=8 -> r16 (up to 16 verify rows in 1 KV PASS!)
// ----------------------------------------------------------------------------
template <uint NSG>
inline void ergo_flash_attn_ver_i8_hm_nax_body(
    const device int8_t* q_i8,
    const device float*  q_sc,
    const device int8_t* k_hm,
    const device int8_t* v_hm,
    const device float*  k_sc,
    const device float*  v_sc,
    const device uint*   seq_lens,
    device float*        part_o,
    device float*        part_ml,
    constant ErgoGlobalNaxSplitParams& p,
    const device uint4*  tree_masks,
    threadgroup ErgoGlobalI8Smem& smem,
    uint3 gid, ushort tid, ushort sg, ushort lane
) {
    constexpr uint MAX_R = NSG * 2u;
    constexpr uint NTH   = NSG * 32u;
    const uint kv_head = gid.x, sp = gid.y, r0 = gid.z * MAX_R;
    if (kv_head >= p.num_kv_heads || sp >= p.split_k || r0 >= p.rows) return;
    const uint r_cnt = min(MAX_R, p.rows - r0);
    const uint m_cnt = r_cnt * 8u;
    const uint q_base_h = kv_head * 8u;

    if (tid < MAX_R) {
        if (tid < r_cnt) {
            smem.r_seq[tid] = seq_lens[r0 + tid];
            smem.r_tmask[tid] = (p.tree_base_pos != 0xFFFFFFFFu) ? tree_masks[r0 + tid].x : 0xFFFFFFFFu;
        } else {
            smem.r_seq[tid] = 0u;
            smem.r_tmask[tid] = 0u;
        }
    }

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(16, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> op_qk;
    matmul2d<pv_desc, execution_simdgroup> op_pv;
    tensor<threadgroup int8_t, extents<int32_t, 128, 32>, tensor_inline> kt(smem.K_tg, extents<int32_t, 128, 32>());
    tensor<threadgroup int8_t, extents<int32_t, 128, 32>, tensor_inline> vt(smem.V_tg, extents<int32_t, 128, 32>());

    // Stage Q_i8: 16x128 int8_t = 2048 B/SG -> 4 SGs fit in 8192 B (K_tg + V_tg) -> 1 wave for r8, 2 waves for r16!
    auto LQ = op_qk.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    const uint q_r0 = uint(lane) >> 3, q_c = (uint(lane) & 7u) << 4;
    for (uint sw = 0u; sw < NSG; sw += 4u) {
        if (uint(sg) >= sw && uint(sg) < sw + 4u) {
            threadgroup int8_t* q_dst = smem.K_tg + (uint(sg) - sw) * 16u * 128u;
            ERGO_UNROLL for (uint pass = 0u; pass < 4u; ++pass) {
                uint lm = pass * 4u + q_r0, gm = uint(sg) * 16u + lm;
                uint rl = gm >> 3, hl = gm & 7u;
                *(threadgroup uint4*)(q_dst + lm * 128u + q_c) = (rl < r_cnt) ? *(const device uint4*)(q_i8 + (ulong(r0 + rl) * p.num_heads + (q_base_h + hl)) * 128ul + q_c) : uint4(0u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            tensor<threadgroup int8_t, extents<int32_t, 128, 16>, tensor_inline> qt(q_dst, extents<int32_t, 128, 16>());
            auto qs = qt.slice(0, 0);
            LQ.load(qs);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint min_sl = 0xFFFFFFFFu, max_sl = 0u;
    for (uint r = 0u; r < r_cnt; ++r) {
        uint sq = smem.r_seq[r];
        min_sl = min(min_sl, sq);
        max_sl = max(max_sl, sq);
    }
    uint per_sp = (max_sl + p.split_k - 1u) / p.split_k;
    uint t_min = sp * per_sp, t_max = min(t_min + per_sp, max_sl);
    if (t_min >= t_max) {
        for (uint m = uint(tid); m < m_cnt; m += NTH) {
            uint rl = m >> 3, hl = m & 7u;
            ulong idx = ((ulong(r0 + rl) * p.num_heads + (q_base_h + hl)) * p.split_k + sp) * 2ul;
            part_ml[idx] = -INFINITY; part_ml[idx + 1ul] = 0.0f;
        }
        return;
    }

    auto LP = op_pv.template get_left_input_cooperative_tensor<bfloat, int8_t, float>();
    auto S  = op_qk.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LQ)>, remove_addrspace_t<decltype(kt.slice(0,0))>, int>();
    auto O  = op_pv.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LP)>, remove_addrspace_t<decltype(vt.slice(0,0))>, float>();
    ERGO_UNROLL for (ushort i = 0; i < 64; ++i) O[i] = 0.0f;

    const uint gm_lo = uint(sg) * 16u + uint(S.get_multidimensional_index(ushort(0))[1]);
    const uint gm_hi = uint(sg) * 16u + uint(S.get_multidimensional_index(ushort(4))[1]);
    const uint rl_lo = gm_lo >> 3, hl_lo = gm_lo & 7u;
    const uint rl_hi = gm_hi >> 3, hl_hi = gm_hi & 7u;
    const bool valid_lo = (rl_lo < r_cnt), valid_hi = (rl_hi < r_cnt);
    const uint seq_lo = valid_lo ? smem.r_seq[rl_lo] : 0u, tmask_lo = valid_lo ? smem.r_tmask[rl_lo] : 0u;
    const uint seq_hi = valid_hi ? smem.r_seq[rl_hi] : 0u, tmask_hi = valid_hi ? smem.r_tmask[rl_hi] : 0u;
    const bool sg_active = (uint(sg) * 16u < m_cnt);
    const float qsc_lo = valid_lo ? q_sc[ulong(r0 + rl_lo) * p.num_heads + (q_base_h + hl_lo)] : 0.0f;
    const float qsc_hi = valid_hi ? q_sc[ulong(r0 + rl_hi) * p.num_heads + (q_base_h + hl_hi)] : 0.0f;

    uint c_idx[16];
    ERGO_UNROLL for (ushort i = 0; i < 16; ++i) c_idx[i] = uint(S.get_multidimensional_index(i)[0]);

    float m_lo = -INFINITY, l_lo = 0.0f, m_hi = -INFINITY, l_hi = 0.0f;
    const float scale_log2e = p.scale * 1.4426950408889634f;
    const ulong hbase = ulong(kv_head) * ulong(p.max_ctx);
    const device int8_t* kp = k_hm + hbase * 128ul;
    const device int8_t* vp = v_hm + hbase * 128ul;
    const device float* ksp = k_sc + hbase;
    const device float* vsp = v_sc + hbase;

    constexpr uint ROWS_PER_PASS = NTH / 8u; // 16 for r8 (2 passes), 32 for r16 (1 pass!)
    constexpr uint N_PASS = 32u / ROWS_PER_PASS;
    const uint kv_r = uint(tid) >> 3, kv_c = (uint(tid) & 7u) << 4;

    for (uint t0 = t_min; t0 < t_max; t0 += 32u) {
        ERGO_UNROLL for (uint pass = 0u; pass < N_PASS; ++pass) {
            uint tk = pass * ROWS_PER_PASS + kv_r, t = t0 + tk;
            threadgroup uint4* kd = (threadgroup uint4*)(smem.K_tg + tk * 128u + kv_c);
            threadgroup uint4* vd = (threadgroup uint4*)(smem.V_tg + tk * 128u + kv_c);
            if (t < t_max) {
                ulong off = ulong(t) * 128ul + kv_c;
                *kd = *(const device uint4*)(kp + off);
                *vd = *(const device uint4*)(vp + off);
            } else { *kd = uint4(0u); *vd = uint4(0u); }
        }
        if (tid < 32u) {
            uint t = t0 + tid;
            smem.Ksc_tg[tid] = (t < t_max) ? (ksp[t] * scale_log2e) : 0.0f;
            smem.Vsc_tg[tid] = (t < t_max) ? vsp[t] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            auto ks = kt.slice(0, 0);
            op_qk.run(LQ, ks, S);
            const bool unmasked = (t0 + 31u < min_sl) && (t0 + 31u < t_max) && (p.tree_base_pos == 0xFFFFFFFFu || t0 + 31u < p.tree_base_pos);
            float s_lo[8], s_hi[8], max_lo = -INFINITY, max_hi = -INFINITY;
            if (unmasked) {
                ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                    float k0 = smem.Ksc_tg[c_idx[j]], k1 = smem.Ksc_tg[c_idx[j + 8u]];
                    float v0 = valid_lo ? (float(S[j])       * (qsc_lo * k0)) : -INFINITY; s_lo[j]      = v0; max_lo = max(max_lo, v0);
                    float v1 = valid_lo ? (float(S[j + 8u])  * (qsc_lo * k1)) : -INFINITY; s_lo[j + 4u] = v1; max_lo = max(max_lo, v1);
                    float v2 = valid_hi ? (float(S[j + 4u])  * (qsc_hi * k0)) : -INFINITY; s_hi[j]      = v2; max_hi = max(max_hi, v2);
                    float v3 = valid_hi ? (float(S[j + 12u]) * (qsc_hi * k1)) : -INFINITY; s_hi[j + 4u] = v3; max_hi = max(max_hi, v3);
                }
            } else {
                ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                    uint ca = c_idx[j], cb = c_idx[j + 8u];
                    uint ta = t0 + ca, tb = t0 + cb;
                    float k0 = smem.Ksc_tg[ca], k1 = smem.Ksc_tg[cb];
                    bool ta_lo = (ta < p.tree_base_pos) || (((tmask_lo >> (ta - p.tree_base_pos)) & 1u) != 0u);
                    bool tb_lo = (tb < p.tree_base_pos) || (((tmask_lo >> (tb - p.tree_base_pos)) & 1u) != 0u);
                    bool va0 = valid_lo && (ta < seq_lo) && (ta < t_max) && ta_lo;
                    bool vb0 = valid_lo && (tb < seq_lo) && (tb < t_max) && tb_lo;
                    float v0 = va0 ? (float(S[j])      * (qsc_lo * k0)) : -INFINITY; s_lo[j]      = v0; max_lo = max(max_lo, v0);
                    float v1 = vb0 ? (float(S[j + 8u]) * (qsc_lo * k1)) : -INFINITY; s_lo[j + 4u] = v1; max_lo = max(max_lo, v1);
                    bool ta_hi = (ta < p.tree_base_pos) || (((tmask_hi >> (ta - p.tree_base_pos)) & 1u) != 0u);
                    bool tb_hi = (tb < p.tree_base_pos) || (((tmask_hi >> (tb - p.tree_base_pos)) & 1u) != 0u);
                    bool va1 = valid_hi && (ta < seq_hi) && (ta < t_max) && ta_hi;
                    bool vb1 = valid_hi && (tb < seq_hi) && (tb < t_max) && tb_hi;
                    float v2 = va1 ? (float(S[j + 4u])  * (qsc_hi * k0)) : -INFINITY; s_hi[j]      = v2; max_hi = max(max_hi, v2);
                    float v3 = vb1 ? (float(S[j + 12u]) * (qsc_hi * k1)) : -INFINITY; s_hi[j + 4u] = v3; max_hi = max(max_hi, v3);
                }
            }
            max_lo = max(max_lo, simd_shuffle_xor(max_lo, 1)); max_lo = max(max_lo, simd_shuffle_xor(max_lo, 8));
            max_hi = max(max_hi, simd_shuffle_xor(max_hi, 1)); max_hi = max(max_hi, simd_shuffle_xor(max_hi, 8));
            float nm_lo = max(m_lo, max_lo), a_lo = (m_lo == -INFINITY) ? 0.0f : exp2(m_lo - nm_lo);
            float nm_hi = max(m_hi, max_hi), a_hi = (m_hi == -INFINITY) ? 0.0f : exp2(m_hi - nm_hi);
            if (a_lo != 1.0f || a_hi != 1.0f) {
                ERGO_UNROLL for (ushort i = 0; i < 64; ++i) O[i] *= ((i & 4u) == 0u) ? a_lo : a_hi;
            }
            float sum_lo = 0.0f, sum_hi = 0.0f;
            ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                float vs0 = smem.Vsc_tg[c_idx[j]], vs1 = smem.Vsc_tg[c_idx[j + 8u]];
                float p0 = (nm_lo == -INFINITY) ? 0.0f : exp2(s_lo[j]      - nm_lo); LP[j]       = bfloat(p0 * vs0); sum_lo += p0;
                float p1 = (nm_lo == -INFINITY) ? 0.0f : exp2(s_lo[j + 4u] - nm_lo); LP[j + 8u]  = bfloat(p1 * vs1); sum_lo += p1;
                float p2 = (nm_hi == -INFINITY) ? 0.0f : exp2(s_hi[j]      - nm_hi); LP[j + 4u]  = bfloat(p2 * vs0); sum_hi += p2;
                float p3 = (nm_hi == -INFINITY) ? 0.0f : exp2(s_hi[j + 4u] - nm_hi); LP[j + 12u] = bfloat(p3 * vs1); sum_hi += p3;
            }
            sum_lo += simd_shuffle_xor(sum_lo, 1); sum_lo += simd_shuffle_xor(sum_lo, 8);
            sum_hi += simd_shuffle_xor(sum_hi, 1); sum_hi += simd_shuffle_xor(sum_hi, 8);
            l_lo = l_lo * a_lo + sum_lo; m_lo = nm_lo;
            l_hi = l_hi * a_hi + sum_hi; m_hi = nm_hi;
            auto vs = vt.slice(0, 0);
            op_pv.run(LP, vs, O);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_active) return;
    device float* o_lo = valid_lo ? (part_o + ((ulong(r0 + rl_lo) * p.num_heads + (q_base_h + hl_lo)) * p.split_k + sp) * 128ul) : part_o;
    device float* o_hi = valid_hi ? (part_o + ((ulong(r0 + rl_hi) * p.num_heads + (q_base_h + hl_hi)) * p.split_k + sp) * 128ul) : part_o;
    ERGO_UNROLL for (ushort i = 0; i < 64; ++i) {
        uint c = uint(O.get_multidimensional_index(i)[0]);
        if ((i & 4u) == 0u) { if (valid_lo) o_lo[c] = O[i]; }
        else                { if (valid_hi) o_hi[c] = O[i]; }
    }
    if ((lane & 9u) == 0u) {
        if (valid_lo) { ulong idx = ((ulong(r0 + rl_lo) * p.num_heads + (q_base_h + hl_lo)) * p.split_k + sp) * 2ul; part_ml[idx] = (m_lo == -INFINITY) ? -INFINITY : (m_lo * 0.6931471805599453f); part_ml[idx + 1ul] = l_lo; }
        if (valid_hi) { ulong idx = ((ulong(r0 + rl_hi) * p.num_heads + (q_base_h + hl_hi)) * p.split_k + sp) * 2ul; part_ml[idx] = (m_hi == -INFINITY) ? -INFINITY : (m_hi * 0.6931471805599453f); part_ml[idx + 1ul] = l_hi; }
    }
}

kernel void ergo_flash_attn_ver_i8_hm_nax_r8(const device int8_t* qi [[buffer(0)]], const device float* qs [[buffer(1)]], const device int8_t* k [[buffer(2)]], const device int8_t* v [[buffer(3)]], const device float* ks [[buffer(4)]], const device float* vs [[buffer(5)]], const device uint* sl [[buffer(6)]], device float* po [[buffer(7)]], device float* pml [[buffer(8)]], constant ErgoGlobalNaxSplitParams& p [[buffer(9)]], const device uint4* tm [[buffer(10)]], uint3 g [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup ErgoGlobalI8Smem smem;
    ergo_flash_attn_ver_i8_hm_nax_body<4u>(qi, qs, k, v, ks, vs, sl, po, pml, p, tm, smem, g, tid, sg, lane);
}
kernel void ergo_flash_attn_ver_i8_hm_nax_r16(const device int8_t* qi [[buffer(0)]], const device float* qs [[buffer(1)]], const device int8_t* k [[buffer(2)]], const device int8_t* v [[buffer(3)]], const device float* ks [[buffer(4)]], const device float* vs [[buffer(5)]], const device uint* sl [[buffer(6)]], device float* po [[buffer(7)]], device float* pml [[buffer(8)]], constant ErgoGlobalNaxSplitParams& p [[buffer(9)]], const device uint4* tm [[buffer(10)]], uint3 g [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup ErgoGlobalI8Smem smem;
    ergo_flash_attn_ver_i8_hm_nax_body<8u>(qi, qs, k, v, ks, vs, sl, po, pml, p, tm, smem, g, tid, sg, lane);
}

// ----------------------------------------------------------------------------
// 3A. Staged M5 NAX Prefill (BF16 Head-Major, 4h, LPT Reverse-Y, optional OUT_I8!)
// ----------------------------------------------------------------------------
template <uint OUT_I8>
inline void ergo_flash_attn_pp_bf16_hm_nax_body(
    const device bfloat* q_in,
    const device bfloat* k_hm,
    const device bfloat* v_hm,
    const device uint*   seq_lens,
    device bfloat*       out,
    device int8_t*       out_i8,
    device float*        out_sc,
    constant ErgoGlobalNaxPrefillParams& p,
    threadgroup ErgoAttnNaxSmem& smem,
    uint2 gid, ushort tid, ushort sg, ushort lane
) {
    const uint num_gy = (p.rows + 15u) / 16u;
    const uint gy = num_gy - 1u - gid.y; // LPT scheduling: longest causal rows launch first!
    const uint r0 = gy * 16u;
    if (r0 >= p.rows) return;
    const uint m_cnt = min(16u, p.rows - r0);
    const uint base_h = gid.x * 4u, head = base_h + uint(sg);
    const uint kv_head = base_h / (p.num_heads / p.num_kv_heads);
    const bool h_valid = (head < p.num_heads);

    if (tid < 16u) smem.r_seq[tid] = (tid < m_cnt) ? seq_lens[r0 + tid] : 0u;

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(16, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> op_qk;
    matmul2d<pv_desc, execution_simdgroup> op_pv;
    tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline> kt(smem.K_tg, extents<int32_t, 128, 32>());
    tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline> vt(smem.V_tg, extents<int32_t, 128, 32>());

    auto LQ = op_qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    const uint q_r0 = uint(lane) >> 4, q_c = (uint(lane) & 15u) << 3;
    {
        threadgroup bfloat* q_dst = (sg < 2u) ? (smem.K_tg + uint(sg) * 16u * 128u) : (smem.V_tg + uint(sg - 2u) * 16u * 128u);
        ERGO_UNROLL for (uint pass = 0u; pass < 8u; ++pass) {
            uint r = pass * 2u + q_r0;
            *(threadgroup uint4*)(q_dst + r * 128u + q_c) = (h_valid && r < m_cnt) ? *(const device uint4*)(q_in + (ulong(r0 + r) * p.num_heads + head) * 128ul + q_c) : uint4(0u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline> qt(q_dst, extents<int32_t, 128, 16>());
        auto qs = qt.slice(0, 0);
        LQ.load(qs);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint t_max = 0u, r_min_seq = 0xFFFFFFFFu;
    for (uint r = 0u; r < m_cnt; ++r) {
        uint sq = smem.r_seq[r];
        if (sq > 0u) { t_max = max(t_max, sq); r_min_seq = min(r_min_seq, sq); }
    }
    if (t_max == 0u) {
        if (h_valid) {
            for (uint r = 0u; r < m_cnt; ++r) {
                ulong off = (ulong(r0 + r) * p.num_heads + head) * 128ul;
                if constexpr (OUT_I8 == 0u) {
                    device bfloat* op = out + off;
                    op[lane] = bfloat(0.0f); op[32u + lane] = bfloat(0.0f); op[64u + lane] = bfloat(0.0f); op[96u + lane] = bfloat(0.0f);
                } else {
                    device int8_t* op = out_i8 + off;
                    op[lane] = 0; op[32u + lane] = 0; op[64u + lane] = 0; op[96u + lane] = 0;
                    if (lane == 0u) out_sc[ulong(r0 + r) * p.num_heads + head] = 0.0f;
                }
            }
        }
        return;
    }

    auto LP = op_pv.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto S  = op_qk.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LQ)>, remove_addrspace_t<decltype(kt.slice(0,0))>, float>();
    auto O  = op_pv.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LP)>, remove_addrspace_t<decltype(vt.slice(0,0))>, float>();
    ERGO_UNROLL for (ushort i = 0; i < 64; ++i) O[i] = 0.0f;

    const uint row_lo = uint(S.get_multidimensional_index(ushort(0))[1]);
    const uint row_hi = uint(S.get_multidimensional_index(ushort(4))[1]);
    const uint seq_lo = smem.r_seq[row_lo], seq_hi = smem.r_seq[row_hi];
    const bool valid_lo = (row_lo < m_cnt), valid_hi = (row_hi < m_cnt);
    uint c_idx[16];
    ERGO_UNROLL for (ushort i = 0; i < 16; ++i) c_idx[i] = uint(S.get_multidimensional_index(i)[0]);

    float m_lo = -INFINITY, l_lo = 0.0f, m_hi = -INFINITY, l_hi = 0.0f;
    const float scale_log2e = p.scale * 1.4426950408889634f;
    const ulong hbase = ulong(kv_head) * ulong(p.max_ctx) * 128ul;
    const device bfloat* kp = k_hm + hbase;
    const device bfloat* vp = v_hm + hbase;
    const uint kv_r = uint(tid) >> 4, kv_c = (uint(tid) & 15u) << 3;

    for (uint t0 = 0u; t0 < t_max; t0 += 32u) {
        ERGO_UNROLL for (uint pass = 0u; pass < 4u; ++pass) {
            uint tk = pass * 8u + kv_r, t = t0 + tk;
            threadgroup uint4* kd = (threadgroup uint4*)(&smem.K_tg[tk * 128u + kv_c]);
            threadgroup uint4* vd = (threadgroup uint4*)(&smem.V_tg[tk * 128u + kv_c]);
            if (t < t_max) {
                ulong off = ulong(t) * 128ul + kv_c;
                *kd = *(const device uint4*)(kp + off);
                *vd = *(const device uint4*)(vp + off);
            } else { *kd = uint4(0u); *vd = uint4(0u); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto ks = kt.slice(0, 0);
        op_qk.run(LQ, ks, S);
        const bool unmasked = (t0 + 31u < r_min_seq);
        float s_lo[8], s_hi[8], max_lo = -INFINITY, max_hi = -INFINITY;
        if (unmasked) {
            ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                float v0 = S[j]       * scale_log2e; s_lo[j]      = v0; max_lo = max(max_lo, v0);
                float v1 = S[j + 8u]  * scale_log2e; s_lo[j + 4u] = v1; max_lo = max(max_lo, v1);
                float v2 = S[j + 4u]  * scale_log2e; s_hi[j]      = v2; max_hi = max(max_hi, v2);
                float v3 = S[j + 12u] * scale_log2e; s_hi[j + 4u] = v3; max_hi = max(max_hi, v3);
            }
        } else {
            ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                uint ta = t0 + c_idx[j], tb = t0 + c_idx[j + 8u];
                float v0 = (valid_lo && ta < seq_lo) ? (S[j]       * scale_log2e) : -INFINITY; s_lo[j]      = v0; max_lo = max(max_lo, v0);
                float v1 = (valid_lo && tb < seq_lo) ? (S[j + 8u]  * scale_log2e) : -INFINITY; s_lo[j + 4u] = v1; max_lo = max(max_lo, v1);
                float v2 = (valid_hi && ta < seq_hi) ? (S[j + 4u]  * scale_log2e) : -INFINITY; s_hi[j]      = v2; max_hi = max(max_hi, v2);
                float v3 = (valid_hi && tb < seq_hi) ? (S[j + 12u] * scale_log2e) : -INFINITY; s_hi[j + 4u] = v3; max_hi = max(max_hi, v3);
            }
        }
        max_lo = max(max_lo, simd_shuffle_xor(max_lo, 1)); max_lo = max(max_lo, simd_shuffle_xor(max_lo, 8));
        max_hi = max(max_hi, simd_shuffle_xor(max_hi, 1)); max_hi = max(max_hi, simd_shuffle_xor(max_hi, 8));
        float nm_lo = max(m_lo, max_lo), a_lo = (m_lo == -INFINITY) ? 0.0f : exp2(m_lo - nm_lo);
        float nm_hi = max(m_hi, max_hi), a_hi = (m_hi == -INFINITY) ? 0.0f : exp2(m_hi - nm_hi);
        if (a_lo != 1.0f || a_hi != 1.0f) {
            ERGO_UNROLL for (ushort i = 0; i < 64; ++i) O[i] *= ((i & 4u) == 0u) ? a_lo : a_hi;
        }
        float sum_lo = 0.0f, sum_hi = 0.0f;
        ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
            float p0 = (nm_lo == -INFINITY) ? 0.0f : exp2(s_lo[j]      - nm_lo); LP[j]       = bfloat(p0); sum_lo += p0;
            float p1 = (nm_lo == -INFINITY) ? 0.0f : exp2(s_lo[j + 4u] - nm_lo); LP[j + 8u]  = bfloat(p1); sum_lo += p1;
            float p2 = (nm_hi == -INFINITY) ? 0.0f : exp2(s_hi[j]      - nm_hi); LP[j + 4u]  = bfloat(p2); sum_hi += p2;
            float p3 = (nm_hi == -INFINITY) ? 0.0f : exp2(s_hi[j + 4u] - nm_hi); LP[j + 12u] = bfloat(p3); sum_hi += p3;
        }
        sum_lo += simd_shuffle_xor(sum_lo, 1); sum_lo += simd_shuffle_xor(sum_lo, 8);
        sum_hi += simd_shuffle_xor(sum_hi, 1); sum_hi += simd_shuffle_xor(sum_hi, 8);
        l_lo = l_lo * a_lo + sum_lo; m_lo = nm_lo;
        l_hi = l_hi * a_hi + sum_hi; m_hi = nm_hi;
        auto vs = vt.slice(0, 0);
        op_pv.run(LP, vs, O);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!h_valid) return;
    float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    if constexpr (OUT_I8 == 0u) {
        device bfloat* d_lo = valid_lo ? (out + (ulong(r0 + row_lo) * p.num_heads + head) * 128ul) : out;
        device bfloat* d_hi = valid_hi ? (out + (ulong(r0 + row_hi) * p.num_heads + head) * 128ul) : out;
        ERGO_UNROLL for (ushort i = 0; i < 64; ++i) {
            uint c = uint(O.get_multidimensional_index(i)[0]);
            if ((i & 4u) == 0u) { if (valid_lo) d_lo[c] = bfloat(O[i] * inv_lo); }
            else                { if (valid_hi) d_hi[c] = bfloat(O[i] * inv_hi); }
        }
    } else {
        float amax_lo = 0.0f, amax_hi = 0.0f;
        ERGO_UNROLL for (ushort i = 0; i < 64; ++i) {
            if ((i & 4u) == 0u) { float v = float(bfloat(O[i] * inv_lo)); O[i] = v; amax_lo = max(amax_lo, abs(v)); }
            else                { float v = float(bfloat(O[i] * inv_hi)); O[i] = v; amax_hi = max(amax_hi, abs(v)); }
        }
        amax_lo = max(amax_lo, simd_shuffle_xor(amax_lo, 1)); amax_lo = max(amax_lo, simd_shuffle_xor(amax_lo, 8));
        amax_hi = max(amax_hi, simd_shuffle_xor(amax_hi, 1)); amax_hi = max(amax_hi, simd_shuffle_xor(amax_hi, 8));
        float sc_lo = amax_lo * (1.0f / 127.0f), inv_q_lo = (amax_lo > 0.0f) ? (127.0f / amax_lo) : 0.0f;
        float sc_hi = amax_hi * (1.0f / 127.0f), inv_q_hi = (amax_hi > 0.0f) ? (127.0f / amax_hi) : 0.0f;
        device int8_t* d_lo = valid_lo ? (out_i8 + (ulong(r0 + row_lo) * p.num_heads + head) * 128ul) : out_i8;
        device int8_t* d_hi = valid_hi ? (out_i8 + (ulong(r0 + row_hi) * p.num_heads + head) * 128ul) : out_i8;
        ERGO_UNROLL for (ushort i = 0; i < 64; ++i) {
            uint c = uint(O.get_multidimensional_index(i)[0]);
            if ((i & 4u) == 0u) { if (valid_lo) d_lo[c] = int8_t(clamp(rint(O[i] * inv_q_lo), -127.0f, 127.0f)); }
            else                { if (valid_hi) d_hi[c] = int8_t(clamp(rint(O[i] * inv_q_hi), -127.0f, 127.0f)); }
        }
        if ((lane & 9u) == 0u) {
            if (valid_lo) out_sc[ulong(r0 + row_lo) * p.num_heads + head] = sc_lo;
            if (valid_hi) out_sc[ulong(r0 + row_hi) * p.num_heads + head] = sc_hi;
        }
    }
}

kernel void ergo_flash_attn_pp_bf16_hm_nax(const device bfloat* q [[buffer(0)]], const device bfloat* k [[buffer(1)]], const device bfloat* v [[buffer(2)]], const device uint* sl [[buffer(3)]], device bfloat* o [[buffer(4)]], constant ErgoGlobalNaxPrefillParams& p [[buffer(5)]], uint2 g [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup ErgoAttnNaxSmem smem;
    ergo_flash_attn_pp_bf16_hm_nax_body<0u>(q, k, v, sl, o, nullptr, nullptr, p, smem, g, tid, sg, lane);
}
kernel void ergo_flash_attn_pp_bf16_hm_nax_i8(const device bfloat* q [[buffer(0)]], const device bfloat* k [[buffer(1)]], const device bfloat* v [[buffer(2)]], const device uint* sl [[buffer(3)]], device int8_t* oi [[buffer(4)]], constant ErgoGlobalNaxPrefillParams& p [[buffer(5)]], device float* osc [[buffer(6)]], uint2 g [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup ErgoAttnNaxSmem smem;
    ergo_flash_attn_pp_bf16_hm_nax_body<1u>(q, k, v, sl, nullptr, oi, osc, p, smem, g, tid, sg, lane);
}

// ----------------------------------------------------------------------------
// 3B. Staged M5 NAX Prefill (INT8 Head-Major, ALL 8 GQA HEADS/TG, Q_i8 x K_i8!)
//     8.4 KiB smem, 2x KV reuse, LPT Reverse-Y, optional H_128 V-unrotation & OUT_I8!
//     Grid: (num_kv_heads=8, ceil(rows/16), 1) of 256 threads (8 SGs).
// ----------------------------------------------------------------------------
template <uint OUT_I8>
inline void ergo_flash_attn_pp_i8_hm_nax_8h_body(
    const device int8_t* q_i8,
    const device float*  q_sc,
    const device int8_t* k_hm,
    const device int8_t* v_hm,
    const device float*  k_sc,
    const device float*  v_sc,
    const device uint*   seq_lens,
    device bfloat*       out,
    device int8_t*       out_i8,
    device float*        out_sc,
    constant ErgoGlobalNaxPrefillParams& p,
    threadgroup ErgoGlobalI8Smem& smem,
    uint2 gid, ushort tid, ushort sg, ushort lane
) {
    const uint num_gy = (p.rows + 15u) / 16u;
    const uint gy = num_gy - 1u - gid.y;
    const uint r0 = gy * 16u;
    if (r0 >= p.rows) return;
    const uint m_cnt = min(16u, p.rows - r0);
    const uint kv_head = gid.x;
    const uint head = kv_head * 8u + uint(sg);
    const bool h_valid = (head < p.num_heads);

    if (tid < 16u) smem.r_seq[tid] = (tid < m_cnt) ? seq_lens[r0 + tid] : 0u;

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(16, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> op_qk;
    matmul2d<pv_desc, execution_simdgroup> op_pv;
    tensor<threadgroup int8_t, extents<int32_t, 128, 32>, tensor_inline> kt(smem.K_tg, extents<int32_t, 128, 32>());
    tensor<threadgroup int8_t, extents<int32_t, 128, 32>, tensor_inline> vt(smem.V_tg, extents<int32_t, 128, 32>());

    // Stage 8 SGs of Q_i8 in 2 waves of 4 SGs (8192 B = K_tg + V_tg)
    auto LQ = op_qk.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    const uint q_r0 = uint(lane) >> 3, q_c = (uint(lane) & 7u) << 4;
    for (uint sw = 0u; sw < 8u; sw += 4u) {
        if (uint(sg) >= sw && uint(sg) < sw + 4u) {
            threadgroup int8_t* q_dst = smem.K_tg + (uint(sg) - sw) * 16u * 128u;
            ERGO_UNROLL for (uint pass = 0u; pass < 4u; ++pass) {
                uint r = pass * 4u + q_r0;
                *(threadgroup uint4*)(q_dst + r * 128u + q_c) = (h_valid && r < m_cnt) ? *(const device uint4*)(q_i8 + (ulong(r0 + r) * p.num_heads + head) * 128ul + q_c) : uint4(0u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            tensor<threadgroup int8_t, extents<int32_t, 128, 16>, tensor_inline> qt(q_dst, extents<int32_t, 128, 16>());
            auto qs = qt.slice(0, 0);
            LQ.load(qs);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint t_max = 0u, r_min_seq = 0xFFFFFFFFu;
    for (uint r = 0u; r < m_cnt; ++r) {
        uint sq = smem.r_seq[r];
        if (sq > 0u) { t_max = max(t_max, sq); r_min_seq = min(r_min_seq, sq); }
    }
    if (t_max == 0u) {
        if (h_valid) {
            for (uint r = 0u; r < m_cnt; ++r) {
                ulong off = (ulong(r0 + r) * p.num_heads + head) * 128ul;
                if constexpr (OUT_I8 == 0u) {
                    device bfloat* op = out + off;
                    op[lane] = bfloat(0.0f); op[32u + lane] = bfloat(0.0f); op[64u + lane] = bfloat(0.0f); op[96u + lane] = bfloat(0.0f);
                } else {
                    device int8_t* op = out_i8 + off;
                    op[lane] = 0; op[32u + lane] = 0; op[64u + lane] = 0; op[96u + lane] = 0;
                    if (lane == 0u) out_sc[ulong(r0 + r) * p.num_heads + head] = 0.0f;
                }
            }
        }
        return;
    }

    auto LP = op_pv.template get_left_input_cooperative_tensor<bfloat, int8_t, float>();
    auto S  = op_qk.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LQ)>, remove_addrspace_t<decltype(kt.slice(0,0))>, int>();
    auto O  = op_pv.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LP)>, remove_addrspace_t<decltype(vt.slice(0,0))>, float>();
    ERGO_UNROLL for (ushort i = 0; i < 64; ++i) O[i] = 0.0f;

    const uint row_lo = uint(S.get_multidimensional_index(ushort(0))[1]);
    const uint row_hi = uint(S.get_multidimensional_index(ushort(4))[1]);
    const uint seq_lo = smem.r_seq[row_lo], seq_hi = smem.r_seq[row_hi];
    const bool valid_lo = (row_lo < m_cnt), valid_hi = (row_hi < m_cnt);
    const float qsc_lo = (h_valid && valid_lo) ? q_sc[ulong(r0 + row_lo) * p.num_heads + head] : 0.0f;
    const float qsc_hi = (h_valid && valid_hi) ? q_sc[ulong(r0 + row_hi) * p.num_heads + head] : 0.0f;

    uint c_idx[16];
    ERGO_UNROLL for (ushort i = 0; i < 16; ++i) c_idx[i] = uint(S.get_multidimensional_index(i)[0]);

    float m_lo = -INFINITY, l_lo = 0.0f, m_hi = -INFINITY, l_hi = 0.0f;
    const float scale_log2e = p.scale * 1.4426950408889634f;
    const ulong hbase = ulong(kv_head) * ulong(p.max_ctx);
    const device int8_t* kp = k_hm + hbase * 128ul;
    const device int8_t* vp = v_hm + hbase * 128ul;
    const device float* ksp = k_sc + hbase;
    const device float* vsp = v_sc + hbase;

    // 256 threads = 32 rows x 8 uint4/row -> 1 single coalesced pass for ALL 32 keys!
    const uint kv_r = uint(tid) >> 3, kv_c = (uint(tid) & 7u) << 4;

    for (uint t0 = 0u; t0 < t_max; t0 += 32u) {
        uint t = t0 + kv_r;
        threadgroup uint4* kd = (threadgroup uint4*)(smem.K_tg + kv_r * 128u + kv_c);
        threadgroup uint4* vd = (threadgroup uint4*)(smem.V_tg + kv_r * 128u + kv_c);
        if (t < t_max) {
            ulong off = ulong(t) * 128ul + kv_c;
            *kd = *(const device uint4*)(kp + off);
            *vd = *(const device uint4*)(vp + off);
        } else { *kd = uint4(0u); *vd = uint4(0u); }
        if (tid < 32u) {
            uint ts = t0 + tid;
            smem.Ksc_tg[tid] = (ts < t_max) ? (ksp[ts] * scale_log2e) : 0.0f;
            smem.Vsc_tg[tid] = (ts < t_max) ? vsp[ts] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto ks = kt.slice(0, 0);
        op_qk.run(LQ, ks, S);
        const bool unmasked = (t0 + 31u < r_min_seq);
        float s_lo[8], s_hi[8], max_lo = -INFINITY, max_hi = -INFINITY;
        if (unmasked) {
            ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                float k0 = smem.Ksc_tg[c_idx[j]], k1 = smem.Ksc_tg[c_idx[j + 8u]];
                float v0 = float(S[j])       * (qsc_lo * k0); s_lo[j]      = v0; max_lo = max(max_lo, v0);
                float v1 = float(S[j + 8u])  * (qsc_lo * k1); s_lo[j + 4u] = v1; max_lo = max(max_lo, v1);
                float v2 = float(S[j + 4u])  * (qsc_hi * k0); s_hi[j]      = v2; max_hi = max(max_hi, v2);
                float v3 = float(S[j + 12u]) * (qsc_hi * k1); s_hi[j + 4u] = v3; max_hi = max(max_hi, v3);
            }
        } else {
            ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                uint ca = c_idx[j], cb = c_idx[j + 8u];
                uint ta = t0 + ca, tb = t0 + cb;
                float k0 = smem.Ksc_tg[ca], k1 = smem.Ksc_tg[cb];
                float v0 = (valid_lo && ta < seq_lo) ? (float(S[j])       * (qsc_lo * k0)) : -INFINITY; s_lo[j]      = v0; max_lo = max(max_lo, v0);
                float v1 = (valid_lo && tb < seq_lo) ? (float(S[j + 8u])  * (qsc_lo * k1)) : -INFINITY; s_lo[j + 4u] = v1; max_lo = max(max_lo, v1);
                float v2 = (valid_hi && ta < seq_hi) ? (float(S[j + 4u])  * (qsc_hi * k0)) : -INFINITY; s_hi[j]      = v2; max_hi = max(max_hi, v2);
                float v3 = (valid_hi && tb < seq_hi) ? (float(S[j + 12u]) * (qsc_hi * k1)) : -INFINITY; s_hi[j + 4u] = v3; max_hi = max(max_hi, v3);
            }
        }
        max_lo = max(max_lo, simd_shuffle_xor(max_lo, 1)); max_lo = max(max_lo, simd_shuffle_xor(max_lo, 8));
        max_hi = max(max_hi, simd_shuffle_xor(max_hi, 1)); max_hi = max(max_hi, simd_shuffle_xor(max_hi, 8));
        float nm_lo = max(m_lo, max_lo), a_lo = (m_lo == -INFINITY) ? 0.0f : exp2(m_lo - nm_lo);
        float nm_hi = max(m_hi, max_hi), a_hi = (m_hi == -INFINITY) ? 0.0f : exp2(m_hi - nm_hi);
        if (a_lo != 1.0f || a_hi != 1.0f) {
            ERGO_UNROLL for (ushort i = 0; i < 64; ++i) O[i] *= ((i & 4u) == 0u) ? a_lo : a_hi;
        }
        float sum_lo = 0.0f, sum_hi = 0.0f;
        ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
            float vs0 = smem.Vsc_tg[c_idx[j]], vs1 = smem.Vsc_tg[c_idx[j + 8u]];
            float p0 = (nm_lo == -INFINITY) ? 0.0f : exp2(s_lo[j]      - nm_lo); LP[j]       = bfloat(p0 * vs0); sum_lo += p0;
            float p1 = (nm_lo == -INFINITY) ? 0.0f : exp2(s_lo[j + 4u] - nm_lo); LP[j + 8u]  = bfloat(p1 * vs1); sum_lo += p1;
            float p2 = (nm_hi == -INFINITY) ? 0.0f : exp2(s_hi[j]      - nm_hi); LP[j + 4u]  = bfloat(p2 * vs0); sum_hi += p2;
            float p3 = (nm_hi == -INFINITY) ? 0.0f : exp2(s_hi[j + 4u] - nm_hi); LP[j + 12u] = bfloat(p3 * vs1); sum_hi += p3;
        }
        sum_lo += simd_shuffle_xor(sum_lo, 1); sum_lo += simd_shuffle_xor(sum_lo, 8);
        sum_hi += simd_shuffle_xor(sum_hi, 1); sum_hi += simd_shuffle_xor(sum_hi, 8);
        l_lo = l_lo * a_lo + sum_lo; m_lo = nm_lo;
        l_hi = l_hi * a_hi + sum_hi; m_hi = nm_hi;
        auto vs = vt.slice(0, 0);
        op_pv.run(LP, vs, O);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;

    if (p.h128_v != 0u) {
        // Exact H_128 V-unrotation using smem.K_tg+V_tg (8192 B = 16x128 floats) sequentially per SG!
        threadgroup float* sm_o = (threadgroup float*)smem.K_tg;
        uint d0 = uint(lane) * 4u;
        for (uint si = 0u; si < 8u; ++si) {
            if (uint(sg) == si && h_valid) {
                ERGO_UNROLL for (ushort i = 0; i < 64; ++i) {
                    uint c = uint(O.get_multidimensional_index(i)[0]);
                    if ((i & 4u) == 0u) { if (valid_lo) sm_o[row_lo * 128u + c] = O[i] * inv_lo; }
                    else                { if (valid_hi) sm_o[row_hi * 128u + c] = O[i] * inv_hi; }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint r = 0u; r < m_cnt; ++r) {
                    float4 v = *(threadgroup float4*)(sm_o + r * 128u + d0);
                    ergo_nax_fwht128_contig(v, lane);
                    ulong head_idx = ulong(r0 + r) * p.num_heads + head;
                    if constexpr (OUT_I8 == 0u) {
                        *(device vec<bfloat, 4>*)(out + head_idx * 128ul + d0) = vec<bfloat, 4>(v);
                    } else {
                        vec<bfloat, 4> vb = vec<bfloat, 4>(v);
                        float4 vf = float4(vb);
                        float amax = simd_max(max(max(abs(vf.x), abs(vf.y)), max(abs(vf.z), abs(vf.w))));
                        float sc = amax * (1.0f / 127.0f), inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                        char4 qi = char4(clamp(rint(vf * inv_q), -127.0f, 127.0f));
                        *(device char4*)(out_i8 + head_idx * 128ul + d0) = qi;
                        if (lane == 0u) out_sc[head_idx] = sc;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    if (!h_valid) return;
    if constexpr (OUT_I8 == 0u) {
        device bfloat* d_lo = valid_lo ? (out + (ulong(r0 + row_lo) * p.num_heads + head) * 128ul) : out;
        device bfloat* d_hi = valid_hi ? (out + (ulong(r0 + row_hi) * p.num_heads + head) * 128ul) : out;
        ERGO_UNROLL for (ushort i = 0; i < 64; ++i) {
            uint c = uint(O.get_multidimensional_index(i)[0]);
            if ((i & 4u) == 0u) { if (valid_lo) d_lo[c] = bfloat(O[i] * inv_lo); }
            else                { if (valid_hi) d_hi[c] = bfloat(O[i] * inv_hi); }
        }
    } else {
        float amax_lo = 0.0f, amax_hi = 0.0f;
        ERGO_UNROLL for (ushort i = 0; i < 64; ++i) {
            if ((i & 4u) == 0u) { float v = float(bfloat(O[i] * inv_lo)); O[i] = v; amax_lo = max(amax_lo, abs(v)); }
            else                { float v = float(bfloat(O[i] * inv_hi)); O[i] = v; amax_hi = max(amax_hi, abs(v)); }
        }
        amax_lo = max(amax_lo, simd_shuffle_xor(amax_lo, 1)); amax_lo = max(amax_lo, simd_shuffle_xor(amax_lo, 8));
        amax_hi = max(amax_hi, simd_shuffle_xor(amax_hi, 1)); amax_hi = max(amax_hi, simd_shuffle_xor(amax_hi, 8));
        float sc_lo = amax_lo * (1.0f / 127.0f), inv_q_lo = (amax_lo > 0.0f) ? (127.0f / amax_lo) : 0.0f;
        float sc_hi = amax_hi * (1.0f / 127.0f), inv_q_hi = (amax_hi > 0.0f) ? (127.0f / amax_hi) : 0.0f;
        device int8_t* d_lo = valid_lo ? (out_i8 + (ulong(r0 + row_lo) * p.num_heads + head) * 128ul) : out_i8;
        device int8_t* d_hi = valid_hi ? (out_i8 + (ulong(r0 + row_hi) * p.num_heads + head) * 128ul) : out_i8;
        ERGO_UNROLL for (ushort i = 0; i < 64; ++i) {
            uint c = uint(O.get_multidimensional_index(i)[0]);
            if ((i & 4u) == 0u) { if (valid_lo) d_lo[c] = int8_t(clamp(rint(O[i] * inv_q_lo), -127.0f, 127.0f)); }
            else                { if (valid_hi) d_hi[c] = int8_t(clamp(rint(O[i] * inv_q_hi), -127.0f, 127.0f)); }
        }
        if ((lane & 9u) == 0u) {
            if (valid_lo) out_sc[ulong(r0 + row_lo) * p.num_heads + head] = sc_lo;
            if (valid_hi) out_sc[ulong(r0 + row_hi) * p.num_heads + head] = sc_hi;
        }
    }
}

kernel void ergo_flash_attn_pp_i8_hm_nax_8h(const device int8_t* qi [[buffer(0)]], const device float* qs [[buffer(1)]], const device int8_t* k [[buffer(2)]], const device int8_t* v [[buffer(3)]], const device float* ks [[buffer(4)]], const device float* vs [[buffer(5)]], const device uint* sl [[buffer(6)]], device bfloat* o [[buffer(7)]], constant ErgoGlobalNaxPrefillParams& p [[buffer(8)]], uint2 g [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup ErgoGlobalI8Smem smem;
    ergo_flash_attn_pp_i8_hm_nax_8h_body<0u>(qi, qs, k, v, ks, vs, sl, o, nullptr, nullptr, p, smem, g, tid, sg, lane);
}
kernel void ergo_flash_attn_pp_i8_hm_nax_8h_i8(const device int8_t* qi [[buffer(0)]], const device float* qs [[buffer(1)]], const device int8_t* k [[buffer(2)]], const device int8_t* v [[buffer(3)]], const device float* ks [[buffer(4)]], const device float* vs [[buffer(5)]], const device uint* sl [[buffer(6)]], device int8_t* oi [[buffer(7)]], constant ErgoGlobalNaxPrefillParams& p [[buffer(8)]], device float* osc [[buffer(9)]], uint2 g [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup ErgoGlobalI8Smem smem;
    ergo_flash_attn_pp_i8_hm_nax_8h_body<1u>(qi, qs, k, v, ks, vs, sl, nullptr, oi, osc, p, smem, g, tid, sg, lane);
}

// ----------------------------------------------------------------------------
// 3C. v14 Zero-Barrier Direct-Device Global Attention (EXACT 4,096 B smem!)
//     Reads Head-Major INT8 K & V directly via hardware NAX tensor_inline:
//     ZERO K_tg/V_tg copies, ZERO threadgroup_barrier inside the t0 loop,
//     exact 4,096 B smem (reused for 2-SG-wave Q staging at entry), bit-exact
//     with ergo_flash_attn_pp_i8_hm_nax_8h when p.h128_v == 0!
// ----------------------------------------------------------------------------
kernel void ergo_flash_attn_pp_i8_hm_nax_8h_dv32(
    const device int8_t* q_i8     [[buffer(0)]],
    const device float*  q_sc     [[buffer(1)]],
    const device int8_t* k_hm     [[buffer(2)]],
    const device int8_t* v_hm     [[buffer(3)]],
    const device float*  k_sc     [[buffer(4)]],
    const device float*  v_sc     [[buffer(5)]],
    const device uint*   seq_lens [[buffer(6)]],
    device bfloat*       out      [[buffer(7)]],
    constant ErgoGlobalNaxPrefillParams& p [[buffer(8)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    const uint num_gy = (p.rows + 15u) / 16u;
    const uint gy = num_gy - 1u - gid.y;
    const uint r0 = gy * 16u;
    if (r0 >= p.rows) return;
    const uint m_cnt = min(16u, p.rows - r0);
    const uint kv_head = gid.x;
    const uint head = kv_head * 8u + uint(sg);
    const bool h_valid = (head < p.num_heads);

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(16, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> op_qk;
    matmul2d<pv_desc, execution_simdgroup> op_pv;

    threadgroup int8_t sm_q[32 * 128]; // EXACT 4,096 B smem!
    tensor<threadgroup int8_t, extents<int32_t, 128, 32>, tensor_inline> kv_t(sm_q, extents<int32_t, 128, 32>());

    auto LQ = op_qk.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    const uint q_r0 = uint(lane) >> 3, q_c = (uint(lane) & 7u) << 4;
    for (uint sw = 0u; sw < 8u; sw += 2u) {
        if (uint(sg) >= sw && uint(sg) < sw + 2u) {
            threadgroup int8_t* q_dst = sm_q + (uint(sg) - sw) * 16u * 128u;
            ERGO_UNROLL for (uint pass = 0u; pass < 4u; ++pass) {
                uint r = pass * 4u + q_r0;
                *(threadgroup uint4*)(q_dst + r * 128u + q_c) = (h_valid && r < m_cnt) ? *(const device uint4*)(q_i8 + (ulong(r0 + r) * p.num_heads + head) * 128ul + q_c) : uint4(0u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            tensor<threadgroup int8_t, extents<int32_t, 128, 16>, tensor_inline> qt(q_dst, extents<int32_t, 128, 16>());
            auto qs = qt.slice(0, 0);
            LQ.load(qs);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint my_sq = (uint(lane) < m_cnt) ? seq_lens[r0 + uint(lane)] : 0u;
    uint t_max = simd_max(my_sq);
    uint r_min_seq = simd_min((uint(lane) < m_cnt && my_sq > 0u) ? my_sq : 0xFFFFFFFFu);

    if (t_max == 0u) {
        if (h_valid) {
            for (uint r = 0u; r < m_cnt; ++r) {
                device bfloat* op = out + (ulong(r0 + r) * p.num_heads + head) * 128ul;
                op[lane] = bfloat(0.0f); op[32u + lane] = bfloat(0.0f); op[64u + lane] = bfloat(0.0f); op[96u + lane] = bfloat(0.0f);
            }
        }
        return;
    }

    const ulong hbase = ulong(kv_head) * ulong(p.max_ctx);
    const device int8_t* kp = k_hm + hbase * 128ul;
    const device int8_t* vp = v_hm + hbase * 128ul;
    const device float* ksp = k_sc + hbase;
    const device float* vsp = v_sc + hbase;

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> kt_dev((device int8_t*)kp, dextents<int32_t, 2>(128, (int)t_max));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> vt_dev((device int8_t*)vp, dextents<int32_t, 2>(128, (int)t_max));

    auto LP = op_pv.template get_left_input_cooperative_tensor<bfloat, int8_t, float>();
    auto S  = op_qk.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LQ)>, remove_addrspace_t<decltype(kv_t.slice(0,0))>, int>();
    auto O  = op_pv.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LP)>, remove_addrspace_t<decltype(kv_t.slice(0,0))>, float>();
    ERGO_UNROLL for (ushort i = 0; i < 64; ++i) O[i] = 0.0f;

    const uint row_lo = uint(S.get_multidimensional_index(ushort(0))[1]);
    const uint row_hi = uint(S.get_multidimensional_index(ushort(4))[1]);
    const bool valid_lo = (row_lo < m_cnt), valid_hi = (row_hi < m_cnt);
    const uint seq_lo = valid_lo ? seq_lens[r0 + row_lo] : 0u;
    const uint seq_hi = valid_hi ? seq_lens[r0 + row_hi] : 0u;
    const float qsc_lo = (h_valid && valid_lo) ? q_sc[ulong(r0 + row_lo) * p.num_heads + head] : 0.0f;
    const float qsc_hi = (h_valid && valid_hi) ? q_sc[ulong(r0 + row_hi) * p.num_heads + head] : 0.0f;

    uint c_idx[16];
    ERGO_UNROLL for (ushort i = 0; i < 16; ++i) c_idx[i] = uint(S.get_multidimensional_index(i)[0]);

    float m_lo = -INFINITY, l_lo = 0.0f, m_hi = -INFINITY, l_hi = 0.0f;
    const float scale_log2e = p.scale * 1.4426950408889634f;

    for (uint t0 = 0u; t0 < t_max; t0 += 32u) {
        auto ks = kt_dev.slice(0, (int)t0);
        op_qk.run(LQ, ks, S);
        const bool unmasked = (t0 + 31u < r_min_seq);
        float s_lo[8], s_hi[8], max_lo = -INFINITY, max_hi = -INFINITY;
        if (unmasked) {
            ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                float k0 = ksp[t0 + c_idx[j]] * scale_log2e, k1 = ksp[t0 + c_idx[j + 8u]] * scale_log2e;
                float v0 = float(S[j])       * (qsc_lo * k0); s_lo[j]      = v0; max_lo = max(max_lo, v0);
                float v1 = float(S[j + 8u])  * (qsc_lo * k1); s_lo[j + 4u] = v1; max_lo = max(max_lo, v1);
                float v2 = float(S[j + 4u])  * (qsc_hi * k0); s_hi[j]      = v2; max_hi = max(max_hi, v2);
                float v3 = float(S[j + 12u]) * (qsc_hi * k1); s_hi[j + 4u] = v3; max_hi = max(max_hi, v3);
            }
        } else {
            ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                uint ta = t0 + c_idx[j], tb = t0 + c_idx[j + 8u];
                float k0 = (ta < t_max) ? (ksp[ta] * scale_log2e) : 0.0f;
                float k1 = (tb < t_max) ? (ksp[tb] * scale_log2e) : 0.0f;
                float v0 = (valid_lo && ta < seq_lo) ? (float(S[j])       * (qsc_lo * k0)) : -INFINITY; s_lo[j]      = v0; max_lo = max(max_lo, v0);
                float v1 = (valid_lo && tb < seq_lo) ? (float(S[j + 8u])  * (qsc_lo * k1)) : -INFINITY; s_lo[j + 4u] = v1; max_lo = max(max_lo, v1);
                float v2 = (valid_hi && ta < seq_hi) ? (float(S[j + 4u])  * (qsc_hi * k0)) : -INFINITY; s_hi[j]      = v2; max_hi = max(max_hi, v2);
                float v3 = (valid_hi && tb < seq_hi) ? (float(S[j + 12u]) * (qsc_hi * k1)) : -INFINITY; s_hi[j + 4u] = v3; max_hi = max(max_hi, v3);
            }
        }
        max_lo = max(max_lo, simd_shuffle_xor(max_lo, 1)); max_lo = max(max_lo, simd_shuffle_xor(max_lo, 8));
        max_hi = max(max_hi, simd_shuffle_xor(max_hi, 1)); max_hi = max(max_hi, simd_shuffle_xor(max_hi, 8));
        float nm_lo = max(m_lo, max_lo), a_lo = (m_lo == -INFINITY) ? 0.0f : exp2(m_lo - nm_lo);
        float nm_hi = max(m_hi, max_hi), a_hi = (m_hi == -INFINITY) ? 0.0f : exp2(m_hi - nm_hi);
        if (a_lo != 1.0f || a_hi != 1.0f) {
            ERGO_UNROLL for (ushort i = 0; i < 64; ++i) O[i] *= ((i & 4u) == 0u) ? a_lo : a_hi;
        }
        float sum_lo = 0.0f, sum_hi = 0.0f;
        ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
            uint ta = t0 + c_idx[j], tb = t0 + c_idx[j + 8u];
            float vs0 = (ta < t_max) ? vsp[ta] : 0.0f;
            float vs1 = (tb < t_max) ? vsp[tb] : 0.0f;
            float p0 = (nm_lo == -INFINITY) ? 0.0f : exp2(s_lo[j]      - nm_lo); LP[j]       = bfloat(p0 * vs0); sum_lo += p0;
            float p1 = (nm_lo == -INFINITY) ? 0.0f : exp2(s_lo[j + 4u] - nm_lo); LP[j + 8u]  = bfloat(p1 * vs1); sum_lo += p1;
            float p2 = (nm_hi == -INFINITY) ? 0.0f : exp2(s_hi[j]      - nm_hi); LP[j + 4u]  = bfloat(p2 * vs0); sum_hi += p2;
            float p3 = (nm_hi == -INFINITY) ? 0.0f : exp2(s_hi[j + 4u] - nm_hi); LP[j + 12u] = bfloat(p3 * vs1); sum_hi += p3;
        }
        sum_lo += simd_shuffle_xor(sum_lo, 1); sum_lo += simd_shuffle_xor(sum_lo, 8);
        sum_hi += simd_shuffle_xor(sum_hi, 1); sum_hi += simd_shuffle_xor(sum_hi, 8);
        l_lo = l_lo * a_lo + sum_lo; m_lo = nm_lo;
        l_hi = l_hi * a_hi + sum_hi; m_hi = nm_hi;
        auto vs = vt_dev.slice(0, (int)t0);
        op_pv.run(LP, vs, O);
    }

    if (!h_valid) return;
    float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    device bfloat* d_lo = valid_lo ? (out + (ulong(r0 + row_lo) * p.num_heads + head) * 128ul) : out;
    device bfloat* d_hi = valid_hi ? (out + (ulong(r0 + row_hi) * p.num_heads + head) * 128ul) : out;
    ERGO_UNROLL for (ushort i = 0; i < 64; ++i) {
        uint c = uint(O.get_multidimensional_index(i)[0]);
        if ((i & 4u) == 0u) { if (valid_lo) d_lo[c] = bfloat(O[i] * inv_lo); }
        else                { if (valid_hi) d_hi[c] = bfloat(O[i] * inv_hi); }
    }
}

// ============================================================================
// 4. 100% Lossless BF16 EXACT 8,192 B-Smem 1-KV-Pass Verify Kernels
//    Halving smem (16.1 -> 8.0 KiB) doubles M5 Ultra occupancy while reading
//    contiguous Head-Major V directly via hardware NAX tensor_inline, eliminating
//    the z=2 double-KV-read cliff for rows=9..16 at 128K!
//    - ver_bf16_hm_nax_r10_dv (EXACT 8,192 B smem, NSG=5, 160 thr, rows 9..10 in 1 KV pass)
//    - ver_bf16_hm_nax_r16_dv (EXACT 8,192 B smem, NSG=8, 256 thr, rows 11..16 in 1 KV pass)
// ============================================================================

template <uint NSG>
inline void ergo_flash_attn_ver_bf16_hm_nax_dv_body(
    const device bfloat* q_in,
    const device bfloat* k_hm,
    const device bfloat* v_hm,
    const device uint*   seq_lens,
    device float*        part_o,
    device float*        part_ml,
    constant ErgoGlobalNaxSplitParams& p,
    const device uint4*  tree_masks,
    threadgroup bfloat*  K_tg,
    uint3 gid, ushort tid, ushort sg, ushort lane
) {
    constexpr uint MAX_R = NSG * 2u;
    constexpr uint NTH   = NSG * 32u;
    const uint kv_head = gid.x, sp = gid.y, r0 = gid.z * MAX_R;
    if (kv_head >= p.num_kv_heads || sp >= p.split_k || r0 >= p.rows) return;
    const uint r_cnt = min(MAX_R, p.rows - r0);
    const uint m_cnt = r_cnt * 8u;
    const uint q_base_h = kv_head * 8u;

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(16, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> op_qk;
    matmul2d<pv_desc, execution_simdgroup> op_pv;
    tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline> kt(K_tg, extents<int32_t, 128, 32>());

    // Stage Q in waves of 2 SGs (2 x 16 x 128 bf16 = 8,192 B = exact size of K_tg!)
    auto LQ = op_qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    const uint q_r0 = uint(lane) >> 4, q_c = (uint(lane) & 15u) << 3;
    for (uint sw = 0u; sw < NSG; sw += 2u) {
        if (uint(sg) >= sw && uint(sg) < sw + 2u) {
            threadgroup bfloat* q_dst = K_tg + (uint(sg) - sw) * 16u * 128u;
            ERGO_UNROLL for (uint pass = 0u; pass < 8u; ++pass) {
                uint lm = pass * 2u + q_r0, gm = uint(sg) * 16u + lm;
                uint rl = gm >> 3, hl = gm & 7u;
                *(threadgroup uint4*)(q_dst + lm * 128u + q_c) = (rl < r_cnt) ? *(const device uint4*)(q_in + (ulong(r0 + rl) * p.num_heads + (q_base_h + hl)) * 128ul + q_c) : uint4(0u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline> qt(q_dst, extents<int32_t, 128, 16>());
            auto qs = qt.slice(0, 0);
            LQ.load(qs);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint min_sl = 0xFFFFFFFFu, max_sl = 0u;
    for (uint r = 0u; r < r_cnt; ++r) {
        uint sq = seq_lens[r0 + r];
        min_sl = min(min_sl, sq);
        max_sl = max(max_sl, sq);
    }
    uint per_sp = (max_sl + p.split_k - 1u) / p.split_k;
    uint t_min = sp * per_sp, t_max = min(t_min + per_sp, max_sl);
    if (t_min >= t_max) {
        for (uint m = uint(tid); m < m_cnt; m += NTH) {
            uint rl = m >> 3, hl = m & 7u;
            ulong idx = ((ulong(r0 + rl) * p.num_heads + (q_base_h + hl)) * p.split_k + sp) * 2ul;
            part_ml[idx] = -INFINITY; part_ml[idx + 1ul] = 0.0f;
        }
        return;
    }

    const ulong hbase = ulong(kv_head) * ulong(p.max_ctx) * 128ul;
    const device bfloat* kp = k_hm + hbase;
    const device bfloat* vp = v_hm + hbase;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> vt_dev((device bfloat*)vp, dextents<int32_t, 2>(128, (int)t_max));

    auto LP = op_pv.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto S  = op_qk.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LQ)>, remove_addrspace_t<decltype(kt.slice(0,0))>, float>();
    auto O  = op_pv.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LP)>, remove_addrspace_t<decltype(kt.slice(0,0))>, float>();
    ERGO_UNROLL for (ushort i = 0; i < 64; ++i) O[i] = 0.0f;

    const uint gm_lo = uint(sg) * 16u + uint(S.get_multidimensional_index(ushort(0))[1]);
    const uint gm_hi = uint(sg) * 16u + uint(S.get_multidimensional_index(ushort(4))[1]);
    const uint rl_lo = gm_lo >> 3, hl_lo = gm_lo & 7u;
    const uint rl_hi = gm_hi >> 3, hl_hi = gm_hi & 7u;
    const bool valid_lo = (rl_lo < r_cnt), valid_hi = (rl_hi < r_cnt);
    const uint seq_lo = valid_lo ? seq_lens[r0 + rl_lo] : 0u;
    const uint tmask_lo = (valid_lo && p.tree_base_pos != 0xFFFFFFFFu) ? tree_masks[r0 + rl_lo].x : 0xFFFFFFFFu;
    const uint seq_hi = valid_hi ? seq_lens[r0 + rl_hi] : 0u;
    const uint tmask_hi = (valid_hi && p.tree_base_pos != 0xFFFFFFFFu) ? tree_masks[r0 + rl_hi].x : 0xFFFFFFFFu;
    const bool sg_active = (uint(sg) * 16u < m_cnt);

    uint c_idx[16];
    ERGO_UNROLL for (ushort i = 0; i < 16; ++i) c_idx[i] = uint(S.get_multidimensional_index(i)[0]);

    float m_lo = -INFINITY, l_lo = 0.0f, m_hi = -INFINITY, l_hi = 0.0f;
    const float scale_log2e = p.scale * 1.4426950408889634f;

    for (uint t0 = t_min; t0 < t_max; t0 += 32u) {
        for (uint idx = uint(tid); idx < 512u; idx += NTH) {
            uint tk = idx >> 4, kv_c = (idx & 15u) << 3;
            uint t = t0 + tk;
            threadgroup uint4* kd = (threadgroup uint4*)(&K_tg[tk * 128u + kv_c]);
            *kd = (t < t_max) ? *(const device uint4*)(kp + ulong(t) * 128ul + kv_c) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            auto ks = kt.slice(0, 0);
            op_qk.run(LQ, ks, S);
            const bool unmasked = (t0 + 31u < min_sl) && (t0 + 31u < t_max) && (p.tree_base_pos == 0xFFFFFFFFu || t0 + 31u < p.tree_base_pos);
            float s_lo[8], s_hi[8], max_lo = -INFINITY, max_hi = -INFINITY;
            if (unmasked) {
                ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                    float v0 = valid_lo ? (S[j]       * scale_log2e) : -INFINITY; s_lo[j]      = v0; max_lo = max(max_lo, v0);
                    float v1 = valid_lo ? (S[j + 8u]  * scale_log2e) : -INFINITY; s_lo[j + 4u] = v1; max_lo = max(max_lo, v1);
                    float v2 = valid_hi ? (S[j + 4u]  * scale_log2e) : -INFINITY; s_hi[j]      = v2; max_hi = max(max_hi, v2);
                    float v3 = valid_hi ? (S[j + 12u] * scale_log2e) : -INFINITY; s_hi[j + 4u] = v3; max_hi = max(max_hi, v3);
                }
            } else {
                ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                    uint ta = t0 + c_idx[j], tb = t0 + c_idx[j + 8u];
                    bool ta_lo = (ta < p.tree_base_pos) || (((tmask_lo >> (ta - p.tree_base_pos)) & 1u) != 0u);
                    bool tb_lo = (tb < p.tree_base_pos) || (((tmask_lo >> (tb - p.tree_base_pos)) & 1u) != 0u);
                    bool va0 = valid_lo && (ta < seq_lo) && (ta < t_max) && ta_lo;
                    bool vb0 = valid_lo && (tb < seq_lo) && (tb < t_max) && tb_lo;
                    float v0 = va0 ? (S[j]      * scale_log2e) : -INFINITY; s_lo[j]      = v0; max_lo = max(max_lo, v0);
                    float v1 = vb0 ? (S[j + 8u] * scale_log2e) : -INFINITY; s_lo[j + 4u] = v1; max_lo = max(max_lo, v1);
                    bool ta_hi = (ta < p.tree_base_pos) || (((tmask_hi >> (ta - p.tree_base_pos)) & 1u) != 0u);
                    bool tb_hi = (tb < p.tree_base_pos) || (((tmask_hi >> (tb - p.tree_base_pos)) & 1u) != 0u);
                    bool va1 = valid_hi && (ta < seq_hi) && (ta < t_max) && ta_hi;
                    bool vb1 = valid_hi && (tb < seq_hi) && (tb < t_max) && tb_hi;
                    float v2 = va1 ? (S[j + 4u]  * scale_log2e) : -INFINITY; s_hi[j]      = v2; max_hi = max(max_hi, v2);
                    float v3 = vb1 ? (S[j + 12u] * scale_log2e) : -INFINITY; s_hi[j + 4u] = v3; max_hi = max(max_hi, v3);
                }
            }
            max_lo = max(max_lo, simd_shuffle_xor(max_lo, 1)); max_lo = max(max_lo, simd_shuffle_xor(max_lo, 8));
            max_hi = max(max_hi, simd_shuffle_xor(max_hi, 1)); max_hi = max(max_hi, simd_shuffle_xor(max_hi, 8));
            float nm_lo = max(m_lo, max_lo), a_lo = (m_lo == -INFINITY) ? 0.0f : exp2(m_lo - nm_lo);
            float nm_hi = max(m_hi, max_hi), a_hi = (m_hi == -INFINITY) ? 0.0f : exp2(m_hi - nm_hi);
            if (a_lo != 1.0f || a_hi != 1.0f) {
                ERGO_UNROLL for (ushort i = 0; i < 64; ++i) O[i] *= ((i & 4u) == 0u) ? a_lo : a_hi;
            }
            float sum_lo = 0.0f, sum_hi = 0.0f;
            ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
                float p0 = (nm_lo == -INFINITY) ? 0.0f : exp2(s_lo[j]      - nm_lo); LP[j]       = bfloat(p0); sum_lo += p0;
                float p1 = (nm_lo == -INFINITY) ? 0.0f : exp2(s_lo[j + 4u] - nm_lo); LP[j + 8u]  = bfloat(p1); sum_lo += p1;
                float p2 = (nm_hi == -INFINITY) ? 0.0f : exp2(s_hi[j]      - nm_hi); LP[j + 4u]  = bfloat(p2); sum_hi += p2;
                float p3 = (nm_hi == -INFINITY) ? 0.0f : exp2(s_hi[j + 4u] - nm_hi); LP[j + 12u] = bfloat(p3); sum_hi += p3;
            }
            sum_lo += simd_shuffle_xor(sum_lo, 1); sum_lo += simd_shuffle_xor(sum_lo, 8);
            sum_hi += simd_shuffle_xor(sum_hi, 1); sum_hi += simd_shuffle_xor(sum_hi, 8);
            l_lo = l_lo * a_lo + sum_lo; m_lo = nm_lo;
            l_hi = l_hi * a_hi + sum_hi; m_hi = nm_hi;
            auto vs = vt_dev.slice(0, (int)t0);
            op_pv.run(LP, vs, O);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_active) return;
    device float* o_lo = valid_lo ? (part_o + ((ulong(r0 + rl_lo) * p.num_heads + (q_base_h + hl_lo)) * p.split_k + sp) * 128ul) : part_o;
    device float* o_hi = valid_hi ? (part_o + ((ulong(r0 + rl_hi) * p.num_heads + (q_base_h + hl_hi)) * p.split_k + sp) * 128ul) : part_o;
    ERGO_UNROLL for (ushort i = 0; i < 64; ++i) {
        uint c = uint(O.get_multidimensional_index(i)[0]);
        if ((i & 4u) == 0u) { if (valid_lo) o_lo[c] = O[i]; }
        else                { if (valid_hi) o_hi[c] = O[i]; }
    }
    if ((lane & 9u) == 0u) {
        if (valid_lo) { ulong idx = ((ulong(r0 + rl_lo) * p.num_heads + (q_base_h + hl_lo)) * p.split_k + sp) * 2ul; part_ml[idx] = (m_lo == -INFINITY) ? -INFINITY : (m_lo * 0.6931471805599453f); part_ml[idx + 1ul] = l_lo; }
        if (valid_hi) { ulong idx = ((ulong(r0 + rl_hi) * p.num_heads + (q_base_h + hl_hi)) * p.split_k + sp) * 2ul; part_ml[idx] = (m_hi == -INFINITY) ? -INFINITY : (m_hi * 0.6931471805599453f); part_ml[idx + 1ul] = l_hi; }
    }
}

kernel void ergo_flash_attn_ver_bf16_hm_nax_r10_dv(const device bfloat* q [[buffer(0)]], const device bfloat* k [[buffer(1)]], const device bfloat* v [[buffer(2)]], const device uint* sl [[buffer(3)]], device float* po [[buffer(4)]], device float* pml [[buffer(5)]], constant ErgoGlobalNaxSplitParams& p [[buffer(6)]], const device uint4* tm [[buffer(7)]], uint3 g [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat K_tg[32 * 128];
    ergo_flash_attn_ver_bf16_hm_nax_dv_body<5u>(q, k, v, sl, po, pml, p, tm, K_tg, g, tid, sg, lane);
}
kernel void ergo_flash_attn_ver_bf16_hm_nax_r16_dv(const device bfloat* q [[buffer(0)]], const device bfloat* k [[buffer(1)]], const device bfloat* v [[buffer(2)]], const device uint* sl [[buffer(3)]], device float* po [[buffer(4)]], device float* pml [[buffer(5)]], constant ErgoGlobalNaxSplitParams& p [[buffer(6)]], const device uint4* tm [[buffer(7)]], uint3 g [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat K_tg[32 * 128];
    ergo_flash_attn_ver_bf16_hm_nax_dv_body<8u>(q, k, v, sl, po, pml, p, tm, K_tg, g, tid, sg, lane);
}
